"""train.py - one training script for both models.

    python train/train.py --model lstm
    python train/train.py --model logreg
    python train/train.py --model lstm --labels full_labels_5s        (5 s window, 50 boxes)
    python train/train.py --model lstm --smoke                         (tiny quick test run)
    python train/train.py --model lstm --dropout 0.3 --noise 1 --tag tune/h64_d03_n1   (tuning run)

Same for both models: data, episode split, 2 s causal windows, train-only standardization,
masked log-loss, optimizer, early stopping on validation loss, and scoring.
Each run writes results/<run name>/: config.json, train_log.csv, best.pt (model + standardization),
report_val.txt, metrics_val.json, evaluation_val.png.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import (Cache, WindowBatcher, bias_levels, filter_eps, fit_standardizer, hazard_rate, noise_levels,  # noqa: E402
                  parse_spec, select_signals, standardize, window_ends)
from evaluate import evaluate_run  # noqa: E402
from loss import masked_bce  # noqa: E402
from models import build_model, init_output_bias, n_params  # noqa: E402

ROOT = os.path.expanduser("~/go2_fall_countdown")


def git_version():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "describe", "--always", "--dirty", "--tags"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(arr, size):
    for i in range(0, len(arr), size):
        yield arr[i:i + size]


@torch.no_grad()
def mean_loss(model, batcher, ends, size):
    model.eval()
    tot, n = 0.0, 0
    for e in batches(ends, size):
        x, y = batcher.get(e)
        m = (y >= 0).sum().item()
        tot += masked_bce(model(x), y).item() * m
        n += m
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "logreg", "mlp", "tcn", "tilt"], required=True)
    ap.add_argument("--cache", default=f"{ROOT}/data/full_cache")
    ap.add_argument("--labels", default="full_labels", help="full_labels (3 s) or full_labels_5s (5 s)")
    ap.add_argument("--win", type=int, default=100, help="input window in steps (100 = 2 s)")
    ap.add_argument("--stride", type=int, default=5, help="training windows every N steps (shifted each epoch)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4, help="stop after this many epochs without a better validation loss")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4, help="weight decay (L2)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--short", type=int, default=25, help="logreg: short summary window in steps (25 = 0.5 s)")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="training augmentation: uniform sensor noise, 1 = standard level (gyro 0.2 rad/s, ...), 0 = off")
    ap.add_argument("--alarm_thr", type=float, default=None, help="default: chosen on validation (max F1)")
    ap.add_argument("--alarm_min_on", type=int, default=5, help="steps the alarm must hold (5 = 0.1 s)")
    ap.add_argument("--score_from_step", type=int, default=0,
                    help="final scoring starts at this step at the earliest (window-length test: 199 for all)")
    ap.add_argument("--signals", default="all", help="sensor groups to use: all, or e.g. gyro,acc,grav (step 3)")
    ap.add_argument("--exclude", default="", help="leave out of training AND validation, e.g. cause:push (step 4)")
    ap.add_argument("--augment", default="", help="realistic corruption while training, e.g. bias=1,delay=2,drop=0.05")
    ap.add_argument("--tag", default="", help="extra name for the run folder, e.g. tune/h64_d03")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data_on_gpu", type=int, default=1, help="1 = keep all data on the GPU (fast), 0 = in normal memory")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the code: 300 episodes, 2 epochs")
    a = ap.parse_args()

    set_seed(a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        print("WARNING: no GPU found, running on the CPU (slow)")
        a.data_on_gpu = 0
    data_dev = dev if a.data_on_gpu else torch.device("cpu")
    torch.backends.cudnn.benchmark = True

    base = f"{a.model}_{a.labels}_w{a.win}_s{a.seed}" + ("_smoke" if a.smoke else "")
    name = a.out or (f"{ROOT}/results/{a.tag}" if a.tag else f"{ROOT}/results/{base}")
    os.makedirs(name, exist_ok=True)

    # ---- data ----
    t0 = time.time()
    cache = Cache(a.cache, a.labels)
    select_signals(cache, a.signals)
    train_eps, val_eps = cache.episodes("train"), cache.episodes("val")
    if a.exclude:
        train_eps = filter_eps(cache, train_eps, exclude=a.exclude)
        val_eps = filter_eps(cache, val_eps, exclude=a.exclude)
        print(f"left out of training and validation: {a.exclude}")
    if a.smoke:
        rng = np.random.default_rng(a.seed)
        train_eps = np.sort(rng.choice(train_eps, min(300, len(train_eps)), replace=False))
        val_eps = np.sort(rng.choice(val_eps, min(100, len(val_eps)), replace=False))
        a.epochs = 2
    print(f"data: {len(train_eps)} train / {len(val_eps)} val episodes, {cache.n_box} boxes of {cache.box} s, "
          f"window {a.win} steps = {a.win * cache.dt:g} s  ({time.time() - t0:.0f} s to load)")

    mean, std = fit_standardizer(cache, train_eps)                        # TRAIN episodes only
    Z, clipped = standardize(cache.X, mean, std)
    print(f"standardized with train statistics; clipped share {clipped * 100:.4f}%")
    batcher = WindowBatcher(Z, cache.Y, a.win, dev, data_dev, ep_start=cache.ep_start if a.augment else None)
    del Z

    val_ends, _ = window_ends(cache, val_eps, a.win, stride=a.stride, phase=0)
    tr_ends0, _ = window_ends(cache, train_eps, a.win, stride=a.stride, phase=0)
    rate = hazard_rate(cache.Y, tr_ends0)
    print(f"windows per epoch: train {len(tr_ends0):,}  val {len(val_ends):,}   average danger rate per box {rate:.5f}")

    # ---- model ----
    model = build_model(a.model, len(cache.signals), cache.n_box, a).to(dev)
    if hasattr(model, "in_mean"):                                        # tilt rule: physical units back
        model.in_mean.copy_(torch.from_numpy(mean)); model.in_std.copy_(torch.from_numpy(std))
    if hasattr(model, "fit_feature_standardizer"):
        model.fit_feature_standardizer(batcher.get(e)[0] for e in batches(tr_ends0, 8192))   # TRAIN windows only
    init_output_bias(model, rate)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    noise = torch.tensor(noise_levels(cache.signals) / std * a.noise, device=dev) if a.noise > 0 else None
    if noise is not None:
        print(f"training with sensor noise x{a.noise:g} (validation stays clean)")
    aug = None
    if a.augment:
        sp = parse_spec(a.augment)
        aug = {"delay": int(sp.get("delay", 0)), "drop": sp.get("drop", 0.0),
               "bias": torch.tensor(bias_levels(cache.signals) / std * sp["bias"], device=dev) if sp.get("bias") else None}
        print(f"training with realistic corruption: {a.augment}")
    print(f"model {a.model}: {n_params(model):,} trainable numbers")

    cfg = vars(a).copy()
    cfg.update({"n_box": cache.n_box, "box_s": cache.box, "dt": cache.dt, "signals": cache.signals,
                "n_train_eps": int(len(train_eps)), "n_val_eps": int(len(val_eps)), "code_version": git_version(),
                "clipped_share": clipped, "hazard_rate": rate, "n_params": n_params(model),
                "torch": torch.__version__, "device": str(dev)})
    with open(os.path.join(name, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)

    # ---- training ----
    log_path = os.path.join(name, "train_log.csv")
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "train_loss", "val_loss", "lr", "seconds"])
    best, bad = float("inf"), 0
    rng = np.random.default_rng(a.seed)
    for ep in range(1, a.epochs + 1):
        t1 = time.time()
        ends, _ = window_ends(cache, train_eps, a.win, stride=a.stride, phase=int(rng.integers(a.stride)))
        ends = ends[rng.permutation(len(ends))]
        model.train()
        tot, n = 0.0, 0
        for e in batches(ends, a.batch):
            x, y = batcher.get(e, noise, aug)
            loss = masked_bce(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); n += 1
        tr_loss = tot / max(n, 1)
        va_loss = mean_loss(model, batcher, val_ends, 1024)
        lr_now = opt.param_groups[0]["lr"]
        sched.step(va_loss)
        sec = time.time() - t1
        better = va_loss < best - 1e-6
        print(f"epoch {ep:3d}  train loss {tr_loss:.5f}  val loss {va_loss:.5f}  lr {lr_now:.1e}  {sec:.0f} s"
              + ("  *best" if better else ""))
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow([ep, f"{tr_loss:.6f}", f"{va_loss:.6f}", f"{lr_now:.2e}", f"{sec:.1f}"])
        if better:
            best, bad = va_loss, 0
            torch.save({"model": model.state_dict(), "mean": mean.tolist(), "std": std.tolist(),
                        "n_box": cache.n_box, "epoch": ep, "val_loss": va_loss}, os.path.join(name, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"stopping: no better validation loss for {a.patience} epochs")
                break

    # ---- scoring on the validation episodes, every step ----
    del batcher
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"\nscoring the best model (val loss {best:.5f}) on every validation step ...")
    if a.smoke:
        # score only the smoke episodes: mark the others so evaluate_run skips them
        keep = set(val_eps.tolist())
        for i, m in enumerate(cache.meta):
            if m["split"] == "val" and i not in keep:
                m["split"] = "val_unused"
        smoke_cache = os.path.join(name, "_smoke_cache")
        _write_smoke_cache(cache, smoke_cache)
        evaluate_run(name, smoke_cache, "val", a.device, a.alarm_thr, min_on=a.alarm_min_on, exclude=a.exclude or None)
    else:
        evaluate_run(name, a.cache, "val", a.device, a.alarm_thr, min_on=a.alarm_min_on, exclude=a.exclude or None)
    print(f"\nall results in {name}")


def _write_smoke_cache(cache, path):
    """Small cache with only the smoke validation episodes (keeps the smoke test fast)."""
    os.makedirs(path, exist_ok=True)
    eps = cache.episodes("val")
    rows = np.concatenate([np.arange(cache.ep_start[e], cache.ep_start[e + 1]) for e in eps])
    lens = [cache.ep_start[e + 1] - cache.ep_start[e] for e in eps]
    np.save(os.path.join(path, "X.npy"), cache.X[rows])
    np.save(os.path.join(path, f"Y_{cache.labels}.npy"), cache.Y[rows])
    np.save(os.path.join(path, "ep_start.npy"), np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
    meta = [cache.meta[e] for e in eps]
    with open(os.path.join(path, "meta.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(meta[0].keys()))
        w.writeheader(); w.writerows(meta)
    with open(os.path.join(path, "info.json"), "w") as fh:
        json.dump(cache.info, fh)


if __name__ == "__main__":
    main()
