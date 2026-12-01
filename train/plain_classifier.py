"""plain_classifier.py - survival head vs a plain yes/no classifier (post hoc, exploratory).

Plan: prereg/PREREG_plain_classifier.md (written before any run).

    python train/plain_classifier.py check                 (self-test, needs no data and no GPU)
    python train/plain_classifier.py train --seed 0        (one run; do seeds 0..4)
    python train/plain_classifier.py score                 (locked test set, all finished runs)

The only difference to the main LSTM runs is the loss.
  survival head: output k = danger in box k.      loss = log-loss on "did it fall IN box k"
                 chance of falling within k boxes = 1 - (1-d_1)...(1-d_k)
  plain yes/no : output k = chance of falling WITHIN the first k boxes, read directly.
                 loss = log-loss on "did it fall within k boxes" (yes / no / unknown)
Same network, same data, same settings, same seed (settings are copied from the main run's config.json).
train.py is not edited: this script swaps its loss function and calls its main().
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.expanduser("~/go2_fall_countdown")
RES = f"{ROOT}/results"
SEEDS = [0, 1, 2, 3, 4]


def ref_run(seed):
    """The main-table LSTM run with this seed (same list as stats.py SETS['main'])."""
    return "tune/h64_d03_wd1e-3_n1" if seed == 0 else f"seeds/lstm_s{seed}"


def plain_run(seed):
    return f"plain/lstm_s{seed}"


# ---------------- the labels and the loss ----------------

def _as_int(y):
    return y.long() if hasattr(y, "long") else np.asarray(y).astype(np.int64)


def cumulative_labels(y):
    """y: (B, n_box) with 1 = fell in this box, 0 = survived this box, -1 = unknown (after a fall, or after the end).
    Returns (pos, keep), both (B, n_box) bool, for the question 'does it fall within the first k boxes?':
      pos  = a fall happened in boxes 1..k            -> answer yes
      keep = answer known: yes, or all of boxes 1..k observed and survived (no)
    Same rule as evaluate.horizon_rows."""
    y = _as_int(y)
    pos = ((y == 1) * 1).cumsum(1) > 0
    neg = ((y == 0) * 1).cumprod(1) > 0
    return pos, pos | neg


def cumulative_bce(logits, y):
    """Drop-in replacement for loss.masked_bce: plain yes/no log-loss for 'fall within the first k boxes'."""
    import torch.nn.functional as F
    pos, keep = cumulative_labels(y)
    cell = F.binary_cross_entropy_with_logits(logits, pos.float(), reduction="none")
    m = keep.float()
    return (cell * m).sum() / m.sum().clamp(min=1.0)


# ---------------- train ----------------

def train_cmd(seed):
    path = f"{RES}/{ref_run(seed)}/config.json"
    with open(path) as fh:
        cfg = json.load(fh)
    if cfg["model"] != "lstm" or int(cfg["seed"]) != seed:
        sys.exit(f"{path}: expected an lstm run with seed {seed}, found {cfg['model']} / seed {cfg['seed']}")
    argv = ["--model", "lstm"]
    for key in ("cache", "labels", "win", "stride", "batch", "epochs", "patience", "lr", "wd", "hidden",
                "layers", "dropout", "noise", "alarm_min_on", "seed", "device", "data_on_gpu"):
        argv += [f"--{key}", str(cfg[key])]
    for key in ("exclude", "augment"):
        if cfg.get(key):
            argv += [f"--{key}", str(cfg[key])]
    if cfg.get("score_from_step"):
        argv += ["--score_from_step", str(cfg["score_from_step"])]
    argv += ["--tag", plain_run(seed)]
    print("settings copied from", path)
    print("train.py", " ".join(argv))
    import train as T
    T.masked_bce = cumulative_bce                       # the one change
    T.evaluate_run = lambda *a, **k: print("(scoring is done later: plain_classifier.py score)")
    sys.argv = ["train.py"] + argv
    T.main()


# ---------------- score ----------------

def predict_plain(run):
    """Like stats.predict_cached, but the outputs are read directly as 'chance within k boxes'."""
    import stats as S
    path = os.path.join(RES, run, f"pred_{S.SPLIT}_s{S.STRIDE}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    import argparse as ap_
    import torch
    import evaluate as ev
    from data import Cache, WindowBatcher, select_signals, standardize, window_ends
    from models import build_model
    rd = os.path.join(RES, run)
    cfg = json.load(open(os.path.join(rd, "config.json")))
    ck = torch.load(os.path.join(rd, "best.pt"), map_location="cpu", weights_only=False)
    cache = Cache(S.CACHE, S.LABELS)
    select_signals(cache, cfg.get("signals", "all"))
    model = build_model(cfg["model"], len(cache.signals), cache.n_box, ap_.Namespace(**cfg))
    model.load_state_dict(ck["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    Z, _ = standardize(cache.X, np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32))
    b = WindowBatcher(Z, cache.Y, cfg["win"], dev, dev)
    eps = cache.episodes(S.SPLIT)
    ends, owner = window_ends(cache, eps, cfg["win"], stride=1, first=cfg.get("score_from_step", 0))
    ends, owner = ends[::S.STRIDE], owner[::S.STRIDE]
    C = ev.predict(model, b, ends).astype(np.float32)   # NO cumulative product: the outputs are the chances
    out = {"C": C, "Y": cache.Y[ends], "owner": owner, "t": ((ends - cache.ep_start[owner]) * cache.dt).astype(np.float32)}
    np.savez_compressed(path, **out)
    del b
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def monotone_stats(C):
    """Chance within k boxes should never go DOWN as k grows. Share of rows where it does, and how far."""
    d = np.diff(C.astype(np.float64), axis=1)
    bad = (d < -1e-6).any(1)
    drop = np.maximum(0.0, -d.min(1)) + 0.0          # + 0.0 turns -0.0 into 0.0
    return 100.0 * float(bad.mean()), float(drop.mean()), float(drop.max())


def run_metrics(C, Y, masks, rows, time, event, kt):
    import evaluate as ev
    import stats as S
    out = dict(S.scores(C, masks, rows))
    for h in (1.0, 3.0):
        k, keep, pos = masks[h]
        s, l = C[keep, k - 1], pos[keep]
        out[f"Brier {h:g} s"] = float(np.mean((s - l) ** 2))
        out[f"ECE {h:g} s"] = ev.calibration(s, l.astype(np.float64))[1]
    out["Integrated Brier"] = S.integrated_brier(C, Y)
    out["C-index"] = S.c_index(C[kt, -1].astype(np.float64), time[kt], event[kt])
    pct, mean_drop, max_drop = monotone_stats(C)
    out["rows not monotone %"], out["mean drop"], out["max drop"] = pct, mean_drop, max_drop
    return out


def score_cmd(boot, seed0):
    import stats as S
    surv, plain = [], []
    for s in SEEDS:
        for lst, run, fn in ((surv, ref_run(s), S.predict_cached), (plain, plain_run(s), predict_plain)):
            if os.path.exists(os.path.join(RES, run, "best.pt")):
                lst.append((s, fn(run)))
            else:
                print(f"missing: {run}")
    have = sorted(set(s for s, _ in surv) & set(s for s, _ in plain))
    if not have:
        sys.exit("no seed has both runs finished")
    surv = [p for s, p in surv if s in have]
    plain = [p for s, p in plain if s in have]
    base = surv[0]
    Y, owner, t = base["Y"], base["owner"], base["t"]
    for p in surv + plain:
        if len(p["owner"]) != len(owner) or not np.array_equal(p["owner"], owner):
            sys.exit("scored rows differ between runs")
    groups = {"Survival head (main LSTM)": surv,
              "Plain yes/no classifier": plain,
              "Plain + running max": [{"C": np.maximum.accumulate(p["C"], axis=1)} for p in plain]}
    meta = S.episode_meta()
    masks = S.horizon_masks(Y)
    time, event, kt = S.survival_times(t, owner, meta)
    all_rows = np.arange(len(owner))
    point = {}
    for g, ps in groups.items():
        per = [run_metrics(p["C"], Y, masks, all_rows, time, event, kt) for p in ps]
        point[g] = {k: (float(np.mean([x[k] for x in per])), float(np.std([x[k] for x in per], ddof=1)) if len(per) > 1 else 0.0)
                    for k in per[0]}
        print("  point estimates done:", g)
    keys = [k for k in point[next(iter(point))] if k.startswith(("AUROC", "AP"))]
    eps = np.unique(owner)
    starts = np.searchsorted(owner, eps)
    stops = np.r_[starts[1:], len(owner)]
    rng = np.random.default_rng(seed0)
    bs = {g: {k: [] for k in keys} for g in groups}
    for b in range(boot):
        pick = rng.integers(0, len(eps), len(eps))
        rows = np.concatenate([np.arange(starts[i], stops[i]) for i in pick])
        for g, ps in groups.items():
            per = [S.scores(p["C"], masks, rows) for p in ps]
            for k in keys:
                bs[g][k].append(np.mean([x[k] for x in per]))
        if (b + 1) % 20 == 0:
            print(f"  bootstrap {b + 1} / {boot}")
    ref = "Survival head (main LSTM)"
    out = {"seeds": have, "n_episodes": int(len(eps)), "n_rows": int(len(owner)), "n_boot": boot, "groups": {}}
    for g in groups:
        out["groups"][g] = {}
        for k, (mu, sd) in point[g].items():
            d = {"mean": mu, "seed_sd": sd}
            if k in keys:
                v = np.array(bs[g][k])
                d["ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                if g != ref:
                    diff = np.array(bs[ref][k]) - v
                    d["survival_minus_this"] = float(point[ref][k][0] - mu)
                    d["diff_ci95"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
                    d["p_two_sided"] = float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))
            out["groups"][g][k] = d
    lines = [f"SURVIVAL HEAD vs PLAIN YES/NO CLASSIFIER (post hoc; locked test; seeds {have}; mean +- seed SD)",
             f"{len(eps)} test episodes, every {S.STRIDE}th step, {boot} bootstrap resamples of episodes",
             "Intervals: bootstrap over test episodes, mean over seeds in every resample (like stats.py). "
             "'S - this' = survival head minus this model, paired on the same resamples.", ""]
    for k in point[ref]:
        lines.append(k)
        for g in groups:
            d = out["groups"][g][k]
            s = f"  {g:28s} {d['mean']:8.4f} +- {d['seed_sd']:.4f}"
            if "ci95" in d:
                s += f"  [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]"
            if "diff_ci95" in d:
                s += f"   S - this: {d['survival_minus_this']:+.4f} [{d['diff_ci95'][0]:+.4f}, {d['diff_ci95'][1]:+.4f}]  p={d['p_two_sided']:.3f}"
            lines.append(s)
        lines.append("")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(RES, "plain_classifier.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(RES, "plain_classifier.txt"), "w") as fh:
        fh.write(text + "\n")
    print(f"saved {RES}/plain_classifier.json and .txt")


# ---------------- self-test (no data, no GPU) ----------------

def check():
    # 1. the labels: hand-made rows
    y = np.array([[0, 0, 1, -1, -1],      # falls in box 3
                  [0, 0, 0, 0, 0],        # never falls
                  [0, 0, 0, -1, -1],      # episode ends after 3 boxes (censored)
                  [1, -1, -1, -1, -1],    # falls in box 1
                  [-1, -1, -1, -1, -1]])  # nothing known
    pos, keep = cumulative_labels(y)
    want_pos = np.array([[0, 0, 1, 1, 1], [0] * 5, [0] * 5, [1] * 5, [0] * 5], bool)
    want_keep = np.array([[1] * 5, [1] * 5, [1, 1, 1, 0, 0], [1] * 5, [0] * 5], bool)
    assert (pos == want_pos).all() and (keep == want_keep).all(), "cumulative_labels: wrong on hand-made rows"
    # 2. the same rule as evaluate.horizon_rows, on random valid rows, for every k
    rng = np.random.default_rng(0)
    n, nb = 4000, 30
    Y = np.zeros((n, nb), np.int8)
    for i in range(n):
        fall = rng.integers(0, nb + 8)                 # box of the fall (>= nb: no fall in the window)
        end = rng.integers(1, nb + 1) if rng.random() < 0.3 else nb   # censored end
        Y[i, end:] = -1
        if fall < end:
            Y[i, fall] = 1
            Y[i, fall + 1:] = -1
    pos, keep = cumulative_labels(Y)
    for k in range(1, nb + 1):
        yk = Y[:, :k]
        p = (yk == 1).any(1)
        kp = p | (yk == 0).all(1)
        assert (pos[:, k - 1] == p).all() and (keep[:, k - 1] == kp).all(), f"disagrees with horizon_rows at k={k}"
    # 3. monotone_stats
    C = np.array([[0.1, 0.2, 0.3], [0.1, 0.3, 0.2], [0.5, 0.5, 0.5]])
    pct, mean_drop, max_drop = monotone_stats(C)
    assert abs(pct - 100 / 3) < 1e-9 and abs(max_drop - 0.1) < 1e-9 and abs(mean_drop - 0.1 / 3) < 1e-9
    print("self-test OK: labels match evaluate.horizon_rows for all 30 horizons on 4000 random rows")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True, choices=SEEDS)
    s = sub.add_parser("score")
    s.add_argument("--boot", type=int, default=200)
    s.add_argument("--seed", type=int, default=0, help="seed of the bootstrap")
    a = ap.parse_args()
    if a.cmd == "check":
        check()
    elif a.cmd == "train":
        train_cmd(a.seed)
    else:
        score_cmd(a.boot, a.seed)


if __name__ == "__main__":
    main()
