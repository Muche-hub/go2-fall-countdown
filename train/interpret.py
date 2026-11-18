"""interpret.py - Step 5: which sensors does each model rely on? (permutation importance, locked test set)

    python train/interpret.py

For one sensor group at a time (gyro, accelerometer, gravity direction, joint positions, joint speeds),
its values are shuffled across all moments of the test set, which destroys their information while
keeping their overall distribution. The drop in AUROC (at 1 s and 3 s) measures how much the model
relies on that group. Repeated 3 times. Done overall and for each single cause.
Models: LSTM, TCN, MLP (seed 0). Writes results/interpret_test.json and prints a table.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402

ROOT = os.path.expanduser("~/go2_fall_countdown")
RES = f"{ROOT}/results"
CACHE, LABELS, SPLIT, STRIDE = f"{ROOT}/data/locked_cache", "locked_labels", "test", 5
RUNS = {"LSTM": "tune/h64_d03_wd1e-3_n1", "TCN": "baselines/tcn_s0", "MLP": "baselines/mlp_s0"}
GROUPS = {"gyro": "gyro_", "accelerometer": "acc_", "gravity dir.": "proj_grav_",
          "joint pos.": "joint_pos_", "joint vel.": "joint_vel_"}
CAUSES = ["push", "slip", "weak_motor", "delay", "payload"]


def auc_at(C, Y, h, rows):
    k = int(round(h / 0.1))
    yk = Y[rows, :k]
    pos = (yk == 1).any(1); keep = pos | (yk == 0).all(1)
    return ev.auroc(C[rows][keep, k - 1], pos[keep])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    import torch
    from data import Cache, WindowBatcher, select_signals, standardize, window_ends
    from models import build_model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for name, run in RUNS.items():
        rd = os.path.join(RES, run)
        if not os.path.exists(os.path.join(rd, "best.pt")):
            print(f"skip {name}: {run} not found"); continue
        cfg = json.load(open(os.path.join(rd, "config.json")))
        ck = torch.load(os.path.join(rd, "best.pt"), map_location="cpu", weights_only=False)
        cache = Cache(CACHE, LABELS)
        select_signals(cache, cfg.get("signals", "all"))
        model = build_model(cfg["model"], len(cache.signals), cache.n_box, argparse.Namespace(**cfg))
        model.load_state_dict(ck["model"]); model.to(dev)
        Z, _ = standardize(cache.X, np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32))
        eps = cache.episodes(SPLIT)
        ends, owner = window_ends(cache, eps, cfg["win"], stride=1, first=cfg.get("score_from_step", 0))
        ends, owner = ends[::STRIDE], owner[::STRIDE]
        Y = cache.Y[ends]
        rows_all = np.arange(len(ends))
        subsets = {"all": rows_all}
        for c in CAUSES:
            keep_eps = {e for e in eps if cache.meta[e]["group"] == c}
            subsets[c] = rows_all[np.isin(owner, list(keep_eps))]

        def run_once(Zx):
            b = WindowBatcher(Zx, cache.Y, cfg["win"], dev, dev)
            C = ev.fall_chance(ev.predict(model, b, ends))
            del b
            return {s: {h: auc_at(C, Y, h, r) for h in (1.0, 3.0)} for s, r in subsets.items()}
        base = run_once(Z)
        res = {"baseline": base, "drop": {}}
        rng = np.random.default_rng(0)
        for g, pre in GROUPS.items():
            cols = [i for i, s in enumerate(cache.signals) if s.startswith(pre)]
            if not cols:
                continue
            drops = []
            for _ in range(a.repeats):
                Zp = Z.copy()
                Zp[:, cols] = Z[rng.permutation(len(Z))][:, cols]
                r = run_once(Zp)
                drops.append({s: {h: base[s][h] - r[s][h] for h in (1.0, 3.0)} for s in subsets})
            res["drop"][g] = {s: {h: float(np.mean([d[s][h] for d in drops])) for h in (1.0, 3.0)} for s in subsets}
            print(f"  {name}: {g} done")
        out[name] = res
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(RES, "interpret_test.json"), "w"), indent=1, default=float)

    for name, res in out.items():
        for h in (1.0, 3.0):
            print(f"\n{name}: drop in AUROC (fall within {h:g} s) when a sensor group is shuffled  [bigger = more important]")
            cols = ["all"] + CAUSES
            print(f"{'':15s}" + "".join(f"{c:>11s}" for c in cols))
            for g, d in res["drop"].items():
                print(f"{g:15s}" + "".join(f"{d[c][h]:11.3f}" for c in cols))
    print(f"\nsaved {RES}/interpret_test.json")


if __name__ == "__main__":
    main()
