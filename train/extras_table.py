"""extras_table.py - tables for steps 3, 4 and 6 (locked test set), from the saved metrics files.

    python train/extras_table.py      -> prints, and writes results/extras_test.json

  Step 3  sensor ablation: LSTM trained on fewer sensors (3 seeds each; 'all' = the main LSTM)
  Step 4  leave-one-out: LSTM trained WITHOUT a cause / terrain, scored only on that cause / terrain,
          next to the main LSTM (which saw it in training) on exactly the same episodes
  Step 6  realistic sensor problems at test time: delay, dropped readings, bias, all together
"""
import json
import os

import numpy as np

R = os.path.expanduser("~/go2_fall_countdown/results")
MAIN = "tune/h64_d03_wd1e-3_n1"
ABL = {"all 33 (main)": [MAIN, "seeds/lstm_s1", "seeds/lstm_s2"],
       "IMU only (9)": [f"ablation/imu_s{s}" for s in range(3)],
       "IMU + joint pos. (21)": [f"ablation/imu_jpos_s{s}" for s in range(3)],
       "IMU + joint vel. (21)": [f"ablation/imu_jvel_s{s}" for s in range(3)],
       "joints only (24)": [f"ablation/joints_s{s}" for s in range(3)]}
LOO = ["cause:push", "cause:slip", "cause:weak_motor", "cause:delay", "cause:payload",
       "terrain:flat", "terrain:rough", "terrain:slope_up", "terrain:slope_down", "terrain:stairs_up", "terrain:stairs_down"]
CORRUPT = {"clean": None, "delay 40 ms": "delay=2", "10% dropped": "drop=0.1", "bias": "bias=1",
           "noise x1": "noise=1", "all together": "bias=1,delay=2,drop=0.05,noise=1"}
CMODELS = {"LSTM (noise-trained)": MAIN, "LSTM (robust-trained)": "robust/lstm_s0", "LSTM (clean-trained)": "tune/h64_d03_wd1e-3",
           "TCN": "baselines/tcn_s0", "MLP": "baselines/mlp_s0", "LogReg": "tune/logreg", "Tilt rule": "baselines/tilt_s0"}


def load(run, tag):
    p = os.path.join(R, run, f"metrics_{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def get(m, h, key="auroc", table="by_lead_time"):
    if m is None:
        return float("nan")
    return next((r[key] for r in m[table] if abs(r["h"] - h) < 1e-9), float("nan"))


def tag_for(spec):
    return "test" if spec is None else "test_corrupt_" + spec.replace("=", "").replace(",", "_").replace(".", "p")


def f(x):
    return "   n/a" if not np.isfinite(x) else f"{x:.3f}"


def main():
    out = {}
    print("\nSTEP 3  Sensor ablation (LSTM, locked test, mean over 3 seeds)")
    print(f"{'sensors':24s}{'AUROC 1 s':>11s}{'AUROC 3 s':>11s}{'AP 1 s':>9s}{'AP 3 s':>9s}{'warned>=1s %':>14s}{'seeds':>7s}")
    out["ablation"] = {}
    for name, runs in ABL.items():
        ms = [m for m in (load(r, "test") for r in runs) if m]
        if not ms:
            print(f"{name:24s}   (not run)"); continue
        v = {k: float(np.mean([get(m, h, key) for m in ms])) for k, (h, key) in
             {"auroc1": (1.0, "auroc"), "auroc3": (3.0, "auroc"), "ap1": (1.0, "ap"), "ap3": (3.0, "ap")}.items()}
        v["warned1"] = float(np.mean([m["two_level"]["caution"]["warned_>=1s_%"] for m in ms]))
        out["ablation"][name] = v
        print(f"{name:24s}{f(v['auroc1']):>11s}{f(v['auroc3']):>11s}{f(v['ap1']):>9s}{f(v['ap3']):>9s}{v['warned1']:14.1f}{len(ms):7d}")

    print("\nSTEP 4  Leave-one-out (locked test, scored only on the held-out cause / terrain)")
    print(f"{'held out':22s}{'AUROC 1 s unseen':>18s}{'seen (main)':>13s}{'AUROC 3 s unseen':>18s}{'seen (main)':>13s}{'episodes':>10s}")
    out["loo"] = {}
    for spec in LOO:
        tag = "test_only_" + spec.replace(":", "_")
        mu = load("loo/" + spec.replace(":", "_"), tag)
        ms = load(MAIN, tag)
        if mu is None and ms is None:
            continue
        row = {"unseen1": get(mu, 1.0), "seen1": get(ms, 1.0), "unseen3": get(mu, 3.0), "seen3": get(ms, 3.0),
               "episodes": (mu or ms)["n_episodes"]}
        out["loo"][spec] = row
        print(f"{spec:22s}{f(row['unseen1']):>18s}{f(row['seen1']):>13s}{f(row['unseen3']):>18s}{f(row['seen3']):>13s}{row['episodes']:10d}")

    for h in (1.0, 3.0):
        print(f"\nSTEP 6  Realistic sensor problems at test time: AUROC, fall within {h:g} s (seed 0)")
        print(f"{'model':24s}" + "".join(f"{c:>14s}" for c in CORRUPT))
        for mname, run in CMODELS.items():
            vals = [get(load(run, tag_for(s)), h) for s in CORRUPT.values()]
            if all(not np.isfinite(v) for v in vals):
                continue
            out.setdefault("corrupt", {}).setdefault(mname, {})[f"{h:g}s"] = dict(zip(CORRUPT, vals))
            print(f"{mname:24s}" + "".join(f"{f(v):>14s}" for v in vals))
    json.dump(out, open(os.path.join(R, "extras_test.json"), "w"), indent=1, default=float)
    print(f"\nsaved {R}/extras_test.json")


if __name__ == "__main__":
    main()
