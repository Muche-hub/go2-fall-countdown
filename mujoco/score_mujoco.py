"""score_mujoco.py - ZERO-SHOT test of the fixed models on the MuJoCo data (sim-to-sim).

    ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/mujoco/score_mujoco.py

Rules: no retraining, no re-tuning, thresholds unchanged (read from each run's operating.json, chosen on Isaac
validation). Results are written next to each run as metrics_mujoco.json / report_mujoco.txt (the Isaac files
metrics_test.json etc. are never touched). The table puts MuJoCo next to the Isaac locked test.
"""
import contextlib
import io
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.expanduser("~/go2_fall_countdown")
sys.path.insert(0, os.path.join(ROOT, "train"))
from evaluate import evaluate_run  # noqa: E402

R = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, "data", "mujoco_cache")
TAG = "mujoco"
MODELS = {"LSTM (main)": ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)],
          "LSTM 21 inputs, robust (robot)": [f"deploy/lstm21_s{s}" for s in range(5)],
          "TCN": [f"baselines/tcn_s{s}" for s in range(5)],
          "MLP": [f"baselines/mlp_s{s}" for s in range(5)],
          "LogReg": ["tune/logreg"] + [f"seeds/logreg_s{s}" for s in range(1, 5)],
          "Tilt rule": [f"baselines/tilt_s{s}" for s in range(5)]}
ROWS = [("AUROC 0.5 s", ["by_lead_time", 0.5, "auroc"]), ("AUROC 1 s", ["by_lead_time", 1.0, "auroc"]),
        ("AUROC 2 s", ["by_lead_time", 2.0, "auroc"]), ("AUROC 3 s", ["by_lead_time", 3.0, "auroc"]),
        ("AP 1 s", ["by_lead_time", 1.0, "ap"]), ("ECE 3 s", ["calibration", "3s", "ece"]),
        ("Caution: falls warned %", ["two_level", "caution", "fallers_warned_%"]),
        ("Caution: median warning s", ["two_level", "caution", "median_warning_s"]),
        ("Caution: healthy alarmed %", ["two_level", "caution", "healthy_alarmed_%"]),
        ("Imminent: falls warned %", ["two_level", "imminent", "fallers_warned_%"]),
        ("Imminent: median warning s", ["two_level", "imminent", "median_warning_s"]),
        ("Imminent: healthy alarmed %", ["two_level", "imminent", "healthy_alarmed_%"]),
        ("Imminent: survivors alarmed %", ["two_level", "imminent", "survivors_alarmed_%"])]


def val(m, path):
    x = m
    for p in path:
        x = next((r for r in x if abs(r["h"] - p) < 1e-9), None) if isinstance(x, list) else x[p]
    return float(x)


def cell(v):
    v = np.array([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return "n/a"
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.3f}±{sd:.3f}" if abs(v.mean()) < 10 else f"{v.mean():.1f}±{sd:.1f}"


def main():
    t0 = time.time()
    todo = [r for runs in MODELS.values() for r in runs]
    for n, r in enumerate(todo, 1):
        rd = os.path.join(R, r)
        if not os.path.exists(os.path.join(rd, "best.pt")):
            print(f"  [{n}/{len(todo)}] {r}: no best.pt, skipped"); continue
        if os.path.exists(os.path.join(rd, f"metrics_{TAG}.json")):
            print(f"  [{n}/{len(todo)}] {r}: already scored"); continue
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            evaluate_run(rd, CACHE, "test", "cuda", None, tag=TAG, labels="mujoco_labels")
        with open(os.path.join(rd, f"log_{TAG}.txt"), "w") as fh:
            fh.write(log.getvalue())
        print(f"  [{n}/{len(todo)}] {r}: done  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    out = {}
    lines = ["ZERO-SHOT sim-to-sim: models trained on Isaac, tested on MuJoCo (mean ± SD over seeds)",
             "thresholds unchanged (Isaac validation); Isaac column = locked Isaac test set", ""]
    for name, runs in MODELS.items():
        lines.append(f"{name}   ({sum(os.path.exists(os.path.join(R, r, f'metrics_{TAG}.json')) for r in runs)} seeds)")
        lines.append(f"  {'':31s}{'Isaac (locked)':>16s}{'MuJoCo':>16s}")
        out[name] = {}
        for label, path in ROWS:
            cols = []
            for tag in ("test", TAG):
                v = []
                for r in runs:
                    p = os.path.join(R, r, f"metrics_{tag}.json")
                    if os.path.exists(p):
                        try:
                            v.append(val(json.load(open(p)), path))
                        except (KeyError, TypeError):
                            pass
                cols.append(v)
            out[name][label] = {"isaac": cols[0], "mujoco": cols[1]}
            lines.append(f"  {label:31s}{cell(cols[0]):>16s}{cell(cols[1]):>16s}")
        lines.append("")
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(R, "mujoco_zero_shot.txt"), "w") as fh:
        fh.write(txt)
    with open(os.path.join(R, "mujoco_zero_shot.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"saved results/mujoco_zero_shot.txt and .json   ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
