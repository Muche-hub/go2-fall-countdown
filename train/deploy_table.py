"""deploy_table.py - the candidate models for the real robot, on the locked test set:
clean data and with all realistic sensor problems together (delay 40 ms, 5% drops, bias, noise)."""
import json
import os

import numpy as np

R = os.path.expanduser("~/go2_fall_countdown/results")
MODELS = {"LSTM 33 inputs, noise-trained (main)": ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)],
          "LSTM 21 inputs (IMU + joint pos.), robust": [f"deploy/lstm21_s{s}" for s in range(5)],
          "LSTM 9 inputs (IMU only), robust": [f"deploy/lstm9_s{s}" for s in range(3)]}
TAGS = {"clean": "test", "all problems": "test_corrupt_bias1_delay2_drop0p05_noise1"}


def val(m, path):
    x = m
    for p in path:
        x = next((r for r in x if abs(r["h"] - p) < 1e-9), None) if isinstance(x, list) else x[p]
    return x


ROWS = [("AUROC 1 s", ["by_lead_time", 1.0, "auroc"]), ("AUROC 3 s", ["by_lead_time", 3.0, "auroc"]),
        ("AP 1 s", ["by_lead_time", 1.0, "ap"]), ("AP 3 s", ["by_lead_time", 3.0, "ap"]),
        ("Caution: warned >= 1 s [%]", ["two_level", "caution", "warned_>=1s_%"]),
        ("Caution: healthy alarmed [%]", ["two_level", "caution", "healthy_alarmed_%"]),
        ("Imminent: falls warned [%]", ["two_level", "imminent", "fallers_warned_%"]),
        ("Imminent: survivors alarmed [%]", ["two_level", "imminent", "survivors_alarmed_%"]),
        ("Imminent: median warning [s]", ["two_level", "imminent", "median_warning_s"])]

print("=== Candidate models for the real robot (locked test, mean ± SD over seeds) ===")
for name, runs in MODELS.items():
    print(f"\n{name}")
    print(f"  {'':34s}" + "".join(f"{t:>18s}" for t in TAGS))
    for label, path in ROWS:
        cells = []
        for tag in TAGS.values():
            v = []
            for r in runs:
                p = os.path.join(R, r, f"metrics_{tag}.json")
                if os.path.exists(p):
                    v.append(val(json.load(open(p)), path))
            v = np.array(v, float)
            cells.append("n/a" if not len(v) else (f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}" if abs(v.mean()) < 10
                                                   else f"{v.mean():.1f} ± {v.std(ddof=1) if len(v) > 1 else 0:.1f}"))
        print(f"  {label:34s}" + "".join(f"{c:>18s}" for c in cells))
