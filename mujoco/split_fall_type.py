"""split_fall_type.py - are TIPPING falls still predicted well in MuJoCo, and only SINKING falls missed?

    ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/mujoco/split_fall_type.py

Uses the MuJoCo prediction caches made by analyze_mujoco.py (pred_mujoco_s5.npz, every 5th step) - no new model
runs, no thresholds changed, no locked data. Fall type comes from data/mujoco/episodes.csv:
  tipping = roll or pitch passed 46 deg first ("tilt"),  sinking = trunk touched the ground first ("contact").
For each type: AUROC with the SAME negatives (all non-falling moments), and the share of fallers whose 1-s chance
reached the imminent threshold (from Isaac validation) in the last second before the fall.
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.expanduser("~/go2_fall_countdown")
sys.path.insert(0, os.path.join(ROOT, "train"))
import evaluate as ev  # noqa: E402
from data import Cache  # noqa: E402

R = os.path.join(ROOT, "results")
MODELS = {"LSTM": ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)],
          "LSTM21 robot": [f"deploy/lstm21_s{s}" for s in range(5)],
          "TCN": [f"baselines/tcn_s{s}" for s in range(5)],
          "MLP": [f"baselines/mlp_s{s}" for s in range(5)],
          "LogReg": ["tune/logreg"] + [f"seeds/logreg_s{s}" for s in range(1, 5)],
          "Tilt rule": [f"baselines/tilt_s{s}" for s in range(5)]}

meta = Cache(os.path.join(ROOT, "data", "mujoco_cache"), "mujoco_labels").meta
reason = {r["file"]: r["fall_reason"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "mujoco", "episodes.csv")))}
kind = np.array([("tip" if reason[m["file"]] == "tilt" else "sink") if m["fell"] else "none" for m in meta])
grp = np.array([m["group"] for m in meta])
ft = np.array([m["fall_time"] if m["fell"] else np.nan for m in meta])
print(f"MuJoCo fallers: tipping {np.sum(kind == 'tip')}, sinking {np.sum(kind == 'sink')}   "
      f"(payload alone: tipping {np.sum((kind == 'tip') & (grp == 'payload'))}, sinking {np.sum((kind == 'sink') & (grp == 'payload'))})\n")

print(f"  {'':14s}{'AUROC 1 s':>22s}{'AUROC 3 s':>22s}{'1-s chance >= imminent thr':>32s}")
print(f"  {'':14s}{'tipping / sinking':>22s}{'tipping / sinking':>22s}{'in last 1 s, tipping / sinking':>32s}")
out = {}
for name, runs in MODELS.items():
    res = {"a1": [], "a3": [], "w": []}
    for r in runs:
        p = os.path.join(R, r, "pred_mujoco_s5.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        C, Y, owner, t = z["C"], z["Y"], z["owner"], z["t"]
        thr = json.load(open(os.path.join(R, r, "operating.json")))["imminent_threshold"]
        k_of = owner
        a1, a3, w = [], [], []
        for typ in ("tip", "sink"):
            drop = (kind[k_of] != typ) & (kind[k_of] != "none")         # remove fallers of the OTHER type
            for h, store in ((1.0, a1), (3.0, a3)):
                k = int(round(h / 0.1))
                yk = Y[:, :k]
                pos = (yk == 1).any(1); keep = (pos | (yk == 0).all(1)) & ~drop
                store.append(ev.auroc(C[keep, k - 1], pos[keep]))
            eps = np.where(kind == typ)[0]
            hit = []
            for e in eps:
                lo, hi = np.searchsorted(owner, e), np.searchsorted(owner, e, side="right")   # rows of episode e
                tt = t[lo:hi]
                sel = (tt >= ft[e] - 1.0) & (tt <= ft[e])
                hit.append(bool(sel.any() and C[lo:hi][sel, 9].max() >= thr))
            w.append(100 * np.mean(hit) if hit else np.nan)
        res["a1"].append(a1); res["a3"].append(a3); res["w"].append(w)
    m = {k: np.nanmean(np.array(v), 0) for k, v in res.items()}
    out[name] = {k: v.tolist() for k, v in m.items()}
    print(f"  {name:14s}{m['a1'][0]:>12.3f} / {m['a1'][1]:<8.3f}{m['a3'][0]:>12.3f} / {m['a3'][1]:<8.3f}"
          f"{m['w'][0]:>16.1f} / {m['w'][1]:<8.1f}")
with open(os.path.join(R, "mujoco_fall_type.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("\n(mean over seeds; every 5th step; the last column ignores the 5-step hold of the real alarm)")
print("saved results/mujoco_fall_type.json")
