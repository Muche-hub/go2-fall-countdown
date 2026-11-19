"""check_fall_types.py - do the robots fall in the SAME WAY in MuJoCo and Isaac? (payload looked very different)

    python3 ~/go2_fall_countdown/mujoco/check_fall_types.py

Reads only recordings: Isaac training data (data/full) and MuJoCo (data/mujoco). No model, no locked set.
Per single cause: how the fall happens (tilt over vs trunk sinking to the ground), how long from cause to fall,
how much the body sinks, how much it tilts in the last second before the fall.
"""
import csv
import os

import numpy as np

D = os.path.expanduser("~/go2_fall_countdown/data")
SETS = {"Isaac": os.path.join(D, "full"), "MuJoCo": os.path.join(D, "mujoco")}
GROUPS = ["push", "slip", "weak_motor", "delay", "payload"]
N_FILES = 80                                   # fallers read per group and simulator


def describe(folder, group):
    rows = [r for r in csv.DictReader(open(os.path.join(folder, "episodes.csv"))) if r["group"] == group]
    f = [r for r in rows if r["fell"] == "1"]
    contact = 100 * np.mean([r["fall_reason"] == "contact" for r in f]) if f else np.nan
    lead = np.median([float(r["lead_s"]) for r in f if r["lead_s"] != ""]) if f else np.nan
    sink, tilt_last, tilt_1s_before, h_fall = [], [], [], []
    for r in f[:N_FILES]:
        flat = r["terrain"] in ("flat", "rough")       # heights only mean something on level ground
        z = np.load(os.path.join(folder, r["file"]), allow_pickle=True)
        t, ft = z["t"], float(z["fall_time"])
        k = int(np.argmin(np.abs(t - ft)))
        k1 = max(0, k - 50)
        pg = z["proj_grav"]
        tilt = np.degrees(np.arccos(np.clip(-pg[:, 2], -1, 1)))
        h = z["base_height"]
        c = int(np.argmin(np.abs(t - float(z["first_cause_time"]))))
        if flat:
            sink.append(h[max(c - 25, 0):c].mean() - h[k])     # how far the body sank: before cause -> fall
            h_fall.append(h[k])
        tilt_1s_before.append(tilt[k1])
        tilt_last.append(tilt[k])
    return {"n": len(rows), "fell %": 100 * len(f) / max(len(rows), 1), "contact falls %": contact,
            "cause->fall s": lead, "sink m": np.median(sink) if sink else np.nan,
            "height at fall m": np.median(h_fall) if h_fall else np.nan,
            "tilt 1 s before deg": np.median(tilt_1s_before) if tilt_1s_before else np.nan,
            "tilt at fall deg": np.median(tilt_last) if tilt_last else np.nan}


keys = ["n", "fell %", "contact falls %", "cause->fall s", "sink m", "height at fall m", "tilt 1 s before deg", "tilt at fall deg"]
print("single causes; median over fallers (up to 80 files each).  Is = Isaac, Mj = MuJoCo")
print(f"  {'':12s}" + "".join(f"{k:>22s}" for k in keys))
for g in GROUPS:
    a, b = describe(SETS["Isaac"], g), describe(SETS["MuJoCo"], g)
    print(f"  {g:12s}" + "".join(f"{a[k]:>10.2f} / {b[k]:<9.2f}" for k in keys))
print("sink and height at fall: flat + rough only (on slopes / stairs the height changes with the ground)")
print("\ncontact fall = trunk touched the ground before tilting past 46 deg (a 'sinking' fall, not a 'tipping' fall)")
