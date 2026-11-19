"""compare_gait.py - compare HOW the healthy robot walks in Isaac and in MuJoCo, and try 3 more settings.

    python3 ~/go2_fall_countdown/mujoco/compare_gait.py

Fingerprint at command 0.33-0.47 m/s (Isaac recordings) vs 0.4 m/s (MuJoCo), after the first 3 s:
joint angles, |torque| per joint, policy action size, step rhythm, foot contact share.
Settings: C (current), F motor model at 500 Hz, G motor delay 0-2 physics steps (as in the Isaac
recording), H stiffer ground contact, and F+G+H. Healthy walking only - no faults, no predictor.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from go2_mj import DT, FALL_DEG, Go2Sim  # noqa: E402

JN = ["FLh", "FRh", "RLh", "RRh", "FLt", "FRt", "RLt", "RRt", "FLc", "FRc", "RLc", "RRc"]


def rhythm(x):
    x = x - x.mean()
    f = np.fft.rfftfreq(len(x), DT)
    p = np.abs(np.fft.rfft(x))
    k = (f > 0.5) & (f < 6)
    return f[k][np.argmax(p[k])]


def fingerprint(jpos, tau, act, contact):
    return {"jpos": jpos.mean(0), "tau": np.abs(tau).mean(0), "act": np.abs(act).mean(),
            "hz": rhythm(jpos[:, 4]), "duty": contact.mean(0)}


def show(name, fp):
    print(f"  {name:28s} rhythm {fp['hz']:.2f} Hz   |action| {fp['act']:.2f}   foot contact FL/FR/RL/RR "
          f"{' '.join(f'{x:.2f}' for x in fp['duty'])}")
    print(f"  {'':28s} joint angle  " + " ".join(f"{j}:{v:+.2f}" for j, v in zip(JN, fp["jpos"])))
    print(f"  {'':28s} |torque| Nm  " + " ".join(f"{j}:{v:4.1f}" for j, v in zip(JN, fp["tau"])))


# ---------------- Isaac ----------------
FULL = os.path.expanduser("~/go2_fall_countdown/data/full")
pick = [r["file"] for r in csv.DictReader(open(os.path.join(FULL, "episodes.csv")))
        if r["group"] == "none" and r["terrain"] == "flat" and 0.33 <= float(r["cmd_vx"]) < 0.47][:60]
J, T, A, C = [], [], [], []
for nm in pick:
    z = np.load(os.path.join(FULL, nm), allow_pickle=True)
    s = z["t"] > 3.0
    J.append(z["joint_pos"][s]); T.append(z["torque"][s]); A.append(z["action"][s]); C.append(z["foot_contact"][s])
iso = fingerprint(np.concatenate(J), np.concatenate(T), np.concatenate(A), np.concatenate(C))
print(f"FINGERPRINT (healthy, flat, about 0.4 m/s, after 3 s)")
show(f"ISAAC ({len(pick)} runs)", iso)

# ---------------- MuJoCo settings ----------------
CONFIGS = {
    "C current (5 ms motor)": dict(),
    "F motor 500 Hz (2 ms)": dict(motor_dt=0.002),
    "G motor delay 0-2 steps": dict(lag_range=(0, 2)),
    "H stiff contact": dict(contact_tc=0.005),
    "F+G+H": dict(motor_dt=0.002, lag_range=(0, 2), contact_tc=0.005),
}
summary = []
for name, cfg in CONFIGS.items():
    falls, ratio, hs, tilts, fp_runs = 0, [], [], [], []
    for seed in (0, 1):
        sim = Go2Sim(seed=seed, **cfg)
        for vx in (0.25, 0.4, 0.6):
            sim.reset(cmd=(vx, 0.0), lag=None)
            jp, tq, ac, ct, v, h, tl, fell = [], [], [], [], [], [], [], False
            for k in range(int(20.0 / DT)):
                a = sim.step()
                t = (k + 1) * DT
                rl, pt = sim.tilt_deg()
                base_hit, feet = sim.contacts()
                if t > 0.5 and (abs(rl) > FALL_DEG or abs(pt) > FALL_DEG or base_hit):
                    fell = True; break
                if t > 3.0:
                    s = sim.sensors()
                    jp.append(s["joint_pos"]); tq.append(sim.applied.copy()); ac.append(a); ct.append(feet)
                    v.append(s["base_lin_vel"][0]); h.append(s["base_height"]); tl.append(max(abs(rl), abs(pt)))
            falls += fell
            if v:
                ratio.append(np.mean(v) / vx); hs.append(np.mean(h)); tilts.append(np.max(tl))
            if vx == 0.4 and len(jp) > 200:
                fp_runs.append((np.array(jp), np.array(tq), np.array(ac), np.array(ct)))
    print()
    if fp_runs:
        show(f"MuJoCo {name}", fingerprint(*[np.concatenate([r[i] for r in fp_runs]) for i in range(4)]))
    summary.append((name, falls, np.mean(ratio) if ratio else np.nan, np.mean(hs) if hs else np.nan,
                    np.mean(tilts) if tilts else np.nan))
    print(f"  {'':28s} falls {falls}/6   speed/cmd {summary[-1][2]:.2f}   height {summary[-1][3]:.3f}   max tilt {summary[-1][4]:.1f}",
          flush=True)

print("\nSUMMARY   (Isaac target: 0 falls, speed/cmd 0.80, height 0.332 m, max tilt about 6 deg)")
for name, f_, r_, h_, t_ in summary:
    print(f"  {name:26s} falls {f_}/6   speed/cmd {r_:.2f}   height {h_:.3f}   max tilt {t_:.1f}")
