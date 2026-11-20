"""compare_physics.py - which MuJoCo contact / integrator settings make the HEALTHY robot walk like in Isaac?

    python3 ~/go2_fall_countdown/mujoco/compare_physics.py

Part 1 reads our Isaac recordings (healthy robots on flat ground) to get the target: forward speed vs command,
height, tilt. Part 2 runs the healthy robot in MuJoCo with several settings (3 speeds x 20 s, observation
noise on, like in our Isaac recording). Only healthy walking is used to choose - no faults, no predictor.
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from go2_mj import DT, FALL_DEG, Go2Sim  # noqa: E402

# ---------------- part 1: Isaac target ----------------
print("PART 1  Isaac target (healthy robots, flat ground, after the first 3 s)")
import csv  # noqa: E402
FULL = os.path.expanduser("~/go2_fall_countdown/data/full")
pick = [r["file"] for r in csv.DictReader(open(os.path.join(FULL, "episodes.csv")))
        if r["group"] == "none" and r["terrain"] == "flat"]
rows = []
for name in pick:
    z = np.load(os.path.join(FULL, name), allow_pickle=True)
    t = z["t"]; s = t > 3.0
    pg = z["proj_grav"][s]
    tilt = np.degrees(np.arccos(np.clip(-pg[:, 2], -1, 1)))
    rows.append((float(z["cmd"][0, 0]), z["base_lin_vel"][s, 0].mean(), z["base_height"][s].mean(), tilt.max()))
    if len(rows) >= 300:
        break
r = np.array(rows)
for lo, hi in ((0.2, 0.33), (0.33, 0.47), (0.47, 0.61)):
    k = (r[:, 0] >= lo) & (r[:, 0] < hi)
    if k.any():
        print(f"  cmd {lo:.2f}-{hi:.2f} m/s: forward speed {r[k, 1].mean():+.2f} (speed / cmd = {np.mean(r[k, 1] / r[k, 0]):.2f})"
              f"   height {r[k, 2].mean():.3f} m   max tilt {r[k, 3].mean():.1f} deg   ({k.sum()} runs)")
print(f"  overall: speed / command = {np.mean(r[:, 1] / r[:, 0]):.2f}, height {r[:, 2].mean():.3f} m")

# ---------------- part 2: MuJoCo settings ----------------
CONFIGS = {
    "A default (pyramidal, euler, 5 ms)": dict(cone=None, impratio=None, integrator=None, substeps=1),
    "B elliptic + impratio 100": dict(cone="elliptic", impratio=100, integrator=None, substeps=1),
    "C B + implicitfast": dict(cone="elliptic", impratio=100, integrator="implicitfast", substeps=1),
    "D C + 2.5 ms physics (motor 5 ms)": dict(cone="elliptic", impratio=100, integrator="implicitfast", substeps=2),
    "E D + Unitree joint damping": dict(cone="elliptic", impratio=100, integrator="implicitfast", substeps=2,
                                        isaac_joint_params=False),
}
SPEEDS = (0.25, 0.4, 0.6)
SEEDS = (0, 1)
print(f"\nPART 2  MuJoCo, healthy robot, flat ground, {len(SPEEDS)} speeds x {len(SEEDS)} seeds x 20 s, observation noise ON")
print(f"  {'setting':36s} {'falls':>6s} {'speed/cmd':>10s} {'height':>8s} {'max tilt':>9s}")
for name, cfg in CONFIGS.items():
    falls, ratio, h, tilt = 0, [], [], []
    for seed in SEEDS:
        sim = Go2Sim(seed=seed, **cfg)
        for vx in SPEEDS:
            sim.reset(cmd=(vx, 0.0))
            vxs, hs, tl, fell = [], [], [], False
            for k in range(int(20.0 / DT)):
                sim.step()
                t = (k + 1) * DT
                rl, pt = sim.tilt_deg()
                if t > 0.5 and (abs(rl) > FALL_DEG or abs(pt) > FALL_DEG or sim.contacts()[0]):
                    fell = True; break
                if t > 3.0:
                    s = sim.sensors(); vxs.append(s["base_lin_vel"][0]); hs.append(s["base_height"]); tl.append(max(abs(rl), abs(pt)))
            falls += fell
            if vxs:
                ratio.append(np.mean(vxs) / vx); h.append(np.mean(hs)); tilt.append(np.max(tl))
    n = len(SPEEDS) * len(SEEDS)
    print(f"  {name:36s} {falls:>3d}/{n:<2d} {np.mean(ratio) if ratio else float('nan'):>10.2f} "
          f"{np.mean(h) if h else float('nan'):>8.3f} {np.mean(tilt) if tilt else float('nan'):>9.1f}", flush=True)
print("\nGoal: 0 falls, speed/cmd and height close to the Isaac target in part 1.")
