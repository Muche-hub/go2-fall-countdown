"""check_terrain.py - our own MuJoCo terrains (same shapes as the Isaac recorder) + healthy walking on them.

    python3 ~/go2_fall_countdown/mujoco/check_terrain.py                  (all 6 terrains)
    python3 ~/go2_fall_countdown/mujoco/check_terrain.py stairs_up stairs_down   (only these)

Part 0: shape check - ground height along +x measured with a ray, next to what the Isaac recipe says.
Part 1: Isaac target per terrain (healthy robots in our Isaac recordings): falls, speed / command, max tilt.
Part 2: MuJoCo, healthy robot, 6 terrains x 3 speeds x 2 seeds x 20 s, observation noise ON (like Isaac).
Healthy walking only - no faults, no predictor.
"""
import csv
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import go2_mj as g  # noqa: E402

TERR = tuple(sys.argv[1:]) or ("flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down")


def expected(terrain, x):
    a0, p0 = g.STAIR_PLATFORM / 2, g.SLOPE_PLATFORM / 2
    run = lambda x: np.clip(x - p0, 0, g.HF_HALF - 0.25 - p0)
    if terrain == "stairs_up":
        return 0.0 if x < a0 else min(g.N_STEPS, int((x - a0) // g.STEP_W) + 1) * g.STEP_H
    if terrain == "stairs_down":
        return g.N_STEPS * g.STEP_H - (0.0 if x < a0 else min(g.N_STEPS, int((x - a0) // g.STEP_W) + 1) * g.STEP_H)
    if terrain == "slope_up":
        return g.SLOPE * run(x)
    if terrain == "slope_down":
        return g.SLOPE * (run(99) - run(x))
    if terrain == "rough":
        return float("nan")                      # random 0.01-0.06 m
    return 0.0


print("PART 0  terrain shape: ground height [m] along +x (ray), MuJoCo vs Isaac recipe")
xs = (1.0, 2.0, 4.0, 6.0, 9.0, 12.0)
print("  " + " " * 12 + "".join(f"  x={x:.0f} m      " for x in xs))
sims = {}
for t in TERR:
    sims[t] = g.Go2Sim(seed=0, terrain=t)
    m, d = sims[t].m, sims[t].d
    gid = np.zeros(1, dtype=np.int32)
    grp = np.array([1, 1, 1, 0, 1, 1], dtype=np.uint8)          # skip group 3 (switched-off Unitree boxes)
    row = []
    for x in xs:
        args = (m, d, np.array([x, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]), grp, 1, sims[t].base, gid)
        try:
            dist = mujoco.mj_ray(*args)
        except TypeError:                                         # newer MuJoCo: extra 'normal' output
            dist = mujoco.mj_ray(*args, np.zeros(3))
        row.append(f"{10.0 - dist:5.2f} ({expected(t, x):4.2f})")
    print(f"  {t:12s}" + "".join(f"  {r:13s}" for r in row) + f"   start ground {sims[t].ground0:.2f}")
print("  (number in brackets = Isaac recipe; rough is random 0.01-0.06)")

print("\nPART 1  Isaac target (healthy robots in our recordings, after the first 3 s)")
FULL = os.path.expanduser("~/go2_fall_countdown/data/full")
rows = list(csv.DictReader(open(os.path.join(FULL, "episodes.csv"))))
for t in TERR:
    pick = [r for r in rows if r["group"] == "none" and r["terrain"] == t][:120]
    if not pick:
        print(f"  {t:12s} no healthy runs found"); continue
    fell = np.mean([int(r["fell"]) for r in pick])
    ratio, tilt = [], []
    for r in pick:
        z = np.load(os.path.join(FULL, r["file"]), allow_pickle=True)
        s = z["t"] > 3.0
        if s.sum() < 10:
            continue
        ratio.append(z["base_lin_vel"][s, 0].mean() / z["cmd"][0, 0])
        tilt.append(np.degrees(np.arccos(np.clip(-z["proj_grav"][s, 2], -1, 1))).max())
    print(f"  {t:12s} falls {100 * fell:4.1f}%   speed/cmd {np.mean(ratio):.2f}   max tilt {np.mean(tilt):5.1f} deg   ({len(pick)} runs)")

print("\nPART 2  MuJoCo, healthy robot, 3 speeds x 2 seeds x 20 s, observation noise ON")
for t in TERR:
    falls, info, ratio, tilt = 0, [], [], []
    for seed, yaw in ((0, 0.0), (1, 0.6)):                     # second seed walks 34 deg off the stair direction
        sim = g.Go2Sim(seed=seed, terrain=t) if seed else sims[t]
        for vx in (0.25, 0.4, 0.6):
            sim.reset(cmd=(vx, 0.0), yaw=yaw)
            v, tl, fell_at = [], [], None
            for k in range(int(20.0 / g.DT)):
                sim.step()
                tt = (k + 1) * g.DT
                rl, pt = sim.tilt_deg()
                if tt > 0.5 and (abs(rl) > g.FALL_DEG or abs(pt) > g.FALL_DEG or sim.contacts()[0]):
                    fell_at = tt; break
                if tt > 3.0:
                    s = sim.sensors()
                    v.append(s["base_lin_vel"][0])
                    tl.append(np.degrees(np.arccos(np.clip(-s["proj_grav"][2], -1, 1))))
            if fell_at:
                p = sim.sensors()["pos_xy"]
                falls += 1; info.append(f"{vx} m/s seed {seed} at {fell_at:.1f} s, {np.hypot(*p):.1f} m from start")
            if v:
                ratio.append(np.mean(v) / vx); tilt.append(np.max(tl))
    print(f"  {t:12s} falls {falls}/6   speed/cmd {np.mean(ratio):.2f}   max tilt {np.mean(tilt):5.1f} deg"
          + (f"\n     falls: {'; '.join(info)}" if info else ""))
print("\nGoal: healthy falls about as rare as in Isaac (part 1) on every terrain.")
