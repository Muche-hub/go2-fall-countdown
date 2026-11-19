"""check_where.py - WHERE and HOW does the healthy robot fall?

    python3 ~/go2_fall_countdown/mujoco/check_where.py

Without noise the falls happen at exactly the same time for every seed (10.2 s at 0.4 m/s, 6.0 s at 0.6 m/s).
That smells like something in the WORLD (an object or edge about 2 m ahead), not the robot.
Test: start the same walk from different places and directions. Same world spot -> the scene; same walked
distance -> the robot.
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import go2_mj as g  # noqa: E402

sim = g.Go2Sim(seed=0, obs_noise=False)
m, d = sim.m, sim.d
def gtype(i):
    try:
        return str(mujoco.mjtGeom(int(i))).split(".")[-1]
    except Exception:
        return str(int(i))


print("0) WORLD GEOMS IN THE SCENE")
for gi in sorted(sim.world_geoms):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or f"geom{gi}"
    print(f"   {nm:20s} type {gtype(m.geom_type[gi]):18s} pos {np.round(m.geom_pos[gi], 2)}  "
          f"size {np.round(m.geom_size[gi], 2)}  contype {m.geom_contype[gi]} conaff {m.geom_conaffinity[gi]}")

print("\n0b) GYRO again, both read at the same instant (after mj_forward)")
sim.reset(cmd=(0.4, 0.0))
for k in range(100):
    sim.step()
mujoco.mj_forward(m, d)
print(f"   ours {np.round(sim.sensors()['gyro'], 3)}   MuJoCo IMU {np.round(d.sensordata[sim.s_gyro:sim.s_gyro + 3], 3)}")


def run(vx, x0, y0, yaw0, T=20.0):
    sim.reset(cmd=(vx, 0.0), yaw=yaw0)
    d.qpos[0:2] = [x0, y0]
    mujoco.mj_forward(m, d)
    log = []
    for k in range(int(T / g.DT)):
        sim.step()
        t = (k + 1) * g.DT
        rl, pt = sim.tilt_deg()
        base, feet = sim.contacts()
        s = sim.sensors()
        log.append((t, *s["pos_xy"], np.degrees(sim.yaw()), rl, pt, s["base_height"], feet.copy(), s["base_lin_vel"][0]))
        why = []
        if abs(rl) > g.FALL_DEG: why.append("roll")
        if abs(pt) > g.FALL_DEG: why.append("pitch")
        if base: why.append("base touched " + ",".join(
            sorted({mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2 if c.geom1 in sim.base_geoms else c.geom1)) or "?"
                    for c in d.contact[:d.ncon] if (c.geom1 in sim.base_geoms) or (c.geom2 in sim.base_geoms)})))
        if t > 0.5 and why:
            walked = np.hypot(s["pos_xy"][0] - x0, s["pos_xy"][1] - y0)
            print(f"   {vx} m/s start ({x0:+.0f},{y0:+.0f}) facing {np.degrees(yaw0):4.0f}: FELL at {t:4.1f} s  "
                  f"at ({s['pos_xy'][0]:+.2f},{s['pos_xy'][1]:+.2f})  walked {walked:.2f} m  reason: {'; '.join(why)}")
            return log
    s = sim.sensors()
    print(f"   {vx} m/s start ({x0:+.0f},{y0:+.0f}) facing {np.degrees(yaw0):4.0f}: no fall, ended at "
          f"({s['pos_xy'][0]:+.2f},{s['pos_xy'][1]:+.2f})")
    return log


print("\n1) SAME WALK, DIFFERENT START PLACES / DIRECTIONS (no noise)")
logs = {}
for vx in (0.4, 0.6):
    for (x0, y0, yaw0) in ((0, 0, 0.0), (-3, 0, 0.0), (0, 4, 0.0), (0, 0, np.pi / 2)):
        logs[(vx, x0, y0, yaw0)] = run(vx, x0, y0, yaw0)

print("\n2) THE LAST 2 SECONDS BEFORE THE FALL (0.6 m/s, normal start), every 0.2 s")
print("      t      x      y   yaw   roll  pitch  height  feet(FL FR RL RR)  fwd speed")
L = logs[(0.6, 0, 0, 0.0)]
for row in L[-100::10] + [L[-1]]:
    t, x, y, yw, rl, pt, h, ft, v = row
    print(f"   {t:4.1f}  {x:+.2f}  {y:+.2f}  {yw:+4.0f}  {rl:+5.1f}  {pt:+5.1f}   {h:.3f}    {ft.astype(int)}        {v:+.2f}")
