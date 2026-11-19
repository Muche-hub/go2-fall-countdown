"""check_gyro_noise.py - two last checks on healthy walking in MuJoCo.

    python3 ~/go2_fall_countdown/mujoco/check_gyro_noise.py

1) Turn-rate frame/sign: our gyro (free-joint angular velocity) vs MuJoCo's own IMU gyro sensor, and the sign
   of roll / pitch / yaw rate during a known, slow rotation of a robot held in the air.
2) Observation noise ON vs OFF: 3 speeds x 3 seeds x 20 s, falls (with time), speed/cmd, height, tilt.
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import go2_mj as g  # noqa: E402

print("1) TURN-RATE CHECK")
sim = g.Go2Sim(seed=0)
m, d = sim.m, sim.d
for axis, name in ((0, "roll (about x, left side up)"), (1, "pitch (about y, nose down)"), (2, "yaw (about z, turn left)")):
    sim.reset(z=1.0)
    w = np.zeros(3); w[axis] = 0.5                         # +0.5 rad/s about the body axis
    for k in range(20):
        d.qpos[0:3] = [0, 0, 1.0]; d.qvel[0:3] = 0; d.qvel[3:6] = w
        mujoco.mj_forward(m, d)
    ours = sim.sensors()["gyro"]
    imu = d.sensordata[sim.s_gyro:sim.s_gyro + 3]
    print(f"  set +0.5 rad/s {name:30s} ours {np.round(ours, 3)}   MuJoCo IMU {np.round(imu, 3)}")
print("  expected: +0.5 in the matching slot (x, y, z) for BOTH; any sign or slot difference is a problem")
sim.reset()
for k in range(100):
    sim.step()
ours = sim.sensors()["gyro"]; imu = d.sensordata[sim.s_gyro:sim.s_gyro + 3]
print(f"  while walking:  ours {np.round(ours, 3)}   MuJoCo IMU {np.round(imu, 3)}   (should be the same)")

print("\n2) OBSERVATION NOISE ON vs OFF (healthy, flat)")
for noise in (True, False):
    falls, info, ratio, hs, tl = 0, [], [], [], []
    for seed in (0, 1, 2):
        sim = g.Go2Sim(seed=seed, obs_noise=noise)
        for vx in (0.25, 0.4, 0.6):
            sim.reset(cmd=(vx, 0.0))
            v, h, t_, fell_at = [], [], [], None
            for k in range(int(20.0 / g.DT)):
                sim.step()
                t = (k + 1) * g.DT
                rl, pt = sim.tilt_deg()
                if t > 0.5 and (abs(rl) > g.FALL_DEG or abs(pt) > g.FALL_DEG or sim.contacts()[0]):
                    fell_at = t; break
                if t > 3.0:
                    s = sim.sensors(); v.append(s["base_lin_vel"][0]); h.append(s["base_height"]); t_.append(max(abs(rl), abs(pt)))
            if fell_at:
                falls += 1; info.append(f"{vx} m/s seed {seed} at {fell_at:.1f} s")
            if v:
                ratio.append(np.mean(v) / vx); hs.append(np.mean(h)); tl.append(np.max(t_))
    print(f"  noise {'ON ' if noise else 'OFF'}: falls {falls}/9   speed/cmd {np.mean(ratio):.2f}   height {np.mean(hs):.3f}   "
          f"max tilt {np.mean(tl):.1f}" + (f"\n     falls: {'; '.join(info)}" if info else ""))
print("  Isaac target: 0 falls, speed/cmd 0.80, height 0.332, max tilt about 6")
