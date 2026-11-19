"""diag.py - find out why the robot collapses in MuJoCo, one cause at a time.

    python3 ~/go2_fall_countdown/mujoco/diag.py
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import go2_mj as g  # noqa: E402


def heading(s):
    print("\n" + "=" * 8 + " " + s + " " + "=" * 8)


sim = g.Go2Sim(seed=0)
m, d = sim.m, sim.d

heading("1. motor definitions in the MuJoCo model")
for i in range(m.nu):
    print(f"  {m.actuator(i).name:9s} trn joint {m.joint(m.actuator_trnid[i, 0]).name:16s} gaintype {int(m.actuator_gaintype[i])} "
          f"biastype {int(m.actuator_biastype[i])} gain {m.actuator_gainprm[i, :3].round(2)} bias {m.actuator_biasprm[i, :3].round(2)} "
          f"gear {m.actuator_gear[i, 0]:.1f} ctrllimited {int(m.actuator_ctrllimited[i])}")
print("  (biastype 0 + gain 1 = a pure torque motor: ctrl is a torque in N m)")
print("  our mapping, Isaac order -> actuator:", [m.actuator(a).name for a in sim.aid])
print("  joint ranges (Isaac order):", [tuple(m.jnt_range[m.actuator_trnid[a, 0]].round(2)) for a in sim.aid])
print("  integrator:", int(m.opt.integrator), " timestep:", m.opt.timestep, " gravity:", m.opt.gravity)

heading("2. stand with the motor model only (no policy): hold the default pose for 3 s")
sim.reset()
for k in range(int(3.0 / g.PHYS_DT)):
    sim.target_buf.pop(0); sim.target_buf.append(g.DEFAULT.copy())
    d.ctrl[sim.aid] = sim.torques()
    for _ in range(sim.substeps):
        mujoco.mj_step(m, d)
    if k % 100 == 99:
        r, p = sim.tilt_deg()
        print(f"  t {(k + 1) * g.PHYS_DT:.1f} s  height {d.qpos[2]:.3f} m  roll {r:+.1f}  pitch {p:+.1f}  "
              f"joint error max {np.abs(d.qpos[sim.qadr] - g.DEFAULT).max():.3f} rad  torque max {np.abs(sim.torques()).max():.1f} N m")

heading("3. joint direction test: lift the robot, give each joint +0.3 rad target, see which way it moves")
for j, name in enumerate(g.ISAAC_JOINTS):
    sim.reset(z=1.0)
    m.body_mass[:] = sim.mass0
    tgt = g.DEFAULT.copy(); tgt[j] += 0.3
    for k in range(60):
        d.qpos[0:3] = [0, 0, 1.0]; d.qvel[0:6] = 0; d.qpos[3:7] = [1, 0, 0, 0]       # hold the trunk in the air
        sim.target_buf.pop(0); sim.target_buf.append(tgt)
        d.ctrl[sim.aid] = sim.torques()
        mujoco.mj_step(m, d)
    moved = d.qpos[sim.qadr][j] - g.DEFAULT[j]
    print(f"  {name:16s} moved {moved:+.3f} rad  {'OK (same direction)' if moved > 0.1 else '<-- WRONG / not moving'}")

heading("4. policy: the first observation (by part) and the first actions")
sim.reset(cmd=(0.4, 0.0))
sim.obs_noise = False
obs = sim.observe(); sim.hist = None
names = ["ang_vel x0.2", "proj_grav", "command", "joint_pos - default", "joint_vel x0.05", "last_action"]
sizes = [3, 3, 3, 12, 12, 12]
o = 0
for n_, s_ in zip(names, sizes):
    newest = obs[o + 4 * s_: o + 5 * s_]
    print(f"  {n_:20s} newest: {np.round(newest, 3)}")
    o += 5 * s_
for k in range(10):
    a = sim.step()
    if k < 5 or k == 9:
        print(f"  step {k}: action min {a.min():+.2f} max {a.max():+.2f}  |action| mean {np.abs(a).mean():.2f}  height {d.qpos[2]:.3f}")
print("  (in Isaac, walking actions are usually within about +-2)")

heading("5. policy WITHOUT observation noise, 5 s")
sim.reset(cmd=(0.4, 0.0)); sim.obs_noise = False
for k in range(int(5.0 / g.DT)):
    sim.step()
    if (k + 1) % 25 == 0:
        r, p = sim.tilt_deg()
        print(f"  t {(k + 1) * g.DT:.1f} s  height {d.qpos[2]:.3f}  roll {r:+.1f}  pitch {p:+.1f}  forward {sim.sensors()['base_lin_vel'][0]:+.2f}")
