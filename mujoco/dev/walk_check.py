"""walk_check.py - stage 2: does policy 15998 walk healthily in MuJoCo? (no faults)

    python3 ~/go2_fall_countdown/mujoco/walk_check.py                    # 3 runs on flat ground, printed table
    python3 ~/go2_fall_countdown/mujoco/walk_check.py --view             # watch one run in the MuJoCo window
    python3 ~/go2_fall_countdown/mujoco/walk_check.py --mj_joint_params  # keep Unitree's joint damping/armature
Prints every second: height, roll, pitch, forward speed (body frame), yaw rate, command.
A healthy robot must stay up for the whole 20 s and walk at roughly the commanded speed.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from go2_mj import DT, FALL_DEG, Go2Sim  # noqa: E402


def one_run(sim, vx, seconds, view=None, verbose=True):
    sim.reset(cmd=(vx, 0.0))
    fell_at = None
    rows = []
    for k in range(int(seconds / DT)):
        sim.step()
        roll, pitch = sim.tilt_deg()
        base_hit, _ = sim.contacts()
        t = (k + 1) * DT
        if t > 0.5 and fell_at is None and (abs(roll) > FALL_DEG or abs(pitch) > FALL_DEG or base_hit):
            fell_at = t
        s = sim.sensors()
        rows.append((t, s["base_height"], roll, pitch, s["base_lin_vel"][0], s["gyro"][2]))
        if view is not None:
            view.sync(); time.sleep(DT)
        if verbose and abs(t - round(t)) < 1e-9:
            print(f"  t {t:4.0f} s   height {s['base_height']:.3f} m   roll {roll:+6.1f}   pitch {pitch:+6.1f}   "
                  f"forward {s['base_lin_vel'][0]:+.2f} m/s (cmd {vx:.2f})   yaw rate {s['gyro'][2]:+.2f}")
    r = np.array(rows)
    later = r[r[:, 0] > 3.0]
    return {"fell_at": fell_at, "mean_height": later[:, 1].mean(), "max_tilt": np.abs(later[:, 2:4]).max(),
            "mean_vx": later[:, 4].mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--mj_joint_params", action="store_true", help="keep Unitree's MuJoCo joint damping / armature / friction")
    ap.add_argument("--no_obs_noise", action="store_true")
    a = ap.parse_args()
    sim = Go2Sim(seed=0, isaac_joint_params=not a.mj_joint_params, obs_noise=not a.no_obs_noise)
    print(f"policy activation: {sim.policy.act}   joint params: {'Unitree MuJoCo' if a.mj_joint_params else 'Isaac-like'}   "
          f"obs noise: {not a.no_obs_noise}")
    if a.view:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(sim.m, sim.d) as v:
            print(one_run(sim, 0.4, a.seconds, view=v))
        return
    results = []
    for vx in (0.25, 0.4, 0.6):
        print(f"\n--- flat ground, command {vx} m/s ---")
        r = one_run(sim, vx, a.seconds)
        results.append((vx, r))
    print("\nSUMMARY (after the first 3 s)")
    for vx, r in results:
        ok = r["fell_at"] is None and r["max_tilt"] < 20
        print(f"  cmd {vx:.2f} m/s: {'FELL at %.1f s' % r['fell_at'] if r['fell_at'] else 'stayed up'}   "
              f"mean height {r['mean_height']:.3f} m   max tilt {r['max_tilt']:.1f} deg   mean forward speed {r['mean_vx']:+.2f} m/s"
              f"   {'OK' if ok else '<-- PROBLEM'}")


if __name__ == "__main__":
    main()
