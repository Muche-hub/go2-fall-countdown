#!/usr/bin/env python3
"""speed_estimate_check.py - does the real-robot leg speed estimate read below the true speed?

On the real Go2 (9 Dec 2026) a constant 0.6 m/s command gave a leg-based speed estimate of about 0.42 m/s.
This script drives the same policy in MuJoCo, where the true body speed is known, and computes the SAME leg
estimate as real_robot/alarm_causes.py (minus the fore-aft foot velocity of feet in stance, thigh and calf
0.213 m, 0.5 s mean), with stance from MuJoCo foot contacts instead of foot-force sensors.

    cd ~/go2_fall_countdown
    python3 mujoco/speed_estimate_check.py                  # 0.4 and 0.6 m/s, seeds 0-2, 30 s each

Prints, per command speed, the median true forward speed and the median leg estimate in steady walking
(from 2 s after the command starts). Writes results/speed_estimate_check.csv.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from go2_mj import Go2Sim  # noqa: E402

DT = 0.02
L1 = L2 = 0.213          # Go2 thigh and calf lengths (m), as in real_robot/alarm_causes.py


class DrivenSim(Go2Sim):
    def command(self):
        return np.array(self.cmd_now, dtype=float)


def smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same")


def run(vx, seed, T):
    """same start as steady_speed_test.py: 2 s standing, then the forward command."""
    sim = DrivenSim(seed=seed, terrain="flat")
    sim.reset(cmd=(0.0, 0.0))
    sim.cmd_now = (0.0, 0.0, 0.0)
    for _ in range(100):
        sim.step()
    true_v, leg_v = [], []
    for _ in range(int(T / DT)):
        sim.cmd_now = (vx, 0.0, 0.0)
        sim.step()
        s = sim.sensors()
        _, feet = sim.contacts()                                   # Isaac leg order FL, FR, RL, RR
        q, qd = s["joint_pos"], s["joint_vel"]                    # Isaac order: hips 0-3, thighs 4-7, calves 8-11
        th, ca, dth, dca = q[4:8], q[8:12], qd[4:8], qd[8:12]
        vxf = -L1 * np.cos(th) * dth - L2 * np.cos(th + ca) * (dth + dca)   # foot fore-aft velocity, body frame
        st = feet > 0
        leg_v.append(float(np.mean(-vxf[st])) if st.any() else np.nan)
        true_v.append(float(s["base_lin_vel"][0]))
    leg_v = np.array(leg_v)
    ok = ~np.isnan(leg_v)
    leg_v = np.interp(np.arange(len(leg_v)), np.where(ok)[0], leg_v[ok])
    return smooth(np.array(true_v), 25), smooth(leg_v, 25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.4, 0.6])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--T", type=float, default=30.0)
    a = ap.parse_args()
    rows = []
    for vx in a.speeds:
        tv, lv = [], []
        for seed in a.seeds:
            t, l = run(vx, seed, a.T)
            tv.append(t[100:-25]); lv.append(l[100:-25])            # steady: 2 s after the command starts
        tv, lv = np.concatenate(tv), np.concatenate(lv)
        rows.append(dict(command_mps=vx, true_speed_median=round(float(np.median(tv)), 3),
                         leg_estimate_median=round(float(np.median(lv)), 3),
                         estimate_over_true=round(float(np.median(lv) / np.median(tv)), 3)))
        print(f"command {vx:.2f} m/s: true speed median {rows[-1]['true_speed_median']:.3f}, "
              f"leg estimate median {rows[-1]['leg_estimate_median']:.3f}, "
              f"ratio {rows[-1]['estimate_over_true']:.2f}")
    out = os.path.join(HERE, "..", "results", "speed_estimate_check.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
