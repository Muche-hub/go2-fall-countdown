#!/usr/bin/env python3
"""steady_speed_test.py - healthy straight walking in MuJoCo at several speeds, scored like the real-Go2 test of 7 Dec 2026.

    cd ~/go2_fall_countdown
    python3 mujoco/steady_speed_test.py                      # 0.4 and 0.6 m/s, seeds 0-2, 60 s each
    python3 mujoco/steady_speed_test.py --speeds 0.4 0.5 0.6

Same robot, policy, flat terrain, 2 s warm-up standing and seeds (0, 1, 2) as the "steady forward 0.4 m/s" pattern of
stopstart_test.py; only the forward command changes. stopstart_test.py itself is not changed.

Per speed it reports, with the same rules as real_robot/alarm_causes.py:
  - CAUTION and IMMINENT alarm onsets per hour (all scored time, and steady walking only),
  - F(3 s) median and 90th percentile in steady walking,
  - share of steady predictions above the CAUTION line, by sideways body acceleration (0.5 s mean),
  - SD of each inertial signal relative to the training SD (pooled over the seeds).
Steady walking (main): the constant command from 2 s after it starts to the end of the run (no stops or turns here).
Also reported: the real-robot rule (thigh swing >= 0.12 rad, |yaw rate| <= 0.2 rad/s, without the first 2 s and last
0.5 s of each walk), and the median thigh swing and yaw rate, because the swing threshold was set on the real robot.
Writes results/steady_speed_test.csv.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from go2_mj import Go2Sim  # noqa: E402
from np_predictor import NumpyLSTM  # noqa: E402

DT = 0.02
BINS = [-9, -0.6, -0.3, 0.3, 0.6, 9]
BIN_NAMES = ["< -0.6 (right)", "-0.6 to -0.3", "-0.3 to 0.3", "0.3 to 0.6", "> 0.6 (left)"]
REAL = "real Go2, 7 Dec (0.6 m/s, 78.7 s steady): 274 CAUTION/h steady, F(3 s) median 0.04, p90 0.11, " \
       "above line 22.9% / 1.3% (right sway < -0.6 / |a_y| < 0.3), acc_y SD 1.32x training (1.64x steady)"


class DrivenSim(Go2Sim):
    def command(self):
        return np.array(self.cmd_now, dtype=float)


def run(vx, seed, T):
    """same start as stopstart_test.py: 2 s standing, then the forward command from t = 0."""
    sim = DrivenSim(seed=seed, terrain="flat")
    sim.reset(cmd=(0.0, 0.0))
    sim.cmd_now = (0.0, 0.0, 0.0)
    for _ in range(100):
        sim.step()
    X, fell = [], False
    for _ in range(int(T / DT)):
        sim.cmd_now = (vx, 0.0, 0.0)
        sim.step()
        s = sim.sensors()
        X.append(np.concatenate([s["gyro"], s["acc"], s["proj_grav"], s["joint_pos"]]))
        if s["base_height"] < sim.ground0 + 0.15:
            fell = True
    return np.array(X), fell


def smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same")


def runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def onsets(a):
    return np.where(np.diff(np.r_[0, a.astype(int)]) == 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.4, 0.6])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--T", type=float, default=60.0, help="seconds per run after the warm-up")
    a = ap.parse_args()
    p = NumpyLSTM(os.path.join(HERE, "predictors", "lstm21.npz"))
    sig = {n: p.signals.index(n) for n in ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_z")}
    rows = []
    for vx in a.speeds:
        n_c = n_i = n_cs = n_is = n_cr = 0
        scored = steady_s = rule_s = 0.0
        F, side, Xall, Xst, falls, amps, yaws = [], [], [], [], 0, [], []
        for seed in a.seeds:
            X, fell = run(vx, seed, a.T)
            falls += int(fell)
            C = p.chance_episode(X)
            al = p.alarms(C)
            valid = ~np.isnan(C[:, 0])
            amp = np.array([X[max(0, i - 25):i + 1, 13:17].std(0).mean() for i in range(len(X))])
            yaw = smooth(X[:, 2], 25)
            liny = smooth(X[:, 4] + 9.81 * X[:, 7], 25)          # sideways acc. without gravity, 0.5 s mean
            steady = valid & (np.arange(len(X)) >= 100)          # constant command, from 2 s after it starts
            walking = (amp >= 0.12) & (np.abs(yaw) <= 0.2) & valid
            rule = np.zeros(len(X), bool)                         # the real-robot rule, for reference
            for s0, e0 in runs(walking):
                s1, e1 = s0 + 100, e0 - 25
                if e1 - s1 >= 25:
                    rule[s1:e1] = True
            oc, oi = onsets(al["caution"]), onsets(al["imminent"])
            n_c += len(oc); n_i += len(oi)
            n_cs += int(steady[oc].sum()); n_is += int(steady[oi].sum()); n_cr += int(rule[oc].sum())
            scored += valid.sum() * DT; steady_s += steady.sum() * DT; rule_s += rule.sum() * DT
            F.append(C[steady, -1]); side.append(liny[steady])
            Xall.append(X[valid]); Xst.append(X[steady]); amps.append(amp[steady]); yaws.append(yaw[steady])
            print(f"  {vx:.2f} m/s seed {seed}: fell={fell}, CAUTION {len(oc)} ({int(steady[oc].sum())} steady), "
                  f"IMMINENT {len(oi)}, steady {steady.sum() * DT:.1f} s, real-robot rule {rule.sum() * DT:.1f} s, "
                  f"thigh swing median {np.median(amp[steady]):.3f} rad, |yaw| median {np.median(np.abs(yaw[steady])):.3f}")
        F, side = np.concatenate(F), np.concatenate(side)
        Xall, Xst = np.concatenate(Xall), np.concatenate(Xst)
        amps, yaws = np.concatenate(amps), np.concatenate(yaws)
        row = dict(speed_mps=vx, runs=len(a.seeds), falls=falls, scored_s=round(scored, 1), steady_s=round(steady_s, 1),
                   real_rule_steady_s=round(rule_s, 1), thigh_swing_median=round(float(np.median(amps)), 3),
                   abs_yaw_median=round(float(np.median(np.abs(yaws))), 3),
                   caution_onsets=n_c, imminent_onsets=n_i, caution_per_h=round(n_c / scored * 3600, 1),
                   imminent_per_h=round(n_i / scored * 3600, 1), caution_steady=n_cs, imminent_steady=n_is,
                   caution_per_h_steady=round(n_cs / max(steady_s, 1e-9) * 3600, 1), caution_real_rule=n_cr,
                   F3_median_steady=round(float(np.median(F)), 3), F3_p90_steady=round(float(np.percentile(F, 90)), 3),
                   share_above_caution_steady=round(float((F >= p.caution_thr).mean()), 4))
        b = np.digitize(side, BINS[1:-1])
        for j, nm in enumerate(BIN_NAMES):
            m = b == j
            row[f"seconds {nm}"] = round(m.sum() * DT, 1)
            row[f"above_line {nm}"] = round(float((F[m] >= p.caution_thr).mean()), 4) if m.any() else ""
        for nm, i in sig.items():
            row[f"SD ratio {nm} (scored)"] = round(float(Xall[:, i].std() / p.std[i]), 2)
            row[f"SD ratio {nm} (steady)"] = round(float(Xst[:, i].std() / p.std[i]), 2)
        rows.append(row)
    print("\nMuJoCo, healthy straight walking on flat ground (lstm21, frozen thresholds):")
    for r in rows:
        print(f"{r['speed_mps']:.2f} m/s: {r['steady_s']} s steady, falls {r['falls']}/{r['runs']}, "
              f"CAUTION {r['caution_per_h_steady']}/h steady ({r['caution_steady']} onsets), {r['caution_per_h']}/h all; "
              f"IMMINENT {r['imminent_onsets']}; F(3 s) median {r['F3_median_steady']}, p90 {r['F3_p90_steady']}; "
              f"above line {100 * r['share_above_caution_steady']:.1f}% of steady; "
              f"acc_y SD {r['SD ratio acc_y (scored)']}x training ({r['SD ratio acc_y (steady)']}x steady); "
              f"seconds with right sway < -0.6: {r['seconds < -0.6 (right)']}; thigh swing median {r['thigh_swing_median']} rad "
              f"(real robot: 0.18-0.21), real-robot rule finds {r['real_rule_steady_s']} s")
    print("for comparison, " + REAL)
    os.makedirs(os.path.join(os.path.dirname(HERE), "results"), exist_ok=True)
    out = os.path.join(os.path.dirname(HERE), "results", "steady_speed_test.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
