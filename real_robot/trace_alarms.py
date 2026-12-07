#!/usr/bin/env python3
"""trace_alarms.py - look closely at each CAUTION alarm in real-Go2 recordings: what was the robot doing?

    python3 real_robot/trace_alarms.py ~/go2_shadow/20261207_*p15998_steady_v06*.csv          (steady-walk alarms)
    python3 real_robot/trace_alarms.py ~/go2_shadow/20261207_*p15998_steady_v06*.csv --all    (every alarm)

For each alarm it prints a short report and saves one picture in ~/go2_shadow/alarm_traces/:
  - the fall chance F(3 s) and F(1 s) with their alarm lines, from 4 s before to 2 s after the alarm,
  - body turning speeds (gyro), accelerations, body tilt, thigh and calf angles.
The report gives:
  1. "unusual signals": the signals that moved furthest from their normal range IN THIS SAME WALK during the
     0.5 s before the alarm (in units of that walk's own spread). Big numbers point at the event.
  2. "which sensors made the alarm" (rough): the 2 s the monitor saw, with one sensor group swapped for the
     calmest 2 s of the same walk. If F(3 s) falls a lot, that group carried the alarm.
  3. "old or new" (rough): the same swap for the older 1.5 s or the newest 0.5 s of the window.
Same model, thresholds and input conversion as score_shadow.py. Nothing is sent to the robot.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_shadow as S  # noqa: E402
from np_predictor import NumpyLSTM  # noqa: E402
from analyze_shadow import runs  # noqa: E402

DT = 0.02
GROUPS = {"gyro (turning speeds)": [0, 1, 2], "acc (accelerations)": [3, 4, 5], "tilt (gravity dir.)": [6, 7, 8],
          "hips": [9, 10, 11, 12], "thighs": [13, 14, 15, 16], "calves": [17, 18, 19, 20]}
LEGS = ["FL", "FR", "RL", "RR"]


def f3_of(p, W):
    """fall chance within 3 s for one 2 s window W (win, 21)."""
    D = p.danger(W[None])[0]
    return float(1.0 - np.prod(1.0 - D))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--all", action="store_true", help="trace every CAUTION alarm, not only those in steady walking")
    a = ap.parse_args()
    p = NumpyLSTM(os.path.join(S.REPO, "mujoco", "predictors", "lstm21.npz"))
    out_dir = os.path.expanduser("~/go2_shadow/alarm_traces")
    os.makedirs(out_dir, exist_ok=True)
    W = p.win
    n_done = 0
    for f in sorted(x for x in a.files if x.endswith(".csv")):
        r = S.load(f)
        if r is None:
            continue
        t, X33 = r
        X = X33[:, p.cols]
        C = p.chance_episode(X33)
        al = p.alarms(C)
        cau = al["caution"].astype(int)
        amp = np.array([X[max(0, i - 25):i + 1, 13:17].std(0).mean() for i in range(len(X))])
        turn = np.convolve(X[:, 2], np.ones(25) / 25, mode="same")
        v = ~np.isnan(C[:, 0])
        walking = (amp >= 0.12) & (np.abs(turn) <= 0.2) & v
        stretches = [(s + 100, e - 25) for s, e in runs(walking) if (e - 25) - (s + 100) >= 25]
        onsets = np.where(np.diff(np.r_[0, cau]) == 1)[0]
        name = os.path.basename(f)[:-4]
        for i in onsets:
            st = next(((s, e) for s, e in stretches if s <= i < e), None)
            if st is None and not a.all:
                continue
            # reference stretch = the steady stretch it is in, else the whole valid recording
            s0, e0 = st if st else (int(np.argmax(v)), len(X))
            j = i
            while j < len(cau) and cau[j]:
                j += 1
            seg = X[s0:e0]
            med = np.median(seg, 0)
            sd = 1.4826 * np.median(np.abs(seg - med), 0) + 1e-6
            dev = np.abs(X[max(0, i - 25):i + 1] - med).max(0) / sd
            top = np.argsort(-dev)[:5]
            # calmest 2 s window of the same reference stretch (lowest F(3 s)), for the swap tests
            cand = np.arange(max(s0, W - 1), e0)
            cand = cand[~np.isnan(C[cand, -1])]
            cand = cand[np.abs(cand - i) > W]          # not overlapping the alarm window
            swaps, oldnew = {}, {}
            if len(cand):
                k = int(cand[np.argmin(C[cand, -1])])
                Wa, Wc = X[i - W + 1:i + 1].copy(), X[k - W + 1:k + 1]
                f_alarm, f_calm = f3_of(p, Wa), f3_of(p, Wc)
                for g, cols in GROUPS.items():
                    Wx = Wa.copy(); Wx[:, cols] = Wc[:, cols]
                    swaps[g] = f3_of(p, Wx)
                Wx = Wa.copy(); Wx[:W - 25] = Wc[:W - 25]; oldnew["older 1.5 s swapped"] = f3_of(p, Wx)
                Wx = Wa.copy(); Wx[W - 25:] = Wc[W - 25:]; oldnew["newest 0.5 s swapped"] = f3_of(p, Wx)
            where = (f"{(i - s0) * DT:.1f} s after steady start, {(e0 - i) * DT:.1f} s before its end"
                     if st else "not in a steady stretch")
            print(f"\n=== {name}  alarm at t = {t[i]:.1f} s  ({where})")
            print(f"    lasted {(j - i) * DT:.2f} s, peak F(3 s) {np.nanmax(C[i:j + 1, -1]):.2f} "
                  f"(line {p.caution_thr:.2f}), peak F(1 s) {np.nanmax(C[i:j + 1, 9]):.2f} (line {p.imminent_thr:.2f})")
            print(f"    leg swing {amp[i]:.2f} rad, yaw rate {turn[i]:+.2f} rad/s")
            print("    unusual signals (vs. this walk's normal, in its own spreads): "
                  + ", ".join(f"{p.signals[c]} {dev[c]:.1f}" for c in top))
            if swaps:
                print(f"    which sensors made the alarm: F(3 s) {f_alarm:.2f}, calmest window {f_calm:.2f}; with one group calm:")
                print("      " + ", ".join(f"{g} -> {fv:.2f}" for g, fv in sorted(swaps.items(), key=lambda kv: kv[1])))
                print("    old or new: " + ", ".join(f"{g} -> {fv:.2f}" for g, fv in oldnew.items()))

            # picture: -4 s .. +2 s around the alarm
            lo, hi = max(0, i - 200), min(len(X), i + 100)
            tt = t[lo:hi] - t[i]
            fig, ax = plt.subplots(6, 1, figsize=(8, 11), sharex=True)
            ax[0].plot(tt, C[lo:hi, -1], label="F(3 s)")
            ax[0].plot(tt, C[lo:hi, 9], label="F(1 s)")
            ax[0].axhline(p.caution_thr, ls="--", c="C0", lw=0.8)
            ax[0].axhline(p.imminent_thr, ls="--", c="C1", lw=0.8)
            on = cau[lo:hi].astype(bool)
            ax[0].fill_between(tt, 0, 1, where=on, color="0.85", step="mid", label="CAUTION on")
            ax[0].set_ylim(0, 1); ax[0].set_ylabel("fall chance"); ax[0].legend(loc="upper left", fontsize=8, ncol=3)
            for c, lab in zip([0, 1, 2], ["roll rate", "pitch rate", "yaw rate"]):
                ax[1].plot(tt, X[lo:hi, c], label=lab)
            ax[1].set_ylabel("rad/s")
            for c, lab in zip([3, 4, 5], ["acc x (fwd)", "acc y (side)", "acc z (up)"]):
                ax[2].plot(tt, X[lo:hi, c], label=lab)
            ax[2].set_ylabel("m/s²")
            for c, lab in zip([6, 7], ["grav x (pitch)", "grav y (roll)"]):
                ax[3].plot(tt, X[lo:hi, c], label=lab)
            ax[3].set_ylabel("tilt")
            for n, c in enumerate(range(13, 17)):
                ax[4].plot(tt, X[lo:hi, c], label=f"thigh {LEGS[n]}")
            ax[4].set_ylabel("rad")
            for n, c in enumerate(range(17, 21)):
                ax[5].plot(tt, X[lo:hi, c], label=f"calf {LEGS[n]}")
            ax[5].set_ylabel("rad"); ax[5].set_xlabel("time from alarm onset (s)")
            for x in ax[1:]:
                x.legend(loc="upper left", fontsize=8, ncol=4)
            for x in ax:
                x.axvline(0, c="k", lw=0.8)
                x.axvspan(-W * DT, 0, color="C2", alpha=0.06)   # the 2 s the monitor saw
            ax[0].set_title(f"{name}, alarm at t = {t[i]:.1f} s (green = the 2 s the monitor saw)", fontsize=9, loc="left")
            fig.tight_layout()
            png = os.path.join(out_dir, f"{name}_t{t[i]:05.1f}.png")
            fig.savefig(png, dpi=110); plt.close(fig)
            print(f"    picture: {png}")
            n_done += 1
    print(f"\n{n_done} alarms traced.")


if __name__ == "__main__":
    main()
