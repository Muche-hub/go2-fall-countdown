#!/usr/bin/env python3
"""analyze_shadow.py - WHERE do the false alarms of the real-robot shadow test happen?

    python3 analyze_shadow.py ~/go2_shadow/*p15998*.csv

For each recording: CAUTION alarms, what the robot was doing when each alarm came on (start, stop,
turn, speed change, steady walk, standing; automatic and rough labels from the leg motion and turning
speed), alarms per 20 s piece, and the alarms during STEADY walking only: walking (thigh swing >= 0.12,
turning <= 0.2 rad/s) for at least 2 s, so the monitor's 2 s window holds no start, and >= 0.5 s before
the walk ends. Same model, thresholds and input conversion as score_shadow.py.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_shadow as S  # noqa: E402
from np_predictor import NumpyLSTM  # noqa: E402  (score_shadow puts ~/go2_fall_countdown/mujoco on the path)


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def main():
    p = NumpyLSTM(os.path.join(S.REPO, "mujoco", "predictors", "lstm21.npz"))
    files = sorted(f for f in sys.argv[1:] if f.endswith(".csv"))
    tot = dict(secs=0.0, n=0, ons=0, on=0.0, F=[])
    for f in files:
        name = os.path.basename(f)
        X = S.load(f)[1][:, :21]
        C = p.chance_episode(X)
        al = p.alarms(C)["caution"].astype(int)
        amp = np.array([X[max(0, i - 25):i + 1, 13:17].std(0).mean() for i in range(len(X))])  # thigh swing, last 0.5 s
        turn = np.convolve(X[:, 2], np.ones(25) / 25, mode="same")
        ons = np.where(np.diff(np.r_[0, al]) == 1)[0]
        cats = {}
        for a in ons:
            lo, hi = max(0, a - 100), min(len(X) - 1, a + 25)
            before, now, seg = amp[lo:lo + 25].mean(), amp[a], amp[lo:hi]
            if now < 0.02 and before < 0.02: c = "standing"
            elif before < 0.03 and now >= 0.05: c = "start"
            elif before >= 0.05 and amp[min(len(X) - 1, a + 50)] < 0.03: c = "stop"
            elif np.abs(turn[lo:hi]).max() > 0.3: c = "turn (usually right after a stop)"
            elif seg.std() / max(seg.mean(), 1e-6) > 0.25: c = "speed change"
            else: c = "steady walk"
            cats[c] = cats.get(c, 0) + 1
        v = ~np.isnan(C[:, 0])
        v0 = int(np.argmax(v))
        per = [int((np.diff(np.r_[0, al[s:s + 1000]]) == 1).sum()) for s in range(v0, len(X) - 999, 1000)]
        walking = (amp >= 0.12) & (np.abs(turn) <= 0.2) & v
        n = ons_s = 0; secs = on = 0.0
        for a, b in runs(walking):
            s, e = a + 100, b - 25
            if e - s < 25: continue
            seg = al[s:e]
            n += 1; secs += (e - s) * 0.02; on += seg.sum() * 0.02
            ons_s += int((np.diff(np.r_[al[s - 1], seg]) == 1).sum()); tot["F"].append(C[s:e, -1])
        tot["secs"] += secs; tot["n"] += n; tot["ons"] += ons_s; tot["on"] += on
        print(f"\n{name}: {len(ons)} CAUTION alarms in {v.sum() * 0.02:.0f} s")
        print("  robot was doing:", cats)
        print("  alarms per 20 s piece:", per)
        print(f"  steady walking: {n} stretches, {secs:.1f} s, alarm onsets {ons_s}, alarm on {100 * on / max(secs, 1e-9):.1f}% of it")
    if tot["F"]:
        F = np.concatenate(tot["F"])
        print(f"\nALL STEADY WALKING: {tot['n']} stretches, {tot['secs']:.0f} s; alarm onsets {tot['ons']}; "
              f"alarm on {100 * tot['on'] / tot['secs']:.1f}% of the time; F(3 s) median {np.median(F):.2f}, "
              f"90th percentile {np.percentile(F, 90):.2f}")


if __name__ == "__main__":
    main()
