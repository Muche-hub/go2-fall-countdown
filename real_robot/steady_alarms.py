#!/usr/bin/env python3
"""steady_alarms.py - list each CAUTION alarm that starts inside steady walking (analyze_shadow.py rule).

    python3 real_robot/steady_alarms.py ~/go2_shadow/20261207_*p15998_steady_v06*.csv
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_shadow as S
from np_predictor import NumpyLSTM
from analyze_shadow import runs
p = NumpyLSTM(os.path.join(S.REPO, "mujoco", "predictors", "lstm21.npz"))
for f in sorted(a for a in sys.argv[1:] if a.endswith(".csv")):
    X = S.load(f)[1][:, :21]
    C = p.chance_episode(X)
    al = p.alarms(C)["caution"].astype(int)
    amp = np.array([X[max(0, i - 25):i + 1, 13:17].std(0).mean() for i in range(len(X))])
    turn = np.convolve(X[:, 2], np.ones(25) / 25, mode="same")
    v = ~np.isnan(C[:, 0])
    walking = (amp >= 0.12) & (np.abs(turn) <= 0.2) & v
    for a, b in runs(walking):
        s, e = a + 100, b - 25
        if e - s < 25: continue
        seg = al[s:e]
        for o in np.where(np.diff(np.r_[al[s - 1], seg]) == 1)[0]:
            i = s + o; j = i
            while j < len(al) and al[j]: j += 1
            print(f"{os.path.basename(f)[9:15]}  {o*0.02:5.1f} s after steady start, {(e-i)*0.02:5.1f} s before end, "
                  f"lasts {(j-i)*0.02:.2f} s, peak F3 {np.nanmax(C[i:j+1,-1]):.2f}, swing {amp[i]:.2f}, turn {turn[i]:+.2f}")
