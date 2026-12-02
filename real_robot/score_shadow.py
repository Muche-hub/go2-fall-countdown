#!/usr/bin/env python3
"""score_shadow.py - run the frozen fall monitor (lstm21) offline on real-Go2 recordings and count false alarms.

All recordings must be HEALTHY walks (no pushes, no faults, no falls). Every alarm is then a false alarm.

    python3 score_shadow.py ~/go2_shadow/*.csv
    python3 score_shadow.py ~/go2_shadow/*.csv --exclude walk07        (drop runs with a stumble, by label)

What it does, per file:
  1. converts the Unitree SDK joint order to the Isaac Lab order the model was trained on,
  2. computes projected gravity from the IMU quaternion,
  3. runs the model every 20 ms (needs 2 s of history) and the two alarms with the FROZEN thresholds,
  4. cuts the run into 20 s pieces, like the 20 s simulated episodes, and reports:
     share of 20 s pieces with a CAUTION / IMMINENT alarm, alarm onsets per hour, and
     the thresholds that WOULD give 2 %, 5 %, 10 % and 12 % alarmed pieces (for shadow-mode re-tuning; preliminary).
  5. input check: how far each real signal's mean is from the training mean (in training standard deviations).
     Large values (|z| > 2) mean the robot looks different from the training data, so alarms may be unreliable.

Writes <first file's folder>/shadow_report.txt and shadow_pieces.csv. Nothing is sent to the robot.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.expanduser("~/go2_fall_countdown")
sys.path.insert(0, os.path.join(REPO, "mujoco"))
from np_predictor import NumpyLSTM  # noqa: E402

# Isaac order: FL, FR, RL, RR hips, then thighs, then calves.  SDK order: FR(0-2) FL(3-5) RR(6-8) RL(9-11) as hip, thigh, calf.
SDK_FOR_ISAAC = [3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8]
PIECE = 20.0          # seconds, same as a simulated episode
DT = 0.02


def proj_gravity(qwxyz):
    """gravity direction in the body frame, (0, 0, -1) when level (same as Isaac Lab projected_gravity_b)."""
    w, x, y, z = (qwxyz[:, i] for i in range(4))
    n = np.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    # third row of R (body->world) gives R^T (0,0,1); negate for (0,0,-1)
    gx = 2 * (x * z - w * y)
    gy = 2 * (y * z + w * x)
    gz = 1 - 2 * (x * x + y * y)
    return -np.stack([gx, gy, gz], axis=1)


def load(path):
    rows = list(csv.DictReader(open(path)))
    if len(rows) < 150:
        return None
    col = lambda names: np.array([[float(r[n]) for n in names] for r in rows])
    t = col(["t"])[:, 0]
    gyro = col([f"gyro_{c}" for c in "xyz"])
    acc = col([f"acc_{c}" for c in "xyz"])
    quat = col([f"quat_{c}" for c in "wxyz"])
    q = col([f"q_{i}" for i in range(12)])[:, SDK_FOR_ISAAC]
    dq = col([f"dq_{i}" for i in range(12)])[:, SDK_FOR_ISAAC]
    # resample to an exact 20 ms grid (newest sample at or before each tick)
    grid = np.arange(t[0], t[-1], DT)
    idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    X33 = np.concatenate([gyro, acc, proj_gravity(quat), q, dq], axis=1)[idx]
    return grid - grid[0], X33


def first_on(a):
    return int(np.sum(np.diff(np.r_[0, a.astype(int)]) == 1))


def held_max(c, hold):
    """largest value that stayed above itself for `hold` steps = what the alarm rule can see."""
    c = np.nan_to_num(c, nan=0.0)
    if len(c) < hold:
        return 0.0
    v = np.lib.stride_tricks.sliding_window_view(c, hold).min(axis=1)
    return float(v.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default=os.path.join(REPO, "mujoco", "predictors", "lstm21.npz"))
    ap.add_argument("--exclude", default="", help="comma-separated parts of file names to skip")
    a = ap.parse_args()
    pred = NumpyLSTM(a.model)
    excl = [e for e in a.exclude.split(",") if e]
    files = sorted(f for f in a.files if f.endswith(".csv") and not any(e in f for e in excl))
    out_dir = os.path.dirname(os.path.abspath(files[0]))
    lines, pieces, allX = [], [], []
    tot_s, on_c, on_i = 0.0, 0, 0
    for f in files:
        r = load(f)
        if r is None:
            lines.append(f"{os.path.basename(f)}: too short, skipped"); continue
        t, X33 = r
        allX.append(X33)
        C = pred.chance_episode(X33)
        al = pred.alarms(C)
        valid = ~np.isnan(C[:, 0])
        secs = valid.sum() * DT
        tot_s += secs
        nc, ni = first_on(al["caution"]), first_on(al["imminent"])
        on_c += nc; on_i += ni
        lines.append(f"{os.path.basename(f)}: {secs:6.1f} s scored, CAUTION onsets {nc}, IMMINENT onsets {ni}, "
                     f"CAUTION on {100 * al['caution'][valid].mean():.1f}% of the time, "
                     f"max chance 3 s {np.nanmax(C[:, -1]):.2f}, 1 s {np.nanmax(C[:, 9]):.2f}, "
                     f"acc_z mean {X33[:, 5].mean():+.2f}")
        v0 = int(np.argmax(valid))
        n_p = int((len(t) - v0) // int(PIECE / DT))
        for k in range(n_p):
            s, e = v0 + k * int(PIECE / DT), v0 + (k + 1) * int(PIECE / DT)
            pieces.append(dict(file=os.path.basename(f), piece=k,
                               caution=int(al["caution"][s:e].any()), imminent=int(al["imminent"][s:e].any()),
                               max3=held_max(C[s:e, -1], pred.hold), max1=held_max(C[s:e, 9], pred.hold)))
    P = len(pieces)
    rep = ["REAL GO2 SHADOW-MODE FALSE-ALARM TEST (healthy walks only; nothing acted on the alarms)",
           f"model {os.path.basename(a.model)}, frozen thresholds: CAUTION {pred.caution_thr:.3f} on F(3 s), "
           f"IMMINENT {pred.imminent_thr:.3f} on F(1 s), on after {pred.hold} steps, off below {pred.hyst} x threshold", ""]
    rep += lines + [""]
    rep.append(f"total scored time {tot_s / 60:.1f} min in {len(files)} files")
    if tot_s > 0:
        rep.append(f"alarm onsets per hour: CAUTION {on_c / tot_s * 3600:.1f}, IMMINENT {on_i / tot_s * 3600:.1f}")
    if P:
        pc = np.mean([p["caution"] for p in pieces]); pi = np.mean([p["imminent"] for p in pieces])
        rep.append(f"20 s pieces: {P}; with a CAUTION alarm {100 * pc:.1f}%, with an IMMINENT alarm {100 * pi:.1f}%")
        rep.append("  (simulation, served model lstm21 seed 0: CAUTION 12.0% of healthy Isaac runs, 26.4% in MuJoCo; IMMINENT 0.0% in both)")
        m3 = np.array([p["max3"] for p in pieces]); m1 = np.array([p["max1"] for p in pieces])
        rep.append("thresholds that would give this share of alarmed 20 s pieces (PRELIMINARY, needs about 100 pieces):")
        for share in (0.02, 0.05, 0.10, 0.12):
            rep.append(f"  {100 * share:5.1f}%:  CAUTION {np.quantile(m3, 1 - share):.3f}   IMMINENT {np.quantile(m1, 1 - share):.3f}")
    if allX:
        X = np.concatenate(allX)[:, pred.cols]
        z = (X.mean(0) - pred.mean) / pred.std
        rep.append("")
        rep.append("input check: real mean minus training mean, in training SDs (|z| > 2 = looks different from training):")
        rep.append("  " + "  ".join(f"{n}={v:+.1f}" for n, v in zip(pred.signals, z)))
        big = [n for n, v in zip(pred.signals, z) if abs(v) > 2]
        rep.append("  signals with |z| > 2: " + (", ".join(big) if big else "none"))
    txt = "\n".join(rep)
    print(txt)
    open(os.path.join(out_dir, "shadow_report.txt"), "w").write(txt + "\n")
    if P:
        with open(os.path.join(out_dir, "shadow_pieces.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pieces[0])); w.writeheader(); w.writerows(pieces)
    print(f"\nwrote {out_dir}/shadow_report.txt and shadow_pieces.csv")


if __name__ == "__main__":
    main()
