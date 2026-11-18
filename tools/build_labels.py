"""build_labels.py - make the 30-box label table for every recorded episode.

Reads  <data>/*.npz  (raw recordings, never changed)
Writes <data>_labels/<same name>.npz  with  y (steps x 30, int8: 1 / 0 / -1 = skip)

Healthy robots that fell, and robots that fell before their first cause, are listed and
left OUT (they break the rule "only a cause makes the robot fall").

Usage:
    python3 tools/build_labels.py ~/go2_fall_countdown/data/sample              (3 s, 30 boxes)
    python3 tools/build_labels.py ~/go2_fall_countdown/data/sample --horizon 5  (5 s, 50 boxes)
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labels import NBOX, make_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--horizon", type=float, default=3.0, help="how far ahead [s]; 3.0 = 30 boxes, 5.0 = 50 boxes")
    a = ap.parse_args()
    src = os.path.expanduser(a.data).rstrip("/")
    nbox = int(round(a.horizon / 0.1))
    suffix = "_labels" if nbox == NBOX else f"_labels_{a.horizon:g}s"
    dst = os.path.expanduser(a.out) if a.out else src + suffix
    files = sorted(glob.glob(os.path.join(src, "*.npz")))
    if not files:
        sys.exit(f"no .npz files in {src}")
    os.makedirs(dst, exist_ok=True)
    n_ok, left_out, counts = 0, [], np.zeros(3, np.int64)       # counts of -1, 0, 1
    for f in files:
        d = np.load(f, allow_pickle=True)
        if int(d["pre_cause_fall"]):
            left_out.append(f"{os.path.basename(f)} ({d['group'].item()}, {d['terrain'].item()})")
            continue
        y = make_labels(d["t"], float(d["fall_time"]), float(d["end_time"]), nbox=nbox)
        np.savez_compressed(os.path.join(dst, os.path.basename(f)), y=y)
        counts += np.array([(y == -1).sum(), (y == 0).sum(), (y == 1).sum()])
        n_ok += 1
    tot = counts.sum()
    print(f"labelled {n_ok} episodes -> {dst}   ({nbox} boxes of 0.1 s = {a.horizon:g} s ahead)")
    print(f"cells: skip {counts[0] / tot * 100:.1f}%   0 {counts[1] / tot * 100:.1f}%   1 {counts[2] / tot * 100:.3f}%  "
          f"({counts[2]} fall cells)")
    if left_out:
        print(f"left out {len(left_out)} episodes that fell without / before a cause:")
        for s in left_out[:30]:
            print("  ", s)


if __name__ == "__main__":
    main()
