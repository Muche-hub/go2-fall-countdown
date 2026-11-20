"""check_wide.py - is the 68-signal cache safe to use?  (stops the night if not)

    python3 train/check_wide.py data/full_cache data/full_cache68
    python3 train/check_wide.py data/mujoco_cache data/mujoco_cache68

Checks: same episodes in the same order, same split, same step counts, the first 33 columns IDENTICAL to the
normal cache, and no NaN / inf in any column. Prints the value range of every new signal group.
"""
import csv
import json
import os
import sys

import numpy as np

old, new = (os.path.expanduser(p) for p in sys.argv[1:3])
ok = True


def fail(msg):
    global ok
    ok = False
    print("  PROBLEM:", msg)


mo = list(csv.DictReader(open(os.path.join(old, "meta.csv"))))
mn = list(csv.DictReader(open(os.path.join(new, "meta.csv"))))
if [m["file"] for m in mo] != [m["file"] for m in mn]:
    fail("episodes differ or are in a different order")
if [m["split"] for m in mo] != [m["split"] for m in mn]:
    fail("train / validation split differs")
eo, en = np.load(os.path.join(old, "ep_start.npy")), np.load(os.path.join(new, "ep_start.npy"))
if not np.array_equal(eo, en):
    fail("episode lengths differ")
Xo = np.load(os.path.join(old, "X.npy"), mmap_mode="r")
Xn = np.load(os.path.join(new, "X.npy"), mmap_mode="r")
sig = json.load(open(os.path.join(new, "info.json")))["signals"]
print(f"{new}: {Xn.shape[0]:,} steps x {Xn.shape[1]} signals, {len(mn)} episodes")
if Xn.shape[1] != 68 or len(sig) != 68:
    fail(f"expected 68 signals, found {Xn.shape[1]}")
step = 1_000_000
for s in range(0, Xo.shape[0], step):
    a, b = np.asarray(Xo[s:s + step]), np.asarray(Xn[s:s + step, :Xo.shape[1]])
    if not np.array_equal(a, b):
        fail(f"first {Xo.shape[1]} columns differ near step {s}")
        break
    if not np.all(np.isfinite(np.asarray(Xn[s:s + step]))):
        fail(f"NaN or inf near step {s}")
        break
groups = {}
for i, n in enumerate(sig[Xo.shape[1]:], start=Xo.shape[1]):
    groups.setdefault(n.rsplit("_", 1)[0], []).append(i)
sample = np.asarray(Xn[::50])
print("  new signal groups (min / mean / max over a 1-in-50 sample):")
for g, ix in groups.items():
    v = sample[:, ix]
    print(f"    {g:14s} {len(ix):2d} cols   {v.min():9.3f} {v.mean():9.3f} {v.max():9.3f}")
    if np.allclose(v, v.flat[0]):
        fail(f"{g} is constant (not recorded?)")
print("  CHECK OK" if ok else "  CHECK FAILED")
sys.exit(0 if ok else 1)
