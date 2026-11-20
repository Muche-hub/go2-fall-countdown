"""build_both.py - item 11: one cache with BOTH simulators (Isaac + MuJoCo), 33 signals.

    python3 train/build_both.py            -> data/both_cache   (about 2 GB, 1-3 min)

Isaac episodes keep their own train / val split (the locked test set is not used).
MuJoCo episodes are split ONCE, by episode, stratified by (cause group, terrain), fixed seed 0:
    40 % train   10 % val   50 % test  (= the HELD-OUT half: never trained on, never used to choose thresholds)
Every model, old (Isaac only) and new (both), is scored on the same held-out half.
Extra columns in meta.csv: sim (isaac / mujoco), reason (tilt = tipping, contact = sinking, '' = no fall),
mj_rank (random 0..1, used to train with only part of the MuJoCo training episodes).
Labels are saved as Y_full_labels.npy (same 30 boxes of 0.1 s in both simulators).
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.expanduser("~/go2_fall_countdown")
D = os.path.join(ROOT, "data")
OUT = os.path.join(D, "both_cache")
FR = {"train": 0.4, "val": 0.1}               # the rest (50 %) is the held-out test half


def load(name, labels):
    p = os.path.join(D, name)
    X = np.load(os.path.join(p, "X.npy"), mmap_mode="r")
    Y = np.load(os.path.join(p, f"Y_{labels}.npy"), mmap_mode="r")
    ep = np.load(os.path.join(p, "ep_start.npy"))
    meta = list(csv.DictReader(open(os.path.join(p, "meta.csv"))))
    info = json.load(open(os.path.join(p, "info.json")))
    return X, Y, ep, meta, info


def reasons(folder):
    return {r["file"]: r.get("fall_reason", "") for r in csv.DictReader(open(os.path.join(D, folder, "episodes.csv")))}


Xi, Yi, epi, mi, ii = load("full_cache", "full_labels")
Xm, Ym, epm, mm, im = load("mujoco_cache", "mujoco_labels")
if ii["signals"] != im["signals"] or Yi.shape[1] != Ym.shape[1]:
    sys.exit("the two caches have different signals or label boxes - stopping")
ri, rm = reasons("full"), reasons("mujoco")

rng = np.random.default_rng(0)
strata = {}
for k, m in enumerate(mm):
    strata.setdefault(f"{m['group']}|{m['terrain']}", []).append(k)
msplit = ["test"] * len(mm)
for ks in strata.values():
    ks = list(rng.permutation(ks))
    n_tr, n_va = int(round(FR["train"] * len(ks))), int(round(FR["val"] * len(ks)))
    for k in ks[:n_tr]:
        msplit[k] = "train"
    for k in ks[n_tr:n_tr + n_va]:
        msplit[k] = "val"
mrank = rng.random(len(mm))

os.makedirs(OUT, exist_ok=True)
N = Xi.shape[0] + Xm.shape[0]
X = np.lib.format.open_memmap(os.path.join(OUT, "X.npy"), mode="w+", dtype=np.float32, shape=(N, Xi.shape[1]))
Y = np.lib.format.open_memmap(os.path.join(OUT, "Y_full_labels.npy"), mode="w+", dtype=Yi.dtype, shape=(N, Yi.shape[1]))
step = 2_000_000
for s in range(0, Xi.shape[0], step):
    e = min(s + step, Xi.shape[0])
    X[s:e] = Xi[s:e]
    Y[s:e] = Yi[s:e]
X[Xi.shape[0]:] = Xm
Y[Xi.shape[0]:] = Ym
X.flush(); Y.flush()
np.save(os.path.join(OUT, "ep_start.npy"), np.concatenate([epi[:-1], epm + epi[-1]]).astype(np.int64))

meta = []
for m in mi:
    meta.append(dict(m, sim="isaac", reason=ri.get(m["file"], "") if m["fell"] in ("1", "1.0") else "", mj_rank="nan"))
for k, m in enumerate(mm):
    meta.append(dict(m, split=msplit[k], sim="mujoco", reason=rm.get(m["file"], "") if m["fell"] in ("1", "1.0") else "",
                     mj_rank=f"{mrank[k]:.6f}"))
fields = list(meta[0].keys())
with open(os.path.join(OUT, "meta.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(meta)
info = dict(ii, source="full_cache + mujoco_cache", labels=["full_labels"], n_episodes=len(meta), n_steps=int(N),
            mujoco_split={s: msplit.count(s) for s in ("train", "val", "test")}, mujoco_split_seed=0)
json.dump(info, open(os.path.join(OUT, "info.json"), "w"), indent=2)

# ---- checks
ep = np.load(os.path.join(OUT, "ep_start.npy"))
ok = ep[-1] == N and len(ep) == len(meta) + 1 and np.array_equal(np.asarray(X[:1000]), np.asarray(Xi[:1000])) \
    and np.array_equal(np.asarray(X[-1000:]), np.asarray(Xm[-1000:]))
mt = [m for m in meta if m["sim"] == "mujoco"]
print(f"both_cache: {len(meta)} episodes ({len(mi)} Isaac, {len(mm)} MuJoCo), {N:,} steps, {X.shape[1]} signals")
for s in ("train", "val", "test"):
    sel = [m for m in mt if m["split"] == s]
    nf = sum(m["reason"] != "" for m in sel)
    print(f"  MuJoCo {s:5s}: {len(sel):4d} episodes, falls {nf:4d} (sinking {sum(m['reason'] == 'contact' for m in sel)})")
print(f"  Isaac: train {sum(m['split'] == 'train' for m in mi)}, val {sum(m['split'] == 'val' for m in mi)}  (unchanged)")
print("  CHECK OK" if ok else "  CHECK FAILED")
sys.exit(0 if ok else 1)
