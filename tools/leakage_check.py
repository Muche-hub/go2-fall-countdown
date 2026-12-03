#!/usr/bin/env python3
"""leakage_check.py - show that no episode is shared between train, validation and the locked test set.

Reads only (changes nothing):
    <full>/meta.csv, X.npy, ep_start.npy      train + validation recording (split made by train/prepare.py)
    <locked>/meta.csv, X.npy, ep_start.npy    locked test recording (every episode 'test')

Checks:
  1. episodes per split, and falls per split
  2. inside each recording, no file name twice (so train and validation share no episode); between the two
     recordings the same names are expected (files are named by batch and robot index, b000_e0000, ...),
     so for every same-named pair the sensor data are compared to show they are different episodes
  3. no duplicate episode CONTENT anywhere: every episode's sensor data is hashed (SHA-256 of the raw
     float32 rows), so a copy would be caught even if it had been renamed; this covers the two recordings
  4. the recording seeds of the two recordings differ (if info.json stores them)

Usage (from the repo folder):
    python3 tools/leakage_check.py --full data/full_cache --locked data/locked_cache --out docs/leakage_check.txt
Exit code 0 = all checks passed, 1 = a check failed.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np


def load(path, name):
    path = os.path.expanduser(path)
    meta = list(csv.DictReader(open(os.path.join(path, "meta.csv"))))
    X = np.load(os.path.join(path, "X.npy"), mmap_mode="r")
    ep = np.load(os.path.join(path, "ep_start.npy"))
    info = {}
    if os.path.exists(os.path.join(path, "info.json")):
        info = json.load(open(os.path.join(path, "info.json")))
    assert len(ep) == len(meta) + 1, f"{name}: ep_start has {len(ep)} entries for {len(meta)} episodes"
    rows = []
    for i, m in enumerate(meta):
        seg = np.ascontiguousarray(X[ep[i]:ep[i + 1]], dtype=np.float32)
        rows.append(dict(rec=name, file=m["file"], split=m["split"], fell=m.get("fell", ""),
                         group=m.get("group", ""), terrain=m.get("terrain", ""), lo=int(ep[i]), hi=int(ep[i + 1]),
                         steps=len(seg), sha=hashlib.sha256(seg.tobytes()).hexdigest()))
    return rows, info, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default="data/full_cache")
    ap.add_argument("--locked", default="data/locked_cache")
    ap.add_argument("--out", default="docs/leakage_check.txt")
    a = ap.parse_args()

    full, info_f, Xf = load(a.full, "full")
    locked, info_l, Xl = load(a.locked, "locked")
    allr = full + locked
    out, ok = [], True

    def say(s=""):
        out.append(s)
        print(s)

    say("LEAKAGE CHECK - train / validation / locked test")
    say(f"run {datetime.datetime.now().isoformat(timespec='seconds')}")
    say(f"full recording:   {a.full}  ({len(full)} episodes)")
    say(f"locked recording: {a.locked}  ({len(locked)} episodes)")
    say()

    say("1. Episodes per split")
    by = defaultdict(list)
    for r in allr:
        by[(r["rec"], r["split"])].append(r)
    for (rec, sp), rs in sorted(by.items()):
        nf = sum(1 for r in rs if str(r["fell"]) == "1")
        say(f"   {rec:6s} {sp:5s}: {len(rs):6d} episodes, {nf:5d} falls, {sum(r['steps'] for r in rs):,} steps")
    bad_split = [r for r in full if r["split"] not in ("train", "val")] + [r for r in locked if r["split"] != "test"]
    if bad_split:
        ok = False
        say(f"   FAIL: {len(bad_split)} episodes in an unexpected split (full must be train/val, locked must be test)")
    say()

    say("2. File names")
    fail2 = False
    for rec, rs in (("full", full), ("locked", locked)):
        c = Counter(r["file"] for r in rs)
        rep = [f for f, n in c.items() if n > 1]
        say(f"   {rec}: {len(c)} distinct names for {len(rs)} episodes, repeated names: {len(rep)}")
        fail2 |= bool(rep)
    tv = {r["file"] for r in full if r["split"] == "train"} & {r["file"] for r in full if r["split"] == "val"}
    say(f"   names in both train and validation: {len(tv)}")
    fail2 |= bool(tv)
    say("   " + ("FAIL" if fail2 else "PASS"))
    ok &= not fail2
    fl = {r["file"]: r for r in full}
    pairs = [(fl[r["file"]], r) for r in locked if r["file"] in fl]
    say(f"   same name in both recordings: {len(pairs)} of {len(locked)} locked episodes (expected: both recordings")
    say("   name files by batch and robot index). Same-named pairs compared:")
    if pairs:
        same_ct = sum(1 for f, l in pairs if f["group"] == l["group"] and f["terrain"] == l["terrain"])
        same_len = sum(1 for f, l in pairs if f["steps"] == l["steps"])
        diffs = []
        for f, l in pairs:
            n = min(f["steps"], l["steps"], 100)
            diffs.append(float(np.abs(np.asarray(Xf[f["lo"]:f["lo"] + n], np.float32)
                                      - np.asarray(Xl[l["lo"]:l["lo"] + n], np.float32)).mean()))
        diffs = np.array(diffs)
        say(f"     same cause group and terrain: {same_ct} / {len(pairs)};  same length: {same_len} / {len(pairs)}")
        say(f"     mean absolute sensor difference over the first 2 s (raw units): smallest {diffs.min():.3f}, "
            f"median {np.median(diffs):.3f}; pairs below 1e-4: {int((diffs < 1e-4).sum())}")
        if (diffs < 1e-4).any():
            ok = False
            say("     FAIL: some same-named pairs start with (almost) the same data")
        else:
            say("     PASS: same-named files hold different episodes")
    say()

    say("3. Episode content: no two episodes with identical sensor data (SHA-256 of raw rows)")
    groups = defaultdict(list)
    for r in allr:
        groups[r["sha"]].append(r)
    dups = [g for g in groups.values() if len(g) > 1]
    cross_rec = [g for g in dups if len({r["rec"] for r in g}) > 1]
    cross_split = [g for g in dups if len({(r["rec"], r["split"]) for r in g}) > 1]
    say(f"   distinct contents: {len(groups)} for {len(allr)} episodes")
    say(f"   duplicate groups: {len(dups)} (between the two recordings: {len(cross_rec)}, between splits: {len(cross_split)})")
    for g in dups[:10]:
        say("     " + ", ".join(f"{r['rec']}:{r['split']}:{r['file']}" for r in g))
    if dups:
        ok = False
        say("   FAIL")
    else:
        say("   PASS")
    say()

    say("4. Recording settings")
    for k in ("rec_seed", "seed", "split_seed", "val_frac", "created"):
        if k in info_f or k in info_l:
            say(f"   {k}: full={info_f.get(k, '-')}  locked={info_l.get(k, '-')}")
    rs_f, rs_l = info_f.get("rec_seed"), info_l.get("rec_seed")
    if rs_f is not None and rs_l is not None and rs_f == rs_l:
        ok = False
        say("   FAIL: both recordings used the same recording seed")
    say("   (the train/val split is by episode, never by step, stratified by cause group and terrain; train/prepare.py)")
    say()
    say("RESULT: " + ("ALL CHECKS PASSED - no leakage found" if ok else "A CHECK FAILED - see above"))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"\nwritten {a.out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
