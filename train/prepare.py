"""prepare.py - pack all episodes into one fast cache and make the train/validation split.

Reads  <data>/*.npz            raw recordings (never changed)
       <data>_labels*/ *.npz   label tables made by tools/build_labels.py
Writes <out>/X.npy             all steps of all episodes, 33 raw sensor values (float32, NOT standardized)
       <out>/Y_<labels>.npy    label rows (int8: 1 / 0 / -1 = skip), one file per label set
       <out>/ep_start.npy      where each episode starts in X (episode e = rows ep_start[e] : ep_start[e+1])
       <out>/meta.csv          one row per episode (cause group, terrain, fall time, ..., split)
       <out>/info.json         signal names, settings, counts

Split: by EPISODE (never by step), 80 / 20, stratified by (cause group, terrain), fixed seed.
       Both models read this same split, so they are compared on identical episodes.

Usage:
    python train/prepare.py --data ~/go2_fall_countdown/data/full \
        --labels full_labels,full_labels_5s --out ~/go2_fall_countdown/data/full_cache
    # locked test set, at the very end only (every episode is 'test'):
    python train/prepare.py --data ~/go2_fall_countdown/data/locked \
        --labels locked_labels --out ~/go2_fall_countdown/data/locked_cache --all_split test
"""
import argparse
import csv
import datetime
import glob
import json
import os
import sys

import numpy as np

# sensors a real Go2 has; push_force and base_height are left out on purpose (not measurable on the robot)
SIGNALS = [("gyro", ["x", "y", "z"]),
           ("acc", ["x", "y", "z"]),
           ("proj_grav", ["x", "y", "z"]),
           ("joint_pos", [str(i) for i in range(12)]),
           ("joint_vel", [str(i) for i in range(12)])]
CAUSES = ["push", "slip", "weak_motor", "delay", "payload"]
DT = 0.02


def as_str(v):
    return str(v.item()) if hasattr(v, "item") else str(v)


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def stratified_split(keys, val_frac, seed):
    """keys: list of stratum names, one per episode -> list of 'train' / 'val'."""
    rng = np.random.default_rng(seed)
    split = np.array(["train"] * len(keys), dtype=object)
    keys = np.asarray(keys)
    for k in sorted(set(keys.tolist())):
        idx = np.where(keys == k)[0]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        split[idx[:n_val]] = "val"
    return split.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", default="full_labels,full_labels_5s",
                    help="comma list of label folder names next to the data folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all_split", default=None, help="put every episode in this split (e.g. 'test' for the locked set)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N episodes (quick tests)")
    a = ap.parse_args()

    src = os.path.expanduser(a.data).rstrip("/")
    parent = os.path.dirname(src)
    label_names = [s.strip() for s in a.labels.split(",") if s.strip()]
    label_dirs = [os.path.join(parent, n) for n in label_names]
    for d in label_dirs:
        if not os.path.isdir(d):
            sys.exit(f"label folder not found: {d}  (run tools/build_labels.py first)")
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(src, "*.npz")))
    if a.limit:
        files = files[:a.limit]
    if not files:
        sys.exit(f"no .npz files in {src}")

    X_parts, Y_parts, meta, lengths = [], {n: [] for n in label_names}, [], []
    n_box = {}
    left_out = 0
    for i, f in enumerate(files):
        name = os.path.basename(f)
        lab_files = [os.path.join(d, name) for d in label_dirs]
        if not all(os.path.exists(p) for p in lab_files):
            left_out += 1                                   # e.g. fell before its cause: has no labels
            continue
        d = np.load(f, allow_pickle=True)
        x = np.concatenate([np.asarray(d[k], dtype=np.float32).reshape(len(d["t"]), -1) for k, _ in SIGNALS], axis=1)
        L = x.shape[0]
        ys = []
        for n, p in zip(label_names, lab_files):
            y = np.load(p)["y"]
            if y.shape[0] != L:
                sys.exit(f"length mismatch in {name}: data {L} steps, {n} {y.shape[0]} rows")
            n_box[n] = int(y.shape[1])
            ys.append(y.astype(np.int8))
        if not np.all(np.isfinite(x)):
            sys.exit(f"NaN or inf in sensor data of {name}")
        X_parts.append(x)
        for n, y in zip(label_names, ys):
            Y_parts[n].append(y)
        lengths.append(L)
        ft = as_float(d["fall_time"])
        row = {"file": name,
               "group": as_str(d["group"]),
               "terrain": as_str(d["terrain"]),
               "n_causes": int(d["n_causes"]),
               "onset_type": as_str(d["onset_type"]),
               "fell": int(np.isfinite(ft)),
               "fall_time": ft,
               "end_time": as_float(d["end_time"]),
               "first_cause_time": as_float(d["first_cause_time"]),
               "left_tile": int(d["left_tile"]),
               "n_steps": L}
        for c in CAUSES:
            row[f"{c}_start"] = as_float(d[f"{c}_start"])
        meta.append(row)
        if (i + 1) % 1000 == 0:
            print(f"  read {i + 1} / {len(files)} episodes")

    if a.all_split:
        split = [a.all_split] * len(meta)
    else:
        split = stratified_split([f"{m['group']}|{m['terrain']}" for m in meta], a.val_frac, a.seed)
    for m, s in zip(meta, split):
        m["split"] = s

    ep_start = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    X = np.concatenate(X_parts, axis=0)
    np.save(os.path.join(out, "X.npy"), X)
    for n in label_names:
        np.save(os.path.join(out, f"Y_{n}.npy"), np.concatenate(Y_parts[n], axis=0))
    np.save(os.path.join(out, "ep_start.npy"), ep_start)
    with open(os.path.join(out, "meta.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(meta[0].keys()))
        w.writeheader()
        w.writerows(meta)

    sig_names = [f"{k}_{c}" for k, cs in SIGNALS for c in cs]
    counts = {s: sum(1 for m in meta if m["split"] == s) for s in sorted(set(split))}
    info = {"created": datetime.datetime.now().isoformat(timespec="seconds"),
            "source": src, "labels": label_names, "n_box": n_box, "box_s": 0.1, "dt": DT,
            "signals": sig_names, "n_signals": len(sig_names),
            "n_episodes": len(meta), "n_steps": int(X.shape[0]), "episodes_per_split": counts,
            "split_seed": a.seed, "val_frac": a.val_frac, "left_out_without_labels": left_out}
    with open(os.path.join(out, "info.json"), "w") as fh:
        json.dump(info, fh, indent=2)

    print(f"cache written to {out}")
    print(f"  episodes {len(meta)}  steps {X.shape[0]:,}  signals {X.shape[1]}  "
          f"size {X.nbytes / 1e9:.2f} GB  left out (no labels) {left_out}")
    print(f"  split: {counts}")
    for s in sorted(set(split)):
        ms = [m for m in meta if m["split"] == s]
        fr = np.mean([m["fell"] for m in ms]) * 100
        sd = np.mean([m["onset_type"] == "sudden" for m in ms if m["n_causes"] > 0]) * 100 if any(m["n_causes"] > 0 for m in ms) else 0
        print(f"  {s:5s}: fell {fr:.1f}%   sudden among fault runs {sd:.1f}%")


if __name__ == "__main__":
    main()
