"""Copy the 30 handoff runs and their traces into tests/data and write tests/data/runs.csv.

Run from the repository root:
    .venv/bin/python scripts/make_test_fixtures.py

Source: Muche's handoff (21 Nov 2026), ../share_countdown/GO2_API_HANDOFF/:
episodes/<category>/m*.npz, traces/m*_alarms.csv and episode_alarm_times.csv.
The episodes are copied byte for byte and flat into tests/data/ (the .gitignore
exception only covers files directly in tests/data/), the traces into tests/data/traces/.
runs.csv takes its columns from episode_alarm_times.csv; Muche's "null" becomes an
empty field and every other value is copied as written.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys

import numpy as np

CATEGORIES = ["healthy", "faulty_survivors", "falls"]
N_RUNS = 30
DT = 0.02
KEYS = ["fall_time", "fell", "signals", "t", "x"]
TRACE_HEADER = ["t_s", "p_fall_within_1s", "p_fall_within_3s", "caution_active", "imminent_active"]
FIRST_TRACE_TIME = 1.98   # step 99, the first step with a full 100-step window
# runs.csv column -> column of episode_alarm_times.csv
COLUMNS = {"file": "file", "category": "category", "terrain": "terrain", "cause": "cause_group",
           "cause_start": "first_cause_time_s", "fell": "fell", "fall_time": "fall_time_s",
           "first_caution": "first_caution_s", "first_imminent": "first_imminent_s"}


def refuse_locked(path):
    """Stop before anything from the locked test set is opened."""
    if "locked" in path.lower() or "locked" in os.path.realpath(path).lower():
        sys.exit(f"ERROR: {path} looks like the locked test set, which must not be used here")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def blank(value):
    # Muche writes "null" for "none"; runs.csv uses an empty field
    return "" if value == "null" else value


def check_run(path, row, signals):
    """Stop if an episode does not match the served model or Muche's CSV."""
    z = np.load(path, allow_pickle=False)
    if sorted(z.files) != KEYS:
        sys.exit(f"ERROR: {path}: keys are {sorted(z.files)}, expected {KEYS}")
    if [str(s) for s in z["signals"]] != signals:
        sys.exit(f"ERROR: {path}: signals differ from the model's signals")
    t, x = z["t"], z["x"]
    n = len(t)
    if x.shape != (n, len(signals)) or x.dtype != np.float32:
        sys.exit(f"ERROR: {path}: x is {x.dtype} {x.shape}, expected float32 ({n}, {len(signals)})")
    if np.abs(t - np.arange(n) * DT).max() > 1e-9:
        sys.exit(f"ERROR: {path}: t is not k * {DT} s")
    if n != int(row["samples"]):
        sys.exit(f"ERROR: {path}: {n} steps, but the CSV says {row['samples']}")
    if int(z["fell"]) != int(row["fell"]):
        sys.exit(f"ERROR: {path}: fell is {int(z['fell'])} in the file but {row['fell']} in the CSV")
    fall_time = float(z["fall_time"])
    if row["fall_time_s"] == "null":
        same = np.isnan(fall_time)
    else:
        same = round(fall_time, 3) == round(float(row["fall_time_s"]), 3)
    if not same:
        sys.exit(f"ERROR: {path}: fall_time is {fall_time} in the file but {row['fall_time_s']} in the CSV")


def check_trace(path, row):
    """Stop if a trace does not have the expected header, start time and length."""
    with open(path, newline="") as f:
        lines = list(csv.reader(f))
    if lines[0] != TRACE_HEADER:
        sys.exit(f"ERROR: {path}: header is {lines[0]}, expected {TRACE_HEADER}")
    if len(lines) - 1 != int(row["sampled_predictions"]):
        sys.exit(f"ERROR: {path}: {len(lines) - 1} rows, but the CSV says {row['sampled_predictions']}")
    if abs(float(lines[1][0]) - FIRST_TRACE_TIME) > 1e-9:
        sys.exit(f"ERROR: {path}: first time is {lines[1][0]}, expected {FIRST_TRACE_TIME}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../share_countdown/GO2_API_HANDOFF")
    ap.add_argument("--out", default="tests/data")
    ap.add_argument("--model", default="models/lstm21.npz")
    a = ap.parse_args()

    for p in (a.src, a.out, a.model):
        refuse_locked(p)
    signals = [str(s) for s in np.load(a.model, allow_pickle=False)["signals"]]

    csv_path = os.path.join(a.src, "episode_alarm_times.csv")
    refuse_locked(csv_path)
    with open(csv_path, newline="") as f:
        reference = {r["file"]: r for r in csv.DictReader(f)}

    # find the episodes; the folder name is the category
    category_of = {}
    for category in CATEGORIES:
        folder = os.path.join(a.src, "episodes", category)
        refuse_locked(folder)
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".npz"):
                continue
            if name in category_of:
                sys.exit(f"ERROR: {name} is in two category folders")
            category_of[name] = category
    if len(category_of) != N_RUNS or set(category_of) != set(reference):
        sys.exit(f"ERROR: found {len(category_of)} episodes; expected the {N_RUNS} runs listed in {csv_path}")

    # check everything first, so nothing is copied when a check fails
    copies, rows = [], []
    for name in sorted(category_of):
        r = reference[name]
        if r["category"] != category_of[name]:
            sys.exit(f"ERROR: {name} is in episodes/{category_of[name]}/ but the CSV says {r['category']}")
        npz = os.path.join(a.src, "episodes", category_of[name], name)
        trace_name = name.replace(".npz", "_alarms.csv")
        trace = os.path.join(a.src, "traces", trace_name)
        refuse_locked(npz)
        refuse_locked(trace)
        check_run(npz, r, signals)
        check_trace(trace, r)
        copies.append((npz, os.path.join(a.out, name)))
        copies.append((trace, os.path.join(a.out, "traces", trace_name)))
        rows.append({col: blank(r[src_col]) for col, src_col in COLUMNS.items()})

    os.makedirs(os.path.join(a.out, "traces"), exist_ok=True)
    for src, dst in copies:
        shutil.copyfile(src, dst)
        if md5(src) != md5(dst):
            sys.exit(f"ERROR: the copy of {src} differs from the source")

    out_csv = os.path.join(a.out, "runs.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(COLUMNS))
        w.writeheader()
        w.writerows(rows)

    per_category = ", ".join(f"{c} {sum(r['category'] == c for r in rows)}" for c in CATEGORIES)
    n_caution = sum(r["first_caution"] != "" for r in rows)
    n_imminent = sum(r["first_imminent"] != "" for r in rows)
    print(f"copied {len(rows)} runs to {a.out} and {len(rows)} traces to {os.path.join(a.out, 'traces')} (md5 checked)")
    print(f"runs per category: {per_category}")
    print(f"in Muche's reference: {n_caution} runs with a CAUTION alarm, {n_imminent} with an IMMINENT alarm")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
