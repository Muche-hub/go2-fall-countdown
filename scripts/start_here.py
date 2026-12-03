"""Start here: the served model on three test runs, compared with their expected values.

Run from the repository root (numpy only, no Docker, a few seconds):
    PYTHONPATH=src:mujoco .venv/bin/python scripts/start_here.py
It imports only the standard library and numpy, and finds src/ and mujoco/ itself, so without Python 3.14 a small
virtual environment with numpy also runs it:
    python3 -m venv .venv-min
    .venv-min/bin/pip install numpy
    .venv-min/bin/python scripts/start_here.py

It uses the same code as the API's /predict/run (serving/api.py): go2countdown.data reads and checks the inputs,
and go2countdown.output runs the model (mujoco/np_predictor.py, NumpyLSTM) and its alarm rule. A fall run is scored
up to the fall, as the page does and as Muche scored his reference. The expected values are tests/data/runs.csv,
copied from Muche's reference. For each run it prints the fall time, the first CAUTION and IMMINENT times, the
warning before the fall, and MATCH or DIFFERS. It exits with 1 on any DIFFERS.

The three runs:
    m02125  the example case: a push on rough ground
    m02226  the difficult case: a payload fall with no IMMINENT warning
    m00005  a healthy run with a CAUTION false alarm

Then it scores the ten fall runs of the 30 the same way and prints each one's warnings, to show where m02125 stands.

The repository has no per-run tilt-rule results, so the baseline is printed as aggregates read from paper/numbers/.
"""
import csv
import json
import math
import os
import statistics
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "mujoco")]  # not installed packages
from go2countdown import data, output  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")
RUNS_CSV = os.path.join(DATA, "runs.csv")
MODEL_PATH = os.path.join(ROOT, "models", "lstm21.npz")
ZERO_SHOT = "paper/numbers/mujoco/mujoco_zero_shot.json"
FINAL_TEST = "paper/numbers/isaac/final_test.csv"
LEAD_ROW = "Caution: warned >= 1 s [%]"
LEVELS = ("caution", "imminent")

EXAMPLE = "m02125.npz"
RUNS = [(EXAMPLE, "example case"),
        ("m02226.npz", "difficult case"),
        ("m00005.npz", "healthy run with a false alarm")]


def csv_time(value):
    """A time from runs.csv; an empty field means none."""
    return None if value == "" else float(value)


def show(t):
    return "none" if t is None else f"{t:.2f} s"


def describe(row):
    """The run as runs.csv describes it, e.g. 'falls, rough, push from 5.808 s'."""
    if row["cause"] == "none":
        return f"{row['category']}, {row['terrain']}, no fault"
    return f"{row['category']}, {row['terrain']}, {row['cause']} from {row['cause_start']} s"


def score_run(model, name):
    """Score one run the way /predict/run does. Returns the fall time (None if the robot stayed up),
    the first alarm time of each level, and the warning before the fall of each level."""
    path = os.path.join(DATA, name)
    groups, t = data.load_run(path)
    with np.load(path, allow_pickle=False) as z:
        fall_time = float(z["fall_time"])  # NaN when the robot stayed up
    fall = None if math.isnan(fall_time) else round(fall_time, 2)
    if fall is not None:
        keep = t < fall  # scored up to the fall, as in tests/test_reference.py and on the page
        groups = {group: x[keep] for group, x in groups.items()}
    x = data.check_inputs(groups, data.RATE_HZ, 1, data.MAX_RUN_STEPS)
    _, alarms = output.predict(model, x)
    summary = output.summary(alarms)
    first = {level: summary[f"first_{level}_s"] for level in LEVELS}
    warning = {level: output.warning_time(alarms[level], fall) for level in LEVELS}
    return fall, first, warning


def alarm_text(level, first, warning, fall):
    text = f"first {level.upper()} {show(first)}"
    if warning is not None:
        text += f" ({warning:.2f} s before the fall)"
    elif first is not None and fall is None:
        text += " (no fall: a false alarm)"
    return text


def print_ten_falls(model, rows):
    """The warnings before the fall of the ten fall runs among the 30, and where the example case stands."""
    print("Where the example case stands: the warning before the fall of the ten fall runs in tests/data/runs.csv")
    warnings = {}
    for name, row in rows.items():
        if row["fell"] == "1":
            warnings[name] = score_run(model, name)[2]
            print(f"    {name[:-4]}  CAUTION {show(warnings[name]['caution']):>7s}   "
                  f"IMMINENT {show(warnings[name]['imminent']):>7s}")
    imminent = {name: w["imminent"] for name, w in warnings.items() if w["imminent"] is not None}
    others = [w for name, w in imminent.items() if name != EXAMPLE]
    caution = [w["caution"] for w in warnings.values() if w["caution"] is not None]
    longest = "the longest" if imminent[EXAMPLE] >= max(others) else "not the longest"
    print(f"  IMMINENT: {EXAMPLE[:-4]} {show(imminent[EXAMPLE])}, {longest} of the {len(warnings)}; the "
          f"{len(others)} others with one {min(others):.2f} to {max(others):.2f} s; "
          f"{len(warnings) - len(imminent)} have none")
    print(f"  CAUTION: {EXAMPLE[:-4]} {show(warnings[EXAMPLE]['caution'])}; the {len(caution)} falls: median "
          f"{statistics.median(caution):.2f} s, range {min(caution):.2f} to {max(caution):.2f} s")


def print_baseline():
    print("Baseline: the tilt rule")
    print("  The repository has no per-run tilt-rule results, so these three runs cannot be compared with it one by one.")
    with open(os.path.join(ROOT, ZERO_SHOT)) as f:
        zero_shot = json.load(f)
    served = zero_shot["LSTM 21 inputs, robust (robot)"]
    tilt = zero_shot["Tilt rule"]
    print(f"  All MuJoCo runs ({ZERO_SHOT}): the served model is \"LSTM 21 inputs, robust (robot)\", seed 0;")
    print("  the tilt rule is \"Tilt rule\", mean of its 5 seeds.")
    print(f"    {'':32s}{'served model':>14s}{'tilt rule':>12s}")
    for key, label, unit, digits in (("Caution: median warning s", "CAUTION median warning", "s", 3),
                                     ("Caution: healthy alarmed %", "CAUTION healthy runs alarmed", "%", 1),
                                     ("Imminent: falls warned %", "IMMINENT falls warned", "%", 1),
                                     ("Imminent: median warning s", "IMMINENT median warning", "s", 3)):
        ours = served[key]["mujoco"][0]
        theirs = float(np.mean(tilt[key]["mujoco"]))
        print(f"    {label:32s}{ours:>12.{digits}f} {unit}{theirs:>10.{digits}f} {unit}")
    with open(os.path.join(ROOT, FINAL_TEST), newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["metric"] == LEAD_ROW)
    print(f"  Isaac locked test ({FINAL_TEST}, \"{LEAD_ROW}\"; lstm33, 5 seeds):")
    print(f"    falls warned at least 1 s ahead at CAUTION: LSTM {row['LSTM']} %, tilt rule {row['Tilt rule']} %")


def main():
    model = output.load_model(MODEL_PATH)  # runs the self-check against the saved PyTorch outputs
    print(f"Served model: models/lstm21.npz; self-check against PyTorch, largest difference {model.check_err:.1e}")
    print("Expected values: tests/data/runs.csv. A fall run is scored up to the fall.\n")
    with open(RUNS_CSV, newline="") as f:
        rows = {row["file"]: row for row in csv.DictReader(f)}

    n_match = 0
    for name, role in RUNS:
        row = rows[name]
        fall, first, warning = score_run(model, name)
        print(f"{name[:-4]}  {role}: {describe(row)}")
        parts = [f"fall {show(fall)}" if fall is not None else "no fall"]
        parts += [alarm_text(level, first[level], warning[level], fall) for level in LEVELS]
        print("        " + " | ".join(parts))
        problems = []
        checks = [("fall", fall, csv_time(row["fall_time"]))]
        checks += [(f"first {level.upper()}", first[level], csv_time(row[f"first_{level}"])) for level in LEVELS]
        for what, got, want in checks:
            if got != want:
                problems.append(f"{what} {show(got)}, expected {show(want)}")
        if problems:
            print("        DIFFERS: " + "; ".join(problems))
        else:
            print("        MATCH")
            n_match += 1

    print()
    print_ten_falls(model, rows)
    print()
    print_baseline()
    print(f"\n{n_match} of {len(RUNS)} MATCH")
    return n_match == len(RUNS)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
