"""Step 2: the served model reproduces Muche's reference on the 30 fixture runs.

The test uses src/go2countdown/output.py, the same code the API runs. The reference files are
copies of Muche's handoff (scripts/make_test_fixtures.py): tests/data/runs.csv (first CAUTION
and IMMINENT time per run) and tests/data/traces/ (chance within 1 s and 3 s and both alarm
states at every step from t = 1.98 s). Muche scored fall runs only up to the fall time.
"""
import csv
import os

import numpy as np
import pytest
from np_predictor import SIGNALS33

from go2countdown import output

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")
MODEL = os.path.join(ROOT, "models", "lstm21.npz")
TOL = 1e-6  # the largest difference against the traces is 5e-7 (CLAUDE.md)


def expected_time(value):
    return None if value == "" else float(value)


def read_trace(name):
    """Columns: t_s, chance within 1 s, chance within 3 s, caution on, imminent on."""
    path = os.path.join(DATA, "traces", name.replace(".npz", "_alarms.csv"))
    return np.loadtxt(path, delimiter=",", skiprows=1)


def warning_from_trace(trace, col, fall_time):
    """The train/evaluate.py warning rule applied to Muche's traced alarm states."""
    lead = fall_time - trace[:, 0]
    hit = (trace[:, col] == 1) & (lead > 0) & (lead <= 3.0 + 1e-9)
    if not hit.any():
        return None
    return round(float(lead[np.argmax(hit)]), 2)


@pytest.fixture(scope="module")
def model():
    return output.load_model(MODEL)


@pytest.fixture(scope="module")
def runs(model):
    """Every fixture run: its runs.csv row, inputs, trace, and the model outputs on the full run."""
    with open(os.path.join(DATA, "runs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        z = np.load(os.path.join(DATA, row["file"]), allow_pickle=False)
        C, alarms = output.predict(model, z["x"])
        out.append({"row": row, "t": z["t"], "x": z["x"], "trace": read_trace(row["file"]),
                    "C": C, "alarms": alarms})
    return out


def test_model_loads(model):
    assert model.check_err < 1e-4
    assert model.signals == SIGNALS33[:21]


def test_first_alarm_times(model, runs):
    # guard against an empty or wrong runs.csv (counts from Muche's reference)
    assert len(runs) == 30
    assert sum(r["row"]["first_caution"] != "" for r in runs) == 21
    assert sum(r["row"]["first_imminent"] != "" for r in runs) == 13

    problems = []
    for r in runs:
        row, x = r["row"], r["x"]
        if row["fell"] == "1":
            x = x[r["t"] < float(row["fall_time"])]  # scored only up to the fall, as Muche did
        _, alarms = output.predict(model, x)
        s = output.summary(alarms)
        for level in ("caution", "imminent"):
            want, got = expected_time(row[f"first_{level}"]), s[f"first_{level}_s"]
            if got != want:
                problems.append(f"{row['file']} {level}: expected {want}, got {got}")
    assert not problems, problems


def test_chances_match_traces(model, runs):
    n_warm = model.win - 1  # steps before the first full window
    problems = []
    for r in runs:
        name, trace = r["row"]["file"], r["trace"]
        steps = output.per_step(r["C"], r["alarms"])
        if steps["status"][:n_warm] != ["warm"] * n_warm or steps["status"][n_warm] == "warm":
            problems.append(f"{name}: warm-up is not exactly the first {n_warm} steps")
        idx = np.round(trace[:, 0] / output.DT).astype(int)
        for key, col in (("chance_1s", 1), ("chance_3s", 2)):
            diff = np.abs(np.array([steps[key][i] for i in idx]) - trace[:, col]).max()
            if diff > TOL:
                problems.append(f"{name} {key}: differs from the trace by {diff:.1e}")
        want = np.where(trace[:, 4] == 1, "imminent", np.where(trace[:, 3] == 1, "caution", "safe"))
        got = np.array([steps["status"][i] for i in idx])
        if (got != want).any():
            problems.append(f"{name}: status differs from the traced alarms at {int((got != want).sum())} steps")
    assert not problems, problems


def test_warning_times(runs):
    problems, found = [], {}
    for r in runs:
        row = r["row"]
        fall_time = float(row["fall_time"]) if row["fell"] == "1" else None
        s = output.summary(r["alarms"], fall_time)  # full run, steps after the fall included
        for level, col in (("caution", 3), ("imminent", 4)):
            want = None if fall_time is None else warning_from_trace(r["trace"], col, fall_time)
            got = s[f"{level}_warning_s"]
            found[(row["file"], level)] = got
            if got != want:
                problems.append(f"{row['file']} {level}: expected {want}, got {got}")
    assert not problems, problems
    # the three falls where the 3 s window differs from Muche's lead columns (CLAUDE.md)
    assert found[("m00162.npz", "caution")] == 0.16
    assert found[("m01998.npz", "caution")] == 3.0
    assert found[("m02503.npz", "caution")] == 0.26
