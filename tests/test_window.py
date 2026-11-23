"""The window gives the same outputs as the full run.

Step 3: one 100-step window gives the full run's chances at its last step, so the window endpoint
needs no extra model code.
Step 4: output.window_step, called at every step with the two alarm flags it returned the step
before, gives exactly the run's alarm states at every step of all 30 runs. This proves the one
exception to rule 6 (CLAUDE.md): window_step restates the switch-off half of the alarm rule.
The same is checked through the HTTP endpoint for one run.
"""
import csv
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from go2countdown import data, output
from serving.api import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")
MODEL = os.path.join(ROOT, "models", "lstm21.npz")
TOL = 1e-12  # measured 23 Nov 2026: at most 8.9e-16 (last-bit differences from numpy's batch size)

with open(os.path.join(DATA, "runs.csv"), newline="") as f:
    NAMES = [r["file"] for r in csv.DictReader(f)]


@pytest.fixture(scope="module")
def model():
    return output.load_model(MODEL)


def load_x(name):
    return data.stack_inputs(data.load_run(os.path.join(DATA, name))[0])


def test_data_constants_match_model(model):
    assert data.SIGNALS == model.signals
    assert data.WINDOW_STEPS == model.win


def test_window_matches_run(model):
    w = model.win
    problems, largest, n = [], 0.0, 0
    for name in NAMES:
        x = load_x(name)
        C, _ = output.predict(model, x)
        for k in sorted(set(range(w - 1, len(x), 50)) | {len(x) - 1}):
            Cw, _ = output.predict(model, x[k - w + 1:k + 1])
            if not np.isnan(Cw[:w - 1]).all():
                problems.append(f"{name} step {k}: the window gives values before its last step")
            largest = max(largest, float(np.abs(Cw[-1] - C[k]).max()))
            n += 1
    print(f"{n} windows, largest difference from the full run {largest:.1e}")
    assert not problems, problems
    assert largest < TOL


def test_window_step_by_step_matches_run(model):
    span = model.win + model.hold - 1  # 104 steps: the window plus 4 earlier steps
    problems, calls = [], 0
    kept_on = {"caution": 0, "imminent": 0}      # calls where the flag was on before (restated branch)
    switched_off = {"caution": 0, "imminent": 0}
    for name in NAMES:
        x = load_x(name)
        C, alarms = output.predict(model, x)
        run_status = output.status(C, alarms)
        flags = {"caution": False, "imminent": False}
        for k in range(model.win - 1, len(x)):
            w = output.window_step(model, x[max(0, k - span + 1):k + 1], flags["caution"], flags["imminent"])
            calls += 1
            for level in ("caution", "imminent"):
                if flags[level]:
                    kept_on[level] += 1
                    switched_off[level] += not w[f"{level}_on"]
                flags[level] = w[f"{level}_on"]
                if flags[level] != bool(alarms[level][k]):
                    problems.append(f"{name} step {k} {level}: window {flags[level]}, run {bool(alarms[level][k])}")
            if w["status"] != run_status[k]:
                problems.append(f"{name} step {k}: window status {w['status']}, run {run_status[k]}")
    print(f"{calls} window calls; flag on before: {kept_on}; switched off: {switched_off}")
    assert calls == 21334  # every step from 99 on, in all 30 runs
    assert not problems, problems[:10]
    # both branches of window_step were used, including switch-offs
    assert all(n > 0 for n in kept_on.values()) and switched_off["caution"] > 0


def test_window_endpoint_step_by_step(model):
    """Through HTTP for m00162 (CAUTION on, off and on again; IMMINENT on), feeding back the flags."""
    client = TestClient(app)
    span = model.win + model.hold - 1
    groups, _ = data.load_run(os.path.join(DATA, "m00162.npz"))
    rows = {g: groups[g].tolist() for g, _ in data.GROUPS}
    C, alarms = output.predict(model, data.stack_inputs(groups))
    flags = {"caution_on": False, "imminent_on": False}
    problems, changes = [], 0
    for k in range(model.win - 1, len(C)):
        start = max(0, k - span + 1)
        body = {**{g: r[start:k + 1] for g, r in rows.items()}, "rate_hz": 50, **flags}
        res = client.post("/predict/window", json=body)
        assert res.status_code == 200, res.json()
        w = res.json()
        changes += (w["caution_on"], w["imminent_on"]) != (flags["caution_on"], flags["imminent_on"])
        flags = {"caution_on": w["caution_on"], "imminent_on": w["imminent_on"]}
        if (flags["caution_on"], flags["imminent_on"]) != (bool(alarms["caution"][k]), bool(alarms["imminent"][k])):
            problems.append(f"step {k}: endpoint {flags}, run caution {alarms['caution'][k]} imminent {alarms['imminent'][k]}")
    print(f"m00162: {len(C) - model.win + 1} calls, {changes} flag changes")
    assert not problems, problems[:10]
    assert changes >= 4  # CAUTION on, off, on; IMMINENT on
