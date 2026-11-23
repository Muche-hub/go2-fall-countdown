"""Step 3: one 100-step window gives the same chances as the full run at its last step.

So /predict/window can run output.predict on the window and use its last row. Step 4 adds the
API test: /predict/window called step by step gives the same status as /predict/run, with the
history rule chosen then.
"""
import csv
import os

import numpy as np
import pytest

from go2countdown import data, output

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")
MODEL = os.path.join(ROOT, "models", "lstm21.npz")
TOL = 1e-12  # measured 23 Nov 2026: at most 8.9e-16 (last-bit differences from numpy's batch size)


@pytest.fixture(scope="module")
def model():
    return output.load_model(MODEL)


def test_data_constants_match_model(model):
    assert data.SIGNALS == model.signals
    assert data.WINDOW_STEPS == model.win


def test_window_matches_run(model):
    with open(os.path.join(DATA, "runs.csv"), newline="") as f:
        names = [r["file"] for r in csv.DictReader(f)]
    w = model.win
    problems, largest, n = [], 0.0, 0
    for name in names:
        x = data.stack_inputs(data.load_run(os.path.join(DATA, name))[0])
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
