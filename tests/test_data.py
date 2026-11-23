"""Step 3: the input checks in src/go2countdown/data.py (shapes, values, lengths, rate, warnings)."""
import csv
import os
import re

import numpy as np
import pytest

from go2countdown import data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")
STANDING = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])  # mujoco/go2_mj.py:26
HEALTHY_RUN = os.path.join(DATA, "m00002.npz")


def fixture_paths():
    with open(os.path.join(DATA, "runs.csv"), newline="") as f:
        return [os.path.join(DATA, r["file"]) for r in csv.DictReader(f)]


def good_groups(n=5):
    """n steps of a robot standing still: valid input."""
    return {"gyro": np.zeros((n, 3)), "acc": np.tile([0.0, 0.0, 9.81], (n, 1)),
            "proj_grav": np.tile([0.0, 0.0, -1.0], (n, 1)), "joint_pos": np.tile(STANDING, (n, 1))}


def changed(name, value):
    groups = good_groups()
    groups[name] = value
    return groups


def with_value(name, step, value):
    groups = good_groups()
    groups[name] = groups[name].copy()
    groups[name][step, 0] = value
    return groups


def test_load_run_gives_back_x():
    paths = fixture_paths()
    assert len(paths) == 30
    for path in paths:
        groups, t = data.load_run(path)
        z = np.load(path, allow_pickle=False)
        assert [g.shape[1] for g in groups.values()] == [3, 3, 3, 12]
        assert np.array_equal(data.stack_inputs(groups), z["x"])
        assert np.array_equal(t, z["t"])


BAD_INPUTS = [
    ({k: v for k, v in good_groups().items() if k != "joint_pos"}, "missing sensor group 'joint_pos'"),
    (changed("gyro", np.zeros((5, 2))), "'gyro' must have shape (n, 3), got (5, 2)"),
    (changed("acc", [[0, 0, 9.81]] * 4 + [[0, 0]]), "'acc' rows must all have 3 values"),
    (changed("proj_grav", np.tile([0.0, 0.0, -1.0], (4, 1))), "'proj_grav' has 4 steps, but 'gyro' has 5"),
    (with_value("joint_pos", 3, np.nan), "'joint_pos' has a NaN or infinite value at step 3"),
    (with_value("gyro", 0, np.inf), "'gyro' has a NaN or infinite value at step 0"),
    (with_value("acc", 2, 1e39), "'acc' has a NaN or infinite value at step 2 (or a value too large for float32)"),
]


@pytest.mark.parametrize("groups, message", BAD_INPUTS)
def test_stack_inputs_rejects(groups, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        data.stack_inputs(groups)


def test_rate_must_be_50():
    with pytest.raises(ValueError, match=re.escape("rate_hz must be 50 (the model was trained at 50 Hz), got 49")):
        data.check_inputs(good_groups(), 49, 1, data.MAX_RUN_STEPS)


@pytest.mark.parametrize("n, ok", [(0, False), (1, True), (15000, True), (15001, False)])
def test_run_length(n, ok):
    if ok:
        assert data.check_inputs(good_groups(n), 50, 1, data.MAX_RUN_STEPS).shape == (n, 21)
    else:
        with pytest.raises(ValueError, match=re.escape(f"'gyro' has {n} steps; expected 1 to 15000")):
            data.check_inputs(good_groups(n), 50, 1, data.MAX_RUN_STEPS)


@pytest.mark.parametrize("n, ok", [(99, False), (100, True)])
def test_window_minimum_length(n, ok):
    max_steps = data.MAX_RUN_STEPS  # the window maximum is chosen in step 4; only the minimum is tested here
    if ok:
        assert data.check_inputs(good_groups(n), 50, data.WINDOW_STEPS, max_steps).shape == (n, 21)
    else:
        with pytest.raises(ValueError, match=re.escape(f"'gyro' has 99 steps; expected 100 to {max_steps}")):
            data.check_inputs(good_groups(n), 50, data.WINDOW_STEPS, max_steps)


def test_no_warnings_on_fixtures():
    for path in fixture_paths():
        x = data.stack_inputs(data.load_run(path)[0])
        assert data.input_warnings(x) == [], path
        for k in range(data.WINDOW_STEPS - 1, len(x), 50):
            assert data.input_warnings(x[k - data.WINDOW_STEPS + 1:k + 1]) == [], (path, k)


def test_calf_warning_for_offsets():
    x = data.stack_inputs(data.load_run(HEALTHY_RUN)[0])
    x[:, 9:21] -= STANDING  # joint_pos sent as offsets from the standing pose
    warnings = data.input_warnings(x)
    assert len(warnings) == 1 and warnings[0].startswith("mean calf angle is")


def test_length_warning_for_m_s2():
    x = data.stack_inputs(data.load_run(HEALTHY_RUN)[0])
    x[:, data.PROJ_GRAV] *= 9.81  # gravity in m/s^2 instead of the unit direction
    warnings = data.input_warnings(x)
    assert len(warnings) == 1 and warnings[0].startswith("mean proj_grav length is 9.81")


@pytest.mark.parametrize("scale, warns", [(0.95, False), (0.85, True), (1.05, False), (1.15, True)])
def test_length_limits(scale, warns):
    x = data.stack_inputs(data.load_run(HEALTHY_RUN)[0])
    x[:, data.PROJ_GRAV] *= scale
    assert (len(data.input_warnings(x)) == 1) == warns
