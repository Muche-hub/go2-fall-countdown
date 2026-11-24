"""From the model's chances and alarm states to what the API shows: per-step status,
chances and countdown, and a run summary.

The chances and the alarm states come from mujoco/np_predictor.py (NumpyLSTM.chance_episode
and NumpyLSTM.alarms). Nothing here recomputes them. Sources for every rule are in CLAUDE.md.
"""
import math

import numpy as np
from np_predictor import NumpyLSTM

DT = 0.02             # s per step, 50 Hz
BOX_S = 0.1           # each of the 30 boxes covers 0.1 s
N_BOX = 30
COL_1S = 9            # chance of falling within 1 s (the IMMINENT column in NumpyLSTM.alarms)
COL_3S = 29           # chance of falling within 3 s (the CAUTION column, the last one)
COUNTDOWN_P = 0.5     # countdown: first box whose chance is at least 50% (mujoco/demo_video.py:328)
WARNING_WINDOW_S = 3.0  # train/evaluate.py: an alarm only counts as a warning in the last 3 s before the fall


def load_model(path):
    """Load the model; NumpyLSTM checks itself against saved PyTorch outputs while loading."""
    model = NumpyLSTM(path)
    # the API sends the model's own columns, so they must be the first ones of SIGNALS33
    if model.cols != list(range(len(model.signals))):
        raise ValueError(f"{path}: the model's signals are not the first {len(model.signals)} of SIGNALS33")
    if model.n_box != N_BOX:
        raise ValueError(f"{path}: the model has {model.n_box} boxes, expected {N_BOX}")
    return model


def predict(model, x):
    """x: (T, 21) raw sensor values in the model's signal order.
    Returns the chances (T, 30), NaN for the first 99 steps, and the two alarm states."""
    C = model.chance_episode(x)
    return C, model.alarms(C)


def step_status(warm, caution_on, imminent_on):
    """Status of one step: warm, imminent, caution or safe (mujoco/demo_video.py:432)."""
    if warm:
        return "warm"
    if imminent_on:
        return "imminent"
    if caution_on:
        return "caution"
    return "safe"


def status(C, alarms):
    """Status at each step of a run."""
    return [step_status(np.isnan(C[i, 0]), alarms["caution"][i], alarms["imminent"][i]) for i in range(len(C))]


def countdown(c):
    """One row of chances -> seconds until the first box with a chance of at least 50%, or None."""
    hit = np.nonzero(c >= COUNTDOWN_P)[0]
    if len(hit) == 0:
        return None
    return round((int(hit[0]) + 1) * BOX_S, 1)


def step_times(n):
    """Time in s of each of n steps, rounded to 2 decimals."""
    return [round(k * DT, 2) for k in range(n)]


def first_time(on):
    """Time in s (2 decimals) of the first step where the alarm is on, or None if it never is."""
    if not on.any():
        return None
    return round(int(np.argmax(on)) * DT, 2)


def count_events(on):
    """Number of times the alarm switches on. Step 0 counts as a switch if the alarm is on there."""
    if len(on) == 0:
        return 0
    return int(on[0]) + int((on[1:] & ~on[:-1]).sum())


def warning_time(on, fall_time):
    """Seconds from the first alarm step in the last 3 s before the fall to the fall
    (train/evaluate.py level_summary and danger_rows). None if fall_time is unknown
    or the alarm is not on in that window."""
    if fall_time is None or math.isnan(fall_time):
        return None
    lead = fall_time - np.arange(len(on)) * DT
    hit = on & (lead > 0) & (lead <= WARNING_WINDOW_S + 1e-9)
    if not hit.any():
        return None
    return round(float(lead[np.argmax(hit)]), 2)


def per_step(C, alarms):
    """Outputs at every step. Chances and countdown are None while warming up (JSON has no NaN).
    Both alarm flags are returned: each level carries its own state, and a client should not rely on
    how the two thresholds relate, which is a property of the model file, not of the alarm rule."""
    warm = np.isnan(C[:, 0])
    return {
        "time_s": step_times(len(C)),
        "status": status(C, alarms),
        "chance_1s": [None if warm[i] else float(C[i, COL_1S]) for i in range(len(C))],
        "chance_3s": [None if warm[i] else float(C[i, COL_3S]) for i in range(len(C))],
        "countdown_s": [None if warm[i] else countdown(C[i]) for i in range(len(C))],
        "caution_on": [bool(a) for a in alarms["caution"]],
        "imminent_on": [bool(a) for a in alarms["imminent"]],
    }


def summary(alarms):
    """First alarm time and number of alarm events for both alarms, over every step given.
    No warning time: the API takes no fall time (CLAUDE.md, API); the page applies warning_time itself."""
    out = {}
    for level in ("caution", "imminent"):
        on = alarms[level]
        out[f"first_{level}_s"] = first_time(on)
        out[f"{level}_events"] = count_events(on)
    return out


def window_step(model, x, caution_on, imminent_on):
    """Outputs at the last step of a window, given both alarm flags at the step before.

    x holds the last 104 steps (fewer only from the start of a run, never fewer than 100).
    A flag that was off comes from NumpyLSTM.alarms on the last 5 chances: starting from off, it can
    only switch on at the 5th of them, so it is on exactly when all 5 are at or above the threshold.
    A flag that was on stays on unless the latest chance is below HYST x threshold. That line restates
    the switch-off half of the alarm rule: the one exception to rule 6 (CLAUDE.md), proved step by step
    against the run in tests/test_window.py.
    """
    if len(x) < model.win:
        raise ValueError(f"a window needs at least {model.win} steps, got {len(x)}")
    C = model.chance_episode(x)
    last = C[-1]
    fresh = model.alarms(C[-model.hold:])
    new = {}
    for level, was_on, col, thr in (("caution", caution_on, COL_3S, model.caution_thr),
                                    ("imminent", imminent_on, COL_1S, model.imminent_thr)):
        if was_on:
            new[level] = bool(last[col] >= model.hyst * thr)  # restated switch-off rule (CLAUDE.md, rule 6)
        else:
            new[level] = bool(fresh[level][-1])
    return {
        "status": step_status(False, new["caution"], new["imminent"]),
        "chance_1s": float(last[COL_1S]),
        "chance_3s": float(last[COL_3S]),
        "countdown_s": countdown(last),
        "chances": [float(c) for c in last],
        "caution_on": new["caution"],
        "imminent_on": new["imminent"],
    }
