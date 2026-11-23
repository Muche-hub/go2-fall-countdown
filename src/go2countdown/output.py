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


def status(C, alarms):
    """Status at each step: warm, imminent, caution or safe (mujoco/demo_video.py:432)."""
    out = []
    for i in range(len(C)):
        if np.isnan(C[i, 0]):
            out.append("warm")
        elif alarms["imminent"][i]:
            out.append("imminent")
        elif alarms["caution"][i]:
            out.append("caution")
        else:
            out.append("safe")
    return out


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
    """Outputs at every step. Chances and countdown are None while warming up (JSON has no NaN)."""
    warm = np.isnan(C[:, 0])
    return {
        "time_s": step_times(len(C)),
        "status": status(C, alarms),
        "chance_1s": [None if warm[i] else float(C[i, COL_1S]) for i in range(len(C))],
        "chance_3s": [None if warm[i] else float(C[i, COL_3S]) for i in range(len(C))],
        "countdown_s": [None if warm[i] else countdown(C[i]) for i in range(len(C))],
    }


def summary(alarms, fall_time=None):
    """First alarm time, number of alarm events and warning time for both alarms.
    First times and events count every step given; only the warning time stops at the fall."""
    out = {}
    for level in ("caution", "imminent"):
        on = alarms[level]
        out[f"first_{level}_s"] = first_time(on)
        out[f"{level}_events"] = count_events(on)
        out[f"{level}_warning_s"] = warning_time(on, fall_time)
    return out
