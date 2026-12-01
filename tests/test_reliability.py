"""Batch B: reliability checks that must keep holding (expectations written on 30 Nov 2026, before the tests).

- R10: one missing sample sent as NaN is refused by every window that contains it: 104 calls in a row,
  then the answers are valid again.
- R11: holding the last value instead gives no refusal, and the chances change by less than 0.01.
- R14: an API restart in the middle of the window protocol changes no output, because the client keeps
  the two alarm flags and the API keeps no state.
- R9: front legs swapped (hip, thigh and calf) are scored with no warning: the swap cannot be detected.

scripts/checks/check_reliability.py runs the same scenarios on all 30 runs and writes serving/reliability.txt.
"""
import csv
import importlib
import json
import os

import numpy as np
from fastapi.testclient import TestClient

import serving.api
from go2countdown import data
from serving.api import app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")
client = TestClient(app)

NAME = "m00162.npz"  # 621 steps; falls at 11.4 s
with open(os.path.join(DATA, "runs.csv"), newline="") as f:
    FALL_TIME = {r["file"]: float(r["fall_time"]) for r in csv.DictReader(f) if r["fell"] == "1"}
FALL_STEP = int((np.load(os.path.join(DATA, NAME))["t"] < FALL_TIME[NAME]).sum())  # steps before the fall: 570
SPAN = serving.api.MAX_WINDOW_STEPS  # 104: a window request holds the last 104 steps
FIRST = serving.api.MODEL.win - 1    # 99: the first step with a prediction
NO_FLAGS = {"caution_on": False, "imminent_on": False}  # the flags of a first window call
# FL <-> FR for hip, thigh and calf; joint order FL, FR, RL, RR per joint type (GET /model, joint_order)
FRONT_LEGS_SWAPPED = [1, 0, 2, 3, 5, 4, 6, 7, 9, 8, 10, 11]


def run_body(name, start=0, stop=None):
    """JSON body for steps start to stop of a fixture run: the 4 sensor groups and rate_hz."""
    groups, _ = data.load_run(os.path.join(DATA, name))
    body = {group: groups[group][start:stop].tolist() for group, _ in data.GROUPS}
    body["rate_hz"] = 50
    return body


def window_body(run, k, flags):
    """The window request at step k: the last 104 steps up to k, and the flags from the previous answer."""
    start = max(0, k - SPAN + 1)
    return {**{group: run[group][start:k + 1] for group, _ in data.GROUPS}, "rate_hz": 50, **flags}


def post_json(c, endpoint, body):
    """POST with Python's json.dumps, which writes NaN; httpx refuses NaN with json= (see test_api.py)."""
    return c.post(endpoint, content=json.dumps(body), headers={"content-type": "application/json"})


def window_protocol(c, run, steps, flags):
    """Window calls at the given steps on client c, each with the flags of the answer before. Returns the answers."""
    answers = {}
    for k in steps:
        r = c.post("/predict/window", json=window_body(run, k, flags))
        assert r.status_code == 200, r.json()
        answers[k] = r.json()
        flags = {"caution_on": answers[k]["caution_on"], "imminent_on": answers[k]["imminent_on"]}
    return answers


def test_nan_sample_refused_for_104_window_calls():
    """R10: the window protocol on m00162 with step 470 (2.0 s before the fall) sent as NaN."""
    run = run_body(NAME)
    s = FALL_STEP - 100
    for group, width in data.GROUPS:
        run[group][s] = [float("nan")] * width
    flags = dict(NO_FLAGS)
    codes = {}
    for k in range(s - 5, len(run["gyro"])):
        r = post_json(client, "/predict/window", window_body(run, k, flags))
        codes[k] = r.status_code
        if r.status_code == 200:
            flags = {"caution_on": r.json()["caution_on"], "imminent_on": r.json()["imminent_on"]}
        else:
            step_in_window = s - max(0, k - SPAN + 1)
            assert f"'gyro' has a NaN or infinite value at step {step_in_window}" in r.json()["detail"]
    refused = [k for k, code in codes.items() if code == 422]
    print(f"NaN at step {s}: {len(refused)} calls refused, steps {refused[0]} to {refused[-1]}; "
          f"{len(codes) - len(refused)} calls answered 200")
    assert refused == list(range(s, s + SPAN))
    assert all(code == 200 for k, code in codes.items() if k not in refused)
    assert codes[s + SPAN] == 200  # valid answers again right after the last window that holds the NaN


def test_held_sample_keeps_chances():
    """R11: m00162 up to the fall, step 520 (1.0 s before the fall) holding the value of step 519."""
    clean_body = run_body(NAME, stop=FALL_STEP)
    held_body = run_body(NAME, stop=FALL_STEP)
    s = FALL_STEP - 50
    for group, _ in data.GROUPS:
        held_body[group][s] = held_body[group][s - 1]
    clean = client.post("/predict/run", json=clean_body)
    held = client.post("/predict/run", json=held_body)
    assert clean.status_code == 200 and held.status_code == 200
    largest = 0.0
    for key in ("chance_1s", "chance_3s"):
        a = np.array(clean.json()["steps"][key][FIRST:], dtype=float)
        b = np.array(held.json()["steps"][key][FIRST:], dtype=float)
        largest = max(largest, float(np.abs(a - b).max()))
    print(f"held sample at step {s}: largest change of the 1 s or 3 s chance {largest:.5f}")
    assert largest < 0.01


def test_restart_mid_run_same_outputs():
    """R14: the window protocol on m00162, on one instance, and with a restart in the middle."""
    run = run_body(NAME)
    n = len(run["gyro"])
    middle = n // 2
    one_instance = window_protocol(client, run, range(FIRST, n), NO_FLAGS)
    old_app, old_model = serving.api.app, serving.api.MODEL
    importlib.reload(serving.api)  # runs api.py again: loads the model, self-check, md5, new app, as a restart does
    assert serving.api.app is not old_app and serving.api.MODEL is not old_model
    restarted = TestClient(serving.api.app)
    # the client keeps the flags of its last answer and sends them to the new instance
    handed_over = {"caution_on": one_instance[middle - 1]["caution_on"],
                   "imminent_on": one_instance[middle - 1]["imminent_on"]}
    after_restart = window_protocol(restarted, run, range(middle, n), handed_over)
    different = [k for k in after_restart if after_restart[k] != one_instance[k]]
    print(f"restart before step {middle}, flags handed over {handed_over}; "
          f"{len(after_restart)} steps compared, {len(different)} different")
    assert different == []


def test_front_legs_swapped_not_detected():
    """R9: documents that a front-leg swap cannot be detected: scored, and no warning."""
    for name, stop in ((NAME, FALL_STEP), ("m00002.npz", None)):
        body = run_body(name, stop=stop)
        body["joint_pos"] = [[row[j] for j in FRONT_LEGS_SWAPPED] for row in body["joint_pos"]]
        r = client.post("/predict/run", json=body)
        print(name, r.status_code, r.json()["warnings"])
        assert r.status_code == 200
        assert r.json()["warnings"] == []
