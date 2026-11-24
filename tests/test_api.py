"""Step 4: the API endpoints: health, model card, run outputs against the reference, rejected
inputs, input warnings and the window response. The window called step by step is in test_window.py."""
import csv
import hashlib
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from go2countdown import data, output
from serving.api import MODEL, app

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")
MODEL_PATH = os.path.join(ROOT, "models", "lstm21.npz")
STANDING = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])  # mujoco/go2_mj.py:26
client = TestClient(app)

with open(os.path.join(DATA, "runs.csv"), newline="") as f:
    RUNS = list(csv.DictReader(f))


def run_body(name, start=0, stop=None):
    """JSON body for steps start to stop of a fixture run: the 4 sensor groups and rate_hz."""
    groups, _ = data.load_run(os.path.join(DATA, name))
    body = {group: groups[group][start:stop].tolist() for group, _ in data.GROUPS}
    body["rate_hz"] = 50
    return body


def replaced(body, **changes):
    return {**body, **changes}


def without(body, key):
    return {k: v for k, v in body.items() if k != key}


def zeros(steps):
    """A body with `steps` steps of zeros, to test the length limits."""
    body = {group: [[0.0] * width for _ in range(steps)] for group, width in data.GROUPS}
    body["rate_hz"] = 50
    return body


def expected_time(value):
    return float(value) if value != "" else None


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "deploy/lstm21_s0"}


def test_model_card():
    with open(MODEL_PATH, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    r = client.get("/model")
    assert r.status_code == 200
    card = r.json()
    assert card["md5"] == md5 == "42624dbb076dc2318a160e8432cd000d"
    assert card["signals"] == MODEL.signals == data.SIGNALS
    assert card["alarms"]["caution"]["threshold"] == MODEL.caution_thr == 0.2080527691097741
    assert card["alarms"]["imminent"]["threshold"] == MODEL.imminent_thr == 0.5
    assert (card["alarms"]["hold_steps"], card["alarms"]["off_factor"]) == (5, 0.7)
    assert (card["window_steps"], card["max_window_steps"]) == (100, 104)
    assert card["joint_order"][:4] == ["FL_hip", "FR_hip", "RL_hip", "RR_hip"]
    assert card["joint_order"][8:] == ["FL_calf", "FR_calf", "RL_calf", "RR_calf"]
    assert card["test_results"]["caution"]["false_alarms_per_healthy_hour"] == 29.4


@pytest.mark.parametrize("row", RUNS, ids=[r["file"] for r in RUNS])
def test_run_matches_reference(row):
    """/predict/run gives Muche's first alarm times. Fall runs are sent only up to the fall, as he scored them."""
    t = np.load(os.path.join(DATA, row["file"]), allow_pickle=False)["t"]
    n = int((t < float(row["fall_time"])).sum()) if row["fell"] == "1" else len(t)
    r = client.post("/predict/run", json=run_body(row["file"], stop=n))
    assert r.status_code == 200
    out = r.json()
    assert out["summary"]["first_caution_s"] == expected_time(row["first_caution"])
    assert out["summary"]["first_imminent_s"] == expected_time(row["first_imminent"])
    assert sorted(out["summary"]) == ["caution_events", "first_caution_s", "first_imminent_s", "imminent_events"]
    assert out["warnings"] == []
    steps = out["steps"]
    keys = ["time_s", "status", "chance_1s", "chance_3s", "countdown_s", "caution_on", "imminent_on"]
    assert sorted(steps) == sorted(keys)
    assert all(len(steps[k]) == n for k in keys)
    assert steps["time_s"][:3] == [0.0, 0.02, 0.04]
    warm = MODEL.win - 1
    assert steps["status"][:warm] == ["warm"] * warm and steps["status"][warm] != "warm"
    for k in ["chance_1s", "chance_3s", "countdown_s"]:
        assert steps[k][:warm] == [None] * warm
    assert not any(steps["caution_on"][:warm]) and not any(steps["imminent_on"][:warm])


SHORT = run_body("m00162.npz", stop=40)
WINDOW = run_body("m00162.npz", start=200, stop=304)
GROUPS_MESSAGE = "unknown field; the sensor groups are gyro, acc, proj_grav, joint_pos"

REJECTED = [
    # (case, endpoint, body, words expected in the error message)
    ("wrong width", "/predict/run", replaced(SHORT, gyro=[row[:2] for row in SHORT["gyro"]]),
     "'gyro' must have shape (n, 3)"),
    ("ragged rows", "/predict/run", replaced(SHORT, acc=SHORT["acc"][:-1] + [[0.0, 9.8]]),
     "'acc' rows must all have 3 values"),
    ("unequal lengths", "/predict/run", replaced(SHORT, joint_pos=SHORT["joint_pos"][:-1]),
     "'joint_pos' has 39 steps, but 'gyro' has 40"),
    ("missing group", "/predict/run", without(SHORT, "proj_grav"), "body.proj_grav: Field required"),
    ("wrong rate", "/predict/run", replaced(SHORT, rate_hz=25), "rate_hz must be 50"),
    ("missing rate", "/predict/run", without(SHORT, "rate_hz"), "body.rate_hz: Field required"),
    ("no steps", "/predict/run", zeros(0), "expected 1 to 15000"),
    ("too many steps", "/predict/run", zeros(15001), "expected 1 to 15000"),
    ("window too short", "/predict/window", zeros(99), "'gyro' has 99 steps; expected 100 to 104"),
    ("window too long", "/predict/window", zeros(105), "'gyro' has 105 steps; expected 100 to 104"),
    ("joint_vel in a run", "/predict/run", replaced(SHORT, joint_vel=[[0.0] * 12] * 40),
     f"body.joint_vel: {GROUPS_MESSAGE}"),
    ("joint_vel in a window", "/predict/window", replaced(WINDOW, joint_vel=[[0.0] * 12] * 104),
     f"body.joint_vel: {GROUPS_MESSAGE}"),
    ("fall time (no labels)", "/predict/run", replaced(SHORT, fall_time_s=11.4),
     f"body.fall_time_s: {GROUPS_MESSAGE}"),
]


@pytest.mark.parametrize("case, endpoint, body, words", REJECTED, ids=[c[0] for c in REJECTED])
def test_rejected(case, endpoint, body, words):
    r = client.post(endpoint, json=body)
    print(case, r.status_code, r.json()["detail"])
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], str)
    assert words in r.json()["detail"]


def test_rejected_many_bad_values_short_message():
    """A non-number in all 1,000 rows gives 1,000 Pydantic errors. The answer lists the first 5
    and counts the rest, and does not repeat the request body."""
    body = run_body("m00002.npz")
    assert len(body["gyro"]) == 1000
    for row in body["gyro"]:
        row[0] = "abc"
    r = client.post("/predict/run", json=body)
    detail = r.json()["detail"]
    print(len(r.content), "bytes:", detail)
    assert r.status_code == 422
    assert detail.startswith("body.gyro.0.0: Input should be a valid number")
    assert detail.endswith("; and 995 more")
    assert len(detail.split("; ")) == 6
    assert len(r.content) < 1000


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
@pytest.mark.parametrize("endpoint", ["/predict/run", "/predict/window"])
def test_rejected_non_finite(endpoint, bad_value):
    """Standard JSON has no NaN, and httpx refuses to send it with json=. Python's json.dumps
    writes NaN and Infinity anyway, and the server's parser accepts them, so they must be caught."""
    body = run_body("m00162.npz", start=200, stop=304)
    body["joint_pos"][5][0] = bad_value
    r = client.post(endpoint, content=json.dumps(body), headers={"content-type": "application/json"})
    print(endpoint, bad_value, r.status_code, r.json()["detail"])
    assert r.status_code == 422
    assert "'joint_pos' has a NaN or infinite value at step 5" in r.json()["detail"]


@pytest.mark.parametrize("endpoint", ["/predict/run", "/predict/window"])
def test_warning_joint_offsets(endpoint):
    """Joint angles sent as offsets from the standing pose: scored, with a calf warning."""
    body = run_body("m00162.npz", start=200, stop=304)
    body["joint_pos"] = (np.array(body["joint_pos"]) - STANDING).tolist()
    r = client.post(endpoint, json=body)
    assert r.status_code == 200
    warnings = r.json()["warnings"]
    assert len(warnings) == 1 and "calf" in warnings[0]


@pytest.mark.parametrize("endpoint", ["/predict/run", "/predict/window"])
def test_warning_proj_grav_length(endpoint):
    """proj_grav sent in m/s^2 instead of as a unit vector: scored, with a proj_grav warning."""
    body = run_body("m00162.npz", start=200, stop=304)
    body["proj_grav"] = (np.array(body["proj_grav"]) * 9.81).tolist()
    r = client.post(endpoint, json=body)
    assert r.status_code == 200
    warnings = r.json()["warnings"]
    assert len(warnings) == 1 and "proj_grav" in warnings[0]


def test_window_response():
    """One 104-step window: 30 chances, both flags, and the run's chances and countdown at that step."""
    r = client.post("/predict/window", json=WINDOW)
    assert r.status_code == 200
    w = r.json()
    assert sorted(w) == sorted(["status", "chance_1s", "chance_3s", "countdown_s", "chances",
                                "caution_on", "imminent_on", "warnings"])
    assert len(w["chances"]) == 30
    assert isinstance(w["caution_on"], bool) and isinstance(w["imminent_on"], bool)
    x = data.stack_inputs(data.load_run(os.path.join(DATA, "m00162.npz"))[0])
    C, alarms = output.predict(MODEL, x)
    run = output.per_step(C, alarms)
    k = 303  # the last step of the window
    assert abs(w["chance_1s"] - run["chance_1s"][k]) < 1e-12
    assert abs(w["chance_3s"] - run["chance_3s"][k]) < 1e-12
    assert w["countdown_s"] == run["countdown_s"][k]
    assert np.abs(np.array(w["chances"]) - C[k]).max() < 1e-12
