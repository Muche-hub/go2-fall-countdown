"""Check the API container on port 8000 against the local code and Muche's reference.

Checks GET /health and GET /model; for all 30 runs, the chances, status and both alarm flags at
every step against the local numpy model and the chances against Muche's traces; the first alarm
times against runs.csv (fall runs sent only up to the fall); two rejected requests; and
/predict/window called step by step for m00162.

Start the container first (docker compose up -d --build), then run from the repo root:
    .venv/bin/python scripts/checks/check_api_container.py
"""
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

# scripts/checks/ -> repo root
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "mujoco")]
from go2countdown import data, output  # noqa: E402  (local numpy, to compare with the container)

URL = "http://127.0.0.1:8000"
DATA = os.path.join(ROOT, "tests", "data")
MODEL_PATH = os.path.join(ROOT, "models", "lstm21.npz")
LOCAL_TOL = 1e-9   # container (Linux numpy) against local (macOS numpy)
TRACE_TOL = 1e-6   # against Muche's traces, as in tests/test_reference.py


def get(path):
    with urllib.request.urlopen(URL + path) as r:
        return r.status, json.load(r)


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def body_of(groups, start=0, stop=None):
    body = {g: groups[g][start:stop].tolist() for g, _ in data.GROUPS}
    body["rate_hz"] = 50
    return body


def expected_time(value):
    return float(value) if value != "" else None


# wait up to 20 s for the server to start
for _ in range(40):
    try:
        status, health = get("/health")
        break
    # URLError: nothing listens yet; ConnectionError: Docker accepted the connection but the server has not started
    except (urllib.error.URLError, ConnectionError):
        time.sleep(0.5)
assert status == 200 and health == {"status": "ok", "model": "deploy/lstm21_s0"}, health
print("GET /health:", health)

model = output.load_model(MODEL_PATH)
with open(MODEL_PATH, "rb") as f:
    md5 = hashlib.md5(f.read()).hexdigest()
status, card = get("/model")
assert status == 200 and card["md5"] == md5 == "42624dbb076dc2318a160e8432cd000d", card["md5"]
assert card["alarms"]["caution"]["threshold"] == model.caution_thr
assert card["alarms"]["imminent"]["threshold"] == model.imminent_thr
assert (card["alarms"]["hold_steps"], card["alarms"]["off_factor"]) == (model.hold, model.hyst)
assert (card["window_steps"], card["max_window_steps"]) == (100, 104)
print(f"GET /model: md5 {card['md5']}, thresholds, HOLD, HYST and window match the local model")

with open(os.path.join(DATA, "runs.csv"), newline="") as f:
    rows = list(csv.DictReader(f))
largest_local, largest_trace, n_steps = 0.0, 0.0, 0
for row in rows:
    groups, t = data.load_run(os.path.join(DATA, row["file"]))
    # full run: every step against the local model, and the traced steps against Muche
    status, out = post("/predict/run", body_of(groups))
    assert status == 200 and out["warnings"] == [], (row["file"], status)
    C, alarms = output.predict(model, data.stack_inputs(groups))
    local = output.per_step(C, alarms)
    for key in ("status", "countdown_s", "caution_on", "imminent_on"):
        assert out["steps"][key] == local[key], (row["file"], key)
    warm = model.win - 1
    for key in ("chance_1s", "chance_3s"):
        diff = np.abs(np.array(out["steps"][key][warm:]) - np.array(local[key][warm:])).max()
        largest_local = max(largest_local, float(diff))
    trace = np.loadtxt(os.path.join(DATA, "traces", row["file"].replace(".npz", "_alarms.csv")),
                       delimiter=",", skiprows=1)
    idx = np.round(trace[:, 0] / output.DT).astype(int)
    for key, col in (("chance_1s", 1), ("chance_3s", 2)):
        diff = np.abs(np.array(out["steps"][key])[idx].astype(float) - trace[:, col]).max()
        largest_trace = max(largest_trace, float(diff))
    n_steps += len(t)
    # up to the fall, as Muche scored it: first alarm times against runs.csv
    n = int((t < float(row["fall_time"])).sum()) if row["fell"] == "1" else len(t)
    status, out = post("/predict/run", body_of(groups, stop=n))
    assert status == 200
    assert out["summary"]["first_caution_s"] == expected_time(row["first_caution"]), row["file"]
    assert out["summary"]["first_imminent_s"] == expected_time(row["first_imminent"]), row["file"]
assert largest_local < LOCAL_TOL, largest_local
assert largest_trace < TRACE_TOL, largest_trace
print(f"POST /predict/run, all {len(rows)} runs ({n_steps} steps): status, countdown and both flags "
      f"identical to local; largest chance difference to local {largest_local:.1e}, to Muche's traces "
      f"{largest_trace:.1e}; first alarm times equal runs.csv")

short = body_of(data.load_run(os.path.join(DATA, "m00162.npz"))[0], stop=40)
status, out = post("/predict/run", {**short, "rate_hz": 25})
assert status == 422 and "rate_hz must be 50" in out["detail"], (status, out)
print("POST /predict/run rate_hz 25:", status, out["detail"])
status, out = post("/predict/run", {**short, "joint_vel": [[0.0] * 12] * 40})
assert status == 422 and "unknown field; the sensor groups are gyro, acc, proj_grav, joint_pos" in out["detail"]
print("POST /predict/run with joint_vel:", status, out["detail"])

# /predict/window step by step for m00162, feeding back the flags
groups, _ = data.load_run(os.path.join(DATA, "m00162.npz"))
C, alarms = output.predict(model, data.stack_inputs(groups))
span = model.win + model.hold - 1
flags = {"caution_on": False, "imminent_on": False}
for k in range(model.win - 1, len(C)):
    status, w = post("/predict/window", {**body_of(groups, max(0, k - span + 1), k + 1), **flags})
    assert status == 200, w
    flags = {"caution_on": w["caution_on"], "imminent_on": w["imminent_on"]}
    assert (flags["caution_on"], flags["imminent_on"]) == (bool(alarms["caution"][k]), bool(alarms["imminent"][k])), k
print(f"POST /predict/window step by step, m00162: {len(C) - model.win + 1} calls, flags equal the local run at every step")
print("all checks passed")
