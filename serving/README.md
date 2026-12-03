# Serving layer for the Go2 fall countdown predictor

This part of the repository makes lstm21, the fall predictor Muche trained for the Unitree Go2, usable
from other programs. It has two parts: a web API (Application Programming Interface) in a Docker
container and a small Streamlit page. lstm21 is an LSTM (Long Short-Term Memory) network. It reads
21 sensor values at 50 Hz and gives, at every step, the chance that the robot falls within the next
0.1, 0.2, ..., 3.0 s. Two alarms come from these chances: CAUTION (a fall within 3 s has become
possible) and IMMINENT FALL (a fall within 1 s).

The serving layer was first built for the team's earlier version of this project
(Muche-hub/go2-fall-prediction, branch serving) and then ported here: the request format (without
the joint velocities, which lstm21 does not use), the input checks and the latency method carried
over, and the model and its outputs changed.

The model runs in plain numpy (`mujoco/np_predictor.py`), so serving it needs no PyTorch and no GPU.
The API reports chances and alarms. It does not decide what the robot should do.

Everything here was trained and measured in simulation, in Isaac Lab and in MuJoCo. The only
real-robot data is one exploratory shadow session that checks false alarms only
([docs/REAL_ROBOT_SHADOW_RESULT.md](../docs/REAL_ROBOT_SHADOW_RESULT.md)). The
[model card](#model-card-lstm21) says what the numbers mean and where they come from.

## Files

```
mujoco/np_predictor.py         the model code (NumpyLSTM), from the research code; used as is
models/lstm21.npz              the model: weights, input mean and std, thresholds (md5 in the model card)
src/go2countdown/data.py       reads run files, checks API inputs, builds the 21-value input array
src/go2countdown/output.py     status, chances, countdown, alarm flags and run summary from the model's output
serving/api.py                 the FastAPI app
serving/latency.txt            latency measurements (scripts/measure_latency.py)
serving/reliability.txt        reliability record, expected vs observed (scripts/checks/check_reliability.py)
ui/app.py                      the Streamlit page; every prediction comes from the API over HTTP
tests/                         pytest tests; tests/data holds the 30 test runs, runs.csv and Muche's traces
tests/test_reliability.py      fast reliability tests: dropout refusal, hold-last-value, restart, leg swap
scripts/make_test_fixtures.py  copies the 30 runs from Muche's handoff and writes tests/data/runs.csv
scripts/measure_latency.py     writes serving/latency.txt
scripts/checks/                checks against the running containers
scripts/checks/check_reliability.py  writes serving/reliability.txt; in-process, no Docker
Dockerfile.api, Dockerfile.ui, docker-compose.yml, .dockerignore
requirements-serving.txt       what the API needs
requirements-ui.txt            what the page needs (the full pip freeze of the ui container)
requirements-dev.txt           both, plus pytest and httpx
```

## Run it with Docker

From the repository root:

```bash
docker compose up -d --build
```

This builds two images on `python:3.14.10-slim` and starts:

- the API at http://127.0.0.1:8000
- the page at http://127.0.0.1:8501

Both ports are published on 127.0.0.1 only, so other machines on the network cannot reach them. The
page container starts only after the API answers `GET /health`. Both containers run as an ordinary
user, not root. Stop and remove them with `docker compose down`.

## Run it without Docker

We used Python 3.14.8 on macOS. From the repository root:

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

Then start the API and the page in two terminals:

```bash
PYTHONPATH=src:mujoco .venv/bin/python -m uvicorn serving.api:app --host 127.0.0.1 --port 8000
API_URL=http://127.0.0.1:8000 PYTHONPATH=src:mujoco .venv/bin/streamlit run ui/app.py
```

`PYTHONPATH` is needed because `go2countdown` (in src/) and `np_predictor` (in mujoco/) are not
installed as packages. The page reads the API address from `API_URL`.

## The API

| Endpoint | What it does |
| --- | --- |
| `GET /health` | answers `{"status": "ok", "model": "deploy/lstm21_s0"}` when the server is up |
| `GET /model` | the model card as JSON: signals, units, joint order, window, thresholds, the window protocol, test results and notes |
| `POST /predict/run` | a whole run of 1 to 15,000 steps: the outputs at every step, and a summary |
| `POST /predict/window` | the last 100 to 104 steps of a run, plus two alarm flags: the outputs at the last step, and the flags for the next call |

### Inputs

Both `POST` endpoints take a JSON (JavaScript Object Notation) body with `rate_hz`, which must be 50,
and the four sensor groups. Each group is a list of rows in time order, one row per step (0.02 s),
and all groups must have the same number of steps.

| Group | Values per row | Unit |
| --- | --- | --- |
| `gyro` | 3 | rad/s, trunk frame |
| `acc` | 3 | m/s^2, including gravity (standing reads about +9.8 on z) |
| `proj_grav` | 3 | unit vector: the gravity direction in the trunk frame (standing about (0, 0, -1)) |
| `joint_pos` | 12 | rad, absolute angles (standing about 0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5) |

The 12 joints are in this order: FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh, FR_thigh, RL_thigh,
RR_thigh, FL_calf, FR_calf, RL_calf, RR_calf (FL front left, FR front right, RL rear left, RR rear
right). Another joint order gives wrong chances without any error. The order and units were checked
against the research code and the recorded runs (CLAUDE.md, "The model").

lstm21 uses no joint velocities, unlike the older 33-input model. The API takes sensor data only and
never labels such as the fall time. A field that is not one of the groups above (for example
`joint_vel` or `fall_time_s`) is rejected with HTTP 422, and the message lists the four groups.

### Outputs

At every step, `POST /predict/run` returns these lists (one value per step):

| Field | Meaning |
| --- | --- |
| `time_s` | k x 0.02 s, rounded to 2 decimals |
| `status` | `warm`, `safe`, `caution` or `imminent` |
| `chance_1s`, `chance_3s` | the chance of a fall within 1 s and within 3 s |
| `countdown_s` | the first 0.1 s step at which the chance of a fall reaches 50%, e.g. 0.9; null if it does not within 3 s |
| `caution_on`, `imminent_on` | the state of each alarm |

The model needs 2 s of data. The first 99 steps (up to 1.96 s) are `warm`: no prediction yet, so
the chances and the countdown are null and both flags are false. The first prediction is at 1.98 s.

The alarm rule comes from the model file and a request cannot change it. CAUTION switches on when
the chance of a fall within 3 s has been at or above 0.208 for 5 steps in a row (0.1 s). It
switches off when that chance drops below 0.7 x 0.208 = 0.146. IMMINENT works the same way with the
chance within 1 s, 0.5 and 0.35. The status is `imminent` when IMMINENT is on, else `caution` when
CAUTION is on, else `safe`. Both flags are returned because each alarm keeps its own state.

The countdown is rough (see the model card). It is an extra, not the main output.

`summary` gives `first_caution_s`, `caution_events`, `first_imminent_s` and `imminent_events` over
every step sent. An event is a switch-on; step 0 counts if the alarm is already on there. The API
gives no warning times because it takes no fall time. The page computes warning times itself, from
the flags and the fall time in the file (see [The page](#the-page)).

### The window protocol

A robot calling the API live sends `POST /predict/window` at every step with:

- the last 104 steps: the 100-step window plus 4 earlier steps. Send fewer only at the start of a
  run, and never fewer than 100;
- `caution_on` and `imminent_on` from the previous answer (false for the first call).

An alarm needs history: it switches on only after 5 steps at or above its threshold, and off only
below 0.7 x the threshold. With the last 104 steps the API can compute the last 5 chances. With the
two flags it knows whether each alarm was already on. Under these conditions the answer equals the
alarm state of the whole run at that step. `tests/test_window.py` checks this at every step of all
30 test runs (21,334 calls). A window of fewer than 104 steps in the middle of a run could miss an
alarm switching on.

The flags are sent instead of the status word because each alarm has its own state. For this model
IMMINENT on also means CAUTION on, but that depends on the two thresholds in the model file, and the
protocol should not rely on it.

### Example: one window

This is step 566 of tests/data/m00162.npz (t = 11.32 s), a fall run on flat ground (push, slip and a
weak motor). CAUTION has been on since 11.24 s, and IMMINENT switches on at this step. Run from the
repository root with the API running:

```python
import json
import urllib.request

import numpy as np

with np.load("tests/data/m00162.npz") as z:
    x = z["x"]  # 21 columns: gyro, acc, proj_grav, joint_pos
groups = {"gyro": x[:, 0:3], "acc": x[:, 3:6], "proj_grav": x[:, 6:9], "joint_pos": x[:, 9:21]}
k = 566
body = {name: g[k - 103:k + 1].tolist() for name, g in groups.items()}  # the last 104 steps
body.update(rate_hz=50, caution_on=True, imminent_on=False)  # the flags returned for step 565
req = urllib.request.Request("http://127.0.0.1:8000/predict/window", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    print(json.dumps(json.load(r)))
```

The answer (`chances` shortened; it has 30 values, for 0.1 to 3.0 s):

```json
{"status": "imminent", "chance_1s": 0.8895394239984846, "chance_3s": 0.9224903241763907, "countdown_s": 0.1,
 "chances": [0.5494525155960316, 0.7379070379269195, 0.799425366210567, ..., 0.9224903241763907],
 "caution_on": true, "imminent_on": true, "warnings": []}
```

### Example: a whole run

The same run up to its fall at 11.40 s, as in the reference results:

```python
import json
import urllib.request

import numpy as np

with np.load("tests/data/m00162.npz") as z:
    x, t = z["x"], z["t"]
n = int((t < 11.40).sum())
groups = {"gyro": x[:n, 0:3], "acc": x[:n, 3:6], "proj_grav": x[:n, 6:9], "joint_pos": x[:n, 9:21]}
body = {name: g.tolist() for name, g in groups.items()}
body["rate_hz"] = 50
req = urllib.request.Request("http://127.0.0.1:8000/predict/run", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    out = json.load(r)
print(out["summary"])
print(len(out["steps"]["status"]), "steps, warnings:", out["warnings"])
```

It prints Muche's reference first alarm times for this run (tests/data/runs.csv):

```
{'first_caution_s': 5.44, 'caution_events': 2, 'first_imminent_s': 11.32, 'imminent_events': 1}
570 steps, warnings: []
```

### Rejected requests (HTTP 422)

A bad request gets HTTP 422 with a short `detail` string that says what is wrong:

- `rate_hz` is not 50, e.g. `rate_hz must be 50 (the model was trained at 50 Hz), got 25.0`
- a sensor group or `rate_hz` is missing
- an unknown field, e.g. `body.joint_vel: unknown field; the sensor groups are gyro, acc, proj_grav, joint_pos`
- a value is not a number (the first 5 such errors are listed, then "and N more")
- a row has the wrong number of values, or the groups do not have the same number of steps
- a NaN (Not a Number) or infinite value, or a value too large for float32 (the message gives the step)
- `/predict/run` with 0 or more than 15,000 steps; `/predict/window` with fewer than 100 or more than 104

The limits are `MAX_RUN_STEPS` and `WINDOW_STEPS` in `src/go2countdown/data.py`, and
`MAX_WINDOW_STEPS` in `serving/api.py`.

### Warnings (the request is still scored)

- The mean calf angle is above -0.5 rad. Standing is about -1.5 rad, so `joint_pos` was probably
  sent as offsets from the standing pose instead of absolute angles.
- The mean length of `proj_grav` is outside 0.9 to 1.1. It must be a unit vector, not gravity in
  m/s^2.

On the 30 test runs the mean calf angle is -1.85 to -1.42 rad per run and the `proj_grav` length is
exactly 1, so neither warning appears there.

## The page

The page at http://127.0.0.1:8501 shows what the API predicts for one run. Every prediction comes
from the API. From the serving code, the page only uses `data.load_run`, to read files, and
`output.warning_time`, for the warning time before a fall.

- **Run.** Pick one of the 30 test runs (labelled with the outcome, terrain and cause from
  tests/data/runs.csv), or upload an `.npz` in the same format: `t`, `x` (21 columns), `signals`,
  and optionally `fall_time`. A file whose `t` does not start at 0, such as a piece cut from a longer run, is moved to start at 0 (`t` and `fall_time` together), and the page says so.
- **Fall runs.** When the fall time is known, the run is sent to the API only up to the fall, as in
  the reference results. After the fall the robot is already down. A file without a fall time is
  sent whole.
- **Summary.** First CAUTION and first IMMINENT, the number of events of each, the fault start
  (test runs only) and the fall. For a known fall it also shows the warning time: the fall time
  minus the first alarm step in the last 3 s before the fall, the same rule as the test-set numbers
  below.
- **Status card** at a time picked with a slider, for example:

  > **CAUTION**
  > Chance of a fall within 1 s: 1% · within 3 s: 21%
  > No countdown: a fall within the next 3 s is still less likely than not (21%).

  A caption explains that CAUTION is an early warning, not a prediction that a fall is likely.
- **Risk curve** at the same time: the chance of a fall within 0.1 to 3.0 s, from one
  `/predict/window` call.
- **The chances within 1 s and 3 s over time**, with both thresholds and a strip that shows when
  each alarm is on.
- **About the model:** the test results and notes from `GET /model`.

The colours and status words (SAFE, CAUTION, IMMINENT FALL, WARMING UP) are the ones of the demo
video (`mujoco/demo_video.py`).

## Model card (lstm21)

All numbers in this card are lstm21's own: run `deploy/lstm21_s0`, the model that is served.

### Model

| | |
| --- | --- |
| Model | lstm21, run `deploy/lstm21_s0`, trained by Muche (handoff of 21 Nov 2026) |
| File | `models/lstm21.npz`, md5 `42624dbb076dc2318a160e8432cd000d` |
| Inputs | 21 values at 50 Hz: gyro (3), acc (3), proj_grav (3), joint_pos (12); window 100 steps (2 s) |
| Network | 2 LSTM layers with 64 hidden units, then a linear layer to 30 outputs |
| Parameters | 57,502 (the PyTorch count, `n_params` in `numbers/lstm21_s0/config.json`). `mujoco/speed_test.py` reports 56,990 for the same model because `np_predictor.py` adds the two bias vectors of each LSTM layer together. |
| Output | 30 danger rates, one per 0.1 s. The chance of a fall within k x 0.1 s is 1 minus the product of (1 - rate) over the first k rates. |
| CAUTION | chance within 3 s >= 0.208; threshold with the best F1 for "fall within 3 s" on Isaac validation runs |
| IMMINENT | chance within 1 s >= 0.5; chosen on Isaac validation runs within budgets of at most 2% of healthy runs and 20% of faulty runs that stayed up |
| Alarm rule | on after 5 steps at or above the threshold, off below 0.7 x the threshold |
| Check | on loading, `NumpyLSTM` compares itself with saved PyTorch outputs; largest difference 2.2e-08 |

### Intended use

A warning layer for a walking Go2 under human oversight. It raises CAUTION and IMMINENT FALL alarms
that a person or a higher-level controller can act on. It is not meant to be the only protection
against falls, and it does not choose a reaction. It was built for research and demonstration in
simulation.

### Results on the Isaac locked test set

From [`numbers/lstm21_s0/report_test.txt`](numbers/lstm21_s0/report_test.txt), section 6 (copied from Muche's
handoff; see [`numbers/lstm21_s0/README.md`](numbers/lstm21_s0/README.md)): 2,816 Isaac Lab runs, simulation only,
with the alarm rule that is served. The thresholds are in `numbers/lstm21_s0/operating.json`.

| | CAUTION | IMMINENT |
| --- | --- | --- |
| Falls warned | 100.0% | 91.3% |
| Warned at least 0.5 s ahead | 90.8% | 34.7% |
| Warned at least 1 s ahead | 68.4% | 14.2% |
| Median warning | 1.62 s | 0.38 s |
| Healthy runs alarmed | 12.0% | 0.0% |
| False alarms per healthy hour | 29.4 | 0.0 |
| Faulty runs that stayed up, alarmed | 93.3% | 19.7% |

A fall counts as warned when the alarm is on within the last 3 s before it.

Countdown (section 3 of the same file): of the 164,111 steps with a fall within the next 3 s, the model gave a
countdown at only 33.4%; at the other 66.6% it said "not likely within 3 s". Where it gave one, the
mean error was 0.63 s. With a fall 0.5 to 1.0 s ahead, it said "not likely within 3 s" 53.3% of the
time. So the countdown is only a rough extra.

This model was trained after the locked test set was first opened (tag `locked-test-done`,
18 Nov 2026; this run's code is commit `301ce0f`, 19 Nov 2026). So these numbers are not a first
look at unseen data.

### Results on a second simulator (MuJoCo)

The model was also run unchanged, with the same thresholds, on 2,879 MuJoCo runs: no retraining and
no re-tuning ("zero-shot"). The source is `paper/numbers/mujoco/mujoco_zero_shot.json`, entry
"LSTM 21 inputs, robust (robot)", the first of its 5 seeds, which is `deploy/lstm21_s0`. Its Isaac
column equals the table above. The alarm rule is the same as in the Isaac table.

| | Isaac CAUTION | MuJoCo CAUTION | Isaac IMMINENT | MuJoCo IMMINENT |
| --- | --- | --- | --- | --- |
| Falls warned | 100.0% | 97.6% | 91.3% | 68.1% |
| Median warning | 1.62 s | 1.56 s | 0.38 s | 0.38 s |
| Healthy runs alarmed | 12.0% | 26.4% | 0.0% | 0.0% |
| Faulty runs that stayed up, alarmed | 93.3% | (not in the file) | 19.7% | 23.1% |

MuJoCo falls are either tipping (roll or pitch passes 46 degrees first) or sinking (the trunk
touches the ground first). `paper/numbers/mujoco/warning_time_lstm21.json` takes 400 random falls of
each kind and counts a fall as warned when the first alarm comes within the last 5 s before it:

| MuJoCo falls | CAUTION warned | IMMINENT warned | IMMINENT median warning |
| --- | --- | --- | --- |
| tipping | 100.0% | 96.8% | 0.40 s |
| sinking | 95.5% | 36.5% | 0.23 s |

So IMMINENT works for falls where the robot tips over, but misses most sinking falls.

### Re-tuning the thresholds on a new simulator (experiment)

`paper/numbers/mujoco/threshold_retune_lstm21.json` moves only the two thresholds; the weights are
unchanged and no falls are used. Each threshold is set so that on K healthy MuJoCo runs it alarms
the same share of runs as the original threshold did on 300 healthy Isaac validation runs (CAUTION
15.3%, IMMINENT 0%). It is then tested on all other MuJoCo runs, with 10 random draws of the K runs.

This experiment checks the alarm only every 0.1 s and switches it on after one such check. It also
counts a fall as warned by an alarm at any time before it. That is why its "before" numbers are
higher than in the table above: CAUTION alarms 38.2% of healthy runs here, against 26.4% with the
served rule. Compare "before" and "after" within this table, not with the tables above.

Mean over 10 draws (standard deviation in brackets):

| K healthy runs | CAUTION healthy alarmed | CAUTION falls warned | IMMINENT healthy alarmed | IMMINENT falls warned |
| --- | --- | --- | --- | --- |
| 25 | 38.2% -> 17.8% (5.1) | 99.7% -> 97.0% (0.9) | 0.3% -> 6.7% (4.2) | 76.5% -> 90.1% (5.3) |
| 50 | 38.0% -> 14.4% (3.7) | 99.7% -> 96.2% (0.9) | 0.3% -> 1.1% (0.6) | 76.5% -> 82.7% (2.9) |
| 100 | 38.1% -> 15.6% (5.5) | 99.7% -> 96.5% (1.0) | 0.3% -> 0.4% (0.3) | 76.5% -> 78.3% (3.3) |
| 200 | 38.1% -> 15.0% (2.4) | 99.7% -> 96.4% (0.4) | 0.3% -> 0.4% (0.4) | 76.5% -> 77.6% (3.2) |

With any K, re-tuning brings CAUTION's false alarms back to about 14 to 18%, near the Isaac budget,
while about 96 to 97% of falls stay warned. IMMINENT needs more data. With only 25 healthy runs its
re-tuned threshold is unstable (0.19 with a standard deviation of 0.12), and its healthy false
alarms rise to about 6.7% (sd 4.2). From 100 runs on they stay near 0.4%. So re-tune on about 100
healthy walks, not a few.

### How the numbers above were computed

| Source | Alarm checked | A fall counts as warned when | Falls |
| --- | --- | --- | --- |
| Isaac table (report_test.txt) and MuJoCo table (mujoco_zero_shot.json) | every 20 ms, on after 5 steps, hysteresis | the alarm is on within the last 3 s | all |
| By fall type (warning_time_lstm21.json) | every 20 ms, on after 5 steps | the first alarm is within the last 5 s | 400 random falls of each kind |
| Re-tuning (threshold_retune_lstm21.json) | every 0.1 s, on after 1 check | the first alarm is at any time before the fall | all |

Falls before the first 2 s are left out of the last two sources, because the model has no
prediction yet.

### Limitations and responsible use

- **Simulation, plus one exploratory real-robot shadow session that checks false alarms only.** On a
  real Go2 that walked with no fault, driven by remote with starts, stops and turns, CAUTION went off
  669 times per hour and IMMINENT 19.8 times per hour; in 30 s of steady walking no alarm came
  (`real_robot/results/shadow_report.txt`, `real_robot/results/analyze_shadow.txt`). Whether real
  falls are warned is not tested. Real sensors have noise, delays and offsets that neither simulator
  models exactly.
- **Sinking falls.** IMMINENT warns 36.5% of MuJoCo sinking falls, against 96.8% of tipping falls.
  CAUTION still warns 95.5% of them.
- **A new simulator raises CAUTION's false alarms:** 12.0% of healthy runs in Isaac, 26.4% in
  MuJoCo. Before using the model in a new setting, re-tune the two thresholds on about 100 healthy
  walks from that setting, as in the experiment above. With only 25, IMMINENT becomes unstable.
- **Trained after the locked test set was first opened,** so the Isaac numbers may be somewhat
  optimistic.
- **The countdown is rough:** it is missing at most steps before a fall, and 0.63 s off on average
  where it is given. The chances and the alarms are the main output.
- **The 30 test runs are not a sample for rates.** They were picked for testing: 10 healthy runs, 10
  faulty runs that stayed up, and 10 falls. Only 1 of the 10 healthy runs (m00005) has a CAUTION
  alarm, against 26.4% of all MuJoCo healthy runs under the same rule. Use the tables above for
  rates.
- **Inputs must be right.** The joints must be in the order above, at 50 Hz, with absolute angles.
  A wrong joint order gives wrong chances without any error. The two warnings catch joint offsets
  and gravity in m/s^2, but not a wrong order.
- **No prediction in the first 2 s** of a run.
- **Intended use:** a warning layer under human oversight, not the only protection. The API reports
  chances and alarms and does not choose what the robot does.

## Tests and checks

From the repository root, with requirements-dev.txt installed:

```bash
.venv/bin/python -m pytest
```

There are 89 serving tests. pytest also runs the 73 tests of the policy-switch study (docs/policy_switch/)
and the 1 test of the plain-classifier study (tests/test_plain_classifier.py), 163 in total, in about 2
minutes, most of it for the window test. pyproject.toml
lets the tests import `go2countdown`, `serving` and `np_predictor` without installing them. The tests
do not need Docker; the API tests use FastAPI's test client.

| File | What it checks |
| --- | --- |
| tests/test_reference.py | The model loads and passes its self-check. On all 30 runs, the first CAUTION and IMMINENT times equal Muche's reference exactly, with fall runs cut at the fall. The chances within 1 s and 3 s match his traces within 1e-6 at every step. The status matches his alarm states, and the warning times match the same rule applied to his traces. |
| tests/test_data.py | Every input check and its message, the length limits at their edges, and the two warnings (on changed copies of a test run, since the test runs never trigger them). |
| tests/test_window.py | One 100-step window gives the same chances as the whole run. `/predict/window` called step by step with the returned flags gives exactly the run's alarm states at every step of all 30 runs, through the window function and through HTTP for one run. |
| tests/test_api.py | `/health` and `/model`; `/predict/run` on all 30 runs against the reference; rejected requests (including `joint_vel` and `fall_time_s`); NaN and infinity; the warnings; the window answer. |
| tests/test_reliability.py | 4 tests on m00162 (the leg swap also on m00002): dropout refusal (a NaN sample refuses exactly the 104 window calls that hold it, then the answers are valid again); hold-last-value (one held sample keeps the chances within 0.01 in this run); restart (a new API instance in the middle of the window protocol gives identical outputs); undetected leg swap (front legs swapped are scored with no warning). |
| scripts/checks/check_reliability.py | Not a test: runs 13 scenarios in-process (no Docker) and prints expected vs observed; `--write` saves serving/reliability.txt. See [Reliability](#reliability). |

The 30 test runs are copies of Muche's handoff: 10 healthy runs, 10 faulty runs that stayed up and
10 falls, all from MuJoCo and none from the locked test set. `scripts/make_test_fixtures.py` copied
them byte for byte and wrote tests/data/runs.csv. His per-step reference values are in
tests/data/traces/.

### Checks against the running containers

These scripts test the real containers from the outside, the way a user reaches them:

```bash
docker compose up -d --build
.venv/bin/python scripts/checks/check_ui_pins.py
.venv/bin/python scripts/checks/check_api_container.py
.venv/bin/python scripts/checks/check_ui_container.py
.venv/bin/python scripts/checks/check_page.py
API_URL=http://127.0.0.1:8999 .venv/bin/python scripts/checks/check_page.py --api-down
docker compose down
```

| Script | What it checks |
| --- | --- |
| check_ui_pins.py | `pip freeze` in the ui container gives exactly the versions in requirements-ui.txt |
| check_api_container.py | `/health` and `/model`; on all 30 runs, the chances, status and flags at every step equal the local code and Muche's traces; first alarm times equal runs.csv; two rejected requests; the window called step by step for one run |
| check_ui_container.py | the page loads at localhost:8501 and 127.0.0.1:8501 and runs with no error, so the page container reaches the API |
| check_page.py | runs the page with Streamlit's AppTest. The numbers shown for all 30 runs equal values worked out without the API; it also checks the slider, three uploads, a piece of a test run whose time does not start at 0, and four bad uploads. With `--api-down` (nothing listens on port 8999), the page says the API is not reachable. |

check_page.py can also run inside the ui container, with its own packages and the API at
http://api:8000. The image has no traces, so they are copied in for the check:

```bash
docker compose cp scripts/checks/check_page.py ui:/app/
docker compose cp tests/data/traces ui:/app/tests/data/traces
docker compose exec ui python check_page.py
```

On 3 Dec 2026 pytest passed (163 tests, with the one starlette warning). The container checks above
passed again on 3 Dec 2026, on images built from commit 85284ca, every file in them byte-identical to
that commit (md5). Since then the only file in the images that has changed is this one, a text file.

## Reliability

`scripts/checks/check_reliability.py` runs the API on ordinary inputs, difficult inputs and three operational failures,
and prints what we expected next to what happened. The expected behaviour was written down on 30 Nov 2026, before the
script existed, and is printed unchanged. The full record is [`reliability.txt`](reliability.txt). It runs in-process
(no Docker) in about a minute: `.venv/bin/python scripts/checks/check_reliability.py`. Fast versions of the failure cases
are in `tests/test_reliability.py`. Everything here is the 30 MuJoCo test runs replayed through the API, not a live robot.

| | Scenario | Observed | Result |
|---|---|---|---|
| R1 | All 30 runs through `/predict/run` | first CAUTION and IMMINENT times equal `runs.csv` in 30 of 30 runs | PASS |
| R3 – R6 | Wrong rate, extra field, label field, one NaN | 422 with the reason; the NaN's step is named | PASS |
| R7 | Joint angles sent as offsets | warning in 30 of 30 runs; the largest change of the 3 s chance has a median of 0.493 | PASS |
| R8 | Gravity in m/s² | warning in 30 of 30 runs; all 60 first-alarm times change | PASS |
| R9 | Front legs swapped left and right | no warning, as expected; 33 of 60 first-alarm times change, and 5 healthy runs with no alarm get a CAUTION | PASS |
| R10 | One sample missing, sent as NaN | 104 calls refused (2.08 s with no prediction); all 7 IMMINENT warnings lost when it is 1.0 s or 2.0 s before the fall | PASS |
| R11 | One sample missing, last value held | nothing refused and no first-alarm time changed, but the chances moved by up to 0.161, not under 0.01 as expected | DIFFERS |
| R12 | Gaps of 0.1, 0.5 and 1.0 s, last value held | 0.1 s: no warning lost, 2 first-alarm times moved (at most 0.16 s); 0.5 s: 5 of 7 IMMINENT warnings lost | MEASURED |
| R13 | 5 % of samples dropped at random, last value held (as in training) | first alarms moved by more than 0.1 s in 2 of 30 runs; in m00162, IMMINENT came 5.80 s earlier | PASS |
| R14 | API restarted in the middle of a run | identical outputs at all 311 compared steps | PASS |
| R15, R16 | API down; 4 × 2,000 HTTP calls | the page shows "API not reachable"; no call failed | cited |

R11 is the one expectation that was wrong. When the held sample hides a jump in acceleration (3.96 m/s² on acc_y in
m02125, 1.0 s before the fall), the 3 s chance at the next step drops from 0.461 to 0.299. No first-alarm time or
warning before the fall changed in any of the 20 placements, but in 3 of them the CAUTION state differed at 1 to 8 steps
(at most 0.16 s), and the chances are not as stable as we expected.

R13 is PASS by the rule fixed before the run: at most 5 of the 30 runs may have a first alarm that moves by more than
0.1 s, and 2 did. The rule counts runs, not how far an alarm moves, and one move is large. In m00162 (fault from
4.375 s, fall at 11.40 s), IMMINENT came at 5.52 s instead of 11.32 s. With the safe-policy switch, CAUTION at 5.46 s
would already have stopped the robot, and the crouch would start 5.88 s before this run's fall instead of 0.08 s.
Whether that early crouch helps or hurts was not simulated.

**What this means for a robot integration:**
- **Never send a missing sample as NaN.** The API is right to refuse it, but one refused sample leaves the robot without
  a prediction for 2.08 s, and in our 10 falls that cost every IMMINENT warning (R10).
- **Hold the last value for a short gap.** This is what the model saw in training: 5 % of samples dropped, last value
  held (`train/data.py`, `corrupt`). Single samples and 0.1 s gaps lost no warning in our runs (R11, R12).
- **Hand over after longer gaps.** From 0.5 s on, warnings were lost and false alarms appeared (R12). If more than 5
  samples (0.1 s) in a row are missing, the client should mark the predictor as unavailable until 104 clean samples
  have arrived, and leave the decision to the operator and the walking controller. This rule comes from the
  measurements above; it has not been tested on a robot.
- **Check the joint order once, at start-up.** A left-right swap of the front legs gives no warning and changes many
  alarms (R9). A check while walking does not work: in 11 of the 30 correct runs, the mean front-left minus front-right
  hip angle over 100 steps drops below zero, so a sign test would also warn on correct data. Standing still, the order
  is easy to check: the hips read +0.1 rad on the left and −0.1 rad on the right at the start of all 30 runs.
- **A restart of the API is safe** (R14). The client keeps the two alarm flags, so a new API instance continues
  exactly where the old one stopped.

## Latency

`scripts/measure_latency.py` times one `/predict/window` step three ways, on the same 2,100 windows
of 104 steps spread over the 30 test runs. Each measurement has 100 warm-up calls that are not
counted, then 2,000 timed calls. The budget is 20 ms (milliseconds), one step at 50 Hz.

- **Model alone:** the network on one 100-step window, which is what `mujoco/speed_test.py` times.
- **`window_step`:** the model part of `/predict/window` (5 windows, because an alarm that was off
  needs the last 5 chances).
- **HTTP:** the whole API call to the container.

From serving/latency.txt ("after 1"; Apple M3 Pro laptop, 23 Nov 2026; the API container sets
`OPENBLAS_NUM_THREADS=1`):

| Times in ms | Median | p99 (99th percentile) | Max | Over 20 ms |
| --- | --- | --- | --- | --- |
| Model alone, 1 window | 2.02 | 2.22 | 4.90 | 0 |
| `window_step`, 104 steps | 4.02 | 4.11 | 4.31 | 0 |
| HTTP `/predict/window` | 7.77 | 8.98 | 10.86 | 0 |

A second run ("after 2") gave HTTP a median of 7.80 ms, a p99 of 9.44 ms and 0 calls over 20 ms.
During the review on 23 Nov 2026, three shorter probes (50 warm-up calls, then 500 timed calls each,
on windows from three runs) gave a median of 7.48 to 7.62 ms and a p99 of 8.97, 10.72 and 11.68 ms.
One of those calls took 30.9 ms. The probe script and its output were kept outside the repository, so
these numbers cannot be checked from the files here.

**How to read this.** The 20 ms budget is met in-process: if the predictor ran on the robot itself, it
would run in numpy without HTTP, and `window_step` takes about 4 ms. HTTP through Docker Desktop on a
laptop is the demonstration setup. With `OPENBLAS_NUM_THREADS=1`, the two committed runs gave a median
of 7.77 and 7.80 ms, a p99 of 8.98 and 9.44 ms and no call over 20 ms; the probes above suggest that an
occasional single call can still take more than 20 ms. The model alone takes about 2 ms here;
`mujoco/speed_test.py` measured 2.94 ms on an Intel i7-14650HX with one thread (the ≈ 3 ms in the
README's Highlights).

**A late answer.** On the robot, the model should run in-process (about 4 ms). Over HTTP, a late
answer should be treated like a missing sample: keep the last answer for up to 5 steps (0.1 s); if
more than 5 answers in a row are late, mark the predictor as unavailable and leave the decision to the
operator and the walking controller, as in [Reliability](#reliability). This has not been tested.

**The OPENBLAS_NUM_THREADS experiment.** Without the setting, numpy in the container used several
threads for these tiny matrices. Two runs gave an HTTP median of about 14.2 to 14.6 ms, a p99 of
19.1 to 21.9 ms, and 12 to 29 of 2,000 calls over 20 ms. With the setting, two runs gave about 7.8 ms,
a p99 of 9.0 to 9.4 ms, and no call over 20 ms. The rule to keep the setting was fixed before the
runs. All four reports are in serving/latency.txt. `mujoco/speed_test.py` points the same way for the
model alone on the Intel i7-14650HX: with all threads, paper/numbers/mujoco/speed_test_all.json gives
a median of 9.28 ms and a p99 of 42.7 ms, against 2.94 ms and 3.45 ms with one thread
(speed_test_1.json).

Limits of these numbers: measured on a laptop, not on the Go2's onboard computer, with one client
sending one request at a time. To measure again, start the API container and run
`.venv/bin/python scripts/measure_latency.py` (it overwrites serving/latency.txt; `--append` adds a
report instead).

## Known warning

pytest prints one warning: `StarletteDeprecationWarning: Using httpx with starlette.testclient is
deprecated; install httpx2 instead`. It comes from the pinned starlette 1.10.0 and only concerns
the test client that the tests use. It does not affect the API. The pins are kept as they are.
