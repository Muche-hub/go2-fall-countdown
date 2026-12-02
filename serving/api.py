"""The Go2 fall countdown predictor (lstm21) as a web API (FastAPI).

Run from the repo root:
    PYTHONPATH=src:mujoco .venv/bin/python -m uvicorn serving.api:app --host 127.0.0.1 --port 8000

The API takes sensor data only, never labels such as the fall time. Every fact below has its
source in CLAUDE.md.
"""
import hashlib
import os

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from go2countdown import data, output

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "lstm21.npz")
MODEL = output.load_model(MODEL_PATH)  # loaded once, when the server starts; runs the self-check
if data.SIGNALS != MODEL.signals or data.WINDOW_STEPS != MODEL.win:
    raise RuntimeError(f"{MODEL_PATH} does not match the input checks in go2countdown/data.py")
with open(MODEL_PATH, "rb") as f:
    MD5 = hashlib.md5(f.read()).hexdigest()

# a window request holds the 100-step window plus 4 earlier steps, so that the last 5 chances
# (HOLD) can be computed for an alarm that was off
MAX_WINDOW_STEPS = MODEL.win + MODEL.hold - 1
MAX_ERRORS_SHOWN = 5
GROUP_NAMES = ", ".join(name for name, _ in data.GROUPS)

CARD = {
    "model": MODEL.name,
    "md5": MD5,
    "signals": MODEL.signals,
    "rate_hz": data.RATE_HZ,
    "window_steps": MODEL.win,
    "max_window_steps": MAX_WINDOW_STEPS,
    "boxes": {"count": MODEL.n_box, "width_s": output.BOX_S,
              "meaning": "chances[k] = chance of falling within (k + 1) x 0.1 s"},
    "alarms": {
        "caution": {"chance": "within 3 s", "threshold": MODEL.caution_thr},
        "imminent": {"chance": "within 1 s", "threshold": MODEL.imminent_thr},
        "hold_steps": MODEL.hold,
        "off_factor": MODEL.hyst,
        "rule": "on after hold_steps steps in a row at or above the threshold; "
                "off when the chance drops below off_factor x threshold",
    },
    "units": {"gyro": "rad/s, trunk frame", "acc": "m/s^2, including gravity (about +9.8 on z standing)",
              "proj_grav": "unit gravity direction in the trunk frame (about (0, 0, -1) standing)",
              "joint_pos": "absolute joint angles in rad"},
    "joint_order": ["FL_hip", "FR_hip", "RL_hip", "RR_hip", "FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh",
                    "FL_calf", "FR_calf", "RL_calf", "RR_calf"],
    "window_protocol": (f"send the last {MAX_WINDOW_STEPS} steps (fewer only from the start of a run, never fewer "
                        f"than {MODEL.win}) with caution_on and imminent_on from the previous response "
                        "(false for the first call)"),
    "test_results": {
        "source": "locked test set, 2,816 Isaac episodes, simulation only "
                  "(serving/numbers/lstm21_s0/report_test.txt section 6)",
        "caution": {"fallers_warned_%": 100.0, "warned_at_least_0.5s_%": 90.8, "warned_at_least_1s_%": 68.4,
                    "median_warning_s": 1.62, "healthy_runs_alarmed_%": 12.0,
                    "false_alarms_per_healthy_hour": 29.4, "faulty_survivors_alarmed_%": 93.3},
        "imminent": {"fallers_warned_%": 91.3, "warned_at_least_0.5s_%": 34.7, "warned_at_least_1s_%": 14.2,
                     "median_warning_s": 0.38, "healthy_runs_alarmed_%": 0.0,
                     "false_alarms_per_healthy_hour": 0.0, "faulty_survivors_alarmed_%": 19.7},
        "countdown": {"mean_error_s": 0.627,
                      "fall_0.5_to_1.0s_ahead_said_not_likely_%": 53.3},
    },
    "notes": [
        "simulation, plus one exploratory real-robot shadow session that checks false alarms only "
        "(docs/REAL_ROBOT_SHADOW_RESULT.md)",
        "this model was trained after the locked test set was first opened",
        "the countdown is rough; the chances and the alarms are the main output",
        "the API takes sensor data only, no labels such as the fall time",
    ],
}

app = FastAPI(title="Go2 fall countdown predictor")


@app.exception_handler(RequestValidationError)
def short_validation_error(request, exc):
    """Pydantic's errors as one short string, HTTP 422.

    FastAPI's default answer repeats the whole request body in every error, which is megabytes
    for a long run. Here each error is one line like 'body.gyro.3.0: Input should be a valid
    number', and only the first 5 are listed. An unknown field gets a message that lists the groups.
    """
    errors = exc.errors()
    lines = []
    for e in errors[:MAX_ERRORS_SHOWN]:
        loc = ".".join(str(p) for p in e["loc"])
        if e["type"] == "extra_forbidden":
            lines.append(f"{loc}: unknown field; the sensor groups are {GROUP_NAMES}")
        else:
            lines.append(f"{loc}: {e['msg']}")
    if len(errors) > MAX_ERRORS_SHOWN:
        lines.append(f"and {len(errors) - MAX_ERRORS_SHOWN} more")
    return JSONResponse(status_code=422, content={"detail": "; ".join(lines)})


class SensorData(BaseModel):
    """Raw sensor rows in time order, one row per step. Units and joint order: GET /model."""
    model_config = ConfigDict(extra="forbid")
    rate_hz: float
    gyro: list[list[float]]
    acc: list[list[float]]
    proj_grav: list[list[float]]
    joint_pos: list[list[float]]


class WindowData(SensorData):
    """The last steps of a run, plus both alarm flags returned by the previous call."""
    caution_on: bool = False
    imminent_on: bool = False


def checked_inputs(body, min_steps, max_steps):
    """The (n, 21) input array of a request. A bad request gets HTTP 422 with the reason."""
    groups = {name: getattr(body, name) for name, _ in data.GROUPS}
    try:
        return data.check_inputs(groups, body.rate_hz, min_steps, max_steps)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL.name}


@app.get("/model")
def model_card():
    return CARD


@app.post("/predict/run")
def predict_run(body: SensorData):
    """Status, chances, countdown and both alarm flags at every step of a run (1 to 15,000 steps),
    and a summary. The first 99 steps are 'warm', with null chances and countdown."""
    x = checked_inputs(body, 1, data.MAX_RUN_STEPS)
    C, alarms = output.predict(MODEL, x)
    return {
        "steps": output.per_step(C, alarms),
        "summary": output.summary(alarms),
        "warnings": data.input_warnings(x),
    }


@app.post("/predict/window")
def predict_window(body: WindowData):
    """Outputs at the last step sent, with the 30 chances and both alarm flags for the next call."""
    x = checked_inputs(body, data.WINDOW_STEPS, MAX_WINDOW_STEPS)
    out = output.window_step(MODEL, x, body.caution_on, body.imminent_on)
    out["warnings"] = data.input_warnings(x)
    return out
