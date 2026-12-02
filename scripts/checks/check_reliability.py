"""Reliability checks: expected vs observed (batch B, rubric criterion 11).

Runs scenarios R1 and R3 to R14 in-process (FastAPI TestClient on serving/api.py, no Docker) and prints, for each:
the input, the expected behaviour (written on 30 Nov 2026, before this script existed, and printed unchanged), what
was observed, and one result:
  PASS      matches the expectation;
  DIFFERS   does not match (recorded; not a failure of this script);
  MEASURED  the expectation was "to be measured";
  CITED     shown by another check, cited here (R2, R15, R16).

Run from the repo root (about 1 to 2 minutes):
    .venv/bin/python scripts/checks/check_reliability.py [--write]
--write also writes the report to serving/reliability.txt.

The model is used only through the API and go2countdown.output (CLAUDE.md, rule 6). R13 uses the training code's
own drop function, train/data.py corrupt, unchanged.
"""
import argparse
import csv
import datetime
import importlib
import json
import os
import platform
import re
import subprocess
import sys
import textwrap
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT, os.path.join(ROOT, "mujoco")]  # not installed packages
from fastapi.testclient import TestClient  # noqa: E402

import serving.api  # noqa: E402
from go2countdown import data, output  # noqa: E402
from serving.api import app  # noqa: E402
from train.data import corrupt  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")
MODEL_PATH = os.path.join(ROOT, "models", "lstm21.npz")
OUT = os.path.join(ROOT, "serving", "reliability.txt")
WIDTH = 116  # report line width

STANDING = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])  # tests/test_api.py:18
JOINTS = slice(9, 21)    # joint_pos columns of the 21-value array (go2countdown/data.py)
PROJ_GRAV = data.PROJ_GRAV
# FL <-> FR for hip, thigh and calf; joint order FL, FR, RL, RR per joint type (GET /model, joint_order)
FRONT_LEGS_SWAPPED = [1, 0, 2, 3, 5, 4, 6, 7, 9, 8, 10, 11]
SPAN = serving.api.MAX_WINDOW_STEPS  # 104: a window request holds the last 104 steps
FIRST = serving.api.MODEL.win - 1    # 99: the first step with a prediction
LEVELS = ("caution", "imminent")
UNITS = {"gyro": "rad/s", "acc": "m/s^2", "proj_grav": "(unit vector)", "joint_pos": "rad"}  # GET /model, units
NO_FLAGS = {"caution_on": False, "imminent_on": False}

# The table of the batch B task file (30 Nov 2026, kept outside the repository), copied exactly: (scenario, expected).
EXPECTED = {
    "R1": ("All 30 runs through `/predict/run`",
           "First CAUTION and IMMINENT times equal `tests/data/runs.csv` for 30 of 30 runs"),
    "R2": ("Window protocol, step by step, all 30 runs",
           "Already proved by `tests/test_window.py` (21,334 calls). Cite it; do not rerun it in the script"),
    "R3": ("`rate_hz` 25",
           "422, \"rate_hz must be 50\""),
    "R4": ("Extra field `joint_vel`",
           "422, lists the 4 sensor groups"),
    "R5": ("A label field `fall_time_s`",
           "422 (the API is label-free)"),
    "R6": ("One NaN sample, sent as is",
           "422 that names the step"),
    "R7": ("Joint angles sent as offsets from the standing pose",
           "200 with the calf warning; chances change a lot (measure how much on all 30 runs)"),
    "R8": ("`proj_grav` in m/s^2",
           "200 with the proj_grav warning; measure the change in chances"),
    "R9": ("Front-left and front-right legs swapped (hip, thigh and calf)",
           "200 and no warning: this cannot be detected. Measure how many first-alarm times change across the 30 "
           "runs"),
    "R10": ("Live stream, one sample missing, and the client sends it as NaN",
            "Every window that contains it is refused: 104 calls in a row, 2.08 s with no prediction. Placed 1.0 s "
            "and 2.0 s before each of the 10 falls, a warning that would first switch on inside the blackout "
            "arrives only after the fall. Count the CAUTION and IMMINENT warnings lost"),
    "R11": ("Same position, but the client holds the last value instead (as in training: `train/data.py` line 79, "
            "`drop`, last value held)",
            "No refusal. A single held sample changes the chances by less than 0.01 and no first-alarm time"),
    "R12": ("Gaps of 5, 25 and 50 steps (0.1, 0.5 and 1.0 s) held, ending at the fall for falls and in the middle "
            "of the run for the others",
            "Unknown, to be measured. This finds the longest gap that hold-last-value covers without changing any "
            "alarm. Report, per gap length: first-alarm times changed, warnings lost before a fall, and new false "
            "alarms on healthy runs and faulty survivors"),
    "R13": ("Random drops of 5 % of samples, last value held, all 30 runs, seed 0 (the rate used in training)",
            "First-alarm times change in few runs; measure how many, and by how much"),
    "R14": ("The API restarts in the middle of a run: the window protocol for m00162 runs on one app instance up "
            "to the middle, then on a newly created one",
            "Identical outputs at every step to a single instance, because the client keeps the flags and the API "
            "keeps no state"),
    "R15": ("The API is down while the page is used",
            "The page shows \"API not reachable\". Already proved by `scripts/checks/check_page.py --api-down`; "
            "cite it"),
    "R16": ("Repeated use over HTTP",
            "2,000 timed calls with none failed (`serving/latency.txt`). Cite it"),
}

# Rakan'smeaning of two vague words, set on 30 Nov 2026 before the first run of this script
A_LOT = 0.1         # R7: median over the 30 runs of the largest change of the 3 s chance above this
FEW_RUNS = 5        # R13: at most this many runs with a first-alarm time that moves by more than MOVE_S
MOVE_S = 0.1        # R13: 5 steps, the alarm's hold time


# ---------- inputs and calls ----------

def csv_time(value):
    return None if value == "" else float(value)


def load_runs():
    """The 30 fixture runs, in runs.csv order: name, csv row, fall time, and the (n, 21) inputs that are sent.
    Fall runs are cut at the fall (the steps with t < fall_time), as runs.csv was scored."""
    with open(os.path.join(DATA, "runs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    runs = []
    for row in rows:
        groups, t = data.load_run(os.path.join(DATA, row["file"]))
        x = data.stack_inputs(groups)
        fall = float(row["fall_time"]) if row["fell"] == "1" else None
        n = int((t < fall).sum()) if fall is not None else len(t)
        runs.append({"name": row["file"][:-4], "row": row, "fall": fall, "x": x[:n]})
    return runs


def body_of(x):
    """Request body from an (n, 21) array: the 4 sensor groups and rate_hz."""
    body, start = {}, 0
    for name, width in data.GROUPS:
        body[name] = x[:, start:start + width].tolist()
        start += width
    body["rate_hz"] = data.RATE_HZ
    return body


def post(client, endpoint, body):
    """POST with Python's json.dumps, which writes NaN; httpx refuses NaN with json= (tests/test_api.py)."""
    r = client.post(endpoint, content=json.dumps(body), headers={"content-type": "application/json"})
    return r.status_code, r.json()


def predict_variants(client, runs, change):
    """POST /predict/run for every run with its inputs changed by change(x). Returns {name: (status code, answer)}."""
    return {run["name"]: post(client, "/predict/run", body_of(change(run["x"].copy()))) for run in runs}


# ---------- comparing answers ----------

def chance_array(answer, key):
    return np.array([np.nan if v is None else v for v in answer["steps"][key]], dtype=float)


def largest_change(a, b, key):
    """Largest absolute change of one chance (chance_1s or chance_3s) between two answers for the same run."""
    diff = np.abs(chance_array(a, key) - chance_array(b, key))
    return float(np.nanmax(diff)) if not np.isnan(diff).all() else 0.0


def first_time(answer, level):
    return answer["summary"][f"first_{level}_s"]


def moved(before, after, by=0.0):
    """True if a first-alarm time moved by more than `by` s, or the alarm appeared or disappeared."""
    if before is None or after is None:
        return before != after
    return abs(after - before) > by + 1e-9


def fmt_time(seconds):
    return "none" if seconds is None else f"{seconds:.2f} s"


def shift_text(name, level, before, after):
    text = f"{name} {level.upper()} {fmt_time(before)} -> {fmt_time(after)}"
    if before is not None and after is not None:
        text += f" ({after - before:+.2f} s)"
    return text


def first_time_shifts(runs, clean, answers):
    """Every first-alarm time that changed: list of (run name, level, before, after)."""
    shifts = []
    for run in runs:
        a = answers[run["name"]][1]
        for level in LEVELS:
            before, after = first_time(clean[run["name"]], level), first_time(a, level)
            if moved(before, after):
                shifts.append((run["name"], level, before, after))
    return shifts


def warning_before_fall(answer, level, fall, upto=None):
    """Warning time of one alarm (output.warning_time: on within the last 3 s), using the steps before `upto`."""
    on = np.array(answer["steps"][f"{level}_on"][:upto], dtype=bool)
    return output.warning_time(on, fall)


def change_lines(runs, clean, answers):
    """Observed lines shared by R7, R8 and R9: chance changes and first-alarm times changed."""
    ok = [run for run in runs if answers[run["name"]][0] == 200]
    lines = []
    for key, label in (("chance_3s", "3 s"), ("chance_1s", "1 s")):
        per_run = [largest_change(clean[run["name"]], answers[run["name"]][1], key) for run in ok]
        lines.append(f"Largest change of the {label} chance in a run: median over the {len(ok)} runs "
                     f"{np.median(per_run):.3f}, smallest {min(per_run):.3f}, largest {max(per_run):.3f}.")
    shifts = first_time_shifts(ok, clean, answers)
    affected = len({s[0] for s in shifts})
    lines.append(f"First-alarm times changed: {len(shifts)} of {2 * len(ok)} ({len(ok)} runs x 2 alarms), "
                 f"in {affected} runs.")
    if shifts:
        lines.append("Changed: " + "; ".join(shift_text(*s) for s in shifts) + ".")
    return lines, shifts


# ---------- the scenarios ----------

def r1_reference(runs, clean_codes, clean):
    matched, wrong = 0, []
    for run in runs:
        want = (csv_time(run["row"]["first_caution"]), csv_time(run["row"]["first_imminent"]))
        got = (first_time(clean[run["name"]], "caution"), first_time(clean[run["name"]], "imminent"))
        if clean_codes[run["name"]] == 200 and got == want:
            matched += 1
        else:
            wrong.append(f"{run['name']}: answered {clean_codes[run['name']]}, {got}; runs.csv {want}")
    n_caution = sum(first_time(clean[r["name"]], "caution") is not None for r in runs)
    n_imminent = sum(first_time(clean[r["name"]], "imminent") is not None for r in runs)
    observed = [f"{sum(c == 200 for c in clean_codes.values())} of {len(runs)} runs answered 200. "
                f"{matched} of {len(runs)} runs: first CAUTION and first IMMINENT time both equal runs.csv "
                f"(CAUTION in {n_caution} runs, IMMINENT in {n_imminent})."] + wrong
    return {"input": f"the {len(runs)} runs in tests/data (falls up to the fall), POST /predict/run",
            "observed": observed, "result": "PASS" if matched == len(runs) else "DIFFERS"}


def r2_window_protocol():
    with open(os.path.join(ROOT, "tests", "test_window.py")) as f:
        calls = re.search(r"assert calls == (\d+)", f.read()).group(1)
    return {"input": "none (cited)",
            "observed": [f"tests/test_window.py::test_window_step_by_step_matches_run asserts calls == {calls}: "
                         "output.window_step called at every step from 99 on, in all 30 runs, with the flags it "
                         "returned the step before, gives the run's alarm states and status at every step. It is "
                         "part of the pytest suite; not rerun here."],
            "result": "CITED"}


def rejected(client, body, label):
    code, answer = post(client, "/predict/run", body)
    return code, answer.get("detail", ""), f"{label}: answered {code}: {answer.get('detail', '')}"


def r3_rate(client, m00162):
    body = {**body_of(m00162["x"]), "rate_hz": 25}
    code, detail, line = rejected(client, body, "rate_hz 25")
    ok = code == 422 and "rate_hz must be 50" in detail
    return {"input": f"m00162 ({len(m00162['x'])} steps, up to the fall) with rate_hz 25, POST /predict/run",
            "observed": [line], "result": "PASS" if ok else "DIFFERS"}


def r4_joint_vel(client, m00162):
    n = len(m00162["x"])
    body = {**body_of(m00162["x"]), "joint_vel": [[0.0] * 12 for _ in range(n)]}
    code, detail, line = rejected(client, body, "joint_vel added")
    ok = code == 422 and all(name in detail for name, _ in data.GROUPS)
    return {"input": f"m00162 ({n} steps) plus a joint_vel field ({n} x 12 zeros), POST /predict/run",
            "observed": [line], "result": "PASS" if ok else "DIFFERS"}


def r5_fall_time(client, m00162):
    body = {**body_of(m00162["x"]), "fall_time_s": 11.4}
    code, _, line = rejected(client, body, "fall_time_s added")
    return {"input": f"m00162 ({len(m00162['x'])} steps) plus fall_time_s 11.4, POST /predict/run",
            "observed": [line], "result": "PASS" if code == 422 else "DIFFERS"}


def r6_nan(client, m00162):
    x = m00162["x"].copy()
    x[500] = np.nan
    code, detail, line = rejected(client, body_of(x), "NaN at step 500")
    ok = code == 422 and "at step 500" in detail
    return {"input": f"m00162 ({len(x)} steps), all 21 values of step 500 set to NaN, POST /predict/run",
            "observed": [line], "result": "PASS" if ok else "DIFFERS"}


def r7_joint_offsets(client, runs, clean):
    def change(x):
        x[:, JOINTS] -= STANDING
        return x
    answers = predict_variants(client, runs, change)
    warned = sum(code == 200 and any("calf angle" in w for w in a["warnings"]) for code, a in answers.values())
    lines, _ = change_lines(runs, clean, answers)
    per_run = [largest_change(clean[r["name"]], answers[r["name"]][1], "chance_3s")
               for r in runs if answers[r["name"]][0] == 200]
    ok = warned == len(runs) and np.median(per_run) > A_LOT
    return {"input": "the 30 runs with joint_pos minus the standing pose (STANDING, tests/test_api.py:18, from "
                     "mujoco/go2_mj.py:26), POST /predict/run",
            "judged": f"\"a lot\" = the median over the 30 runs of the largest change of the 3 s chance is above "
                      f"{A_LOT} (set on 30 Nov 2026, before the first run).",
            "observed": [f"{warned} of {len(runs)} runs answered 200 with the calf warning."] + lines,
            "result": "PASS" if ok else "DIFFERS"}


def r8_proj_grav(client, runs, clean):
    def change(x):
        x[:, PROJ_GRAV] *= 9.81
        return x
    answers = predict_variants(client, runs, change)
    warned = sum(code == 200 and any("proj_grav length" in w for w in a["warnings"])
                 for code, a in answers.values())
    lines, _ = change_lines(runs, clean, answers)
    return {"input": "the 30 runs with proj_grav multiplied by 9.81, POST /predict/run",
            "observed": [f"{warned} of {len(runs)} runs answered 200 with the proj_grav warning."] + lines,
            "result": "PASS" if warned == len(runs) else "DIFFERS"}


def r9_legs_swapped(client, runs, clean):
    def change(x):
        x[:, JOINTS] = x[:, JOINTS][:, FRONT_LEGS_SWAPPED]
        return x
    answers = predict_variants(client, runs, change)
    silent = sum(code == 200 and a["warnings"] == [] for code, a in answers.values())
    lines, _ = change_lines(runs, clean, answers)
    return {"input": "the 30 runs with the front-left and front-right hip, thigh and calf columns of joint_pos "
                     "swapped, POST /predict/run",
            "observed": [f"{silent} of {len(runs)} runs answered 200 with no warning."] + lines,
            "note": r9_follow_up(runs),
            "result": "PASS" if silent == len(runs) else "DIFFERS"}


def window_means(d):
    """Mean of d over every window of 100 steps (one value per window, from the window ending at step 99 on)."""
    w = data.WINDOW_STEPS
    c = np.cumsum(np.r_[0.0, d])
    return (c[w:] - c[:-w]) / w


def r9_follow_up(runs):
    """Rakan'scheck after the first run: could a sign test on the hip angles find a front-leg swap?"""
    front, rear, standing = [], [], 0
    for run in runs:
        hips = run["x"][:, JOINTS][:, :4].astype(float)  # FL, FR, RL, RR hip, as sent (falls up to the fall)
        front.append(window_means(hips[:, 0] - hips[:, 1]).min())
        rear.append(window_means(hips[:, 2] - hips[:, 3]).min())
        standing += bool(np.allclose(hips[0], STANDING[:4], atol=1e-6, rtol=0))
    return ("Follow-up, added 30 Nov 2026 after the first run: Rakan checked whether the swap can be seen in the mean "
            f"FL_hip - FR_hip angle. Over every {data.WINDOW_STEPS}-step window of the {len(runs)} correct runs "
            f"(falls up to the fall), the front mean drops below 0 in {sum(m < 0 for m in front)} of {len(runs)} "
            f"runs (lowest {min(front):+.3f} rad); the rear mean (RL_hip - RR_hip) drops below 0 in "
            f"{sum(m < 0 for m in rear)} runs (lowest {min(rear):+.3f} rad). So a sign test while walking would also "
            "warn on correct data. At step 0 the hips equal the standing pose (+0.1, -0.1, +0.1, -0.1 rad) within "
            f"1e-6 in {standing} of {len(runs)} runs.")


def placements(runs):
    """(run, s, seconds): the sample 1.0 s and 2.0 s before each fall, as a step index."""
    out = []
    for run in runs:
        if run["fall"] is not None:
            for seconds in (1.0, 2.0):
                out.append((run, len(run["x"]) - round(seconds / output.DT), seconds))
    return out


def r10_nan_blackout(runs, clean):
    places = placements(runs)
    past_fall = sum(s + SPAN - 1 >= len(run["x"]) for run, s, _ in places)
    lines = [f"{len(places)} placements (10 falls x 2). With the NaN at step s, the windows at steps s to s + 103 "
             f"hold it and are refused, so the client sees alarm states only up to step s - 1. The blackout lasts "
             f"past the fall in {past_fall} of {len(places)} placements."]
    for seconds in (1.0, 2.0):
        for level in LEVELS:
            warned, lost, names = 0, 0, []
            for run, s, sec in places:
                if sec != seconds:
                    continue
                answer = clean[run["name"]]
                if warning_before_fall(answer, level, run["fall"]) is not None:
                    warned += 1
                    if warning_before_fall(answer, level, run["fall"], upto=s) is None:
                        lost += 1
                        names.append(run["name"])
            lines.append(f"NaN {seconds:.1f} s before the fall, {level.upper()}: {warned} of 10 falls warned without "
                         f"the NaN; {lost} of those warnings lost" + (f" ({', '.join(names)})." if names else "."))
    return {"input": "the 10 falls (up to the fall); one sample (all 21 values) missing and sent as NaN at 1.0 s and "
                     "at 2.0 s before the fall",
            "observed": lines,
            "note": "Computed from the clean /predict/run outputs, not with a window call per step. "
                    "tests/test_reliability.py::test_nan_sample_refused_for_104_window_calls proves on m00162 that "
                    "the window protocol refuses exactly the 104 calls whose window holds the NaN and answers again "
                    "after them; tests/test_window.py proves that the window protocol gives the run's alarm states. "
                    "A warning = the alarm on within the last 3 s before the fall (output.warning_time).",
            "result": "PASS" if past_fall == len(places) else "DIFFERS"}


def r11_held_sample(client, runs, clean):
    places = placements(runs)
    answered, largest, where, shifts = 0, 0.0, "", []
    biggest = None  # (run, s, seconds, key, answer) of the largest chance change, for the follow-up note
    state_diffs = {level: [] for level in LEVELS}  # (run name, seconds, steps with a different alarm state)
    warnings_changed = 0
    for run, s, seconds in places:
        x = run["x"].copy()
        x[s] = x[s - 1]
        code, answer = post(client, "/predict/run", body_of(x))
        if code != 200:
            continue
        answered += 1
        for key in ("chance_1s", "chance_3s"):
            change = largest_change(clean[run["name"]], answer, key)
            if change > largest:
                largest, where = change, f"{run['name']}, {key}, sample {seconds:.1f} s before the fall"
                biggest = (run, s, seconds, key, answer)
        for level in LEVELS:
            before, after = first_time(clean[run["name"]], level), first_time(answer, level)
            if moved(before, after):
                shifts.append(shift_text(run["name"], level, before, after))
            clean_on, held_on = clean[run["name"]]["steps"][f"{level}_on"], answer["steps"][f"{level}_on"]
            n_diff = sum(a != b for a, b in zip(clean_on, held_on))
            if n_diff:
                state_diffs[level].append((run["name"], seconds, n_diff))
            if warning_before_fall(clean[run["name"]], level, run["fall"]) != \
                    warning_before_fall(answer, level, run["fall"]):
                warnings_changed += 1
    ok = answered == len(places) and largest < 0.01 and not shifts
    observed = [f"{answered} of {len(places)} placements answered 200.",
                f"Largest change of the 1 s or 3 s chance: {largest:.5f} ({where}).",
                f"First-alarm times changed: {len(shifts)}" + (": " + "; ".join(shifts) + "." if shifts else ".")]
    return {"input": "the same 20 placements; the client sends the sample before instead (all 21 values held), "
                     "POST /predict/run",
            "observed": observed,
            "note": r11_follow_up(answered, state_diffs, warnings_changed, biggest, clean),
            "result": "PASS" if ok else "DIFFERS"}


def r11_follow_up(n_places, state_diffs, warnings_changed, biggest, clean):
    """Rakan'scheck after the first run: the alarm states step by step, and what is behind the largest change."""
    parts = []
    for level in LEVELS:
        diffs = state_diffs[level]
        if not diffs:
            parts.append(f"{level.upper()} differed in 0 placements")
            continue
        counts = [n for _, _, n in diffs]
        span = f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}"
        each = "; ".join(f"{name} {seconds:.1f} s: {n} step{'s' if n > 1 else ''}" for name, seconds, n in diffs)
        parts.append(f"{level.upper()} differed at {span} steps in {len(diffs)} placements ({each})")
    text = ("Follow-up, added 30 Nov 2026 after the first run: the alarm states of the placements compared step by "
            "step with the clean runs. " + "; ".join(parts) + f". Warnings before the fall changed: "
            f"{warnings_changed} of {2 * n_places} ({n_places} placements x 2 alarms).")
    if biggest is None:
        return text
    run, s, seconds, key, answer = biggest
    c, h = chance_array(clean[run["name"]], key), chance_array(answer, key)
    k = int(np.nanargmax(np.abs(h - c)))
    jump = np.abs(run["x"][s].astype(float) - run["x"][s - 1])  # what the held sample hides
    j = int(np.argmax(jump))
    signal = data.SIGNALS[j]
    unit = next(u for prefix, u in UNITS.items() if signal.startswith(prefix))
    return (text + f" The largest chance change ({run['name']}, sample {seconds:.1f} s before the fall) is in the "
            f"{'3 s' if key == 'chance_3s' else '1 s'} chance at step {k} (the held step is {s}): {c[k]:.3f} "
            f"without the held sample, {h[k]:.3f} with it. The held sample hides a jump of {jump[j]:.2f} {unit} in "
            f"{signal}, the largest change of the 21 values between step {s - 1} and step {s}.")


def r12_gaps(client, runs, clean):
    lines, no_change, no_state_change = [], [], []
    for gap in (5, 25, 50):
        answers = {}
        for run in runs:
            x = run["x"].copy()
            n = len(x)
            start = n - gap if run["fall"] is not None else n // 2 - gap // 2
            x[start:start + gap] = x[start - 1]
            answers[run["name"]] = post(client, "/predict/run", body_of(x))
        ok = [run for run in runs if answers[run["name"]][0] == 200]
        shifts = first_time_shifts(ok, clean, answers)
        largest_shift = max((abs(a - b) for _, _, b, a in shifts if a is not None and b is not None), default=0.0)
        falls = [r for r in ok if r["fall"] is not None]
        others = [r for r in ok if r["fall"] is None]
        lost, new_runs, extra = {}, {}, {}
        for level in LEVELS:
            lost[level] = [r["name"] for r in falls
                           if warning_before_fall(clean[r["name"]], level, r["fall"]) is not None
                           and warning_before_fall(answers[r["name"]][1], level, r["fall"]) is None]
            new_runs[level] = [r["name"] for r in others if first_time(clean[r["name"]], level) is None
                               and first_time(answers[r["name"]][1], level) is not None]
            extra[level] = sum(max(0, answers[r["name"]][1]["summary"][f"{level}_events"]
                                   - clean[r["name"]]["summary"][f"{level}_events"]) for r in others)
        state_changed = [r["name"] for r in ok
                         if any(answers[r["name"]][1]["steps"][f"{lv}_on"] != clean[r["name"]]["steps"][f"{lv}_on"]
                                for lv in LEVELS)]
        answered = len(ok)
        lines.append(
            f"Gap {gap} steps ({gap * output.DT:.1f} s): {answered} of {len(runs)} answered 200. First-alarm times "
            f"changed: {len(shifts)} of 60, largest shift {largest_shift:.2f} s"
            + (" (" + "; ".join(shift_text(*s) for s in shifts) + ")" if shifts else "") + ". "
            f"Warnings lost before a fall (of 10): "
            + ", ".join(f"{level.upper()} {len(lost[level])}" + (f" ({', '.join(lost[level])})" if lost[level] else "")
                        for level in LEVELS)
            + ". New false alarms on the 20 runs that did not fall: runs newly alarmed CAUTION "
            f"{len(new_runs['caution'])}, IMMINENT {len(new_runs['imminent'])}; extra switch-ons CAUTION "
            f"{extra['caution']}, IMMINENT {extra['imminent']}. Runs with any alarm state changed at any step: "
            f"{len(state_changed)}" + (f" ({', '.join(state_changed)})." if state_changed else "."))
        if not shifts and not lost["caution"] and not lost["imminent"] and not any(new_runs.values()) \
                and not any(extra.values()):
            no_change.append(gap)
        if not state_changed:
            no_state_change.append(gap)
    lines.append(f"Longest gap with no first-alarm time changed, no warning lost and no new false alarm: "
                 f"{str(max(no_change)) + ' steps' if no_change else 'none of the three gap lengths'}. Longest gap "
                 f"with no alarm state changed at any step of any run: "
                 f"{str(max(no_state_change)) + ' steps' if no_state_change else 'none of the three gap lengths'}.")
    return {"input": "the 30 runs; each step of the gap holds the last value before it. Falls (up to the fall): "
                     "the gap is the last steps before the fall. Other runs: the gap is centred on the middle step",
            "observed": lines,
            "note": "Computed from /predict/run outputs, not with a window call per step (held values are valid "
                    "inputs, so nothing is refused; tests/test_window.py proves that the window protocol gives the "
                    "run's alarm states). A warning = the alarm on within the last 3 s before the fall.",
            "result": "MEASURED"}


def r13_random_drops(client, runs, clean, signals):
    starts = np.cumsum([0] + [len(run["x"]) for run in runs])
    held = corrupt(np.concatenate([run["x"] for run in runs]), starts, signals, {"drop": 0.05}, seed=0)
    answers, n_held = {}, []
    for i, run in enumerate(runs):
        x = held[starts[i]:starts[i + 1]]
        n_held.append(int((x != run["x"]).any(axis=1).sum()))
        answers[run["name"]] = post(client, "/predict/run", body_of(x))
    ok = [run for run in runs if answers[run["name"]][0] == 200]
    answered = len(ok)
    shifts = first_time_shifts(ok, clean, answers)
    big = sorted({name for name, _, before, after in shifts if moved(before, after, by=MOVE_S)})
    largest = max((abs(a - b) for _, _, b, a in shifts if a is not None and b is not None), default=0.0)
    observed = [f"Samples held: {sum(n_held)} of {int(starts[-1])} ({100 * sum(n_held) / starts[-1]:.1f} %), "
                f"{min(n_held)} to {max(n_held)} per run. {answered} of {len(runs)} runs answered 200.",
                f"First-alarm times changed: {len(shifts)} of 60, in {len({s[0] for s in shifts})} runs; "
                f"largest shift {largest:.2f} s.",
                "Every change: " + ("; ".join(shift_text(*s) for s in shifts) if shifts else "none") + ".",
                f"Runs with a first CAUTION or IMMINENT time moved by more than {MOVE_S} s, or appearing or "
                f"disappearing: {len(big)}" + (f" ({', '.join(big)})." if big else ".")]
    return {"input": "the 30 runs (falls up to the fall), stacked in runs.csv order; train/data.py corrupt with "
                     "{'drop': 0.05} and seed 0 (one generator through the runs, as in training), the model's own "
                     "signal names; POST /predict/run",
            "judged": f"\"few\" = at most {FEW_RUNS} of the 30 runs have a first CAUTION or IMMINENT time that moves "
                      f"by more than {MOVE_S} s (5 steps, the alarm's hold time); an alarm that appears or "
                      "disappears counts as a move (set on 30 Nov 2026, before the first run).",
            "observed": observed, "result": "PASS" if len(big) <= FEW_RUNS else "DIFFERS"}


def window_protocol(client, run_rows, steps, flags):
    """Window calls at the given steps, each with the flags of the answer before. Returns {step: (code, answer)}."""
    answers = {}
    for k in steps:
        start = max(0, k - SPAN + 1)
        body = {**{g: rows[start:k + 1] for g, rows in run_rows.items()}, "rate_hz": data.RATE_HZ, **flags}
        answers[k] = post(client, "/predict/window", body)
        if answers[k][0] == 200:
            flags = {"caution_on": answers[k][1]["caution_on"], "imminent_on": answers[k][1]["imminent_on"]}
    return answers


def r14_restart(client):
    groups, _ = data.load_run(os.path.join(DATA, "m00162.npz"))
    run_rows = {g: groups[g].tolist() for g, _ in data.GROUPS}
    n = len(run_rows["gyro"])
    middle = n // 2
    one_instance = window_protocol(client, run_rows, range(FIRST, n), NO_FLAGS)
    old_app, old_model = serving.api.app, serving.api.MODEL
    importlib.reload(serving.api)  # runs api.py again: loads the model, self-check, md5, new app, as a restart does
    new_objects = serving.api.app is not old_app and serving.api.MODEL is not old_model
    handed_over = {"caution_on": one_instance[middle - 1][1]["caution_on"],
                   "imminent_on": one_instance[middle - 1][1]["imminent_on"]}
    after = window_protocol(TestClient(serving.api.app), run_rows, range(middle, n), handed_over)
    answered = sum(code == 200 for code, _ in list(one_instance.values()) + list(after.values()))
    different = [k for k in after if after[k] != one_instance[k]]
    observed = [f"Instance A: {len(one_instance)} window calls (steps {FIRST} to {n - 1}). Restart: api.py loaded "
                f"again (model, self-check, new app); new app and model objects: {new_objects}. Instance B from step "
                f"{middle}, with the flags A returned at step {middle - 1}: {handed_over}.",
                f"{answered} of {len(one_instance) + len(after)} calls answered 200. Steps compared: {len(after)}; "
                f"steps with any output different (status, chances, countdown, flags, warnings): {len(different)}."]
    ok = new_objects and not different and answered == len(one_instance) + len(after)
    return {"input": f"m00162 (all {n} steps), window protocol with the flags fed back; on one instance, and with a "
                     f"restart before step {middle}",
            "observed": observed,
            "note": "The first half of the restart pass is the same calls on the same instance A, so it is not "
                    "repeated.",
            "result": "PASS" if ok else "DIFFERS"}


def r15_api_down():
    return {"input": "none (cited)",
            "observed": ["scripts/checks/check_page.py --api-down runs the page with API_URL pointing at a port where "
                         "nothing listens and asserts exactly one error starting with \"API not reachable at\" "
                         "(check_api_down, line 193). Passed on 23 Nov 2026 and in the rerun of 25 Nov 2026 "
                         "(CLAUDE.md, Page checks and review fix m8). Not rerun here: it needs Streamlit's AppTest."],
            "result": "CITED"}


def r16_repeated_use():
    with open(os.path.join(ROOT, "serving", "latency.txt")) as f:
        text = f.read()
    reports = text.count("Times in ms")
    timed = re.findall(r"then ([\d,]+) timed calls", text)
    http_rows = re.findall(r"^HTTP /predict/window\s+.*$", text, re.M)
    return {"input": "none (cited)",
            "observed": [f"serving/latency.txt holds {reports} reports, each {', '.join(sorted(set(timed)))} timed "
                         f"HTTP calls after 100 warm-up calls, one after another on one connection to the api "
                         f"container. scripts/measure_latency.py stops without writing a report on any answer but "
                         f"200 (http_call), so none of the {reports} x 2,100 calls failed. HTTP rows (median, p99, "
                         f"max, over 20 ms, over 1 s): " + " | ".join(" ".join(r.split()[2:]) for r in http_rows)
                         + "."],
            "result": "CITED"}


# ---------- report ----------

def field(label, text):
    """One labelled field, wrapped to the report width."""
    lines = textwrap.wrap(text, WIDTH - 13, break_long_words=False, break_on_hyphens=False) or [""]
    head = f"  {label + ':' if label else '':11s}"
    return [head + lines[0]] + [" " * 13 + line for line in lines[1:]]


def block(sid, info):
    scenario, expected = EXPECTED[sid]
    lines = textwrap.wrap(f"{sid}  {scenario}", WIDTH, subsequent_indent=" " * 5, break_long_words=False,
                          break_on_hyphens=False)
    lines += field("Input", info["input"])
    lines += field("Expected", expected)
    if "judged" in info:
        lines += field("Judged by", info["judged"])
    for i, text in enumerate(info["observed"]):
        lines += field("Observed" if i == 0 else "", text)
    if "note" in info:
        lines += field("Note", info["note"])
    lines += field("Result", info["result"])
    return lines + [""]


def git_line():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                           cwd=ROOT).stdout.strip()
    return f"Git commit: {commit}" + (" plus uncommitted changes" if dirty else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="also write the report to serving/reliability.txt")
    a = ap.parse_args()
    t0 = time.perf_counter()

    client = TestClient(app)
    card = client.get("/model").json()
    signals = [str(s) for s in np.load(MODEL_PATH)["signals"]]  # the names train/data.py corrupt looks up
    runs = load_runs()
    m00162 = next(run for run in runs if run["name"] == "m00162")
    clean_answers = {run["name"]: post(client, "/predict/run", body_of(run["x"])) for run in runs}
    clean_codes = {name: code for name, (code, _) in clean_answers.items()}
    clean = {name: answer for name, (_, answer) in clean_answers.items()}
    if any(code != 200 for code in clean_codes.values()):  # every other scenario compares against these answers
        sys.exit(f"A clean run was not answered with 200: {clean_codes}")

    results = {
        "R1": r1_reference(runs, clean_codes, clean),
        "R2": r2_window_protocol(),
        "R3": r3_rate(client, m00162),
        "R4": r4_joint_vel(client, m00162),
        "R5": r5_fall_time(client, m00162),
        "R6": r6_nan(client, m00162),
        "R7": r7_joint_offsets(client, runs, clean),
        "R8": r8_proj_grav(client, runs, clean),
        "R9": r9_legs_swapped(client, runs, clean),
        "R10": r10_nan_blackout(runs, clean),
        "R11": r11_held_sample(client, runs, clean),
        "R12": r12_gaps(client, runs, clean),
        "R13": r13_random_drops(client, runs, clean, signals),
        "R14": r14_restart(client),
        "R15": r15_api_down(),
        "R16": r16_repeated_use(),
    }

    lines = [
        f"Reliability checks: expected vs observed (model {card['model']})",
        f"Date: {datetime.datetime.now():%Y-%m-%d %H:%M}",
        git_line(),
        f"Model: models/lstm21.npz, md5 {card['md5']} (GET /model)",
        f"Python {platform.python_version()}, numpy {np.__version__}",
        "How: scripts/checks/check_reliability.py, in-process (FastAPI TestClient on serving/api.py, no Docker).",
        "",
    ]
    lines += textwrap.wrap(
        "The expected behaviour was written down on 30 Nov 2026, before this script existed, and is printed "
        "unchanged. PASS = matches the expectation; DIFFERS = does not match (recorded, not a failure of the "
        "script); MEASURED = the expectation was \"to be measured\"; CITED = shown by another check, cited here.",
        WIDTH, break_on_hyphens=False)
    lines += textwrap.wrap(
        "Runs: the 30 MuJoCo runs in tests/data. Fall runs are sent only up to the fall (the steps with "
        "t < fall_time), as runs.csv was scored; healthy runs and faulty survivors are sent whole. A sample is one "
        "step: all 21 values. A first-alarm time changes when it moves or the alarm appears or disappears.", WIDTH,
        break_on_hyphens=False)
    lines += ["", "=" * WIDTH, ""]
    for sid, info in results.items():
        lines += block(sid, info)
    counts = {r: sum(info["result"] == r for info in results.values())
              for r in ("PASS", "DIFFERS", "MEASURED", "CITED")}
    lines += ["=" * WIDTH, "Results: " + ", ".join(f"{r} {n}" for r, n in counts.items()),
              f"Run time: {time.perf_counter() - t0:.0f} s"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.write:
        with open(OUT, "w") as f:
            f.write(text)
        print(f"wrote {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
