"""Streamlit page for the Go2 fall countdown predictor.

Every prediction comes from the API over HTTP; the page never loads the model or computes chances.
From the serving code it imports only go2countdown.data (to read run files) and
go2countdown.output.warning_time (warning time before a fall, from the flags the API returns).

Run from the repo root, with the API running on port 8000:
    API_URL=http://127.0.0.1:8000 PYTHONPATH=src:mujoco .venv/bin/streamlit run ui/app.py
"""
import csv
import json
import math
import os
import urllib.error
import urllib.request
import zipfile

import numpy as np
import streamlit as st
from matplotlib.figure import Figure

from go2countdown import data, output

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(ROOT, "tests", "data")  # same place in the repo and in the image
TIMEOUT_S = 30
DT = output.DT

# colours and words of mujoco/demo_video.py (COL at line 54; card backgrounds and words at lines 316-318)
COL = {"safe": "#2e8b57", "caution": "#e09b2d", "imminent": "#d1495b", "warm": "#8a8f98",
       "ink": "#1f2328", "p1": "#d1495b", "p3": "#e09b2d"}
CARD_BG = {"safe": "#e7f4ec", "caution": "#fcf0dc", "imminent": "#fae3e6", "warm": "#f3f4f6"}
WORDS = {"safe": "SAFE", "caution": "CAUTION", "imminent": "IMMINENT FALL", "warm": "WARMING UP"}

# rows of the test-result table: key in the /model card -> label
RESULT_ROWS = [("fallers_warned_%", "falls warned", "%"),
               ("warned_at_least_0.5s_%", "warned at least 0.5 s ahead", "%"),
               ("warned_at_least_1s_%", "warned at least 1 s ahead", "%"),
               ("median_warning_s", "median warning", " s"),
               ("healthy_runs_alarmed_%", "healthy runs alarmed", "%"),
               ("false_alarms_per_healthy_hour", "false alarms per healthy hour", ""),
               ("faulty_survivors_alarmed_%", "faulty runs that stayed up, alarmed", "%")]


def call_api(path, body=None):
    """GET `path`, or POST `body` as JSON when it is given. Returns (HTTP status, JSON answer).

    Raises ConnectionError when the API cannot be reached.
    """
    payload = None if body is None else json.dumps(body).encode()
    # urllib sends a GET when data is None and a POST otherwise
    req = urllib.request.Request(API_URL + path, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:  # the API answered with an error status
        text = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(text)
        except ValueError:  # an answer that is not JSON, e.g. a plain-text 500
            return e.code, {"detail": text}
    except OSError as e:  # no answer: connection refused, unknown host, timeout
        raise ConnectionError(f"API not reachable at {API_URL} ({e})")


def call_or_stop(path, body=None):
    """call_api, but on a network error or an error status, show the reason and stop the page."""
    try:
        status, answer = call_api(path, body)
    except ConnectionError as e:
        st.error(str(e))
        st.stop()
    if status != 200:
        st.error(f"The API rejected the request to {path} (HTTP {status}): {answer.get('detail', answer)}")
        st.stop()
    return answer


def rate_of(t):
    """Sampling rate in Hz from the times in s; sent to the API, which rejects anything but 50 Hz."""
    if len(t) < 2:
        raise ValueError("'t' needs at least 2 steps to find the sampling rate")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("the times in 't' must increase")
    return round(1 / dt, 2)


def read_upload(file):
    """Read an uploaded run in the fixtures' format: t, x and signals, fall_time optional.

    Returns (groups, t, fall_time, has_fall_time, t_start), with t and fall_time counted from the file's first
    sample, and t_start the file's own first time. Raises ValueError with a clear reason.
    """
    # an .npz file is a zip archive; checked first because numpy's error for other files is unclear
    if not zipfile.is_zipfile(file):
        raise ValueError("it is not an .npz file")
    file.seek(0)
    with np.load(file, allow_pickle=False) as z:
        for name in ("t", "x", "signals"):
            if name not in z.files:
                raise ValueError(f"the file has no '{name}' array (needed: t, x and signals; fall_time optional)")
        if [str(s) for s in z["signals"]] != data.SIGNALS:
            raise ValueError("its signals are not the model's 21 signals "
                             "(gyro_x ... gyro_z, acc_x ... acc_z, proj_grav_x ... proj_grav_z, joint_pos_0 ... joint_pos_11)")
        has_fall_time = "fall_time" in z.files
        fall_time = float(z["fall_time"]) if has_fall_time else None
    file.seek(0)
    groups, t = data.load_run(file)
    rate_of(t)  # fails early on a broken time axis
    # the API and output.warning_time count time from the first sample, so a file whose time does not start
    # at 0 (for example a piece cut from a longer run) is moved to start at 0, together with its fall_time
    t_start = float(t[0])
    if t_start != 0:
        t = t - t_start
        if fall_time is not None:
            fall_time -= t_start
    return groups, t, fall_time, has_fall_time, t_start


def fixture_runs():
    """The 30 fixture runs, as the rows of runs.csv."""
    with open(os.path.join(RUNS_DIR, "runs.csv"), newline="") as f:
        return list(csv.DictReader(f))


def csv_time(value):
    """A time from runs.csv in s, or None when the cell is empty."""
    return None if value == "" else float(value)


def run_label(row):
    """For example 'm00162 · fell at 11.40 s · flat · push + slip + weak motor'."""
    if row["fell"] == "1":
        outcome = f"fell at {float(row['fall_time']):.2f} s"
    elif row["category"] == "healthy":
        outcome = "healthy"
    else:
        outcome = "faulty, stayed up"
    cause = "no fault" if row["cause"] == "none" else row["cause"].replace("+", " + ").replace("_", " ")
    return f"{row['file'].removesuffix('.npz')} · {outcome} · {row['terrain'].replace('_', ' ')} · {cause}"


def request_body(groups, rate_hz, start, stop):
    """JSON body with steps start to stop - 1 of the 4 sensor groups, and the rate."""
    body = {name: groups[name][start:stop].tolist() for name, _ in data.GROUPS}
    body["rate_hz"] = rate_hz
    return body


def segments(on):
    """(first step, last step) of each stretch of steps where `on` is True."""
    out = []
    start = None
    for k, value in enumerate(on):
        if value and start is None:
            start = k
        elif not value and start is not None:
            out.append((start, k - 1))
            start = None
    if start is not None:
        out.append((start, len(on) - 1))
    return out


def fmt(seconds, missing="none"):
    """A time as '5.02 s', or the text `missing` when there is no time."""
    return missing if seconds is None else f"{seconds:.2f} s"


def pct(chance):
    """A chance as a whole percentage; below 0.5% it shows '<1%' rather than a misleading '0%'."""
    return "<1%" if 100 * chance < 0.5 else f"{100 * chance:.0f}%"


def as_array(values):
    """API list with None while warming up -> float array with NaN (drawn as a gap)."""
    return np.array([np.nan if v is None else v for v in values], float)


def status_card(steps, k):
    """The status at step k, coloured as in the demo video."""
    status = steps["status"][k]
    lines = [f"t = {steps['time_s'][k]:.2f} s",
             f"<span style='font-size:2em;font-weight:bold;color:{COL[status]}'>{WORDS[status]}</span>"]
    if status == "warm":
        lines.append("Collecting the first 2 s of sensor data; no prediction yet.")
    else:
        c1, c3, countdown = steps["chance_1s"][k], steps["chance_3s"][k], steps["countdown_s"][k]
        lines.append(f"Chance of a fall within 1 s: {pct(c1)} &nbsp;·&nbsp; within 3 s: {pct(c3)}")
        if countdown is None:
            lines.append(f"No countdown: a fall within the next 3 s is still less likely than not ({pct(c3)}).")
        else:
            lines.append(f"Rough countdown: a fall is more likely than not within about {countdown:.1f} s.")
    return (f"<div style='background:{CARD_BG[status]};color:{COL['ink']};padding:1em;border-radius:0.5em'>"
            + "<br>".join(lines) + "</div>")


def levels_caption(card):
    """What the two alarms and the countdown mean, with the numbers from the model card."""
    a = card["alarms"]
    caution, imminent, off, hold = a["caution"]["threshold"], a["imminent"]["threshold"], a["off_factor"], a["hold_steps"]
    error = card["test_results"]["countdown"]["mean_error_s"]
    return (f"CAUTION means the chance of a fall within 3 s has reached {pct(caution)}: an early warning, not a "
            f"prediction that a fall is likely. IMMINENT FALL means the chance of a fall within 1 s has reached "
            f"{pct(imminent)}. Each alarm switches on after {hold} steps ({hold * DT:.1f} s) at or above its level, "
            f"and off when the chance drops below {off:.0%} of it ({pct(off * caution)} and {pct(off * imminent)}). "
            f"The countdown is shown only when a fall is more likely than not within 3 s; it is rough "
            f"(mean error {error:.2f} s on the test set).")


def plot_over_time(steps, card, cause_start, fall, t_selected):
    """The chances within 1 s and 3 s over time, with both levels, and a strip with each alarm's state."""
    t = np.array(steps["time_s"])
    a = card["alarms"]
    fig = Figure(figsize=(11, 4.8), layout="constrained")
    ax, strip = fig.subplots(2, 1, sharex=True, height_ratios=[4, 1])

    ax.plot(t, as_array(steps["chance_3s"]), color=COL["p3"], lw=1.5, label="chance of a fall within 3 s")
    ax.plot(t, as_array(steps["chance_1s"]), color=COL["p1"], lw=1.5, label="chance of a fall within 1 s")
    ax.axhline(a["caution"]["threshold"], color=COL["caution"], ls="--", lw=1.4,
               label=f"CAUTION level {pct(a['caution']['threshold'])} (3 s chance)")
    ax.axhline(a["imminent"]["threshold"], color=COL["imminent"], ls="--", lw=1.4,
               label=f"IMMINENT level {pct(a['imminent']['threshold'])} (1 s chance)")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("chance")

    # one row per alarm, coloured where its flag is on; the warm-up (no prediction yet) in grey
    warm = [s == "warm" for s in steps["status"]]
    for row, level in ((1, "caution"), (0, "imminent")):
        for first, last in segments(warm):
            strip.broken_barh([(t[first], t[last] - t[first] + DT)], (row + 0.1, 0.8), color=COL["warm"], alpha=0.35)
        # a step's state holds until the next step, so each stretch ends one step after its last step
        for first, last in segments(steps[f"{level}_on"]):
            strip.broken_barh([(t[first], t[last] - t[first] + DT)], (row + 0.1, 0.8), color=COL[level])
    strip.set_ylim(0, 2)
    strip.set_yticks([0.5, 1.5], labels=["IMMINENT", "CAUTION"])
    strip.set_xlabel("time (s)")

    for axis in (ax, strip):
        first = axis is ax  # labels only once, in the legend of the top plot
        if cause_start is not None:
            axis.axvline(cause_start, color="gray", ls=":", lw=1.2, label="fault starts" if first else None)
        if fall is not None:
            axis.axvline(fall, color="black", lw=1.2, label="fall" if first else None)
        axis.axvline(t_selected, color="#6b7280", lw=0.8, label="selected time" if first else None)
    end = max(t[-1] + DT, fall + 0.1 if fall is not None else 0)
    strip.set_xlim(0, end)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize="small")
    return fig


def plot_risk_curve(chances, status, countdown, card, t_selected):
    """The chance of a fall within 0.1 ... 3.0 s at one step, as in the demo video's risk panel."""
    a = card["alarms"]
    x = np.arange(1, len(chances) + 1) * card["boxes"]["width_s"]
    fig = Figure(figsize=(5.5, 4.8), layout="constrained")
    ax = fig.subplots()
    ax.plot(x, chances, color=COL[status], lw=2)
    ax.fill_between(x, 0, chances, color=COL[status], alpha=0.25, lw=0)
    ax.axhline(output.COUNTDOWN_P, color="#9ca3af", ls=":", lw=1.2, label="50%: countdown")
    ax.plot([3.0], [a["caution"]["threshold"]], marker="D", ms=8, ls="none", color=COL["caution"],
            label="CAUTION level (3 s)")
    ax.plot([1.0], [a["imminent"]["threshold"]], marker="D", ms=8, ls="none", color=COL["imminent"],
            label="IMMINENT level (1 s)")
    if countdown is not None:
        ax.axvline(countdown, color=COL[status], ls="--", lw=1, label=f"rough countdown {countdown:.1f} s")
    ax.set_xlim(0, 3.05)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("within the next ... seconds")
    ax.set_ylabel("chance of a fall")
    ax.set_title(f"Risk curve at t = {t_selected:.2f} s", fontsize="medium")
    # below the plot: inside it, the legend would cover a curve near 100%
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize="small")
    return fig


def show_summary(out, cause_start, cause_missing, fall, fall_missing):
    """First alarm times and event counts from the API, and for a fall the warning times before it."""
    s = out["summary"]
    cols = st.columns(4)
    cols[0].metric("First CAUTION", fmt(s["first_caution_s"]))
    cols[1].metric("CAUTION events", s["caution_events"])
    cols[2].metric("First IMMINENT", fmt(s["first_imminent_s"]))
    cols[3].metric("IMMINENT events", s["imminent_events"])

    cols = st.columns(4)
    cols[0].metric("Fault starts", fmt(cause_start, cause_missing))
    cols[1].metric("Fall", fmt(fall, fall_missing))
    if fall is not None:
        steps = out["steps"]
        cols[2].metric("CAUTION before the fall", fmt(output.warning_time(np.array(steps["caution_on"]), fall)))
        cols[3].metric("IMMINENT before the fall", fmt(output.warning_time(np.array(steps["imminent_on"]), fall)))
        st.caption("Warning time: the fall time minus the first alarm step in the last 3 s before the fall, "
                   "the rule behind the test-set numbers.")


def show_model(card):
    """Test results and notes from the model card."""
    st.subheader("About the model")
    r = card["test_results"]
    rows = []
    for key, label, unit in RESULT_ROWS:
        rows.append({"": label, "CAUTION": f"{r['caution'][key]}{unit}", "IMMINENT": f"{r['imminent'][key]}{unit}"})
    st.table(rows)
    cd = r["countdown"]
    st.caption(f"{r['source']}. Countdown: mean error {cd['mean_error_s']} s; with a fall 0.5 to 1.0 s ahead it "
               f"says 'not likely within 3 s' {cd['fall_0.5_to_1.0s_ahead_said_not_likely_%']}% of the time.")
    st.markdown("\n".join("- " + note for note in card["notes"]))


st.set_page_config(page_title="Go2 fall countdown", layout="wide")
st.title("Go2 fall countdown predictor")

health = call_or_stop("/health")
card = call_or_stop("/model")
st.caption(f"Model {health['model']}, API at {API_URL}")

source = st.radio("Run", ["One of the 30 test runs", "Upload an .npz file"], horizontal=True)
if source == "One of the 30 test runs":
    row = st.selectbox("Test run (MuJoCo simulation)", fixture_runs(), format_func=run_label)
    run_name = row["file"]
    groups, t = data.load_run(os.path.join(RUNS_DIR, run_name))
    cause_start, fall = csv_time(row["cause_start"]), csv_time(row["fall_time"])
    cause_missing, fall_missing = "none", "none"
else:
    upload = st.file_uploader("Run file with arrays t, x and signals (fall_time optional)", type=["npz"])
    if upload is None:
        st.stop()
    run_name = "upload " + upload.name
    try:
        groups, t, fall_time, has_fall_time, t_start = read_upload(upload)
    except (ValueError, KeyError, zipfile.BadZipFile) as e:
        st.error(f"Could not read {upload.name}: {e}")
        st.stop()
    if t_start != 0:
        st.caption(f"Time re-based: the file starts at {t_start:.2f} s.")
    cause_start, cause_missing = None, "not in file"  # the file format has no fault start
    fall = fall_time if fall_time is not None and math.isfinite(fall_time) else None
    # fall_time is NaN when the robot stayed up, so only a missing fall_time is "not in file"
    fall_missing = "none" if has_fall_time else "not in file"

# a run with a known fall is sent only up to the fall, as in the reference results
n = int((t < fall).sum()) if fall is not None else len(t)
rate_hz = rate_of(t)
out = call_or_stop("/predict/run", request_body(groups, rate_hz, 0, n))
for message in out["warnings"]:
    st.warning(message)
show_summary(out, cause_start, cause_missing, fall, fall_missing)
if fall is not None:
    st.caption(f"The run is sent to the API only up to the fall at {fall:.2f} s, as in the reference results: "
               "after it the robot is already down.")

steps = out["steps"]
times = steps["time_s"]
if len(times) > 1:
    # one slider per run (key), so a newly picked run starts at its own last step
    t_selected = st.slider("Time (s)", min_value=0.0, max_value=float(times[-1]), value=float(times[-1]),
                           step=DT, format="%.2f", key=f"time {run_name}")
else:
    t_selected = times[0]
k = min(int(round(t_selected / DT)), len(times) - 1)

left, right = st.columns([2, 3])
left.markdown(status_card(steps, k), unsafe_allow_html=True)
left.caption(levels_caption(card))
if steps["status"][k] == "warm":
    right.info("No risk curve yet: the model needs the first 2 s of data.")
else:
    # /predict/run gives only the 1 s and 3 s chances per step; one window call gives all 30 at step k.
    # Only its chances are used: status and flags come from the run.
    start = max(0, k - card["max_window_steps"] + 1)
    window = call_or_stop("/predict/window", request_body(groups, rate_hz, start, k + 1))
    right.pyplot(plot_risk_curve(window["chances"], steps["status"][k], steps["countdown_s"][k], card, times[k]))

st.pyplot(plot_over_time(steps, card, cause_start, fall, times[k]))
show_model(card)
