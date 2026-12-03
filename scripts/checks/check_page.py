"""Run ui/app.py with Streamlit's AppTest (no browser) and check what the page shows.

Default:
- each of the 30 fixture runs: no error, 2 plots, and the metrics equal values worked out without
  the API (first alarm times, fault start and fall from runs.csv; event counts and warning times from
  Muche's traces with the 3 s rule); the status card at the last step shows the word of the trace's
  last row;
- the slider: m00005 at 5.10 s shows CAUTION with the "No countdown" wording; 1.00 s shows WARMING UP;
- three uploads (fault start "not in file"; fall_time NaN; no fall_time, so the run is sent whole)
  and four bad uploads, each with one clear error.
- a piece of m01285 from step 100 with its own time axis (from 2.00 s): the page moves it to start at 0, says so,
  and shows the uncut run's alarms 2.00 s earlier, with the same warning times.
--api-down: when the API cannot be reached, the page shows one "API not reachable" error.

The page talks to the API at API_URL (default http://127.0.0.1:8000), as ui/app.py does.
Start the containers first (docker compose up -d --build). Then, from the repo root:
    .venv/bin/python scripts/checks/check_page.py
    API_URL=http://127.0.0.1:8999 .venv/bin/python scripts/checks/check_page.py --api-down
(nothing listens on port 8999, so the containers can stay up for the second command).
Inside the ui container (its packages, and the API at http://api:8000); the image has no traces,
so they are copied in for the check:
    docker compose cp scripts/checks/check_page.py ui:/app/
    docker compose cp tests/data/traces ui:/app/tests/data/traces
    docker compose exec ui python check_page.py
"""
import csv
import io
import os
import sys

import numpy as np
from streamlit.testing.v1 import AppTest

# go2countdown and np_predictor for the page, as PYTHONPATH does in the image
sys.path[:0] = [os.path.abspath("src"), os.path.abspath("mujoco")]
from go2countdown import data  # noqa: E402

# absolute, because AppTest reads a relative path from this script's folder, not the working folder
APP = os.path.abspath("ui/app.py")
DATA = "tests/data"
WORDS = {"safe": "SAFE", "caution": "CAUTION", "imminent": "IMMINENT FALL", "warm": "WARMING UP"}
NO_COUNTDOWN = "No countdown: a fall within the next 3 s is still less likely than not"


def csv_time(value):
    return None if value == "" else float(value)


def fmt(seconds):
    return "none" if seconds is None else f"{seconds:.2f} s"


def read_trace(name):
    """Columns: t_s, chance within 1 s, chance within 3 s, caution on, imminent on."""
    return np.loadtxt(os.path.join(DATA, "traces", name.replace(".npz", "_alarms.csv")), delimiter=",", skiprows=1)


def events(column):
    on = column == 1
    return int(on[0]) + int((on[1:] & ~on[:-1]).sum())


def warning_from_trace(trace, col, fall_time):
    """The train/evaluate.py warning rule applied to Muche's traced alarm states (as in test_reference.py)."""
    lead = fall_time - trace[:, 0]
    hit = (trace[:, col] == 1) & (lead > 0) & (lead <= 3.0 + 1e-9)
    return round(float(lead[np.argmax(hit)]), 2) if hit.any() else None


def expected_metrics(row, trace):
    m = {"First CAUTION": fmt(csv_time(row["first_caution"])), "CAUTION events": str(events(trace[:, 3])),
         "First IMMINENT": fmt(csv_time(row["first_imminent"])), "IMMINENT events": str(events(trace[:, 4])),
         "Fault starts": fmt(csv_time(row["cause_start"])), "Fall": fmt(csv_time(row["fall_time"]))}
    if row["fell"] == "1":
        fall_time = float(row["fall_time"])
        m["CAUTION before the fall"] = fmt(warning_from_trace(trace, 3, fall_time))
        m["IMMINENT before the fall"] = fmt(warning_from_trace(trace, 4, fall_time))
    return m


def last_word(trace):
    last = trace[-1]
    return WORDS["imminent"] if last[4] == 1 else WORDS["caution"] if last[3] == 1 else WORDS["safe"]


def metrics(at):
    return {m.label: m.value for m in at.metric}


def card(at):
    """The status card's HTML (the markdown that starts with the time)."""
    cards = [m.value for m in at.markdown if "t = " in m.value and "</span>" in m.value]
    assert len(cards) == 1, cards
    return cards[0]


def rebased(at):
    """The page's "Time re-based" captions (one for a file whose time axis does not start at 0)."""
    return [c.value for c in at.caption if c.value.startswith("Time re-based")]


def check_clean(at, name):
    assert not at.exception, (name, [e.value for e in at.exception])
    assert not at.error, (name, [e.value for e in at.error])


def npz_bytes(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def upload(filename, content):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value("Upload an .npz file").run()
    at.file_uploader[0].set_value((filename, content, "application/octet-stream")).run()
    return at


def check_page():
    with open(os.path.join(DATA, "runs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    by_file = {r["file"]: r for r in rows}
    at = AppTest.from_file(APP, default_timeout=60).run()
    check_clean(at, "first load")
    for i, row in enumerate(rows):
        at.selectbox[0].select_index(i).run()
        check_clean(at, row["file"])
        trace = read_trace(row["file"])
        shown, expected = metrics(at), expected_metrics(row, trace)
        assert shown == expected, (row["file"], shown, expected)
        assert len(at.image) == 2, (row["file"], "expected 2 plots", len(at.image))
        assert not at.warning, (row["file"], [w.value for w in at.warning])
        assert f">{last_word(trace)}</span>" in card(at), (row["file"], card(at))
    print(f"all {len(rows)} runs: metrics match runs.csv and the traces, 2 plots each, "
          "status card at the last step matches the trace")

    # the slider: CAUTION with no countdown (the wording case), then the warm-up
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox[0].select_index(rows.index(by_file["m00005.npz"])).run()
    at.slider[0].set_value(5.10).run()
    check_clean(at, "m00005 at 5.10 s")
    text = card(at)
    assert ">CAUTION</span>" in text and NO_COUNTDOWN in text and len(at.image) == 2, text
    print("m00005 at 5.10 s:", text.split("<br>", 1)[1].replace("</div>", ""))
    at.slider[0].set_value(1.0).run()
    check_clean(at, "m00005 at 1.00 s")
    assert ">WARMING UP</span>" in card(at) and len(at.image) == 1, card(at)
    assert any("No risk curve yet" in m.value for m in at.info)
    print("m00005 at 1.00 s: WARMING UP, 1 plot, no risk curve yet")

    # uploads: the metrics come from the API as for the picked run; the times from the file
    with open(os.path.join(DATA, "m00162.npz"), "rb") as f:
        fall_run = f.read()
    with open(os.path.join(DATA, "m00005.npz"), "rb") as f:
        healthy = f.read()
    with np.load(os.path.join(DATA, "m00534.npz"), allow_pickle=False) as z:  # a fall run without fall_time
        bare = npz_bytes(t=z["t"], x=z["x"], signals=z["signals"])
    uploads = [
        ("m00162.npz", fall_run,
         {**expected_metrics(by_file["m00162.npz"], read_trace("m00162.npz")), "Fault starts": "not in file"}),
        ("m00005.npz", healthy,
         {**expected_metrics(by_file["m00005.npz"], read_trace("m00005.npz")), "Fault starts": "not in file"}),
    ]
    for name, content, expected in uploads:
        at = upload(name, content)
        check_clean(at, "upload " + name)
        assert metrics(at) == expected, ("upload " + name, metrics(at), expected)
        assert not rebased(at), ("upload " + name, rebased(at))
        print(f"upload {name}:", metrics(at))
    # no fall_time: the run is sent whole, so the IMMINENT alarm after the fall at 10.06 s shows (page note 2)
    at = upload("m00534 without fall_time.npz", bare)
    check_clean(at, "upload without fall_time")
    shown = metrics(at)
    assert shown["Fall"] == "not in file" and shown["First CAUTION"] == "7.16 s", shown
    assert shown["First IMMINENT"] == "10.12 s" and "CAUTION before the fall" not in shown, shown
    print("upload m00534 without fall_time:", shown)

    # a piece cut from a test run, with its own time axis (from 2.00 s) and fall_time: the page moves it to start
    # at 0. The piece's first prediction is at 1.98 s of its own time, so an alarm can first come at 2.06 s
    # (5 steps). The uncut run has none before that time (4.06 s in its own time), so the piece must show the
    # uncut run's alarms 2.00 s earlier, and the same events and warning times.
    start = 100
    with np.load(os.path.join(DATA, "m01285.npz"), allow_pickle=False) as z:
        t0 = float(z["t"][start])
        piece = npz_bytes(t=z["t"][start:], x=z["x"][start:], signals=z["signals"], fall_time=z["fall_time"])
    row = by_file["m01285.npz"]
    assert float(row["first_caution"]) >= t0 + 2.06 and float(row["first_imminent"]) >= t0 + 2.06, row
    expected = expected_metrics(row, read_trace("m01285.npz"))
    for label, key in (("First CAUTION", "first_caution"), ("First IMMINENT", "first_imminent"), ("Fall", "fall_time")):
        expected[label] = fmt(float(row[key]) - t0)
    expected["Fault starts"] = "not in file"
    at = upload("m01285 from step 100.npz", piece)
    check_clean(at, "upload m01285 from step 100")
    assert metrics(at) == expected, ("upload m01285 from step 100", metrics(at), expected)
    assert rebased(at) == [f"Time re-based: the file starts at {t0:.2f} s."], rebased(at)
    print(f"upload m01285 from step {start} (its t starts at {t0:.2f} s):", metrics(at), "|", rebased(at)[0])

    t = np.arange(200) * 0.02
    x = np.zeros((200, 21), np.float32)
    signals = np.array(data.SIGNALS)
    cases = [
        ("not an npz", b"hello", "it is not an .npz file"),
        ("missing x", npz_bytes(t=t, signals=signals), "the file has no 'x' array"),
        ("wrong signals", npz_bytes(t=t, x=x, signals=signals[::-1]), "its signals are not the model's 21 signals"),
        ("100 Hz", npz_bytes(t=np.arange(200) * 0.01, x=x, signals=signals), "rate_hz must be 50"),
    ]
    for name, content, message in cases:
        at = upload(name + ".npz", content)
        assert not at.exception, (name, [e.value for e in at.exception])
        errors = [e.value for e in at.error]
        assert len(errors) == 1 and message in errors[0], (name, errors)
        print(f"upload {name}: {errors[0]}")
    print("all page checks passed")


def check_api_down():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    errors = [e.value for e in at.error]
    assert len(errors) == 1 and errors[0].startswith("API not reachable at"), errors
    print("API down:", errors[0])


if __name__ == "__main__":
    if sys.argv[1:] == ["--api-down"]:
        check_api_down()
    else:
        check_page()
