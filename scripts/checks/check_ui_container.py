"""Check from the host that the ui container serves the page on port 8501.

Waits for Streamlit's /_stcore/health. Then, at http://localhost:8501 and http://127.0.0.1:8501,
loads the page as a browser does: GET / (the HTML) and its main script, opens the websocket at
/_stcore/stream with the page's own Origin (as a browser sends it), asks Streamlit to run the page,
and reads its messages until the run ends. The run must show the 6 metrics of the first run
(m00002, healthy, so no warning-time metrics) and 2 plots, with no error. So the page in the
container reached the API.

Start the containers first (docker compose up -d --build), then run from the repo root:
    .venv/bin/python scripts/checks/check_ui_container.py
"""
import re
import time
import urllib.error
import urllib.request

from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from websockets.sync.client import connect

EXPECTED_METRICS = ["First CAUTION", "CAUTION events", "First IMMINENT", "IMMINENT events",
                    "Fault starts", "Fall"]  # the first run, m00002, is healthy
EXPECTED_PLOTS = 2  # the risk curve at the last step, and the chances over time


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.read().decode(errors="replace")


def wait_for_streamlit(base):
    """Wait up to 20 s for Streamlit to answer its health check."""
    for _ in range(40):
        try:
            return get(base + "/_stcore/health")
        # URLError: nothing listens yet; ConnectionError: Docker accepted the connection but Streamlit has not started
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    raise RuntimeError(f"Streamlit did not answer at {base} within 20 s")


def run_page(host):
    """Run the page once over the websocket. Returns (metric labels, number of plots, problems)."""
    labels, plots, problems = [], 0, []
    with connect(f"ws://{host}:8501/_stcore/stream", origin=f"http://{host}:8501",
                 subprotocols=["streamlit"], open_timeout=10) as ws:
        msg = BackMsg()
        msg.rerun_script.query_string = ""
        ws.send(msg.SerializeToString())
        deadline = time.time() + 60
        while True:
            fm = ForwardMsg()
            fm.ParseFromString(ws.recv(timeout=max(1.0, deadline - time.time())))
            if fm.WhichOneof("type") == "script_finished":
                return labels, plots, problems
            if fm.WhichOneof("type") != "delta" or fm.delta.WhichOneof("type") != "new_element":
                continue
            element = fm.delta.new_element
            kind = element.WhichOneof("type")
            if kind == "metric":
                labels.append(element.metric.label)
            elif kind == "imgs":
                plots += 1
            elif kind == "exception":
                problems.append(element.exception.message)
            elif kind == "alert" and element.alert.format == element.alert.ERROR:
                problems.append(element.alert.body)


status, text = wait_for_streamlit("http://127.0.0.1:8501")
assert status == 200 and text == "ok", (status, text)
print("GET /_stcore/health:", status, text)

for host in ("localhost", "127.0.0.1"):
    base = f"http://{host}:8501"
    status, html = get(base + "/")
    scripts = re.findall(r'src="\./(static/js/[^"]+\.js)"', html)
    assert status == 200 and scripts, (host, status, scripts)
    script_status, _ = get(base + "/" + scripts[0])
    assert script_status == 200, (host, scripts[0], script_status)

    labels, plots, problems = run_page(host)
    assert labels == EXPECTED_METRICS and plots == EXPECTED_PLOTS and not problems, (host, labels, plots, problems)
    print(f"{base}: HTML and {scripts[0]} load (200); websocket opened; "
          f"the page ran with {len(labels)} metrics, {plots} plots, no error")
print("the page loads at localhost and 127.0.0.1")
