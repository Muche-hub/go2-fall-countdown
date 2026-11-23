"""Measure how long one /predict/window step takes and write serving/latency.txt.

Run from the repository root, with the api container running (docker compose up -d):
    .venv/bin/python scripts/measure_latency.py [--label "before 1"] [--append]
--label is printed as the first line of the report; --append adds the report to the end of
serving/latency.txt instead of replacing the file (to keep several runs side by side).

Three measurements on the same windows, each 100 warm-up calls and then 2,000 timed calls:
  1. model alone: NumpyLSTM.danger on one 100-step window, as mujoco/speed_test.py times it
  2. window_step: output.window_step on the 104 steps of a request (the model part of /predict/window)
  3. HTTP: POST /predict/window to the api container at 127.0.0.1:8000 (the whole API call)
The budget is 20 ms per step (one step at 50 Hz).
"""
import argparse
import datetime
import http.client
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "mujoco")]  # not installed packages
from go2countdown import data, output  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")
MODEL_PATH = os.path.join(ROOT, "models", "lstm21.npz")
SPEED_TEST = os.path.join(ROOT, "paper", "numbers", "mujoco", "speed_test_1.json")
OUT = os.path.join(ROOT, "serving", "latency.txt")
HOST, PORT = "127.0.0.1", 8000
WARMUP, CALLS = 100, 2000
BUDGET_MS = 20.0  # one step at 50 Hz
SLOW_S = 1.0  # calls slower than this are counted, and the script exits with status 1 at the end


def load_inputs(steps, count):
    """`count` windows of `steps` steps, spread evenly over all full windows of the fixture runs.

    Returns (arrays, bodies, total, n_runs): the (steps, 21) float32 input arrays, the same windows
    as JSON request bodies for /predict/window, the number of full windows to pick from, and the
    number of runs.
    """
    with open(os.path.join(DATA, "runs.csv")) as f:
        names = [line.split(",")[0] for line in f.read().splitlines()[1:]]
    runs = []
    positions = []  # (run index, last step) of every full window
    for name in names:
        groups, _ = data.load_run(os.path.join(DATA, name))
        n = len(groups["gyro"])
        positions += [(len(runs), k) for k in range(steps - 1, n)]
        runs.append(groups)
    picks = np.linspace(0, len(positions) - 1, count).round().astype(int)
    arrays, bodies = [], []
    for p in picks:
        r, k = positions[p]
        window = {name: runs[r][name][k - steps + 1:k + 1] for name, _ in data.GROUPS}
        arrays.append(data.stack_inputs(window))
        rows = {name: w.tolist() for name, w in window.items()}
        bodies.append(json.dumps({**rows, "rate_hz": data.RATE_HZ, "caution_on": False,
                                  "imminent_on": False}).encode())
    return arrays, bodies, len(positions), len(runs)


def model_alone(model, x):
    """What mujoco/speed_test.py times: the network on one 100-step window, then the chances."""
    D = model.danger(x[-model.win:][None])
    return 1.0 - np.cumprod(1.0 - D, axis=1)


def http_call(conn, body):
    """One POST /predict/window on the open connection. Stops the script on any answer but 200."""
    conn.request("POST", "/predict/window", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    answer = resp.read()
    if resp.status != 200:
        sys.exit(f"POST /predict/window answered {resp.status}: {answer[:300].decode(errors='replace')}")


def measure(call, inputs):
    """Time call(x) for each input in turn. Returns the time of every call in s, warm-up included."""
    times = []
    for x in inputs:
        t0 = time.perf_counter()
        call(x)
        times.append(time.perf_counter() - t0)
    return np.array(times)


def run_command(args):
    return subprocess.run(args, capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()


def first_line(path, prefix):
    """The first line of a repo file that starts with `prefix`, e.g. the FROM line of Dockerfile.api."""
    with open(os.path.join(ROOT, path)) as f:
        for line in f:
            if line.startswith(prefix):
                return line.strip()
    sys.exit(f"no line starting with {prefix!r} in {path}")


def docker_lines():
    """What Docker Desktop gives the containers, and the api container's own limits (0 = no limit)."""
    cpus, memory = run_command(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"]).split()
    container = run_command(["docker", "compose", "ps", "-q", "api"])
    if not container:
        sys.exit("The api container is not running. Start it with: docker compose up -d")
    nano_cpus, limit = run_command(["docker", "inspect", "--format",
                                    "{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}", container]).split()
    cpu_limit = "no CPU limit" if nano_cpus == "0" else f"a limit of {int(nano_cpus) / 1e9:g} CPUs"
    memory_limit = "no memory limit" if limit == "0" else f"a limit of {int(limit) / 2**30:.1f} GiB"
    # the number of threads numpy's maths library may use in the container (latency experiment, CLAUDE.md)
    env = run_command(["docker", "inspect", "--format", "{{range .Config.Env}}{{println .}}{{end}}", container])
    threads = [line for line in env.splitlines() if line.startswith("OPENBLAS_NUM_THREADS=")]
    return [f"Docker Desktop: {cpus} CPUs, {int(memory) / 2**30:.1f} GiB memory, shared by the containers",
            f"api container: {cpu_limit}, {memory_limit}",
            f"api container setting: {threads[0] if threads else 'OPENBLAS_NUM_THREADS not set'}"]


def result_row(label, times):
    """Median, 99th percentile and maximum of the timed calls in ms, calls over budget, calls over 1 s."""
    timed = times[WARMUP:] * 1000
    over_budget = int((timed > BUDGET_MS).sum())
    slow = int((times > SLOW_S).sum())
    return (f"{label:26s}{np.median(timed):8.2f}{np.percentile(timed, 99):8.2f}{timed.max():8.2f}"
            f"{over_budget:12d}{slow:10d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="", help="first line of the report, e.g. 'before 1'")
    ap.add_argument("--append", action="store_true", help="add the report to the end of serving/latency.txt")
    a = ap.parse_args()

    model = output.load_model(MODEL_PATH)
    steps = model.win + model.hold - 1  # 104, as MAX_WINDOW_STEPS in serving/api.py
    arrays, bodies, total, n_runs = load_inputs(steps, WARMUP + CALLS)

    # machine and Docker details first, so a stopped container is found before measuring
    chip = run_command(["sysctl", "-n", "machdep.cpu.brand_string"])
    base_image = first_line("Dockerfile.api", "FROM ").split()[1]
    numpy_pin = first_line("requirements-serving.txt", "numpy==")
    docker = docker_lines()
    with open(SPEED_TEST) as f:
        speed = json.load(f)
    speed_lstm21 = speed["models"]["lstm21"]

    t_model = measure(lambda x: model_alone(model, x), arrays)
    t_window = measure(lambda x: output.window_step(model, x, False, False), arrays)

    conn = http.client.HTTPConnection(HOST, PORT, timeout=60)  # a call that takes a minute means a broken server
    try:
        conn.connect()
    except OSError as e:
        sys.exit(f"Cannot reach the API at {HOST}:{PORT} ({e}). Start it with: docker compose up -d")
    sock = conn.sock
    t_http = measure(lambda body: http_call(conn, body), bodies)
    if conn.sock is not sock:
        sys.exit("The server closed the connection during the run, so the HTTP times include new "
                 "connections. Nothing written.")
    conn.close()

    body_kb = np.mean([len(b) for b in bodies]) / 1000
    lines = [
        *([f"Run: {a.label}"] if a.label else []),
        "Latency of one /predict/window step (model lstm21)",
        f"Date: {datetime.datetime.now():%Y-%m-%d %H:%M}",
        f"Machine: {chip}, macOS {platform.mac_ver()[0]}",
        f"Host (.venv): Python {platform.python_version()}, numpy {np.__version__}, default numpy threads",
        f"API container pins: {base_image} (Dockerfile.api), {numpy_pin} (requirements-serving.txt)",
        *docker,
        "",
        f"Inputs: {WARMUP + CALLS:,} windows of the last {steps} steps (one /predict/window request each), spread",
        f"  evenly over the {total:,} full windows of the {n_runs} runs in tests/data. All three measurements use the",
        "  same windows in the same order.",
        f"Each measurement: {WARMUP} warm-up calls not counted, then {CALLS:,} timed calls (time.perf_counter).",
        f"Model alone: NumpyLSTM.danger on the last {model.win} steps, then 1 - cumprod(1 - h): exactly what",
        "  mujoco/speed_test.py times. In-process, on a float32 array.",
        f"window_step: output.window_step on all {steps} steps (chance_episode on {model.hold} windows of {model.win} steps,",
        "  the alarm flags and the outputs): the model part of /predict/window. In-process, no JSON, no input checks.",
        f"HTTP: POST /predict/window to the api container at {HOST}:{PORT}, one request after another on one",
        f"  persistent connection (http.client). Request bodies (mean {body_kb:.1f} kB) are encoded before timing;",
        "  each time runs from sending the request to reading the whole answer, so it is the whole API call:",
        "  JSON parsing, input checks, warnings, the model and the network.",
        f"Budget: {BUDGET_MS:g} ms per step (one step at 50 Hz).",
        "",
        f"{'Times in ms':26s}{'median':>8s}{'p99':>8s}{'max':>8s}{'over 20 ms':>12s}{'over 1 s':>10s}",
        result_row("Model alone, 1 window", t_model),
        result_row(f"window_step, {steps} steps", t_window),
        result_row("HTTP /predict/window", t_http),
        f"p99 is the 99th percentile. 'over 1 s' counts all {WARMUP + CALLS:,} calls, warm-up included;",
        f"the other columns use the {CALLS:,} timed calls.",
        "",
        "Notes",
        "- mujoco/speed_test.py times the model alone; its saved result (paper/numbers/mujoco/speed_test_1.json)",
        f"  gives lstm21 a median of {speed_lstm21['median_ms']:.2f} ms on an {speed['cpu']}, {speed['threads']} thread.",
        "  The 'Model alone' row measures the same thing on this machine; the HTTP row is the whole API call.",
        "- If the predictor ran on the robot itself, it would run in-process (numpy only, no HTTP), so the",
        "  window_step row is the relevant one there; the HTTP row is the cost of serving it over a network.",
        f"- window_step computes {model.hold} windows, not 1: an alarm that was off switches on only when the last",
        f"  {model.hold} chances are all at or above its level, so all {model.hold} are needed (CLAUDE.md, API).",
        "- In-process runs with the host's numpy on macOS. HTTP runs inside the Linux container, behind",
        "  Docker Desktop's port forwarding. So HTTP minus in-process is not only HTTP overhead: it also",
        "  includes a different numpy build, the Docker VM (virtual machine) and the port forwarding.",
        f"- Measured on a laptop ({chip}), not on the Go2's onboard computer. One client, one request at a time.",
    ]
    text = "\n".join(lines) + "\n"
    if a.append:
        with open(OUT, "a") as f:
            f.write("\n" + "=" * 100 + "\n\n" + text)
    else:
        with open(OUT, "w") as f:
            f.write(text)
    print(text, end="")
    print(f"{'appended to' if a.append else 'wrote'} {os.path.relpath(OUT, ROOT)}")

    slow = sum(int((t > SLOW_S).sum()) for t in (t_model, t_window, t_http))
    if slow:
        print(f"{slow} calls took more than {SLOW_S:g} s. Look at the results before using them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
