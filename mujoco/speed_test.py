"""speed_test.py - item 6: how many milliseconds does ONE prediction take on a normal CPU?

    python3 ~/go2_fall_countdown/mujoco/speed_test.py                  (all CPU threads)
    python3 ~/go2_fall_countdown/mujoco/speed_test.py --threads 1      (one thread: closer to a small robot computer)

The robot sensors come at 50 Hz, so a new prediction is needed every 20 ms.
Each prediction = the NumPy copy of the LSTM reading one full 2-s window (100 time steps) and giving
the chance of a fall within 0.1 ... 3.0 s.  No PyTorch and no GPU are used.
Output: results/speed_test_<threads>.json
"""
import os
import sys

if "--threads" in sys.argv:                       # must be set BEFORE numpy is imported
    n = sys.argv[sys.argv.index("--threads") + 1]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = n

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from np_predictor import NumpyLSTM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--threads", default="all")
ap.add_argument("--repeats", type=int, default=500)
a = ap.parse_args()


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


print(f"CPU: {cpu_name()}   threads: {a.threads}   numpy {np.__version__}\n")
rng = np.random.default_rng(0)
res = {"cpu": cpu_name(), "threads": a.threads, "budget_ms": 20.0, "models": {}}
print(f"{'model':8s} {'inputs':>6s} {'weights':>8s}   {'median':>7s} {'mean':>7s} {'95 %':>7s} {'99 %':>7s} {'worst':>7s}   share of the 20 ms budget")
for name in ("lstm21", "lstm33"):
    p = NumpyLSTM(os.path.join(HERE, "predictors", f"{name}.npz"))
    n_par = sum(W.size + U.size + b.size for W, U, b in p.layers) + p.Wo.size + p.bo.size
    x = (p.mean + p.std * rng.standard_normal((1, p.win, len(p.signals)))).astype(np.float64)
    for _ in range(30):                               # warm-up
        p.danger(x)
    ms = []
    for _ in range(a.repeats):
        t0 = time.perf_counter()
        D = p.danger(x)
        C = 1.0 - np.cumprod(1.0 - D, axis=1)         # chance within each box (part of the prediction)
        ms.append((time.perf_counter() - t0) * 1000)
    ms = np.array(ms)
    r = {"inputs": len(p.signals), "weights": int(n_par), "median_ms": float(np.median(ms)), "mean_ms": float(ms.mean()),
         "p95_ms": float(np.percentile(ms, 95)), "p99_ms": float(np.percentile(ms, 99)), "max_ms": float(ms.max())}
    res["models"][name] = r
    print(f"{name:8s} {r['inputs']:6d} {r['weights']:8d}   {r['median_ms']:6.2f}ms {r['mean_ms']:6.2f}ms {r['p95_ms']:6.2f}ms "
          f"{r['p99_ms']:6.2f}ms {r['max_ms']:6.2f}ms   {100 * r['median_ms'] / 20:5.1f} % (median), {100 * r['p99_ms'] / 20:5.1f} % (99 %)")
out = os.path.join(ROOT, "results", f"speed_test_{a.threads}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print(f"\nsaved {out}")
print("Reading: if the 99 % value is clearly below 20 ms, the predictor keeps up with the 50 Hz sensors on this CPU.")
