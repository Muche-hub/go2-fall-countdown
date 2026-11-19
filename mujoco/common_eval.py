"""common_eval.py - small helpers shared by warning_time.py and retune_thresholds.py (NumPy only, no PyTorch).

Alarm logic (same as np_predictor.py / train/evaluate.py):
  an alarm switches ON the first time the chance stays >= threshold for `hold` samples in a row.
  So the FIRST alarm time only needs the "rolling minimum over hold samples" of the chance curve:
  alarm exists  <=>  max(rolling_min) >= threshold.   (hysteresis only matters for switching OFF, not for lead time)
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DT = 0.02                                   # 50 Hz sensor rate
BOX_CAUTION, BOX_IMMINENT = -1, 9           # chance within 3.0 s (last box) / within 1.0 s (10th box)


def load_cache(name):
    """name: 'full_cache' (Isaac) or 'mujoco_cache'.  Returns X (mmap), ep_start, meta (list of dicts, typed)."""
    path = os.path.join(ROOT, "data", name)
    X = np.load(os.path.join(path, "X.npy"), mmap_mode="r")
    ep = np.load(os.path.join(path, "ep_start.npy"))
    meta = list(csv.DictReader(open(os.path.join(path, "meta.csv"))))
    for m in meta:
        m["fell"] = int(float(m["fell"]))
        m["n_causes"] = int(float(m["n_causes"]))
        m["fall_time"] = float(m["fall_time"]) if m["fall_time"] not in ("", "nan", "NaN") else float("nan")
    return X, ep, meta


def fall_reasons():
    """file name -> 'tilt' (tipping) or 'contact' (sinking) for the MuJoCo episodes."""
    p = os.path.join(ROOT, "data", "mujoco", "episodes.csv")
    return {r["file"]: r["fall_reason"] for r in csv.DictReader(open(p))}


def chance_two(pred, X33, stride=1, batch=512):
    """chance of falling within 3 s and within 1 s, for every `stride`-th time step that has a full 2-s window.
    X33: (T, 33) one episode (or a piece of it).  Returns end_rows (T',) and C (T', 2) = [caution, imminent]."""
    X = np.asarray(X33)[:, pred.cols]
    ends = np.arange(pred.win - 1, len(X), stride)
    off = np.arange(-pred.win + 1, 1)
    out = np.empty((len(ends), 2), np.float32)
    for s in range(0, len(ends), batch):
        e = ends[s:s + batch]
        D = pred.danger(X[e[:, None] + off[None, :]])
        C = 1.0 - np.cumprod(1.0 - D, axis=1)
        out[s:s + batch, 0] = C[:, BOX_CAUTION]
        out[s:s + batch, 1] = C[:, BOX_IMMINENT]
    return ends, out


def rolling_min(c, hold):
    """m[i] = min(c[i-hold+1 .. i]); -inf where fewer than `hold` samples exist."""
    c = np.asarray(c, np.float64)
    if hold <= 1:
        return c
    if len(c) < hold:
        return np.full(len(c), -np.inf)
    w = np.lib.stride_tricks.sliding_window_view(c, hold).min(axis=1)
    return np.concatenate([np.full(hold - 1, -np.inf), w])


def first_alarm_time(m, t, thr):
    """time of the first alarm for rolling-min curve m at times t, or nan."""
    hit = m >= thr
    if not hit.any():
        return float("nan")
    return float(t[int(np.argmax(hit))])


def threshold_for_rate(scores, rate):
    """smallest threshold such that at most `rate` of the episodes (score = max of rolling-min) raise an alarm."""
    s = np.sort(np.asarray(scores, np.float64))[::-1]
    k = int(np.floor(rate * len(s) + 1e-9))               # this many episodes may be above the threshold
    if k >= len(s):
        return float(s[-1])
    return float(np.nextafter(s[k], np.inf))              # just above the (k+1)-th largest score


def wilson(k, n, z=1.96):
    """95 % Wilson interval for a rate k/n (in percent)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h)))
