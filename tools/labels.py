"""labels.py - option 3 labels: a 'danger rate per box' (discrete-time survival) target.

The next 3 s after each step are cut into 30 boxes of 0.1 s.
Box j covers time-to-fall in (j*0.1, (j+1)*0.1] seconds.

Label row per step (int8):
   1  = the fall happens in this box
   0  = we watched this box and the robot did NOT fall in it
  -1  = skip (after the fall, or after the end of the recording: we do not know)

Falling run, fall 0.8 s away  -> 0 0 0 0 0 0 0 1 -1 -1 ... (1 in box 0.7-0.8 s)
Fall more than 3 s away       -> all 0
Step at or after the fall     -> all -1
Survivor near the end of run  -> 0 for boxes that end before the run ends, -1 after
"""
import numpy as np

BOX = 0.1
NBOX = 30
EPS = 1e-6


def make_labels(t, fall_time, end_time, box=BOX, nbox=NBOX):
    t = np.asarray(t, dtype=np.float64)
    y = np.zeros((len(t), nbox), dtype=np.int8)
    j = np.arange(nbox)[None, :]
    if fall_time is not None and np.isfinite(fall_time):
        tau = fall_time - t                                   # time left before the fall
        k = np.ceil(tau / box - EPS).astype(int) - 1          # box that holds the fall
        y[:] = np.where(j < k[:, None], 0, np.where(j == k[:, None], 1, -1)).astype(np.int8)
        y[k >= nbox] = 0                                      # fall beyond 3 s: all boxes watched, no fall
        y[tau <= EPS] = -1                                    # at / after the fall: nothing to learn
    else:
        seen = (t[:, None] + (j + 1) * box) <= end_time + EPS  # box ends before the recording ends
        y[:] = np.where(seen, 0, -1).astype(np.int8)
    return y


def chance_of_fall_within(d):
    """d: (..., nbox) danger rates -> (..., nbox) chance of falling within box 1..k."""
    return 1.0 - np.cumprod(1.0 - np.asarray(d), axis=-1)


def countdown(d, box=BOX, level=0.5):
    """Time where the fall chance first passes `level`; inf = 'safe' within the window."""
    c = chance_of_fall_within(d)
    hit = c >= level
    first = np.where(hit.any(-1), hit.argmax(-1), -1)
    return np.where(first >= 0, (first + 1) * box, np.inf)


def row_str(row):
    return " ".join({1: "1", 0: "0", -1: "."}[int(v)] for v in row)
