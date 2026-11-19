"""export_predictor.py - save finished LSTM runs as plain NumPy files (for the demo video, later for the robot).

    ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/mujoco/export_predictor.py

Writes ~/go2_fall_countdown/mujoco/predictors/<name>.npz: weights, the run's own standardization (from Isaac
training data), its thresholds (from Isaac validation, unchanged) and 16 test windows with the PyTorch outputs,
so np_predictor.py can prove it gives the same numbers. Nothing is retrained or re-tuned.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.expanduser("~/go2_fall_countdown")
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "mujoco"))
from data import CLIP, Cache, select_signals  # noqa: E402
from evaluate import HOLD, HYST  # noqa: E402
from models import build_model  # noqa: E402

RUNS = {"lstm21": "deploy/lstm21_s0", "lstm33": "tune/h64_d03_wd1e-3_n1"}
OUT = os.path.join(ROOT, "mujoco", "predictors")

os.makedirs(OUT, exist_ok=True)
for name, run in RUNS.items():
    rd = os.path.join(ROOT, "results", run)
    cfg = json.load(open(os.path.join(rd, "config.json")))
    assert cfg["model"] == "lstm", f"{run} is not an LSTM"
    ck = torch.load(os.path.join(rd, "best.pt"), map_location="cpu", weights_only=False)
    cache = Cache(os.path.join(ROOT, "data", "mujoco_sample_cache"), "mujoco_sample_labels")
    select_signals(cache, cfg.get("signals", "all"))
    model = build_model("lstm", len(cache.signals), cache.n_box, argparse.Namespace(**cfg))
    model.load_state_dict(ck["model"])
    model.eval()
    op = json.load(open(os.path.join(rd, "operating.json")))
    mean, std = np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32)
    rng = np.random.default_rng(0)
    win = int(cfg["win"])
    ends = rng.integers(win - 1, len(cache.X), 16)
    xs = np.stack([cache.X[e - win + 1:e + 1] for e in ends]).astype(np.float32)        # raw values
    with torch.no_grad():
        z = np.clip((xs - mean) / std, -CLIP, CLIP).astype(np.float32)
        out = torch.sigmoid(model(torch.from_numpy(z))).numpy()
    sd = {f"p_{k}": v.cpu().numpy() for k, v in model.state_dict().items()}
    path = os.path.join(OUT, f"{name}.npz")
    np.savez(path, run=run, signals=np.array(cache.signals), mean=mean, std=std, win=win, n_box=cache.n_box,
             clip=CLIP, caution_thr=op["threshold"], imminent_thr=op["imminent_threshold"], hyst=HYST, hold=HOLD,
             test_x=xs, test_out=out, **sd)
    from np_predictor import NumpyLSTM
    p = NumpyLSTM(path)
    print(f"{name}: {run}  {len(cache.signals)} inputs, window {win}, caution {op['threshold']:.2f}, "
          f"imminent {op['imminent_threshold']:.2f}  ->  {path}   NumPy vs PyTorch max diff {p.check_err:.1e}")
