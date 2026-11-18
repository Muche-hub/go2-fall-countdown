"""data.py - load the cache, standardize with TRAIN statistics only, and cut 2 s input windows.

A window is the last `win` steps up to and including step t (causal: nothing after t).
Its target is the label row of step t (which describes only the time after t).
Windows never cross from one episode into another.
"""
import csv
import json
import os

import numpy as np

CLIP = 10.0

# sensor noise levels in physical units (uniform +-level), similar to the noise used when training
# Go2 walking policies in Isaac Lab; the accelerometer level is our own choice
NOISE = {"gyro": 0.2, "acc": 0.5, "proj_grav": 0.05, "joint_pos": 0.01, "joint_vel": 1.5}


def noise_levels(signals):
    """one noise level per signal name, e.g. 'gyro_x' -> 0.2"""
    out = []
    for s in signals:
        key = next(k for k in NOISE if s.startswith(k + "_"))
        out.append(NOISE[key])
    return np.array(out, np.float32)


class Cache:
    def __init__(self, path, labels):
        path = os.path.expanduser(path)
        with open(os.path.join(path, "info.json")) as fh:
            self.info = json.load(fh)
        self.X = np.load(os.path.join(path, "X.npy"))                     # raw, float32
        self.Y = np.load(os.path.join(path, f"Y_{labels}.npy"))           # int8
        self.ep_start = np.load(os.path.join(path, "ep_start.npy"))
        with open(os.path.join(path, "meta.csv")) as fh:
            self.meta = list(csv.DictReader(fh))
        for m in self.meta:
            for k in ("fall_time", "end_time", "first_cause_time"):
                m[k] = float(m[k]) if m[k] not in ("", "nan") else float("nan")
            for k in ("n_causes", "fell", "n_steps", "left_tile"):
                m[k] = int(m[k])
        self.labels = labels
        self.n_box = self.Y.shape[1]
        self.box = float(self.info.get("box_s", 0.1))
        self.dt = float(self.info.get("dt", 0.02))
        self.signals = self.info["signals"]
        assert self.X.shape[0] == self.Y.shape[0] == self.ep_start[-1]

    def episodes(self, split):
        return np.array([i for i, m in enumerate(self.meta) if m["split"] == split], dtype=np.int64)


def observed_rows(Y, rows):
    """rows whose label row is not all skip (all-skip rows teach nothing)."""
    return rows[(Y[rows] != -1).any(axis=1)]


def window_ends(cache, eps, win, stride=1, phase=0, first=0):
    """Global row index of every usable window end in episodes `eps`, plus the episode of each end.
    First usable end is local step win-1 (a full window behind it). `phase` shifts the stride grid,
    so that over several epochs every step gets used for training.
    `first`: start scoring no earlier than this local step (used to score different window lengths on the same steps)."""
    ends, owner = [], []
    for e in eps:
        s, L = cache.ep_start[e], cache.ep_start[e + 1] - cache.ep_start[e]
        js = np.arange(max(win - 1, first) + phase, L, stride)
        if len(js) == 0:
            continue
        g = observed_rows(cache.Y, s + js)
        ends.append(g)
        owner.append(np.full(len(g), e, dtype=np.int64))
    if not ends:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(ends), np.concatenate(owner)


def fit_standardizer(cache, train_eps):
    """Mean and std of every raw signal, from TRAINING episodes only, over the steps that have
    a label (so the 1 s recorded after each fall does not distort them)."""
    s1 = np.zeros(cache.X.shape[1]); s2 = np.zeros(cache.X.shape[1]); n = 0
    for e in train_eps:
        rows = observed_rows(cache.Y, np.arange(cache.ep_start[e], cache.ep_start[e + 1]))
        x = cache.X[rows].astype(np.float64)
        s1 += x.sum(0); s2 += (x * x).sum(0); n += len(x)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
    std[std < 1e-6] = 1.0                                   # a constant signal: leave it as it is
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(X, mean, std, clip=CLIP):
    """(X - mean) / std, then clip to +-clip. Returns the new array and the share of clipped values."""
    Z = (X - mean) / std
    clipped = float(np.mean(np.abs(Z) > clip))
    np.clip(Z, -clip, clip, out=Z)
    return Z.astype(np.float32), clipped


def hazard_rate(Y, ends):
    """Share of observed label cells that are a fall (1), used to start the output bias."""
    y = Y[ends]
    obs = (y >= 0).sum()
    return float((y == 1).sum()) / max(int(obs), 1)


class WindowBatcher:
    """Cuts windows on the fly from the standardized data held as one torch tensor."""

    def __init__(self, Z, Y, win, device, data_device):
        import torch
        self.torch = torch
        self.Z = torch.from_numpy(Z).to(data_device)
        self.Y = torch.from_numpy(Y).to(data_device)
        self.offs = torch.arange(-win + 1, 1, device=data_device)
        self.device = device
        self.data_device = data_device

    def get(self, ends, noise=None):
        """ends: 1-D int64 numpy array -> x (B, win, C) float32, y (B, n_box) int8, on `device`.
        noise: optional (C,) tensor of uniform noise levels in standardized units (training augmentation)."""
        e = self.torch.from_numpy(np.ascontiguousarray(ends)).to(self.data_device)
        idx = e[:, None] + self.offs[None, :]
        x = self.Z[idx].to(self.device, non_blocking=True)
        y = self.Y[e].to(self.device, non_blocking=True)
        if noise is not None:
            x = x + (self.torch.rand_like(x) * 2 - 1) * noise
        return x, y
