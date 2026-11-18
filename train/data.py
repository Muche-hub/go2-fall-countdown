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


# constant per-episode sensor offsets (uniform +-level), for the realistic-corruption tests (our choice)
BIAS = {"gyro": 0.05, "acc": 0.2, "proj_grav": 0.02, "joint_pos": 0.01, "joint_vel": 0.2}
SIGNAL_GROUPS = {"gyro": "gyro_", "acc": "acc_", "grav": "proj_grav_", "jpos": "joint_pos_", "jvel": "joint_vel_"}


def _levels(signals, table):
    return np.array([table[next(k for k in table if s.startswith(k + "_"))] for s in signals], np.float32)


def bias_levels(signals):
    return _levels(signals, BIAS)


def select_signals(cache, sel):
    """Keep only some sensors. sel: 'all' / None, a comma list of groups (gyro,acc,grav,jpos,jvel),
    or a list of exact signal names (as saved in a run's config)."""
    if sel is None or sel == "all" or sel == "":
        return
    names = sel.split(",") if isinstance(sel, str) else list(sel)
    if all(n in cache.signals for n in names):
        idx = [cache.signals.index(n) for n in names]
    else:
        idx = [i for i, s in enumerate(cache.signals) if any(s.startswith(SIGNAL_GROUPS[g]) for g in names)]
    if len(idx) == len(cache.signals):
        return
    cache.X = np.ascontiguousarray(cache.X[:, idx])
    cache.signals = [cache.signals[i] for i in idx]


def match(m, spec):
    """spec 'cause:push' (episode has push, alone or in a mix) or 'terrain:stairs_down'."""
    kind, val = spec.split(":", 1)
    if kind == "cause":
        return val in m["group"].split("+")
    if kind == "terrain":
        return m["terrain"] == val
    raise ValueError(spec)


def filter_eps(cache, eps, exclude=None, only=None):
    if exclude:
        eps = np.array([e for e in eps if not match(cache.meta[e], exclude)], dtype=np.int64)
    if only:
        eps = np.array([e for e in eps if match(cache.meta[e], only)], dtype=np.int64)
    return eps


def parse_spec(s):
    """'bias=1,delay=2,drop=0.05,noise=1' -> dict"""
    out = {}
    for part in (s or "").split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = float(v)
    return out


def corrupt(X, ep_start, signals, spec, seed=0):
    """Realistic sensor problems, per episode, in physical units (test-time robustness):
    delay = readings arrive d steps late; drop = each step lost with probability p (last value held);
    bias = constant offset per episode (x BIAS levels); noise = uniform noise (x NOISE levels)."""
    rng = np.random.default_rng(seed)
    Xc = X.copy()
    lv, bl = noise_levels(signals), bias_levels(signals)
    d = int(spec.get("delay", 0)); p = spec.get("drop", 0.0); b = spec.get("bias", 0.0); n = spec.get("noise", 0.0)
    for s, e in zip(ep_start[:-1], ep_start[1:]):
        seg = Xc[s:e]
        L = len(seg)
        if d > 0:
            seg = np.concatenate([np.repeat(seg[:1], min(d, L), 0), seg[:max(L - d, 0)]])[:L]
        if p > 0:
            keep = rng.random(L) > p; keep[0] = True
            seg = seg[np.maximum.accumulate(np.where(keep, np.arange(L), 0))]
        if b > 0:
            seg = seg + rng.uniform(-1, 1, (1, seg.shape[1])).astype(np.float32) * bl * b
        if n > 0:
            seg = seg + rng.uniform(-1, 1, seg.shape).astype(np.float32) * lv * n
        Xc[s:e] = seg
    return Xc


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

    def __init__(self, Z, Y, win, device, data_device, ep_start=None):
        import torch
        self.torch = torch
        self.Z = torch.from_numpy(Z).to(data_device)
        self.Y = torch.from_numpy(Y).to(data_device)
        self.win = win
        self.offs = torch.arange(-win + 1, 1, device=data_device)
        self.device = device
        self.data_device = data_device
        self.row_start = None
        if ep_start is not None:                            # needed only for delay augmentation
            lens = np.diff(ep_start)
            self.row_start = torch.from_numpy(np.repeat(ep_start[:-1], lens).astype(np.int64)).to(data_device)

    def get(self, ends, noise=None, aug=None):
        """ends: 1-D int64 numpy array -> x (B, win, C) float32, y (B, n_box) int8, on `device`.
        noise: optional (C,) tensor of uniform noise levels in standardized units (training augmentation).
        aug: optional dict for realistic-corruption training: delay (max steps), drop (prob), bias ((C,) tensor)."""
        T = self.torch
        e = T.from_numpy(np.ascontiguousarray(ends)).to(self.data_device)
        e_in = e
        if aug and aug.get("delay", 0) > 0 and self.row_start is not None:
            d = T.randint(0, int(aug["delay"]) + 1, e.shape, device=e.device)
            d = T.minimum(d, e - self.row_start[e] - (self.win - 1)).clamp(min=0)
            e_in = e - d                                    # the inputs arrive late; the label stays at e
        idx = e_in[:, None] + self.offs[None, :]
        x = self.Z[idx].to(self.device, non_blocking=True)
        y = self.Y[e].to(self.device, non_blocking=True)
        if aug and aug.get("drop", 0) > 0:
            B, W, C = x.shape
            keep = T.rand(B, W, device=x.device) > aug["drop"]
            keep[:, 0] = True
            pos = T.where(keep, T.arange(W, device=x.device).expand(B, W), T.zeros_like(keep, dtype=T.long))
            pos = T.cummax(pos, dim=1).values
            x = T.gather(x, 1, pos[:, :, None].expand(B, W, C))
        if aug and aug.get("bias") is not None:
            x = x + (T.rand(x.shape[0], 1, x.shape[2], device=x.device) * 2 - 1) * aug["bias"]
        if noise is not None:
            x = x + (T.rand_like(x) * 2 - 1) * noise
        return x, y
