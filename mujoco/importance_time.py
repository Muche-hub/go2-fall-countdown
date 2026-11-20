"""importance_time.py - WHICH sensors does the predictor look at, and WHEN, before a fall? (occlusion heat maps)

    python3 ~/go2_fall_countdown/mujoco/importance_time.py               (robot model, 21 inputs)
    python3 ~/go2_fall_countdown/mujoco/importance_time.py --model lstm33

Method (occlusion sensitivity): hide one sensor group (replace it by its training average = "no information")
and measure how much the model's chance for the TRUE fall time drops. Big drop = the model relied on it.
  top row     hide one group during one 0.2-s slice of the 2-s input window, 0.5 s before the fall
              -> which sensors, and how far back in the window, carry the warning
  bottom row  hide one group over the whole window, at 3.0 ... 0.1 s before the fall
              -> how the model's reliance changes as the fall gets closer
Three sets of falls: Isaac validation falls (never used for training), MuJoCo tipping falls, MuJoCo sinking
falls. No locked data, no training, no thresholds. Uses the NumPy copy of the model (np_predictor.py).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from np_predictor import NumpyLSTM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="lstm21")
ap.add_argument("--n", type=int, default=300, help="falls per set")
a = ap.parse_args()
pred = NumpyLSTM(os.path.join(HERE, "predictors", f"{a.model}.npz"))
DT, WIN = 0.02, pred.win

GROUPS = [("angular rate (gyro)", lambda s: s.startswith("gyro")), ("acceleration", lambda s: s.startswith("acc")),
          ("tilt (gravity dir.)", lambda s: s.startswith("proj_grav")),
          ("hip angles", lambda s: s.startswith("joint_pos") and int(s.split("_")[-1]) < 4),
          ("thigh angles", lambda s: s.startswith("joint_pos") and 4 <= int(s.split("_")[-1]) < 8),
          ("calf (knee) angles", lambda s: s.startswith("joint_pos") and int(s.split("_")[-1]) >= 8),
          ("hip velocities", lambda s: s.startswith("joint_vel") and int(s.split("_")[-1]) < 4),
          ("thigh velocities", lambda s: s.startswith("joint_vel") and 4 <= int(s.split("_")[-1]) < 8),
          ("calf velocities", lambda s: s.startswith("joint_vel") and int(s.split("_")[-1]) >= 8)]
GROUPS = [(n, [i for i, s in enumerate(pred.signals) if f(s)]) for n, f in GROUPS]
GROUPS = [(n, ix) for n, ix in GROUPS if ix]
TAUS = [3.0, 2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.1]
CHUNK = 10                                           # 10 steps = 0.2 s slices of the 2-s window
TAU_A = 0.5


def load_cache(path):
    X = np.load(os.path.join(path, "X.npy"), mmap_mode="r")
    ep = np.load(os.path.join(path, "ep_start.npy"))
    meta = list(csv.DictReader(open(os.path.join(path, "meta.csv"))))
    return X, ep, meta


def windows(X, ep, eps_ft, tau):
    """raw input windows (model's own signals) ending tau seconds before each fall."""
    out = []
    for e, ft in eps_ft:
        j = int(round((ft - tau) / DT))
        if j < WIN - 1:
            out.append(None); continue
        s = ep[e]
        out.append(np.asarray(X[s + j - WIN + 1:s + j + 1])[:, pred.cols])
    return out


def chance_at(Wn, tau, batch=512):
    k = min(pred.n_box, max(1, int(np.ceil(tau / 0.1 - 1e-9)))) - 1
    out = []
    for i in range(0, len(Wn), batch):
        D = pred.danger(Wn[i:i + batch])
        out.append((1.0 - np.cumprod(1.0 - D, axis=1))[:, k])
    return np.concatenate(out)


def occlude(W, cols, t0=None, t1=None):
    V = W.copy()
    sl = slice(t0, t1)
    for c in cols:
        V[:, sl, c] = pred.mean[c]
    return V


def analyse(name, X, ep, eps_ft):
    print(f"  {name}: {len(eps_ft)} falls", flush=True)
    res = {}
    # top: slices of the window, 0.5 s before the fall
    Wl = [w for w in windows(X, ep, eps_ft, TAU_A) if w is not None]
    W = np.stack(Wl)
    base = chance_at(W, TAU_A)
    nch = WIN // CHUNK
    A = np.zeros((len(GROUPS), nch))
    for gi, (_, cols) in enumerate(GROUPS):
        for c in range(nch):
            A[gi, c] = 100 * np.mean(base - chance_at(occlude(W, cols, c * CHUNK, (c + 1) * CHUNK), TAU_A))
    # bottom: whole window, several times before the fall
    B = np.zeros((len(GROUPS), len(TAUS)))
    basec = []
    for ti, tau in enumerate(TAUS):
        Wl = [w for w in windows(X, ep, eps_ft, tau) if w is not None]
        W2 = np.stack(Wl)
        b2 = chance_at(W2, tau)
        basec.append(float(100 * b2.mean()))
        for gi, (_, cols) in enumerate(GROUPS):
            B[gi, ti] = 100 * np.mean(b2 - chance_at(occlude(W2, cols), tau))
    res.update(A=A.tolist(), B=B.tolist(), base_A=float(100 * base.mean()), base_B=basec, n=len(W))
    return res


rng = np.random.default_rng(0)
sets = {}
X, ep, meta = load_cache(os.path.join(ROOT, "data", "full_cache"))
f = [(i, float(m["fall_time"])) for i, m in enumerate(meta) if m["split"] == "val" and m["fell"] == "1"]
sets["Isaac validation falls"] = (X, ep, [f[i] for i in rng.permutation(len(f))[:a.n]])
Xm, epm, metam = load_cache(os.path.join(ROOT, "data", "mujoco_cache"))
reason = {r["file"]: r["fall_reason"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "mujoco", "episodes.csv")))}
for kind, lab in (("tilt", "MuJoCo tipping falls"), ("contact", "MuJoCo sinking falls")):
    f = [(i, float(m["fall_time"])) for i, m in enumerate(metam) if m["fell"] == "1" and reason[m["file"]] == kind]
    sets[lab] = (Xm, epm, [f[i] for i in rng.permutation(len(f))[:a.n]])

print(f"occlusion analysis, model {a.model} ({len(pred.signals)} inputs), {len(GROUPS)} sensor groups")
R = {lab: analyse(lab, *v) for lab, v in sets.items()}

# ------------------------------------------------------------------ figure
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9ca3af"})
fig, ax = plt.subplots(2, 3, figsize=(15, 7.6), constrained_layout=True)
names = [n for n, _ in GROUPS]
for row, key in enumerate(("A", "B")):
    vmax = max(np.abs(np.array(R[l][key])).max() for l in R)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    for col, lab in enumerate(R):
        M = np.array(R[lab][key])
        if key == "A":
            ext = (-WIN * DT, 0, len(names) - 0.5, -0.5)
            im = ax[row, col].imshow(M, aspect="auto", cmap="RdBu_r", norm=norm, extent=ext, interpolation="nearest")
            ax[row, col].set_xlabel("time inside the 2-s input window [s]  (0 = now)")
            ax[row, col].set_title(f"{lab}  (n={R[lab]['n']})\nhide one slice, 0.5 s before the fall", fontsize=11, loc="left")
        else:
            im = ax[row, col].imshow(M, aspect="auto", cmap="RdBu_r", norm=norm, interpolation="nearest")
            ax[row, col].set_xticks(range(len(TAUS))); ax[row, col].set_xticklabels([f"{t:g}" for t in TAUS])
            ax[row, col].set_xlabel("time before the fall [s]")
            ax[row, col].set_title("hide the whole window, as the fall gets closer", fontsize=11, loc="left")
        ax[row, col].set_yticks(range(len(names)))
        ax[row, col].set_yticklabels(names if col == 0 else [])
    cb = fig.colorbar(im, ax=ax[row, :], shrink=0.9, pad=0.01)
    cb.set_label("drop in predicted fall chance\nwhen hidden [percentage points]")
fig.suptitle(f"What the fall predictor relies on (occlusion sensitivity, {a.model}: "
             f"{len(pred.signals)} inputs)", fontsize=13, x=0.01, ha="left")
odir = os.path.join(ROOT, "paper", "figures", "v2")
os.makedirs(odir, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(odir, f"fig13_importance_time_{a.model}.{ext}"), dpi=200)
with open(os.path.join(ROOT, "results", f"importance_time_{a.model}.json"), "w") as fh:
    json.dump({"groups": names, "taus": TAUS, "chunk_s": CHUNK * DT, "tau_A": TAU_A, "sets": R}, fh, indent=1)

print("\nmost relied-on sensor groups (whole window hidden, mean over 3.0 ... 0.1 s before the fall):")
for lab in R:
    B = np.array(R[lab]["B"]).mean(1)
    top = np.argsort(-B)[:3]
    print(f"  {lab:24s} " + ",  ".join(f"{names[i]} {B[i]:.1f} pp" for i in top)
          + f"   (model's average chance for the true fall time: {np.mean(R[lab]['base_B']):.0f} %)")
print(f"\nsaved paper/figures/v2/fig13_importance_time_{a.model}.png/.pdf and results/importance_time_{a.model}.json")
