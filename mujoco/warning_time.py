"""warning_time.py - item 5: HOW EARLY does the alarm come before a fall?

    python3 ~/go2_fall_countdown/mujoco/warning_time.py                   (robot model, 21 inputs, about 3-6 min)
    python3 ~/go2_fall_countdown/mujoco/warning_time.py --model lstm33 --n 600

For every fall: the time from the FIRST alarm to the moment the robot falls (the "warning time" or "lead time").
Three sets of falls:
  Isaac validation falls   (never used for training; the alarm thresholds were chosen on this split, so it is a
                            little optimistic - the locked Isaac test set is NOT opened here)
  MuJoCo tipping falls     (zero-shot, thresholds unchanged)
  MuJoCo sinking falls     (zero-shot, thresholds unchanged)
Figure: "share of falls that were warned at least x seconds ahead" for both alarm levels.
Output: paper/figures/v2/fig14_warning_time_<model>.png/.pdf  and  results/warning_time_<model>.json
No training, no thresholds changed, no locked data.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_eval as ce  # noqa: E402
from np_predictor import NumpyLSTM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="lstm21")
ap.add_argument("--n", type=int, default=400, help="falls per set (random, fixed seed)")
ap.add_argument("--stride", type=int, default=1, help="1 = alarm checked at every 20-ms step")
a = ap.parse_args()
pred = NumpyLSTM(os.path.join(HERE, "predictors", f"{a.model}.npz"))
DT, WIN = ce.DT, pred.win
HOLD = max(1, int(round(pred.hold / a.stride)))
LEVELS = (("Caution (fall within 3 s)", 0, pred.caution_thr), ("Imminent (fall within 1 s)", 1, pred.imminent_thr))
rng = np.random.default_rng(0)


def pick(items, n):
    if len(items) <= n:
        return items
    return [items[i] for i in sorted(rng.choice(len(items), n, replace=False))]


Xi, epi, mi = ce.load_cache("full_cache")
Xm, epm, mm = ce.load_cache("mujoco_cache")
reason = ce.fall_reasons()
sets = {"Isaac validation falls": (Xi, epi, pick([i for i, m in enumerate(mi) if m["split"] == "val" and m["fell"] == 1], a.n), mi),
        "MuJoCo tipping falls": (Xm, epm, pick([i for i, m in enumerate(mm) if m["fell"] == 1 and reason[m["file"]] == "tilt"], a.n), mm),
        "MuJoCo sinking falls": (Xm, epm, pick([i for i, m in enumerate(mm) if m["fell"] == 1 and reason[m["file"]] == "contact"], a.n), mm)}

lead = {}                                              # set -> level -> array of lead times (nan = not warned)
skipped = {}
for name, (X, ep, eps, meta) in sets.items():
    L2 = {0: [], 1: []}
    sk = 0
    for k, e in enumerate(eps):
        ft = meta[e]["fall_time"]
        jf = int(round(ft / DT))
        s, L = int(ep[e]), int(ep[e + 1] - ep[e])
        if jf < WIN - 1 or jf >= L:                     # fell before a full 2-s window existed: no prediction possible
            sk += 1
            continue
        a0 = max(0, jf - 350)                           # look at the last 5 s before the fall (+ the 2-s window)
        ends, C = ce.chance_two(pred, X[s + a0:s + jf + 1], a.stride)
        t = (a0 + ends) * DT
        for lv, col, thr in ((0, 0, pred.caution_thr), (1, 1, pred.imminent_thr)):
            ta = ce.first_alarm_time(ce.rolling_min(C[:, col], HOLD), t, thr)
            L2[lv].append(ft - ta if np.isfinite(ta) else np.nan)
        if (k + 1) % 100 == 0:
            print(f"  {name}: {k + 1}/{len(eps)}", flush=True)
    lead[name] = {lv: np.array(v) for lv, v in L2.items()}
    skipped[name] = sk

# ------------------------------------------------------------------ numbers
res = {"model": a.model, "caution_thr": pred.caution_thr, "imminent_thr": pred.imminent_thr, "stride": a.stride, "sets": {}}
print(f"\nWARNING TIME  model {a.model}   thresholds: caution {pred.caution_thr:.2f}, imminent {pred.imminent_thr:.2f}  (lead times are capped at about 5 s)")
for lname, lv, thr in LEVELS:
    print(f"\n  {lname}")
    print(f"  {'set':26s} {'falls':>5s} {'warned %':>9s} {'95 % CI':>13s} {'median s':>9s} {'>=0.5 s':>8s} {'>=1 s':>7s} {'>=2 s':>7s}   (share of ALL falls)")
    for name in sets:
        w = lead[name][lv]
        n = len(w)
        ok = np.isfinite(w)
        lo, hi = ce.wilson(int(ok.sum()), n)
        med = float(np.median(w[ok])) if ok.any() else float("nan")
        ge = lambda x: 100.0 * float(np.sum(w[ok] >= x)) / max(n, 1)
        print(f"  {name:26s} {n:5d} {100 * ok.mean():8.1f}% [{lo:5.1f},{hi:5.1f}] {med:9.2f} {ge(0.5):7.1f}% {ge(1.0):6.1f}% {ge(2.0):6.1f}%")
        res["sets"].setdefault(name, {})[lname] = {"falls": n, "warned_%": 100 * float(ok.mean()), "ci95_%": [lo, hi],
                                                  "median_lead_s": med, "ge_0.5s_%": ge(0.5), "ge_1s_%": ge(1.0), "ge_2s_%": ge(2.0)}
for name, sk in skipped.items():
    if sk:
        print(f"\n  note: {sk} falls in '{name}' happened before a 2-s window existed and are left out (no prediction possible)")
        res["sets"][name]["left_out_too_early"] = sk

# ------------------------------------------------------------------ figure
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {"Isaac validation falls": ("#0072B2", "-"), "MuJoCo tipping falls": ("#E69F00", "--"), "MuJoCo sinking falls": ("#D55E00", ":")}
xs = np.linspace(0, 3.0, 301)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
for ax, (lname, lv, thr) in zip(axs, LEVELS):
    for name in sets:
        w = lead[name][lv]
        ok = w[np.isfinite(w)]
        y = [100.0 * np.sum(ok >= x - 1e-9) / max(len(w), 1) for x in xs]
        col, ls = STYLE[name]
        ax.plot(xs, y, color=col, ls=ls, lw=2.0, label=f"{name} (n={len(w)})")
    ax.set_title(f"{lname}\nalarm threshold {thr:.2f}", fontsize=11, loc="left")
    ax.set_xlabel("warning time x [s]  (alarm at least x seconds before the fall)")
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, 102)
    ax.grid(color="#dddddd", lw=0.7)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
axs[0].set_ylabel("share of falls warned in time [%]")
axs[0].legend(loc="lower left", fontsize=9, frameon=False)
fig.suptitle(f"How early does the alarm come?  ({a.model}, thresholds never changed for MuJoCo)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
od = os.path.join(ce.ROOT, "paper", "figures", "v2")
os.makedirs(od, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(od, f"fig14_warning_time_{a.model}.{ext}"), dpi=200)
os.makedirs(os.path.join(ce.ROOT, "results"), exist_ok=True)
json.dump(res, open(os.path.join(ce.ROOT, "results", f"warning_time_{a.model}.json"), "w"), indent=1)
print(f"\nsaved {od}/fig14_warning_time_{a.model}.png/.pdf and results/warning_time_{a.model}.json")
