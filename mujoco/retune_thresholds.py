"""retune_thresholds.py - item 9 (EXTRA EXPERIMENT, clearly separate from the zero-shot sim-to-sim result)

    python3 ~/go2_fall_countdown/mujoco/retune_thresholds.py                 (robot model, about 5-10 min)
    python3 ~/go2_fall_countdown/mujoco/retune_thresholds.py --stride 1      (alarm checked every 20 ms, about 5x slower)

Question: the model is NOT retrained. Only the two ALARM THRESHOLDS are moved, using a little new HEALTHY MuJoCo data.
  Rule (no falls are used at all): choose each threshold so that, on the calibration robots, the share of healthy
  robots that raise this alarm equals the share the ORIGINAL threshold gave on healthy Isaac validation robots.
  ("Keep the false-alarm budget the same, whatever the simulator.")
Test: all other MuJoCo robots (every fall, the survivors and the remaining healthy robots).
Repeated with several random calibration sets and sizes K, so you see how stable it is.

What is NOT touched: the model weights, the Isaac thresholds file, the locked data, the MuJoCo zero-shot result.
Output: results/threshold_retune_<model>.json  (+ results/retune_cache_<model>_s<stride>.npz so a re-run is fast)
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)      # 'mean of empty slice' when a level warns no falls

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_eval as ce  # noqa: E402
from np_predictor import NumpyLSTM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="lstm21")
ap.add_argument("--stride", type=int, default=5, help="5 = alarm checked every 0.1 s")
ap.add_argument("--n_isaac", type=int, default=300, help="healthy Isaac validation robots used for the false-alarm budget")
ap.add_argument("--ks", default="25,50,100,200")
ap.add_argument("--draws", type=int, default=10)
ap.add_argument("--main_k", type=int, default=100)
a = ap.parse_args()
pred = NumpyLSTM(os.path.join(HERE, "predictors", f"{a.model}.npz"))
DT, WIN = ce.DT, pred.win
HOLD = max(1, int(round(pred.hold / a.stride)))
R = os.path.join(ce.ROOT, "results")
os.makedirs(R, exist_ok=True)


def curves(X, ep, idx, label):
    out = []
    for n, e in enumerate(idx):
        s, L = int(ep[e]), int(ep[e + 1] - ep[e])
        ends, C = ce.chance_two(pred, X[s:s + L], a.stride)
        out.append((ends * DT, C))
        if (n + 1) % 200 == 0:
            print(f"  {label}: {n + 1}/{len(idx)}", flush=True)
    return out


def prep(cv):
    """per episode: time grid, rolling-min caution, rolling-min imminent, and the max of each (= alarm score)."""
    T = [t for t, _ in cv]
    M = [[ce.rolling_min(C[:, k], HOLD) for _, C in cv] for k in (0, 1)]
    S = np.array([[m.max() if len(m) else -np.inf for m in M[k]] for k in (0, 1)])
    return T, M, S


# ------------------------------------------------------------------ 1. false-alarm budget from healthy Isaac validation robots
Xi, epi, mi = ce.load_cache("full_cache")
hi = [i for i, m in enumerate(mi) if m["split"] == "val" and m["n_causes"] == 0 and m["fell"] == 0]
rng0 = np.random.default_rng(0)
if len(hi) > a.n_isaac:
    hi = sorted(rng0.choice(hi, a.n_isaac, replace=False).tolist())
print(f"model {a.model}: caution thr {pred.caution_thr:.3f}, imminent thr {pred.imminent_thr:.3f}  (alarm checked every {a.stride * 20} ms, hold {HOLD} sample(s))")
_, _, Si = prep(curves(Xi, epi, hi, "Isaac healthy"))
RATE = (float(np.mean(Si[0] >= pred.caution_thr)), float(np.mean(Si[1] >= pred.imminent_thr)))
print(f"\nfalse-alarm budget = share of {len(hi)} healthy Isaac validation robots alarmed at the ORIGINAL thresholds:"
      f"  caution {100 * RATE[0]:.1f} %,  imminent {100 * RATE[1]:.1f} %")

# ------------------------------------------------------------------ 2. chance curves of all MuJoCo robots (cached)
Xm, epm, mm = ce.load_cache("mujoco_cache")
reason = ce.fall_reasons()
N = len(mm)
cache = os.path.join(R, f"retune_cache_{a.model}_s{a.stride}.npz")
if os.path.exists(cache):
    z = np.load(cache)
    off, CC, EE = z["off"], z["C"], z["ends"]
    cv = [(EE[off[i]:off[i + 1]] * DT, CC[off[i]:off[i + 1]]) for i in range(N)]
    print(f"loaded cached MuJoCo predictions: {cache}")
else:
    cv = curves(Xm, epm, range(N), "MuJoCo")
    off = np.concatenate([[0], np.cumsum([len(t) for t, _ in cv])])
    np.savez(cache, off=off, C=np.concatenate([C for _, C in cv]), ends=np.concatenate([np.rint(t / DT).astype(np.int64) for t, _ in cv]))
T, M, S = prep(cv)

ft = np.array([m["fall_time"] for m in mm])
fell = np.array([m["fell"] for m in mm]) == 1
ncs = np.array([m["n_causes"] for m in mm])
early = fell & (np.rint(ft / DT) < WIN - 1)                   # fell before a 2-s window existed: no prediction possible
FALL = fell & ~early
HEALTHY = (ncs == 0) & ~fell
SURV = (ncs > 0) & ~fell
tilt = np.array([reason.get(m["file"], "") == "tilt" for m in mm])
sink = np.array([reason.get(m["file"], "") == "contact" for m in mm])
print(f"MuJoCo robots: {N}  falls {int(FALL.sum())} (tipping {int((FALL & tilt).sum())}, sinking {int((FALL & sink).sum())}), "
      f"healthy survivors {int(HEALTHY.sum())}, survivors with a cause {int(SURV.sum())}, too-early falls left out {int(early.sum())}")

_lead_cache = {}


def lead_times(level, thr):
    """warning time of every fall (nan = not warned), cached per (level, threshold)."""
    key = (level, round(float(thr), 9))
    if key not in _lead_cache:
        w = np.full(N, np.nan)
        for e in np.flatnonzero(FALL):
            ta = ce.first_alarm_time(M[level][e], T[e], thr)
            if np.isfinite(ta) and ta <= ft[e] + 1e-9:
                w[e] = ft[e] - ta
        _lead_cache[key] = w
    return _lead_cache[key]


def evaluate(mask, thr):
    """both levels, on the robots in `mask`.  thr = (caution, imminent)."""
    out = {}
    for level, name in ((0, "caution"), (1, "imminent")):
        w = lead_times(level, thr[level])
        f = FALL & mask
        warned = np.isfinite(w) & f
        alarmed = S[level] >= thr[level]
        r = {"warned_%": 100 * warned.sum() / max(f.sum(), 1),
             "median_lead_s": float(np.median(w[warned])) if warned.any() else float("nan"),
             "healthy_alarmed_%": 100 * (alarmed & HEALTHY & mask).sum() / max((HEALTHY & mask).sum(), 1),
             "survivors_alarmed_%": 100 * (alarmed & SURV & mask).sum() / max((SURV & mask).sum(), 1)}
        for nm, g in (("tipping", tilt), ("sinking", sink)):
            gg = f & g
            r[f"warned_{nm}_%"] = 100 * (np.isfinite(w) & gg).sum() / max(gg.sum(), 1)
        out[name] = r
    return out


ORIG = (pred.caution_thr, pred.imminent_thr)
allmask = np.ones(N, bool)
base_all = evaluate(allmask, ORIG)

# ------------------------------------------------------------------ 3. re-tune on K healthy MuJoCo robots, test on the rest
hidx = np.flatnonzero(HEALTHY)
Ks = [int(k) for k in a.ks.split(",")]
if a.main_k not in Ks:
    Ks.append(a.main_k)
rows = {}
for K in sorted(Ks):
    if K > len(hidx) - 50:
        print(f"  K={K}: not enough healthy robots, skipped")
        continue
    per = []
    for d in range(a.draws):
        cal = np.random.default_rng(1000 * K + d).choice(hidx, K, replace=False)
        thr = tuple(ce.threshold_for_rate(S[k][cal], RATE[k]) for k in (0, 1))
        mask = np.ones(N, bool)
        mask[cal] = False
        per.append({"thr": thr, "orig": evaluate(mask, ORIG), "new": evaluate(mask, thr)})
    rows[K] = per


def ms(vals):
    v = np.array(vals, float)
    return float(np.nanmean(v)), float(np.nanstd(v))


res = {"model": a.model, "stride": a.stride, "healthy_isaac_budget_%": [100 * RATE[0], 100 * RATE[1]], "original_thresholds": list(ORIG),
       "zero_shot_all_robots": base_all, "by_K": {}}
print("\nEXTRA EXPERIMENT - alarm thresholds re-tuned on a little healthy MuJoCo data (model weights unchanged, no falls used)")
print(f"(mean +- sd over {a.draws} random calibration sets; test = all other MuJoCo robots; healthy robots in the test set = the healthy ones NOT used for calibration)\n")
for lvl in ("caution", "imminent"):
    print(f"  {lvl.upper()} level  (original threshold {ORIG[0 if lvl == 'caution' else 1]:.3f})")
    print(f"  {'K healthy':>9s}  {'new threshold':>15s}  {'falls warned %':>25s}  {'healthy alarmed %':>25s}  {'survivors alarmed %':>25s}  {'median lead s':>14s}")
    print(f"  {'':9s}  {'':>15s}  {'original  ->  re-tuned':>25s}  {'original  ->  re-tuned':>25s}  {'original  ->  re-tuned':>25s}  {'orig -> new':>14s}")
    for K, per in rows.items():
        th = ms([p["thr"][0 if lvl == "caution" else 1] for p in per])
        g = lambda v, k: ms([p[v][lvl][k] for p in per])
        w0, w1, h0, h1, s0, s1, l0, l1 = g("orig", "warned_%"), g("new", "warned_%"), g("orig", "healthy_alarmed_%"), g("new", "healthy_alarmed_%"), \
            g("orig", "survivors_alarmed_%"), g("new", "survivors_alarmed_%"), g("orig", "median_lead_s"), g("new", "median_lead_s")
        mark = "  <- main" if K == a.main_k else ""
        print(f"  {K:9d}  {th[0]:7.3f} +- {th[1]:5.3f}  {w0[0]:7.1f} -> {w1[0]:5.1f} (+-{w1[1]:3.1f})  {h0[0]:7.1f} -> {h1[0]:5.1f} (+-{h1[1]:3.1f})  "
              f"{s0[0]:7.1f} -> {s1[0]:5.1f} (+-{s1[1]:3.1f})  {l0[0]:5.2f} -> {l1[0]:4.2f}{mark}")
        res["by_K"].setdefault(str(K), {})[lvl] = {"threshold_mean_sd": th, "warned_%": [w0, w1], "healthy_alarmed_%": [h0, h1],
                                                  "survivors_alarmed_%": [s0, s1], "median_lead_s": [l0, l1]}
    print()
K = a.main_k
if K in rows:
    print(f"  IMMINENT level, by fall type (K={K}, falls warned %):   original   ->   re-tuned")
    for nm in ("tipping", "sinking"):
        o, n_ = ms([p["orig"]["imminent"][f"warned_{nm}_%"] for p in rows[K]]), ms([p["new"]["imminent"][f"warned_{nm}_%"] for p in rows[K]])
        print(f"      {nm:8s} falls: {o[0]:6.1f} %  ->  {n_[0]:5.1f} % (+-{n_[1]:3.1f})")
        res["by_K"][str(K)].setdefault("imminent_by_type", {})[nm] = [o, n_]
print("\n  Reference: original thresholds on ALL MuJoCo robots (this script's own 0.1-s alarm check):")
for lvl in ("caution", "imminent"):
    b = base_all[lvl]
    print(f"      {lvl:9s} falls warned {b['warned_%']:5.1f} %   healthy alarmed {b['healthy_alarmed_%']:5.1f} %   survivors alarmed {b['survivors_alarmed_%']:5.1f} %"
          f"   median lead {b['median_lead_s']:.2f} s")
print("\n  LABEL FOR THE PAPER: this is an extra experiment (thresholds re-tuned with a little healthy target-simulator data).")
print("  The main sim-to-sim result stays the zero-shot one (nothing re-tuned).")
json.dump(res, open(os.path.join(R, f"threshold_retune_{a.model}.json"), "w"), indent=1)
print(f"\nsaved {R}/threshold_retune_{a.model}.json")
