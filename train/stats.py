"""stats.py - Step 1: confidence intervals, significance tests and survival scores (locked test set).

    python train/stats.py                     (all model groups found)
    python train/stats.py --boot 200          (number of bootstrap resamples, default 200)

What it computes, for every model group (5 seeds each):
  * AUROC and AP at 0.5 / 1 / 2 / 3 s, with 95% bootstrap confidence intervals.
    Bootstrap = resample the TEST EPISODES with replacement (episodes, not steps, because steps of one
    episode are not independent); in every resample the score is averaged over the 5 seeds, so the
    interval covers both training randomness and which robots happened to be tested.
  * Paired comparison with the LSTM on the SAME resamples: difference, its 95% CI, two-sided p-value.
  * C-index (Harrell): for pairs of moments where one robot falls sooner than the other is known to
    stay up, how often the sooner one got the higher risk score (risk = chance of falling within 3 s).
  * Integrated Brier score over lead times 0.1 ... 3 s (moments whose outcome by h is known).
Steps are taken every 0.1 s (every 5th step) for speed; this changes the numbers very little.
Per-step predictions are cached in results/<run>/pred_test_s5.npz for later steps.
Writes results/stats_test.json and results/stats_test.csv.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402

ROOT = os.path.expanduser("~/go2_fall_countdown")
RES = f"{ROOT}/results"
CACHE, LABELS, SPLIT = f"{ROOT}/data/locked_cache", "locked_labels", "test"
STRIDE = 5
SETS = {
    # main table: models as chosen (neural nets trained with noise), clean test data
    "main": {"LSTM": ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)],
             "LogReg": ["tune/logreg"] + [f"seeds/logreg_s{s}" for s in range(1, 5)],
             "MLP": [f"baselines/mlp_s{s}" for s in range(5)],
             "TCN": [f"baselines/tcn_s{s}" for s in range(5)],
             "Tilt rule": [f"baselines/tilt_s{s}" for s in range(5)]},
    # matched condition 1: every model trained WITHOUT noise, tested on clean data
    "clean": {"LSTM": ["tune/h64_d03_wd1e-3"] + [f"fair/lstm_clean_s{s}" for s in range(1, 5)],
              "LogReg": ["tune/logreg"] + [f"seeds/logreg_s{s}" for s in range(1, 5)],
              "MLP": [f"fair/mlp_clean_s{s}" for s in range(5)],
              "TCN": [f"fair/tcn_clean_s{s}" for s in range(5)],
              "Tilt rule": [f"baselines/tilt_s{s}" for s in range(5)]},
    # matched condition 2: every model trained WITH noise, tested with the same noise (use --corrupt noise=1)
    "noisy": {"LSTM": ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)],
              "LogReg": [f"fair/logreg_noise_s{s}" for s in range(5)],
              "MLP": [f"baselines/mlp_s{s}" for s in range(5)],
              "TCN": [f"baselines/tcn_s{s}" for s in range(5)],
              "Tilt rule": [f"fair/tilt_noise_s{s}" for s in range(5)]},
}
GROUPS = SETS["main"]
CORRUPT = None          # e.g. "noise=1": the same corrupted test data (fixed seed) for every model
REF = "LSTM"
HS = [0.5, 1.0, 2.0, 3.0]


def predict_cached(run):
    """Chance-of-fall curves C (N, n_box) on every 5th scored step of the locked set, cached on disk."""
    suffix = "" if not CORRUPT else "_" + CORRUPT.replace("=", "").replace(",", "_").replace(".", "p")
    path = os.path.join(RES, run, f"pred_{SPLIT}_s{STRIDE}{suffix}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    import argparse as ap_
    import torch
    from data import Cache, WindowBatcher, corrupt, parse_spec, select_signals, standardize, window_ends
    from models import build_model
    rd = os.path.join(RES, run)
    cfg = json.load(open(os.path.join(rd, "config.json")))
    ck = torch.load(os.path.join(rd, "best.pt"), map_location="cpu", weights_only=False)
    cache = Cache(CACHE, LABELS)
    select_signals(cache, cfg.get("signals", "all"))
    model = build_model(cfg["model"], len(cache.signals), cache.n_box, ap_.Namespace(**cfg))
    model.load_state_dict(ck["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    X = cache.X if not CORRUPT else corrupt(cache.X, cache.ep_start, cache.signals, parse_spec(CORRUPT), seed=0)
    Z, _ = standardize(X, np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32))
    b = WindowBatcher(Z, cache.Y, cfg["win"], dev, dev)
    eps = cache.episodes(SPLIT)
    ends, owner = window_ends(cache, eps, cfg["win"], stride=1, first=cfg.get("score_from_step", 0))
    ends, owner = ends[::STRIDE], owner[::STRIDE]
    C = ev.fall_chance(ev.predict(model, b, ends)).astype(np.float32)
    out = {"C": C, "Y": cache.Y[ends], "owner": owner, "t": ((ends - cache.ep_start[owner]) * cache.dt).astype(np.float32)}
    np.savez_compressed(path, **out)
    del b
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def episode_meta():
    from data import Cache
    return Cache(CACHE, LABELS).meta


# ---------------- scores ----------------

def horizon_masks(Y, box=0.1):
    """For each lead time h: which rows have a known answer, and the answer."""
    out = {}
    for h in HS:
        k = int(round(h / box))
        yk = Y[:, :k]
        pos = (yk == 1).any(1)
        keep = pos | (yk == 0).all(1)
        out[h] = (k, keep, pos)
    return out


def scores(C, masks, rows):
    """AUROC and AP at each lead time, on a (possibly resampled) set of row indices."""
    r = {}
    for h, (k, keep, pos) in masks.items():
        sel = rows[keep[rows]]
        s, l = C[sel, k - 1], pos[sel]
        r[f"AUROC {h:g} s"] = ev.auroc(s, l)
        r[f"AP {h:g} s"] = ev.average_precision(s, l)
    return r


def c_index(risk, time, event):
    """Harrell's C, O(n log n). Comparable pair: i has an event at time_i and j is known to last longer
    (time_j > time_i, event or censored). Concordant if risk_i > risk_j; ties in risk count 1/2."""
    order = np.argsort(-time, kind="mergesort")             # longest first
    risk, time, event = risk[order], time[order], event[order]
    ranks = np.searchsorted(np.unique(risk), risk) + 1      # 1..m
    m = int(ranks.max())
    tree = np.zeros(m + 1, np.int64)

    def add(i):
        while i <= m:
            tree[i] += 1; i += i & -i

    def count(i):                                           # how many inserted with rank <= i
        s = 0
        while i > 0:
            s += tree[i]; i -= i & -i
        return s
    conc = ties = total = 0.0
    n_in = 0
    i = 0
    n = len(time)
    while i < n:
        j = i
        while j < n and time[j] == time[i]:                 # same time: not comparable with each other
            j += 1
        for q in range(i, j):
            if event[q]:
                lo, eq = count(ranks[q] - 1), count(ranks[q]) - count(ranks[q] - 1)
                conc += lo; ties += eq; total += n_in
        for q in range(i, j):
            add(ranks[q]); n_in += 1
        i = j
    return (conc + 0.5 * ties) / total if total else float("nan")


def survival_times(t, owner, meta):
    ft = np.array([m["fall_time"] if m["fell"] else np.nan for m in meta])[owner]
    et = np.array([m["end_time"] for m in meta])[owner]
    event = np.isfinite(ft) & (ft > t)
    time = np.where(np.isfinite(ft), ft - t, et - t)
    keep = time > 0
    return time, event, keep


def integrated_brier(C, Y, box=0.1):
    bs = []
    for k in range(1, C.shape[1] + 1):
        yk = Y[:, :k]
        pos = (yk == 1).any(1); keep = pos | (yk == 0).all(1)
        bs.append(np.mean((C[keep, k - 1] - pos[keep]) ** 2))
    return float(np.mean(bs))


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", default="main", choices=list(SETS), help="which group of models")
    ap.add_argument("--corrupt", default=None, help="score on corrupted test data, e.g. noise=1")
    a = ap.parse_args()
    global GROUPS, CORRUPT
    GROUPS, CORRUPT = SETS[a.set], a.corrupt
    out_name = "stats_test" if a.set == "main" and not a.corrupt else f"stats_test_{a.set}" + (f"_{a.corrupt.replace('=', '')}" if a.corrupt else "")
    meta = episode_meta()

    groups = {}
    for g, runs in GROUPS.items():
        have = [r for r in runs if os.path.exists(os.path.join(RES, r, "best.pt"))]
        if have:
            print(f"{g}: {len(have)} run(s)")
            groups[g] = [predict_cached(r) for r in have]
    if REF not in groups:
        sys.exit("LSTM runs not found")

    base = groups[REF][0]
    Y, owner, t = base["Y"], base["owner"], base["t"]
    for g, ps in groups.items():                            # every model must be scored on the same rows
        for p in ps:
            if len(p["owner"]) != len(owner) or not np.array_equal(p["owner"], owner):
                sys.exit(f"{g}: scored rows differ from the LSTM's (different window?)")
    masks = horizon_masks(Y)
    eps = np.unique(owner)
    starts = np.searchsorted(owner, eps)
    stops = np.r_[starts[1:], len(owner)]
    all_rows = np.arange(len(owner))

    # point estimates (mean over seeds)
    time, event, kt = survival_times(t, owner, meta)
    point = {}
    for g, ps in groups.items():
        per = [scores(p["C"], masks, all_rows) for p in ps]
        ci = [c_index(p["C"][kt, -1].astype(np.float64), time[kt], event[kt]) for p in ps]
        ib = [integrated_brier(p["C"], Y) for p in ps]
        point[g] = {k: (float(np.mean([x[k] for x in per])), float(np.std([x[k] for x in per], ddof=1)) if len(per) > 1 else 0.0)
                    for k in per[0]}
        point[g]["C-index"] = (float(np.mean(ci)), float(np.std(ci, ddof=1)) if len(ci) > 1 else 0.0)
        point[g]["Integrated Brier"] = (float(np.mean(ib)), float(np.std(ib, ddof=1)) if len(ib) > 1 else 0.0)
        print(f"  point estimates done: {g}")

    # bootstrap over episodes
    rng = np.random.default_rng(a.seed)
    keys = list(scores(groups[REF][0]["C"], masks, all_rows[:1000]).keys())
    boot = {g: {k: [] for k in keys} for g in groups}
    for b in range(a.boot):
        pick = rng.integers(0, len(eps), len(eps))
        rows = np.concatenate([np.arange(starts[i], stops[i]) for i in pick])
        for g, ps in groups.items():
            per = [scores(p["C"], masks, rows) for p in ps]
            for k in keys:
                boot[g][k].append(np.mean([x[k] for x in per]))
        if (b + 1) % 20 == 0:
            print(f"  bootstrap {b + 1} / {a.boot}")

    out, rows_csv = {"n_episodes": int(len(eps)), "n_rows": int(len(owner)), "stride_steps": STRIDE,
                     "n_boot": a.boot, "groups": {}}, []
    for g in groups:
        out["groups"][g] = {"n_runs": len(groups[g])}
        for k in keys + ["C-index", "Integrated Brier"]:
            mu, sd = point[g][k]
            d = {"mean": mu, "seed_sd": sd}
            if k in keys:
                v = np.array(boot[g][k])
                d["ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                if g != REF:
                    diff = np.array(boot[REF][k]) - v
                    d["diff_vs_LSTM"] = float(point[REF][k][0] - mu)
                    d["diff_ci95"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
                    d["p_two_sided"] = float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))
            out["groups"][g][k] = d
            rows_csv.append({"model": g, "metric": k, **{x: (json.dumps(y) if isinstance(y, list) else y) for x, y in d.items()}})
    out["set"], out["corrupt"] = a.set, a.corrupt
    with open(os.path.join(RES, out_name + ".json"), "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(RES, out_name + ".csv"), "w", newline="") as fh:
        fields = ["model", "metric", "mean", "seed_sd", "ci95", "diff_vs_LSTM", "diff_ci95", "p_two_sided"]
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows_csv)

    # print
    print(f"\nlocked test: {len(eps)} episodes, every {STRIDE}th step, {a.boot} bootstrap resamples of episodes"
          f"   [model set: {a.set}; test data: {a.corrupt or 'clean'}]")
    for k in keys + ["C-index", "Integrated Brier"]:
        print(f"\n{k}")
        for g in groups:
            d = out["groups"][g][k]
            s = f"  {g:15s} {d['mean']:.3f}"
            if "ci95" in d:
                s += f"  [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"
            if "diff_ci95" in d:
                p = d["p_two_sided"]
                s += f"   LSTM - {g}: {d['diff_vs_LSTM']:+.3f} [{d['diff_ci95'][0]:+.3f}, {d['diff_ci95'][1]:+.3f}]  p {'< ' + str(round(2 / a.boot, 3)) if p == 0 else '= ' + format(p, '.3f')}"
            print(s)
    print(f"\nsaved {RES}/{out_name}.json and .csv")


if __name__ == "__main__":
    main()
