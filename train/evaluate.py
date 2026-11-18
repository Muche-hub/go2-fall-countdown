"""evaluate.py - score a trained model. The same scoring is used for both models.

What is measured (every step is scored, stride 1, like a robot predicting every control step):
  1. Per lead time h (0.5, 1.0, ... s): "will it fall within h?"  -> AUROC, average precision (AP),
     precision / recall / F1 at threshold 0.5, Brier score.   Rows whose answer is unknown (skip) are left out.
  2. Calibration: are the predicted chances honest? (reliability bins, expected calibration error)
  3. Countdown: predicted time-to-fall (first box where the chance passes 50%) vs the true time-to-fall.
  4. Episode alarms: alarm = chance of falling within the whole window H >= threshold.
       - an alarm is correct if the robot really falls within H after it, otherwise it is a false alarm
       - fallers: warned? how many seconds before the fall?
       - false alarms: % of healthy runs with any alarm, and false alarms per hour of safe walking
  5. The same, split by cause group, number of causes, terrain, and sudden vs gradual onset.

Run on its own (e.g. later on the locked test set, with the run's saved standardization):
    python train/evaluate.py --run results/lstm_full_labels_w100_s0 --cache data/full_cache --split val
    # at the very end:  --cache data/locked_cache --split test --labels locked_labels
"""
import argparse
import json
import os

import numpy as np

HORIZONS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


# ---------- basic metrics (numpy only) ----------

def _avg_ranks(x):
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty_like(sorter); inv[sorter] = np.arange(len(x))
    xs = x[sorter]
    obs = np.r_[True, xs[1:] != xs[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def auroc(score, label):
    label = label.astype(bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _avg_ranks(score.astype(np.float64))
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(score, label):
    label = label.astype(bool)
    if label.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    l = label[order]
    tp = np.cumsum(l)
    prec = tp / np.arange(1, len(l) + 1)
    return float(prec[l].mean())


def prf(score, label, thr):
    pred = score >= thr
    label = label.astype(bool)
    tp = int((pred & label).sum()); fp = int((pred & ~label).sum()); fn = int((~pred & label).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (tp and p + r) else 0.0
    return p, r, f


def best_f1(score, label):
    order = np.argsort(-score, kind="mergesort")
    l = label[order].astype(bool)
    tp = np.cumsum(l); fp = np.cumsum(~l); P = l.sum()
    if P == 0:
        return float("nan"), float("nan")
    f1 = 2 * tp / (tp + fp + P)
    i = int(np.argmax(f1))
    return float(f1[i]), float(score[order][i])


def calibration(score, label, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(score, edges) - 1, 0, n_bins - 1)
    rows, ece = [], 0.0
    for k in range(n_bins):
        m = b == k
        if m.sum() == 0:
            continue
        ps, obs = float(score[m].mean()), float(label[m].mean())
        rows.append({"bin": f"{edges[k]:.1f}-{edges[k + 1]:.1f}", "n": int(m.sum()), "pred": ps, "observed": obs})
        ece += m.sum() / len(score) * abs(ps - obs)
    return rows, float(ece)


def fall_chance(D):
    """danger rates (N, n_box) -> chance of falling within box 1..k (N, n_box)."""
    return 1.0 - np.cumprod(1.0 - D.astype(np.float64), axis=1)


def countdown_from_chance(C, box, level=0.5):
    hit = C >= level
    first = np.where(hit.any(1), hit.argmax(1), -1)
    return np.where(first >= 0, (first + 1) * box, np.inf)


# ---------- the full report ----------

def horizon_rows(C, Y, box, horizons):
    """Binary question per lead time h: does the robot fall within h?"""
    out = []
    n_box = Y.shape[1]
    for h in horizons:
        k = int(round(h / box))
        if k < 1 or k > n_box:
            continue
        yk = Y[:, :k]
        pos = (yk == 1).any(1)
        neg = (yk == 0).all(1)
        keep = pos | neg
        s, l = C[keep, k - 1], pos[keep]
        p, r, f = prf(s, l, 0.5)
        bf, bt = best_f1(s, l)
        out.append({"h": h, "n": int(keep.sum()), "pos_share": float(l.mean()),
                    "auroc": auroc(s, l), "ap": average_precision(s, l),
                    "precision@0.5": p, "recall@0.5": r, "f1@0.5": f,
                    "best_f1": bf, "best_thr": bt, "brier": float(np.mean((s - l) ** 2))})
    return out


def episode_alarms(alarm, t_end, owner, meta, eps, H):
    """alarm: bool per scored row.
    An alarm is CORRECT if the robot really falls within the window H after it, otherwise it is FALSE.
    (So healthy runs can only have false alarms, and a faller's alarm more than H before its fall is false.)
    Warning time of a faller = fall time - first alarm inside the last H seconds before the fall."""
    res = {}
    for e in eps:
        m = meta[e]
        sel = owner == e
        a, t = alarm[sel], t_end[sel]
        step = t[1] - t[0] if len(t) > 1 else 0.02
        if m["fell"]:
            tau = m["fall_time"] - t
            danger = (tau > 0) & (tau <= H + 1e-9)
        else:
            danger = np.zeros(len(t), bool)
        onsets = a & ~np.r_[False, a[:-1]]
        r = {"false_alarm_onsets": int((onsets & ~danger).sum()),
             "safe_s": float((~danger).sum() * step),
             "any_false_alarm": bool((a & ~danger).any()),
             "alarm_after_cause": bool((a & (t >= m["first_cause_time"])).any()) if m["n_causes"] > 0 else False}
        if m["fell"]:
            hit = a & danger
            r["warning_s"] = float(m["fall_time"] - t[hit][0]) if hit.any() else float("nan")
        res[e] = r
    return res


def summarize_alarms(res, meta, eps):
    fallers = [e for e in eps if meta[e]["fell"]]
    healthy = [e for e in eps if meta[e]["n_causes"] == 0]
    survivors = [e for e in eps if meta[e]["n_causes"] > 0 and not meta[e]["fell"]]
    w = np.array([res[e]["warning_s"] for e in fallers]) if fallers else np.zeros(0)
    warned = np.isfinite(w)
    safe_s = sum(res[e]["safe_s"] for e in eps)
    onsets = sum(res[e]["false_alarm_onsets"] for e in eps)
    nan = float("nan")
    return {"n_fallers": len(fallers), "n_healthy": len(healthy), "n_fault_survivors": len(survivors),
            "fallers_warned_%": 100 * float(warned.mean()) if len(w) else nan,
            "warned_>=0.5s_%": 100 * float((w >= 0.5).mean()) if len(w) else nan,
            "warned_>=1s_%": 100 * float((w >= 1.0).mean()) if len(w) else nan,
            "warned_>=2s_%": 100 * float((w >= 2.0).mean()) if len(w) else nan,
            "median_warning_s": float(np.median(w[warned])) if warned.any() else nan,
            "healthy_with_false_alarm_%": 100 * float(np.mean([res[e]["any_false_alarm"] for e in healthy])) if healthy else nan,
            "false_alarms_per_hour": onsets / (safe_s / 3600) if safe_s > 0 else nan,
            "fault_survivors_alarmed_%": 100 * float(np.mean([res[e]["alarm_after_cause"] for e in survivors])) if survivors else nan}


def countdown_rows(C, t_end, owner, meta, box, n_box):
    H = n_box * box
    ft = np.array([meta[e]["fall_time"] if meta[e]["fell"] else np.nan for e in range(len(meta))])[owner]
    tau = ft - t_end
    pred = countdown_from_chance(C, box)
    inside = np.isfinite(tau) & (tau > 0) & (tau <= H + 1e-9)
    outside = ~inside
    rows = []
    edges = np.arange(0, H + 1e-9, 0.5)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = inside & (tau > lo) & (tau <= hi)
        if m.sum() == 0:
            continue
        p = pred[m]
        fin = np.isfinite(p)
        rows.append({"true_s": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                     "said_safe_%": 100 * float((~fin).mean()),
                     "median_pred_s": float(np.median(p[fin])) if fin.any() else float("nan"),
                     "mae_s": float(np.mean(np.abs(p[fin] - tau[m][fin]))) if fin.any() else float("nan")})
    fin = np.isfinite(pred[inside])
    summary = {"rows_with_fall_ahead": int(inside.sum()),
               "mae_s": float(np.mean(np.abs(pred[inside][fin] - tau[inside][fin]))) if fin.any() else float("nan"),
               "said_safe_%": 100 * float((~fin).mean()) if inside.any() else float("nan"),
               "false_countdown_%": 100 * float(np.isfinite(pred[outside]).mean()) if outside.any() else float("nan")}
    return rows, summary, tau, pred


def subgroup_rows(C, Y, owner, meta, eps, res, box, key_fn):
    n_box = Y.shape[1]
    k1, kH = int(round(1.0 / box)), n_box
    groups = {}
    for e in eps:
        groups.setdefault(key_fn(meta[e]), []).append(e)
    out = []
    ep_mask = np.zeros(len(meta), bool)
    for g in sorted(groups):
        es = groups[g]
        ep_mask[:] = False; ep_mask[es] = True
        sel = ep_mask[owner]
        row = {"group": g, "episodes": len(es), "fell_%": 100 * float(np.mean([meta[e]["fell"] for e in es]))}
        for name, k in (("auroc_1s", k1), (f"auroc_{kH * box:g}s", kH)):
            yk = Y[sel, :k]
            pos = (yk == 1).any(1); neg = (yk == 0).all(1); keep = pos | neg
            row[name] = auroc(C[sel][keep, k - 1], pos[keep])
        f = [e for e in es if meta[e]["fell"]]
        w = np.array([res[e]["warning_s"] for e in f])
        row["warned_%"] = 100 * float(np.isfinite(w).mean()) if len(f) else float("nan")
        row["median_warning_s"] = float(np.nanmedian(w)) if np.isfinite(w).any() else float("nan")
        h = [e for e in es if meta[e]["n_causes"] == 0]
        row["false_alarm_%"] = 100 * float(np.mean([res[e]["any_false_alarm"] for e in h])) if h else float("nan")
        out.append(row)
    return out


def full_report(D, Y, ends, owner, ep_start, meta, eps, box, dt, alarm_thr=0.5):
    n_box = Y.shape[1]
    C = fall_chance(D)
    t_end = (ends - ep_start[owner]) * dt
    rep = {"n_scored_steps": int(len(ends)), "n_episodes": int(len(eps)), "alarm_threshold": alarm_thr,
           "window_s": n_box * box}
    rep["by_lead_time"] = horizon_rows(C, Y, box, [h for h in HORIZONS if h <= n_box * box + 1e-9])
    cal = {}
    for h in (1.0, n_box * box):
        k = int(round(h / box))
        yk = Y[:, :k]; pos = (yk == 1).any(1); keep = pos | (yk == 0).all(1)
        rows, ece = calibration(C[keep, k - 1], pos[keep].astype(float))
        cal[f"{h:g}s"] = {"ece": ece, "bins": rows}
    rep["calibration"] = cal
    cd_rows, cd_sum, tau, pred = countdown_rows(C, t_end, owner, meta, box, n_box)
    rep["countdown"] = {"summary": cd_sum, "by_true_time": cd_rows}
    alarm = C[:, -1] >= alarm_thr
    res = episode_alarms(alarm, t_end, owner, meta, eps, n_box * box)
    rep["alarms"] = summarize_alarms(res, meta, eps)

    def single(m):
        return m["group"] if m["n_causes"] <= 1 else f"mix of {m['n_causes']}"
    rep["by_cause"] = subgroup_rows(C, Y, owner, meta, eps, res, box, single)
    rep["by_n_causes"] = subgroup_rows(C, Y, owner, meta, eps, res, box, lambda m: f"{m['n_causes']} causes")
    rep["by_terrain"] = subgroup_rows(C, Y, owner, meta, eps, res, box, lambda m: m["terrain"])
    rep["by_onset"] = subgroup_rows(C, Y, owner, meta, eps, res, box, lambda m: m["onset_type"])
    return rep, {"C": C, "t_end": t_end, "tau": tau, "pred": pred}


def _fmt(v):
    if isinstance(v, float):
        return "  nan" if np.isnan(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def table(rows, cols):
    lines = ["  ".join(f"{c:>14s}" for c in cols)]
    for r in rows:
        lines.append("  ".join(f"{_fmt(r.get(c, '')):>14s}" for c in cols))
    return "\n".join(lines)


def report_text(rep, title):
    L = [f"=== {title} ===",
         f"scored steps {rep['n_scored_steps']:,}   episodes {rep['n_episodes']}   window {rep['window_s']:g} s   "
         f"alarm threshold {rep['alarm_threshold']}", "",
         "1) Will it fall within h?  (every step scored; unknown rows left out)",
         table(rep["by_lead_time"], ["h", "n", "pos_share", "auroc", "ap", "precision@0.5", "recall@0.5", "f1@0.5", "brier"]), "",
         "2) Calibration (expected calibration error, lower = more honest chances): "
         + ", ".join(f"{k}: {v['ece']:.4f}" for k, v in rep["calibration"].items()), "",
         "3) Countdown (true time-to-fall vs predicted)",
         "   " + ", ".join(f"{k} {_fmt(v)}" for k, v in rep["countdown"]["summary"].items()),
         table(rep["countdown"]["by_true_time"], ["true_s", "n", "said_safe_%", "median_pred_s", "mae_s"]), "",
         "4) Episode alarms",
         "   " + "\n   ".join(f"{k}: {_fmt(v)}" for k, v in rep["alarms"].items()), ""]
    cols = ["group", "episodes", "fell_%", "auroc_1s", f"auroc_{rep['window_s']:g}s", "warned_%", "median_warning_s", "false_alarm_%"]
    for key, name in (("by_cause", "cause"), ("by_n_causes", "number of causes"), ("by_terrain", "terrain"), ("by_onset", "onset")):
        L += [f"5) By {name}", table(rep[key], cols), ""]
    return "\n".join(L)


def plots(rep, extra, Y, owner, meta, eps, out_dir, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as ex:                                     # plotting is optional
        print(f"(no plots: {ex})")
        return
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    hr = rep["by_lead_time"]
    hs = [r["h"] for r in hr]
    ax[0, 0].plot(hs, [r["auroc"] for r in hr], "o-", label="AUROC")
    ax[0, 0].plot(hs, [r["ap"] for r in hr], "s-", label="average precision")
    ax[0, 0].plot(hs, [r["pos_share"] for r in hr], ":", color="gray", label="share of positives (chance AP)")
    ax[0, 0].set(xlabel="lead time h [s]", ylabel="score", title="Fall within h?", ylim=(0, 1.02)); ax[0, 0].legend(fontsize=8)
    for k, v in rep["calibration"].items():
        b = v["bins"]
        ax[0, 1].plot([r["pred"] for r in b], [r["observed"] for r in b], "o-", label=f"within {k} (ECE {v['ece']:.3f})")
    ax[0, 1].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0, 1].set(xlabel="predicted chance", ylabel="observed share", title="Calibration"); ax[0, 1].legend(fontsize=8)
    tau, pred = extra["tau"], extra["pred"]
    H = rep["window_s"]
    m = np.isfinite(tau) & (tau > 0) & (tau <= H)
    bins = np.arange(0, H + 1e-9, 0.1)
    mid, med, q1, q3 = [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = m & (tau > lo) & (tau <= hi)
        p = np.where(np.isfinite(pred[s]), pred[s], H + 0.2)       # 'safe' drawn just above the window
        if len(p):
            mid.append((lo + hi) / 2); med.append(np.median(p)); q1.append(np.percentile(p, 25)); q3.append(np.percentile(p, 75))
    ax[1, 0].fill_between(mid, q1, q3, alpha=0.3, label="middle 50%")
    ax[1, 0].plot(mid, med, label="median prediction"); ax[1, 0].plot([0, H], [0, H], "k:", lw=1, label="perfect")
    ax[1, 0].set(xlabel="true time to fall [s]", ylabel="predicted countdown [s]", title="Countdown (above window = 'safe')")
    ax[1, 0].legend(fontsize=8)
    C, t_end = extra["C"], extra["t_end"]
    shown = []
    for want in ("gradual", "sudden"):
        cand = [e for e in eps if meta[e]["fell"] and meta[e]["onset_type"] == want]
        if cand:
            shown.append(cand[len(cand) // 2])
    cand = [e for e in eps if meta[e]["n_causes"] == 0]
    if cand:
        shown.append(cand[len(cand) // 2])
    for e in shown:
        s = owner == e
        lab = f"{meta[e]['group']} / {meta[e]['terrain']} ({meta[e]['onset_type']})"
        line, = ax[1, 1].plot(t_end[s], C[s, -1], label=lab)
        if meta[e]["fell"]:
            ax[1, 1].axvline(meta[e]["fall_time"], color=line.get_color(), ls="--", lw=1)
        if meta[e]["n_causes"] > 0:
            ax[1, 1].axvline(meta[e]["first_cause_time"], color=line.get_color(), ls=":", lw=1)
    ax[1, 1].axhline(rep["alarm_threshold"], color="k", lw=0.8)
    ax[1, 1].set(xlabel="time [s]", ylabel=f"chance of fall within {H:g} s", ylim=(0, 1.02),
                 title="Examples (dotted = first cause, dashed = fall)")
    ax[1, 1].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "evaluation.png"), dpi=130)
    plt.close(fig)


# ---------- running a model over every step (torch) ----------

def predict(model, batcher, ends, batch=4096):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ends), batch):
            x, _ = batcher.get(ends[i:i + batch])
            out.append(torch.sigmoid(model(x)).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, batcher.Y.shape[1]), np.float32)


def evaluate_run(run_dir, cache_path, split, device="cuda", alarm_thr=None, tag=None, labels=None):
    """Load a finished run (model + its saved standardization) and score it on one split of a cache."""
    import torch
    from data import Cache, WindowBatcher, standardize, window_ends
    from models import build_model
    with open(os.path.join(run_dir, "config.json")) as fh:
        cfg = json.load(fh)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    cache = Cache(cache_path, labels or cfg["labels"])
    if cache.n_box != ck["n_box"]:
        raise SystemExit(f"label set has {cache.n_box} boxes but the model has {ck['n_box']}")
    args = argparse.Namespace(**cfg)
    model = build_model(cfg["model"], len(cache.signals), cache.n_box, args)
    model.load_state_dict(ck["model"])
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(dev)
    Z, clipped = standardize(cache.X, np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32))
    batcher = WindowBatcher(Z, cache.Y, cfg["win"], dev, dev if cfg.get("data_on_gpu", True) and dev.type == "cuda" else torch.device("cpu"))
    eps = cache.episodes(split)
    ends, owner = window_ends(cache, eps, cfg["win"], stride=1)
    D = predict(model, batcher, ends)
    thr = cfg.get("alarm_thr", 0.5) if alarm_thr is None else alarm_thr
    rep, extra = full_report(D, cache.Y[ends], ends, owner, cache.ep_start, cache.meta, eps, cache.box, cache.dt, thr)
    rep["clipped_share"] = clipped
    tag = tag or split
    title = f"{os.path.basename(run_dir.rstrip('/'))}  on  {split}"
    with open(os.path.join(run_dir, f"metrics_{tag}.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    txt = report_text(rep, title)
    with open(os.path.join(run_dir, f"report_{tag}.txt"), "w") as fh:
        fh.write(txt)
    plots(rep, extra, cache.Y[ends], owner, cache.meta, eps, run_dir, title)
    if os.path.exists(os.path.join(run_dir, "evaluation.png")):
        os.replace(os.path.join(run_dir, "evaluation.png"), os.path.join(run_dir, f"evaluation_{tag}.png"))
    print(txt)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<run name>")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", default="val", help="val, or test for the locked set")
    ap.add_argument("--alarm_thr", type=float, default=None)
    ap.add_argument("--labels", default=None, help="label set name in the cache (default: the one used in training)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    evaluate_run(os.path.expanduser(a.run), a.cache, a.split, a.device, a.alarm_thr, labels=a.labels)


if __name__ == "__main__":
    main()
