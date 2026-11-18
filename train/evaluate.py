"""evaluate.py - score a trained model. The same scoring is used for both models.

What is measured (every step is scored, stride 1, like a robot predicting every control step):
  1. Per lead time h (0.5, 1.0, ... s): "will it fall within h?"  -> AUROC, average precision (AP),
     precision / recall / F1 at threshold 0.5, Brier score.   Rows whose answer is unknown (skip) are left out.
  2. Calibration: are the predicted chances honest? (reliability bins, expected calibration error)
  3. Countdown: predicted time-to-fall (first box where the chance passes 50%) vs the true time-to-fall.
  4. Episode alarms: alarm = chance of falling within the whole window H >= operating threshold,
     held for at least `min_on` steps in a row (removes flicker; this delays the alarm by min_on-1 steps).
       - the operating threshold is CHOSEN ON VALIDATION (max F1 for "fall within H") and saved in
         operating.json; the locked test set reuses it unchanged
       - an alarm is correct if the robot really falls within H after it, otherwise it is a false alarm
       - fallers: warned? how many seconds before the fall?
       - false alarms, reported separately for healthy runs and for fault runs, per hour of safe walking
       - sensitivity table: the same for min_on = 1, 5, 10, 25 steps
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


def hold(a, m):
    """True only where the alarm has been on for the last m steps in a row (causal)."""
    if m <= 1:
        return a
    run = np.convolve(a.astype(np.int32), np.ones(m, np.int32))[:len(a)]
    return run >= m


def episode_alarms(alarm, t_end, owner, meta, eps, H, min_on=1):
    """alarm: bool per scored row (raw threshold crossing).
    An alarm is CORRECT if the robot really falls within the window H after it, otherwise it is FALSE.
    Warning time of a faller = fall time - first alarm inside the last H seconds before the fall."""
    res = {}
    for e in eps:
        m = meta[e]
        sel = owner == e
        t = t_end[sel]
        a = hold(alarm[sel], min_on)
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
    faulted = [e for e in eps if meta[e]["n_causes"] > 0]
    survivors = [e for e in faulted if not meta[e]["fell"]]
    w = np.array([res[e]["warning_s"] for e in fallers]) if fallers else np.zeros(0)
    warned = np.isfinite(w)
    nan = float("nan")

    def per_hour(es):
        s = sum(res[e]["safe_s"] for e in es)
        return sum(res[e]["false_alarm_onsets"] for e in es) / (s / 3600) if s > 0 else nan
    return {"n_fallers": len(fallers), "n_healthy": len(healthy), "n_fault_survivors": len(survivors),
            "fallers_warned_%": 100 * float(warned.mean()) if len(w) else nan,
            "warned_>=0.5s_%": 100 * float((w >= 0.5).mean()) if len(w) else nan,
            "warned_>=1s_%": 100 * float((w >= 1.0).mean()) if len(w) else nan,
            "warned_>=2s_%": 100 * float((w >= 2.0).mean()) if len(w) else nan,
            "median_warning_s": float(np.median(w[warned])) if warned.any() else nan,
            "healthy_with_false_alarm_%": 100 * float(np.mean([res[e]["any_false_alarm"] for e in healthy])) if healthy else nan,
            "false_alarms_per_hour_healthy": per_hour(healthy),
            "false_alarms_per_hour_fault_runs": per_hour(faulted),
            "false_alarms_per_hour_all": per_hour(list(eps)),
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


# ---------- two-level alarm: caution (chance within H) and imminent (chance within 1 s) ----------
# Each level: switches ON when its chance has stayed >= on-threshold for `hold` steps in a row,
# and switches OFF only when the chance drops below off = HYST * on (hysteresis, removes flicker).
# Caution threshold  = max F1 for "fall within H" on validation (as before).
# Imminent threshold = chosen on validation: catch as many fallers as possible, within fixed budgets:
#                      healthy runs with any imminent alarm <= IMM_HEALTHY_MAX,
#                      faulty runs that survive with any imminent alarm <= IMM_SURV_MAX.
HYST = 0.7
HOLD = 5
IMM_H = 1.0
IMM_HEALTHY_MAX = 0.02
IMM_SURV_MAX = 0.20
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def _local_index(owner):
    starts = np.r_[0, np.nonzero(np.diff(owner))[0] + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, len(owner)]))
    return np.arange(len(owner)) - first


def rolling_min(c, owner, m):
    """min of the chance over the last m steps of the same episode (-inf until m steps exist)."""
    if m <= 1:
        return c.astype(np.float64)
    from numpy.lib.stride_tricks import sliding_window_view
    r = sliding_window_view(np.r_[np.full(m - 1, np.inf), c.astype(np.float64)], m).min(1)
    r[_local_index(owner) < m - 1] = -np.inf
    return r


def hysteresis_alarm(c, owner, on, off, hold):
    trig = rolling_min(c, owner, hold) >= on
    out = np.zeros(len(c), bool)
    state, prev = False, -1
    cl = c.tolist(); tl = trig.tolist(); ol = owner.tolist()
    for i in range(len(cl)):
        if ol[i] != prev:
            state, prev = False, ol[i]
        if not state:
            if tl[i]:
                state = True
        elif cl[i] < off:
            state = False
        out[i] = state
    return out


def danger_rows(t_end, owner, meta, H):
    ft = np.array([m["fall_time"] if m["fell"] else np.nan for m in meta])[owner]
    tau = ft - t_end
    return np.isfinite(tau) & (tau > 0) & (tau <= H + 1e-9)


def choose_imminent(c1, owner, danger, meta, eps, healthy_max, surv_max, hold):
    """Threshold for the imminent level from a grid, within the false-alarm budgets (validation only)."""
    r = rolling_min(c1, owner, hold)
    n = len(meta)
    mx_d = np.full(n, -np.inf); mx_s = np.full(n, -np.inf)
    np.maximum.at(mx_d, owner[danger], r[danger])
    np.maximum.at(mx_s, owner[~danger], r[~danger])
    healthy = np.array([e for e in eps if meta[e]["n_causes"] == 0], int)
    surv = np.array([e for e in eps if meta[e]["n_causes"] > 0 and not meta[e]["fell"]], int)
    fall = np.array([e for e in eps if meta[e]["fell"]], int)
    curve = []
    for th in GRID:
        curve.append({"thr": float(th),
                      "healthy_alarmed_%": 100 * float(np.mean(mx_s[healthy] >= th)) if len(healthy) else 0.0,
                      "survivors_alarmed_%": 100 * float(np.mean(mx_s[surv] >= th)) if len(surv) else 0.0,
                      "fallers_warned_%": 100 * float(np.mean(mx_d[fall] >= th)) if len(fall) else 0.0})
    ok = [p for p in curve if p["healthy_alarmed_%"] <= 100 * healthy_max and p["survivors_alarmed_%"] <= 100 * surv_max]
    if ok:
        best = max(ok, key=lambda p: (p["fallers_warned_%"], -p["survivors_alarmed_%"], p["thr"]))
        return best["thr"], curve, True
    return float(GRID[-1]), curve, False


def level_summary(alarm, c, t_end, owner, meta, eps, danger):
    nan = float("nan")
    rows = {}
    for e in eps:
        sel = owner == e
        a, t, d = alarm[sel], t_end[sel], danger[sel]
        step = t[1] - t[0] if len(t) > 1 else 0.02
        on = a & ~np.r_[False, a[:-1]]
        m = meta[e]
        after = t >= m["first_cause_time"] if m["n_causes"] > 0 else np.ones(len(t), bool)
        r = {"false_onsets": int((on & ~d).sum()), "safe_s": float((~d).sum() * step),
             "any_false": bool((a & ~d).any()),
             "time_in_alarm": float(a[after].mean()) if after.any() else nan}
        if m["fell"]:
            hit = a & d
            r["warning_s"] = float(m["fall_time"] - t[hit][0]) if hit.any() else nan
        rows[e] = r
    fall = [e for e in eps if meta[e]["fell"]]
    healthy = [e for e in eps if meta[e]["n_causes"] == 0]
    faulted = [e for e in eps if meta[e]["n_causes"] > 0]
    surv = [e for e in faulted if not meta[e]["fell"]]
    w = np.array([rows[e]["warning_s"] for e in fall]) if fall else np.zeros(0)

    def ph(es):
        s = sum(rows[e]["safe_s"] for e in es)
        return sum(rows[e]["false_onsets"] for e in es) / (s / 3600) if s > 0 else nan
    return {"fallers_warned_%": 100 * float(np.isfinite(w).mean()) if len(w) else nan,
            "warned_>=0.5s_%": 100 * float((w >= 0.5).mean()) if len(w) else nan,
            "warned_>=1s_%": 100 * float((w >= 1.0).mean()) if len(w) else nan,
            "warned_>=2s_%": 100 * float((w >= 2.0).mean()) if len(w) else nan,
            "median_warning_s": float(np.nanmedian(w)) if np.isfinite(w).any() else nan,
            "healthy_alarmed_%": 100 * float(np.mean([rows[e]["any_false"] for e in healthy])) if healthy else nan,
            "survivors_alarmed_%": 100 * float(np.mean([rows[e]["any_false"] for e in surv])) if surv else nan,
            "survivors_time_in_alarm_%": 100 * float(np.nanmean([rows[e]["time_in_alarm"] for e in surv])) if surv else nan,
            "healthy_time_in_alarm_%": 100 * float(np.nanmean([rows[e]["time_in_alarm"] for e in healthy])) if healthy else nan,
            "false_alarms_per_hour_healthy": ph(healthy), "false_alarms_per_hour_fault_runs": ph(faulted)}, rows


def two_level(C, t_end, owner, meta, eps, box, caution_thr, imm_thr=None,
              healthy_max=IMM_HEALTHY_MAX, surv_max=IMM_SURV_MAX, hold=HOLD):
    H = C.shape[1] * box
    k1 = int(round(IMM_H / box))
    danger = danger_rows(t_end, owner, meta, H)
    c3, c1 = C[:, -1], C[:, k1 - 1]
    out = {"hysteresis_off_factor": HYST, "hold_steps": hold, "imminent_horizon_s": IMM_H,
           "budgets": {"healthy_max_%": 100 * healthy_max, "survivors_max_%": 100 * surv_max}}
    if imm_thr is None:
        imm_thr, curve, met = choose_imminent(c1, owner, danger, meta, eps, healthy_max, surv_max, hold)
        out["imminent_curve"] = curve
        out["budget_met"] = met
        out["imminent_threshold_source"] = "validation (chosen now)"
    else:
        out["imminent_threshold_source"] = "validation (saved)"
    a_c = hysteresis_alarm(c3, owner, caution_thr, HYST * caution_thr, hold)
    a_i = hysteresis_alarm(c1, owner, imm_thr, HYST * imm_thr, hold)
    out["caution_threshold"] = float(caution_thr)
    out["imminent_threshold"] = float(imm_thr)
    out["caution"], rc = level_summary(a_c, c3, t_end, owner, meta, eps, danger)
    out["imminent"], ri = level_summary(a_i, c1, t_end, owner, meta, eps, danger)
    groups = {}
    for e in eps:
        m = meta[e]
        if m["n_causes"] == 0:
            continue
        groups.setdefault(m["group"] if m["n_causes"] == 1 else f"mix of {m['n_causes']}", []).append(e)
    tab = []
    for g in sorted(groups):
        es = groups[g]
        f = [e for e in es if meta[e]["fell"]]; s = [e for e in es if not meta[e]["fell"]]
        wi = np.array([ri[e]["warning_s"] for e in f])
        tab.append({"group": g, "fallers": len(f), "survivors": len(s),
                    "imm_warned_%": 100 * float(np.isfinite(wi).mean()) if len(f) else float("nan"),
                    "imm_median_warning_s": float(np.nanmedian(wi)) if np.isfinite(wi).any() else float("nan"),
                    "surv_caution_%": 100 * float(np.mean([rc[e]["any_false"] for e in s])) if s else float("nan"),
                    "surv_imminent_%": 100 * float(np.mean([ri[e]["any_false"] for e in s])) if s else float("nan")})
    out["by_cause"] = tab
    return out


def operating_threshold(C, Y):
    """Threshold for the alarm, chosen as max F1 for 'fall within the whole window H'. Use on VALIDATION only."""
    yk = Y
    pos = (yk == 1).any(1); keep = pos | (yk == 0).all(1)
    f1, thr = best_f1(C[keep, -1], pos[keep])
    return thr, f1


def pr_curve(score, label, n=200):
    order = np.argsort(-score, kind="mergesort")
    l = label[order].astype(bool)
    tp = np.cumsum(l); P = max(int(l.sum()), 1)
    prec = tp / np.arange(1, len(l) + 1); rec = tp / P
    idx = np.unique(np.linspace(0, len(l) - 1, n).astype(int))
    return rec[idx], prec[idx]


def full_report(D, Y, ends, owner, ep_start, meta, eps, box, dt, op_thr, min_on=5, op_source="validation", imm_thr=None):
    n_box = Y.shape[1]
    H = n_box * box
    C = fall_chance(D)
    t_end = (ends - ep_start[owner]) * dt
    rep = {"n_scored_steps": int(len(ends)), "n_episodes": int(len(eps)), "window_s": H,
           "operating_threshold": float(op_thr), "operating_threshold_source": op_source, "alarm_min_on_steps": int(min_on)}
    rows = horizon_rows(C, Y, box, [h for h in HORIZONS if h <= H + 1e-9])
    pr = {}
    for r in rows:                                               # precision / recall at the operating threshold
        k = int(round(r["h"] / box))
        yk = Y[:, :k]; pos = (yk == 1).any(1); keep = pos | (yk == 0).all(1)
        p, rc, f = prf(C[keep, k - 1], pos[keep], op_thr)
        r.update({"precision@op": p, "recall@op": rc, "f1@op": f})
        if r["h"] in (0.5, 1.0, 2.0, 3.0, 5.0):
            rr, pp = pr_curve(C[keep, k - 1], pos[keep])
            pr[f"{r['h']:g}s"] = {"recall": rr.tolist(), "precision": pp.tolist(), "pos_share": r["pos_share"]}
    rep["by_lead_time"] = rows
    rep["pr_curves"] = pr
    # same question, but leaving out the moments of fault runs BEFORE their first cause
    # (a fall soon after a cause can make those moments 'positive', yet nothing can predict them)
    fc = np.array([m["first_cause_time"] if m["n_causes"] > 0 else -np.inf for m in meta])[owner]
    after = t_end >= fc
    rep["after_cause_share_of_rows"] = float(after.mean())
    rep["by_lead_time_after_cause"] = horizon_rows(C[after], Y[after], box, [h for h in HORIZONS if h <= H + 1e-9])
    cal = {}
    for h in (1.0, H):
        k = int(round(h / box))
        yk = Y[:, :k]; pos = (yk == 1).any(1); keep = pos | (yk == 0).all(1)
        crow, ece = calibration(C[keep, k - 1], pos[keep].astype(float))
        cal[f"{h:g}s"] = {"ece": ece, "bins": crow}
    rep["calibration"] = cal
    cd_rows, cd_sum, tau, pred = countdown_rows(C, t_end, owner, meta, box, n_box)
    rep["countdown"] = {"summary": cd_sum, "by_true_time": cd_rows}
    raw = C[:, -1] >= op_thr
    res = episode_alarms(raw, t_end, owner, meta, eps, H, min_on)
    rep["alarms"] = summarize_alarms(res, meta, eps)
    sens = []
    for m in (1, 5, 10, 25):
        sm = summarize_alarms(episode_alarms(raw, t_end, owner, meta, eps, H, m), meta, eps)
        sens.append({"min_on_steps": m, "min_on_s": m * dt, **{k: sm[k] for k in (
            "fallers_warned_%", "warned_>=1s_%", "median_warning_s", "healthy_with_false_alarm_%",
            "false_alarms_per_hour_healthy", "false_alarms_per_hour_fault_runs")}})
    rep["alarm_hold_sensitivity"] = sens
    rep["two_level"] = two_level(C, t_end, owner, meta, eps, box, op_thr, imm_thr)
    rep["alarms_at_0.5"] = summarize_alarms(episode_alarms(C[:, -1] >= 0.5, t_end, owner, meta, eps, H, min_on), meta, eps)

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
         f"scored steps {rep['n_scored_steps']:,}   episodes {rep['n_episodes']}   window {rep['window_s']:g} s",
         f"operating threshold {rep['operating_threshold']:.3f} (chosen on {rep['operating_threshold_source']}), "
         f"alarm must hold {rep['alarm_min_on_steps']} steps", "",
         "1) Will it fall within h?  (every step scored; unknown rows left out)",
         table(rep["by_lead_time"], ["h", "pos_share", "auroc", "ap", "best_f1", "best_thr",
                                     "precision@op", "recall@op", "f1@op", "brier"]), "",
         "1b) The same, leaving out moments of fault runs before their first cause "
         f"({100 * rep.get('after_cause_share_of_rows', 1):.1f}% of moments kept)",
         table(rep.get("by_lead_time_after_cause", []), ["h", "pos_share", "auroc", "ap", "best_f1", "brier"]), "",
         "2) Calibration (expected calibration error, lower = more honest chances): "
         + ", ".join(f"{k}: {v['ece']:.4f}" for k, v in rep["calibration"].items()), "",
         "3) Countdown (true time-to-fall vs predicted; 'safe' = chance never reaches 50% in the window)",
         "   " + ", ".join(f"{k} {_fmt(v)}" for k, v in rep["countdown"]["summary"].items()),
         table(rep["countdown"]["by_true_time"], ["true_s", "n", "said_safe_%", "median_pred_s", "mae_s"]), "",
         "4) Episode alarms (operating threshold)",
         "   " + "\n   ".join(f"{k}: {_fmt(v)}" for k, v in rep["alarms"].items()),
         "   how long the alarm must hold:",
         table(rep["alarm_hold_sensitivity"], ["min_on_s", "fallers_warned_%", "warned_>=1s_%", "median_warning_s",
                                               "healthy_with_false_alarm_%", "false_alarms_per_hour_healthy",
                                               "false_alarms_per_hour_fault_runs"]), ""]
    cols = ["group", "episodes", "fell_%", "auroc_1s", f"auroc_{rep['window_s']:g}s", "warned_%", "median_warning_s", "false_alarm_%"]
    for key, name in (("by_cause", "cause"), ("by_n_causes", "number of causes"), ("by_terrain", "terrain"), ("by_onset", "onset")):
        L += [f"5) By {name}", table(rep[key], cols), ""]
    tl = rep.get("two_level")
    if tl:
        b = tl["budgets"]
        L += [f"6) Two-level alarm (hold {tl['hold_steps']} steps, switches off below {tl['hysteresis_off_factor']} x threshold)",
              f"   caution  = chance within {rep['window_s']:g} s >= {tl['caution_threshold']:.3f}   (max F1, validation)",
              f"   imminent = chance within {tl['imminent_horizon_s']:g} s >= {tl['imminent_threshold']:.3f}   "
              f"({tl['imminent_threshold_source']}; budgets: healthy <= {b['healthy_max_%']:g}%, "
              f"faulty survivors <= {b['survivors_max_%']:g}%" + ("" if tl.get("budget_met", True) else "  -- BUDGET NOT MET") + ")"]
        keys = list(tl["caution"].keys())
        L.append(f"   {'':34s}{'caution':>12s}{'imminent':>12s}")
        for k in keys:
            L.append(f"   {k:34s}{_fmt(tl['caution'][k]):>12s}{_fmt(tl['imminent'][k]):>12s}")
        L += ["", "   by cause:", table(tl["by_cause"], ["group", "fallers", "survivors", "imm_warned_%", "imm_median_warning_s",
                                                       "surv_caution_%", "surv_imminent_%"]), ""]
    return "\n".join(L)


def plots(rep, extra, Y, owner, meta, eps, out_dir, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as ex:                                     # plotting is optional
        print(f"(no plots: {ex})")
        return
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    ax = axs[:, :2]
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
    ax[1, 1].axhline(rep["operating_threshold"], color="k", lw=0.8)
    ax[1, 1].set(xlabel="time [s]", ylabel=f"chance of fall within {H:g} s", ylim=(0, 1.02),
                 title="Examples (dotted = first cause, dashed = fall)")
    ax[1, 1].legend(fontsize=7)
    for k, v in rep["pr_curves"].items():
        axs[0, 2].plot(v["recall"], v["precision"], label=f"within {k}")
    axs[0, 2].set(xlabel="recall", ylabel="precision", title="Precision-recall", xlim=(0, 1), ylim=(0, 1.02))
    axs[0, 2].legend(fontsize=8)
    sens = rep["alarm_hold_sensitivity"]
    axs[1, 2].plot([r["false_alarms_per_hour_healthy"] for r in sens], [r["warned_>=1s_%"] for r in sens], "o-", label="healthy runs")
    axs[1, 2].plot([r["false_alarms_per_hour_fault_runs"] for r in sens], [r["warned_>=1s_%"] for r in sens], "s-", label="fault runs")
    for r in sens:
        axs[1, 2].annotate(f"{r['min_on_s']:g}s", (r["false_alarms_per_hour_fault_runs"], r["warned_>=1s_%"]), fontsize=7)
    axs[1, 2].set(xlabel="false alarms per hour of safe walking", ylabel="fallers warned >= 1 s ahead [%]",
                  title="Alarm hold time trade-off")
    axs[1, 2].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "evaluation.png"), dpi=130)
    plt.close(fig)


def plot_alarm_curve(rep, out_path, title):
    tl = rep.get("two_level", {})
    curve = tl.get("imminent_curve")
    if not curve:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    th = [p["thr"] for p in curve]
    for k, lab in (("fallers_warned_%", "fallers warned"), ("survivors_alarmed_%", "faulty survivors alarmed"),
                   ("healthy_alarmed_%", "healthy runs alarmed")):
        ax[0].plot(th, [p[k] for p in curve], label=lab)
    ax[0].axvline(tl["imminent_threshold"], color="k", ls=":", lw=1, label="chosen")
    ax[0].set(xlabel="imminent threshold (chance of fall within 1 s)", ylabel="% of runs", title="Imminent level vs threshold")
    ax[0].legend(fontsize=8)
    ax[1].plot([p["survivors_alarmed_%"] for p in curve], [p["fallers_warned_%"] for p in curve], ".-")
    ax[1].axvline(tl["budgets"]["survivors_max_%"], color="r", ls=":", lw=1, label="survivor budget")
    ax[1].set(xlabel="faulty survivors with an imminent alarm [%]", ylabel="fallers warned [%]", title="Trade-off")
    ax[1].legend(fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


# ---------- running a model over every step (torch) ----------

def predict(model, batcher, ends, batch=1024):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ends), batch):
            x, _ = batcher.get(ends[i:i + batch])
            out.append(torch.sigmoid(model(x)).float().cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, batcher.Y.shape[1]), np.float32)


def evaluate_run(run_dir, cache_path, split, device="cuda", alarm_thr=None, tag=None, labels=None,
                 min_on=None, eval_noise=0.0, seed=0, exclude=None, only=None, corrupt_spec=None):
    """Load a finished run (model + its saved standardization) and score it on one split of a cache.
    On 'val' the operating threshold is chosen and saved (operating.json); on any other split it is reused."""
    import torch
    from data import Cache, WindowBatcher, corrupt, filter_eps, noise_levels, parse_spec, select_signals, standardize, window_ends
    from models import build_model
    with open(os.path.join(run_dir, "config.json")) as fh:
        cfg = json.load(fh)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    cache = Cache(cache_path, labels or cfg["labels"])
    select_signals(cache, cfg.get("signals", "all"))
    if cache.n_box != ck["n_box"]:
        raise SystemExit(f"label set has {cache.n_box} boxes but the model has {ck['n_box']}")
    args = argparse.Namespace(**cfg)
    model = build_model(cfg["model"], len(cache.signals), cache.n_box, args)
    model.load_state_dict(ck["model"])
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(dev)
    mean, std = np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32)
    X = cache.X
    if eval_noise > 0:                       # robustness test: uniform sensor noise in physical units
        rng = np.random.default_rng(seed)
        lv = noise_levels(cache.signals) * eval_noise
        X = X + rng.uniform(-1, 1, X.shape).astype(np.float32) * lv
    if corrupt_spec:                         # robustness test: realistic sensor problems (delay, drops, bias, noise)
        X = corrupt(X, cache.ep_start, cache.signals, parse_spec(corrupt_spec), seed)
    Z, clipped = standardize(X, mean, std)
    batcher = WindowBatcher(Z, cache.Y, cfg["win"], dev, dev if cfg.get("data_on_gpu", True) and dev.type == "cuda" else torch.device("cpu"))
    eps = cache.episodes(split)
    # a run trained without some episodes is scored without them too - unless we ask for exactly those (--only)
    excl = exclude if (exclude is not None or only) else (cfg.get("exclude") or None)
    eps = filter_eps(cache, eps, exclude=excl, only=only)
    ends, owner = window_ends(cache, eps, cfg["win"], stride=1, first=cfg.get("score_from_step", 0))
    D = predict(model, batcher, ends)
    Y = cache.Y[ends]
    op_path = os.path.join(run_dir, "operating.json")
    choose = split == "val" and eval_noise == 0 and alarm_thr is None and not only and not corrupt_spec
    imm = None
    if alarm_thr is not None:
        thr, src = alarm_thr, "command line"
    elif choose:
        thr, f1 = operating_threshold(fall_chance(D), Y)
        src = "validation"
    else:
        with open(op_path) as fh:
            op = json.load(fh)
        thr, imm = op["threshold"], op.get("imminent_threshold")
        if imm is None:
            raise SystemExit("operating.json has no imminent threshold: score the validation split again first")
        src = "validation (saved)"
    mo = cfg.get("alarm_min_on", 5) if min_on is None else min_on
    rep, extra = full_report(D, Y, ends, owner, cache.ep_start, cache.meta, eps, cache.box, cache.dt, thr, mo, src, imm)
    if choose:
        tl = rep["two_level"]
        with open(op_path, "w") as fh:
            json.dump({"threshold": thr, "rule": "max F1 for 'fall within the whole window', validation split",
                       "val_f1": f1, "imminent_threshold": tl["imminent_threshold"],
                       "imminent_rule": f"most fallers warned with healthy <= {tl['budgets']['healthy_max_%']:g}% "
                                        f"and faulty survivors <= {tl['budgets']['survivors_max_%']:g}% alarmed, validation",
                       "imminent_budget_met": tl.get("budget_met", True),
                       "hysteresis_off_factor": HYST, "hold_steps": HOLD}, fh, indent=1)
    rep["clipped_share"] = clipped
    rep["eval_noise"] = eval_noise
    rep["only"], rep["exclude"], rep["corrupt"] = only, excl, corrupt_spec
    if tag is None:
        tag = split if eval_noise == 0 else f"{split}_noise{eval_noise:g}"
        if only:
            tag += "_only_" + only.replace(":", "_")
        if corrupt_spec:
            tag += "_corrupt_" + corrupt_spec.replace("=", "").replace(",", "_").replace(".", "p")
    title = f"{os.path.basename(run_dir.rstrip('/'))}  on  {tag}"
    with open(os.path.join(run_dir, f"metrics_{tag}.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    txt = report_text(rep, title)
    with open(os.path.join(run_dir, f"report_{tag}.txt"), "w") as fh:
        fh.write(txt)
    plots(rep, extra, Y, owner, cache.meta, eps, run_dir, title)
    plot_alarm_curve(rep, os.path.join(run_dir, f"alarm_levels_{tag}.png"), title)
    if os.path.exists(os.path.join(run_dir, "evaluation.png")):
        os.replace(os.path.join(run_dir, "evaluation.png"), os.path.join(run_dir, f"evaluation_{tag}.png"))
    print(txt)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<run name>")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", default="val", help="val, or test for the locked set")
    ap.add_argument("--alarm_thr", type=float, default=None, help="override the threshold chosen on validation")
    ap.add_argument("--labels", default=None, help="label set name in the cache (default: the one used in training)")
    ap.add_argument("--min_on", type=int, default=None, help="steps the alarm must hold (default: from the run)")
    ap.add_argument("--eval_noise", type=float, default=0.0, help="robustness test: add sensor noise (1 = standard level)")
    ap.add_argument("--only", default=None, help="score only these episodes, e.g. cause:push or terrain:stairs_down")
    ap.add_argument("--corrupt", default=None, help="realistic sensor problems, e.g. delay=2 / drop=0.1 / bias=1")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    evaluate_run(os.path.expanduser(a.run), a.cache, a.split, a.device, a.alarm_thr, labels=a.labels,
                 min_on=a.min_on, eval_noise=a.eval_noise, only=a.only, corrupt_spec=a.corrupt)


if __name__ == "__main__":
    main()
