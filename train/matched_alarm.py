"""matched_alarm.py - the models of the main table compared at ONE matched false-alarm rate (post hoc).

Plan written before the run: prereg/PREREG_matched_alarm.md (with its amendment: scored every 20 ms, alarm on after
5 steps, exactly as the main table).  CAUTION level only (chance of a fall within 3 s).
For each model and seed: the threshold is the lowest one whose VALIDATION healthy-alarm rate is <= target; it is then
applied unchanged to the locked test set.  No training, no choice on the test set.

    python3 train/matched_alarm.py            # first run scores validation and test at 20 ms (GPU, long); cached after
    python3 train/matched_alarm.py --check    # only the pure-numpy logic self-test

Writes results/matched_alarm.json and .txt (copy to paper/numbers/studies/ to track them).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402

ROOT = os.path.expanduser("~/go2_fall_countdown")
RES = f"{ROOT}/results"
TARGETS = (0.02, 0.05, 0.10)
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
HOLD_ROWS = ev.HOLD      # alarm on after 5 steps in a row (0.1 s), every row = one 20 ms control step
BOX_H = 3.0              # CAUTION looks 3 s ahead


# ---------------- pure logic (unit-tested) ----------------

def episode_max_chance(c3, owner, eps):
    """Highest 3-s chance each episode ever reaches (an alarm ever turns on  <=>  this reaches the threshold)."""
    mx = np.full(int(owner.max()) + 1, -np.inf)
    np.maximum.at(mx, owner, c3.astype(np.float64))
    return {e: float(mx[e]) for e in eps}


def pick_threshold(c3, owner, meta, eps, target, grid=GRID):
    """Lowest threshold on the grid with (healthy episodes ever alarmed) <= target, on this data (validation)."""
    healthy = [e for e in eps if int(meta[e]["n_causes"]) == 0]
    if not healthy:
        raise ValueError("no healthy episode")
    r = ev.rolling_min(c3, owner, HOLD_ROWS)          # same trigger as the alarm rule: HOLD rows in a row
    mx = episode_max_chance(r, owner, healthy)
    v = np.array([mx[e] for e in healthy])
    for th in grid:
        if np.mean(v >= th) <= target + 1e-12:
            return float(th), True
    return float(grid[-1]), False


def score_at(c3, t_end, owner, meta, eps, thr):
    """Test-set summary of the CAUTION alarm at one threshold (the repo's own alarm rule and summary)."""
    danger = ev.danger_rows(t_end, owner, meta, BOX_H)
    alarm = ev.hysteresis_alarm(c3, owner, thr, ev.HYST * thr, HOLD_ROWS)
    out, _ = ev.level_summary(alarm, c3, t_end, owner, meta, eps, danger)
    return out


KEYS = ["healthy_alarmed_%", "fallers_warned_%", "warned_>=1s_%", "median_warning_s",
        "survivors_alarmed_%", "false_alarms_per_hour_healthy"]


def mean_sd(rows, key):
    v = np.array([r[key] for r in rows], float)
    return float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0


# ---------------- data side (needs torch and the caches; mirrors train/stats.py) ----------------

def score_split(run, split):
    """3-s chance (last column) of a finished run on EVERY 20 ms step of 'val' or 'test', cached next to the run."""
    path = os.path.join(RES, run, f"c3_{split}_s1.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    import argparse as ap_
    import torch
    from data import Cache, WindowBatcher, select_signals, standardize, window_ends
    from models import build_model
    rd = os.path.join(RES, run)
    cfg = json.load(open(os.path.join(rd, "config.json")))
    ck = torch.load(os.path.join(rd, "best.pt"), map_location="cpu", weights_only=False)
    if split == "val":
        cache = Cache(f"{ROOT}/data/full_cache", cfg["labels"])
    else:
        cache = Cache(f"{ROOT}/data/locked_cache", "locked_labels")
    select_signals(cache, cfg.get("signals", "all"))
    model = build_model(cfg["model"], len(cache.signals), cache.n_box, ap_.Namespace(**cfg))
    model.load_state_dict(ck["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    Z, _ = standardize(cache.X, np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32))
    b = WindowBatcher(Z, cache.Y, cfg["win"], dev, dev)
    eps = cache.episodes(split)
    ends, owner = window_ends(cache, eps, cfg["win"], stride=1, first=cfg.get("score_from_step", 0))
    C = ev.fall_chance(ev.predict(model, b, ends))
    out = {"c3": C[:, -1].astype(np.float32), "owner": owner.astype(np.int32),
           "t": ((ends - cache.ep_start[owner]) * cache.dt).astype(np.float32)}
    np.savez_compressed(path, **out)
    del b, Z, C
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return selftest()
    import stats as S
    from data import Cache
    val_meta = Cache(f"{ROOT}/data/full_cache", "full_labels").meta
    test_meta = S.episode_meta()
    groups = S.SETS["main"]
    table, report = {}, []
    for name, runs in groups.items():
        per_target = {t: [] for t in TARGETS}
        own = []
        for run in runs:
            v = score_split(run, "val")
            te = score_split(run, "test")
            v3, vo = v["c3"], v["owner"]
            t3, to, tt = te["c3"], te["owner"], te["t"]
            veps, teps = sorted(set(vo.tolist())), sorted(set(to.tolist()))
            for tg in TARGETS:
                thr, met = pick_threshold(v3, vo, val_meta, veps, tg)
                r = score_at(t3, tt, to, test_meta, teps, thr)
                r.update({"thr": thr, "target_met_on_val": met, "run": run})
                per_target[tg].append(r)
            # check: the model's own max-F1 threshold (as in the main table), at our 0.1 s resolution
            okv = None
            try:
                op = json.load(open(os.path.join(RES, run, "operating.json")))["threshold"]
                own.append(score_at(t3, tt, to, test_meta, teps, float(op)))
            except Exception as ex:
                okv = str(ex)
            print(f"{name:10s} {run:40s} done", flush=True)
        table[name] = {"own": own, "targets": per_target}
    lines = ["MATCHED FALSE-ALARM COMPARISON (post hoc; locked test; CAUTION level; mean +- SD over 5 seeds)",
             "thresholds chosen on validation: lowest threshold with healthy-alarm rate <= target", ""]
    hdr = f"{'model':10s} {'target':>6s} {'thr':>5s} {'healthy alarmed %':>18s} {'falls warned %':>15s} {'warned>=1s %':>13s} {'median s':>9s} {'survivors alarmed %':>20s} {'false/h healthy':>16s}"
    for tg in TARGETS:
        lines += [f"--- target: {100 * tg:.0f} % of healthy runs alarmed ---", hdr]
        for name in groups:
            rows = table[name]["targets"][tg]
            thr = np.mean([r["thr"] for r in rows])
            miss = sum(not r["target_met_on_val"] for r in rows)
            cells = []
            for k in KEYS:
                m, s = mean_sd(rows, k)
                cells.append(f"{m:8.2f}+-{s:5.2f}" if k != "median_warning_s" else f"{m:5.2f}+-{s:4.2f}")
            lines.append(f"{name:10s} {100 * tg:5.0f}% {thr:5.2f} {cells[0]:>18s} {cells[1]:>15s} {cells[2]:>13s} {cells[3]:>9s} {cells[4]:>20s} {cells[5]:>16s}"
                         + (f"   (target not reachable on val for {miss} seed(s))" if miss else ""))
        lines.append("")
    lines += ["--- check: each model at its OWN threshold (main-table rule); must match the main table ---", hdr]
    for name in groups:
        rows = table[name]["own"]
        if rows:
            cells = []
            for k in KEYS:
                m, s = mean_sd(rows, k)
                cells.append(f"{m:8.2f}+-{s:5.2f}" if k != "median_warning_s" else f"{m:5.2f}+-{s:4.2f}")
            lines.append(f"{name:10s} {'own':>6s} {'':>5s} {cells[0]:>18s} {cells[1]:>15s} {cells[2]:>13s} {cells[3]:>9s} {cells[4]:>20s} {cells[5]:>16s}")
    txt = "\n".join(lines)
    print("\n" + txt)
    os.makedirs(RES, exist_ok=True)
    open(f"{RES}/matched_alarm.txt", "w").write(txt + "\n")
    json.dump({n: {"own": v["own"], "targets": {str(t): r for t, r in v["targets"].items()}} for n, v in table.items()},
              open(f"{RES}/matched_alarm.json", "w"), indent=1, default=float)
    print(f"\nwrote {RES}/matched_alarm.txt and .json")


def selftest():
    rng = np.random.default_rng(0)
    n_ep, L = 40, 60
    owner = np.repeat(np.arange(n_ep), L)
    t = np.tile(np.arange(L) * 0.1, n_ep)
    meta = []
    c = np.zeros(n_ep * L)
    for e in range(n_ep):
        fell = e % 4 == 0
        m = {"n_causes": 0 if e % 2 else 2, "fell": fell, "fall_time": 4.0 if fell else np.nan,
             "first_cause_time": 2.0, "group": "push"}
        if m["n_causes"] == 0:
            m["fell"] = False; m["fall_time"] = np.nan
        meta.append(m)
        base = rng.uniform(0, 0.02 + 0.015 * (e % 7)) if m["n_causes"] == 0 else 0.02
        cc = np.full(L, base)
        if m["fell"]:
            cc[(t[:L] > 1.5)] = 0.6
        c[e * L:(e + 1) * L] = cc
    eps = list(range(n_ep))
    thr, met = pick_threshold(c, owner, meta, eps, 0.0)
    assert met and 0.0 < thr <= 0.95, (thr, met)
    healthy = [e for e in eps if meta[e]["n_causes"] == 0]
    mx = episode_max_chance(c, owner, healthy)
    assert all(mx[e] < thr + 1e-9 for e in healthy)
    thr_hi, _ = pick_threshold(c, owner, meta, eps, 1.0)
    assert thr_hi == GRID[0]
    r = score_at(c, t, owner, meta, eps, 0.3)
    assert r["fallers_warned_%"] == 100.0 and r["healthy_alarmed_%"] == 0.0, r
    assert 2.0 <= r["median_warning_s"] <= 3.0, r
    thr_none, met_none = pick_threshold(np.full_like(c, 0.99), owner, meta, eps, 0.0)
    assert (not met_none) and thr_none == GRID[-1]
    # a single high sample must NOT raise the alarm (needs HOLD rows in a row), a long one must
    c2 = np.full(L, 0.05); c2[10] = 0.9
    a1 = ev.hysteresis_alarm(c2, np.zeros(L, int), 0.3, 0.21, HOLD_ROWS)
    assert not a1.any()
    c2[10:10 + HOLD_ROWS + 2] = 0.9
    assert ev.hysteresis_alarm(c2, np.zeros(L, int), 0.3, 0.21, HOLD_ROWS).any()
    print("self-test OK")


if __name__ == "__main__":
    main()
