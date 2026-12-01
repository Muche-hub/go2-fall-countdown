"""map_study.py - PREVENTABILITY MAP: for each fault, WHERE (strength x duration x terrain) is a fall preventable by
switching to the safe policy, and does our design (RETURN-3) prevent it and walk on again?

NEW FILE.  It re-uses scenario_study.py and record_mujoco_scen.py unchanged (their hashes stay valid).

One TEMPORARY fault per episode, starting at 5.0 s, then removed (ramped back over 1 s):
    push         0.3 / 1 / 2 s
    slip, delay, payload, weak_motor     2 / 5 / 10 s
strength 0.35 / 0.65 / 1.0 of the recorder's range;  all 6 terrains (incl. stairs up / down);  30-s episodes, 0.35 m/s.

Per episode three runs:
    none           no system
    BEST-CASE      safe policy switched on AT THE MOMENT THE FAULT STARTS and held (the earliest any system could react)
    RETURN-3       our design: safe policy at the caution alarm, crouch at the imminent alarm, back to walking 3 s after
                   the alarm is off (2 s blend)

Cell label (pre-declared, about 4 episodes per cell, so read as a map, not as exact percentages):
    -  robot copes      fewer than half the episodes fall without the system
    P  preventable      at least half fall, and the best-case switch saves at least half of those falls
    U  unpreventable    at least half fall, and the best-case switch saves fewer than half

    python3 mujoco/map_study.py --n 10 --rec_seed 9410                  (smoke test, a few minutes)
    python3 mujoco/map_study.py --n 1140 --rec_seed 9409               (the map, about 4 h)
    python3 mujoco/map_study.py --rec_seed 9409 --n 1140 --summary_only
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reflex_test_safe as R  # noqa: E402
import reflex_test_study2 as S  # noqa: E402
import scenario_study as SC  # noqa: E402

ROOT = os.path.dirname(HERE)
USED = S.SEEN | {9303, 9304, 9306, 9404, 9405, 9406, 9407, 9408}
MAP_SEED = 9409

M_FAULTS = ("push", "slip", "delay", "payload", "weak_motor")
M_LEVELS = (0.35, 0.65, 1.0)
M_DURS = {"push": (0.3, 1.0, 2.0), "slip": (2.0, 5.0, 10.0), "delay": (2.0, 5.0, 10.0),
          "payload": (2.0, 5.0, 10.0), "weak_motor": (2.0, 5.0, 10.0)}
M_TERR = ("flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down")
M_RAMP = 0.5
ONSET = 5.0
BEST = "BEST-CASE safe policy from the fault onset (held)"
DESIGN = SC.P_RET3
FALL_MIN, SAVE_MIN = 0.5, 0.5


# ---------------------------------------------------------------- pure helpers (tested without MuJoCo)
def map_cells(faults=M_FAULTS, levels=M_LEVELS, terrains=M_TERR):
    return [(f, s, d, t) for f in faults for s in levels for d in M_DURS[f] for t in terrains]


def cell_key(f, s, d, t):
    return f"{f}|{s:.2f}|{d:g}|{t}"


def map_plan(n, seed, cells, healthy_every=20):
    """(plan, scen): episode k is healthy if (k+1) % healthy_every == 0, else the next cell of a shuffled cycle."""
    rng = np.random.default_rng(seed)
    order, plan, scen, nh = [], [], {}, 0
    ter = list(dict.fromkeys(c[3] for c in cells))
    for k in range(n):
        if (k + 1) % healthy_every == 0:
            plan.append((k, ter[nh % len(ter)], ()))
            nh += 1
            continue
        if not order:
            order = [cells[j] for j in rng.permutation(len(cells))]
        f, s, d, t = order.pop()
        plan.append((k, t, (f,)))
        scen[k] = {"fault": f, "s": float(s), "onset": ONSET, "dur": float(d), "ramp": M_RAMP,
                   "vx": SC.SC_CMD[0], "vy": SC.SC_CMD[1]}
    return plan, scen


def classify(n, falls, saved, fall_min=FALL_MIN, save_min=SAVE_MIN):
    """'-' robot copes, 'P' preventable, 'U' unpreventable, '?' no data."""
    if n == 0:
        return "?"
    if falls < fall_min * n or falls == 0:
        return "-"
    return "P" if saved >= save_min * falls else "U"


def cell_stats(ds):
    """ds = list of {cond: row} of one cell.  Counts for the map."""
    n = len(ds)
    falls = [d for d in ds if int(float(d["none"]["fell"])) == 1]
    saved = sum(1 for d in falls if BEST in d and int(float(d[BEST]["fell"])) == 0)
    have = [d for d in ds if DESIGN in d]
    dprev = sum(1 for d in falls if DESIGN in d and int(float(d[DESIGN]["fell"])) == 0)
    succ = [SC.episode_success(d[DESIGN]) for d in have]
    succ = [x for x in succ if x is not None]
    return {"n": n, "falls": len(falls), "best_saved": saved, "design_prev": dprev, "design_succ": sum(succ),
            "design_n": len(succ), "label": classify(n, len(falls), saved)}


def group_rows(rows):
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    cells = {}
    for d in by.values():
        n = d.get("none")
        if n and n.get("sc_fault"):
            cells.setdefault((n["sc_fault"], float(n["sc_s"]), float(n["sc_dur"]), n["terrain"]), []).append(d)
    return by, cells


def map_tables(rows):
    by, cells = group_rows(rows)
    L = ["=" * 110, "PREVENTABILITY MAP", "",
         "  label:  -  robot copes (fewer than half fall without the system)",
         "          P  PREVENTABLE (half or more fall, and the best-case switch at the fault onset saves half or more of them)",
         "          U  UNPREVENTABLE by stopping (half or more fall, best-case switch saves fewer than half)",
         "  cell text = label  design SUCCESS / episodes   (SUCCESS = no fall AND back to >= 80 % of the speed before the fault)",
         "  about 4 episodes per cell: read the PATTERN; the pooled rows (all terrains together) are more reliable.", ""]
    rec = []
    for f in M_FAULTS:
        L.append(f"== {f.upper()} ==   rows: strength x duration,  columns: terrain")
        L.append(f"  {'strength':>8s} {'dur s':>6s} | " + " | ".join(f"{t:>11s}" for t in M_TERR) + " ||  ALL TERRAINS: falls / best-case saved / design success")
        for s in M_LEVELS:
            for d in M_DURS[f]:
                parts, pool = [], []
                for t in M_TERR:
                    ds = cells.get((f, s, d, t), [])
                    pool += ds
                    st = cell_stats(ds)
                    rec.append(dict(fault=f, strength=s, dur_s=d, terrain=t, **st))
                    parts.append(f"{st['label']} {st['design_succ']:d}/{st['design_n']:<2d}".rjust(11) if ds else f"{'.':>11s}")
                ps = cell_stats(pool)
                rec.append(dict(fault=f, strength=s, dur_s=d, terrain="ALL", **ps))
                L.append(f"  {s:8.2f} {d:6g} | " + " | ".join(parts) +
                         f" ||  {ps['label']}  fall {ps['falls']:2d}/{ps['n']:<2d}  saved {ps['best_saved']:2d}/{ps['falls']:<2d}"
                         f"  design prevented {ps['design_prev']:2d}/{ps['falls']:<2d}  success {ps['design_succ']:2d}/{ps['design_n']:<2d}")
        L.append("")
    # summary: inside the preventable cells, how does the design do?
    P = [x for x in rec if x["terrain"] != "ALL" and x["label"] == "P"]
    U = [x for x in rec if x["terrain"] != "ALL" and x["label"] == "U"]
    C = [x for x in rec if x["terrain"] != "ALL" and x["label"] == "-"]
    tot = lambda xs, k: sum(x[k] for x in xs)
    L += ["== THE DESIGN INSIDE EACH REGION (all cells of that label together) ==",
          f"  {'region':16s} {'cells':>5s} {'episodes':>8s} {'falls':>6s} {'best-case saved':>16s} {'design prevented':>17s} {'design SUCCESS':>15s}"]
    for nm, xs in (("PREVENTABLE", P), ("UNPREVENTABLE", U), ("robot copes", C)):
        f_, n_ = tot(xs, "falls"), tot(xs, "n")
        dn = tot(xs, "design_n")
        L.append(f"  {nm:16s} {len(xs):5d} {n_:8d} {f_:6d} {tot(xs, 'best_saved'):9d} ({100 * tot(xs, 'best_saved') / max(f_, 1):3.0f}%)"
                 f" {tot(xs, 'design_prev'):9d} ({100 * tot(xs, 'design_prev') / max(f_, 1):3.0f}%) {tot(xs, 'design_succ'):8d}/{dn:<4d}({100 * tot(xs, 'design_succ') / max(dn, 1):3.0f}%)")
    L += ["", "== HOW MANY PREVENTABLE CELLS per fault and terrain (out of 9 strength x duration cells) ==",
          f"  {'fault':12s} " + " ".join(f"{t:>11s}" for t in M_TERR)]
    for f in M_FAULTS:
        L.append(f"  {f:12s} " + " ".join(f"{sum(1 for x in P if x['fault'] == f and x['terrain'] == t):>11d}" for t in M_TERR))
    healthy = [d for d in by.values() if "none" in d and not d["none"].get("sc_fault")]
    if healthy:
        hf = sum(1 for d in healthy if DESIGN in d and int(float(d[DESIGN]["fell"])) == 1)
        L += ["", f"  healthy control robots: {len(healthy)},  falls caused by the design: {hf}"]
    L.append("\nExploratory map (pre-declared labels in PREREG_map.md).  Simulation only.")
    return "\n".join(L), rec


# ---------------------------------------------------------------- simulation (needs MuJoCo)
def build_map_conds():
    C = [dict(name=BEST, chans={"safe": "oracle"}, at_onset=True, pol="v3"),
         dict(name=DESIGN, chans={"safe": "caution", "brace": "imminent"}, pol="v3", off_hold=150, pose="crouch", ramp_out=100)]
    for c in C:
        c.setdefault("lat", 0)
    return C


def job_map(item):
    i, terrain, group = item
    sc = R.rm.SCEN.get(i)
    meta = {"episode": i, "terrain": terrain, "group": "+".join(group) or "none", "n_causes": len(group),
            "sc_fault": sc["fault"] if sc else "", "sc_s": sc["s"] if sc else "", "sc_dur": sc["dur"] if sc else ""}
    R.SAFE = S.POLS["v3"]
    R.OFF_HOLD, R.RAMP_OUT, R.SLOW_V = S.DEF_OFF_HOLD, SC.DEF_RAMP_OUT, S.DEF_SLOW_V
    base = R.simulate(i, terrain, group)
    if base["kind"] != "ok":
        return []
    bimp = dict(S.LAST.get("imp", {}))
    rows = [dict(meta, cond="none", **base, **bimp)]
    for c in S.CONDS2:
        R.SAFE = S.POLS[c.get("pol", "v3")]
        R.OFF_HOLD = c.get("off_hold", S.DEF_OFF_HOLD)
        R.RAMP_OUT = c.get("ramp_out", SC.DEF_RAMP_OUT)
        R.SLOW_V = c.get("vmax", S.DEF_SLOW_V)
        R.A_BRACE = np.asarray(S.POSE_OFFS[c.get("pose", "brace")]) / R.g.ACTION_SCALE
        cc = dict(c, chans=dict(c["chans"]))
        if c.get("at_onset"):
            if not sc or not base["fell"]:
                continue
            r = R.simulate(i, terrain, group, cc, oracle_step=int(round(sc["onset"] / R.g.DT)))
        elif all(base[f"first_{lv}"] is None for lv in c["chans"].values()):
            r = dict(base, n_trig=0, trig_t="", active_s=0.0)
            rows.append(dict(meta, cond=c["name"], **r, **bimp))
            continue
        else:
            r = R.simulate(i, terrain, group, cc)
        if r["kind"] == "ok":
            rows.append(dict(meta, cond=c["name"], **r, **dict(S.LAST.get("imp", {}))))
    return rows


def tables(rows_path, outd, stem):
    txt, rec = map_tables(list(csv.DictReader(open(rows_path))))
    cpath = os.path.join(outd, f"{stem}_cells.csv")
    with open(cpath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec[0].keys()))
        w.writeheader()
        w.writerows(rec)
    txt += f"\n  saved {cpath}  (for the map figure)"
    print(txt)
    with open(os.path.join(outd, f"{stem}_tables.txt"), "w") as fh:
        fh.write(txt + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=1140)
    ap.add_argument("--rec_seed", type=int, default=MAP_SEED)
    ap.add_argument("--model", default="lstm21")
    ap.add_argument("--policy_v3", default=os.path.join(HERE, "policy_safe_final_model17750.npz"))
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--ep_s", type=float, default=30.0)
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.rec_seed in USED:
        raise SystemExit(f"seed {a.rec_seed} was already used. Map {MAP_SEED}, smoke test 9410.")
    outd = os.path.join(ROOT, "results", "reflex")
    os.makedirs(outd, exist_ok=True)
    stem = f"map_{a.model}_seed{a.rec_seed}_n{a.n}_{a.ep_s:.0f}s"
    rows_path = os.path.join(outd, f"{stem}_rows.csv")
    if a.summary_only:
        tables(rows_path, outd, stem)
        return
    if os.path.exists(rows_path) and not a.force:
        raise SystemExit(f"{rows_path} exists (use --summary_only, or --force).")
    plan, scen = map_plan(a.n, a.rec_seed, map_cells())
    tmp0 = tempfile.mkdtemp(prefix="go2map_")
    argv0 = sys.argv
    sys.argv = [argv0[0], "--out", tmp0, "--rec_seed", str(a.rec_seed), "--workers", "1"]
    import record_mujoco_scen as rms
    sys.argv = argv0
    sys.modules["record_mujoco"] = rms
    S.CONDS2 = build_map_conds()
    R.CONDS, R.PRIMARY = S.CONDS2, DESIGN
    R.Reflex = SC.Reflex3
    a.safe_policy = a.policy_v3
    tmp = R.setup(a)
    assert R.rm is rms
    rms.SCEN.update(scen)
    rms.T_STEPS = int(round(a.ep_s / R.g.DT))
    S.POLS["v3"] = R.SAFE
    S._wrap_run_episode()
    SC._wrap_speed()
    print(f"PREVENTABILITY MAP: {a.n} episodes (seed {a.rec_seed}), {len(map_cells())} cells, {a.ep_s:.0f} s each, "
          f"{a.workers} workers", flush=True)
    t0, rows, done = time.time(), [], 0
    with get_context("fork").Pool(a.workers) as pool:
        item = next(p for p in plan if p[2])
        same, detail = pool.apply(R.check, (item,))
        print(f"determinism check (episode {item[0]} run twice): {'IDENTICAL - paired test is valid' if same else 'DIFFERENT'}")
        if not same:
            print("  ", detail)
            sys.exit("stopping: the simulation is not repeatable")
        for res in pool.imap_unordered(job_map, plan):
            rows += res
            done += 1
            if done % 20 == 0 or done == len(plan):
                el = time.time() - t0
                print(f"  {done}/{len(plan)} episodes   {el / 60:5.1f} min   (about {el / done * (len(plan) - done) / 60:4.0f} min left)", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("episode", "cond", "terrain", "group", "n_causes"), k))
    with open(rows_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(tmp0, ignore_errors=True)
    print(f"saved {rows_path}  ({len(rows)} rows)\n")
    tables(rows_path, outd, stem)


if __name__ == "__main__":
    main()
