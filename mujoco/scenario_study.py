"""scenario_study.py - CONTROLLED SCENARIOS: one temporary fault at a fixed, moderate strength, then the switch, then the
return to normal walking.  NEW FILE: reflex_test_study2.py, reflex_test_safe.py and record_mujoco.py are NOT changed
(record_mujoco_scen.py is a copy of the recorder with a default-off scenario hook).

The question, in one sentence: when ONE fault of moderate size (a push, a slippery patch, a burst of motor delay) would normally
make the robot fall, does the alarm + the two policies we already have (walking, safe) prevent the fall, and does the robot go
back to its normal speed afterwards?  Weak motor is the permanent CONTRAST (cannot be switched away, no return expected).

    python3 mujoco/scenario_study.py --variants scen_calib --n 320 --rec_seed 9404      # 1. which cells are preventable
    python3 mujoco/scenario_study.py --variants scen_test --n 400 --rec_seed 9304 --cells results/reflex/<stem>_cells.json --final
    python3 mujoco/scenario_study.py --variants scen_calib --n 10 --rec_seed 9405         # smoke test (10 episodes)
    python3 mujoco/scenario_study.py --variants scen_calib --rec_seed 9404 --summary_only # tables again

Pre-declared in PREREG_scenarios.md (written before the calibration run).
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

ROOT = os.path.dirname(HERE)
SEEN = S.SEEN | {9303}
SC_CALIB_SEED, SC_FINAL_SEED, SC_SMOKE_SEED = 9404, 9304, 9405

# ---------------------------------------------------------------- the scenario grid (fixed BEFORE any scenario run)
SC_FAULTS = ("push", "slip", "delay", "weak_motor")
SC_LEVELS = (0.35, 0.65, 1.0)                       # fraction of the fault's range: 0 = mild, 1 = strongest of the recipe
SC_TERR = ("flat", "rough", "slope_up", "slope_down")
SC_ONSET = 5.0                                      # s, the fault starts here
SC_DUR = {"push": 1.0, "slip": 4.0, "delay": 4.0, "weak_motor": float("inf")}   # s the fault lasts (push = its own length)
SC_RAMP = {"push": 0.0, "slip": 0.5, "delay": 0.5, "weak_motor": 1.0}
SC_CMD = (0.35, 0.0)                                # fixed walking command (m/s): keeps the robot on the 26 m tile for 30 s
PERMANENT = ("weak_motor",)
RET_FRAC = 0.8                                      # "back to normal speed" = last-5-s speed >= 80 % of the speed before the fault
EP_S = 30.0

P_RET3 = "RETURN-3  stand@caution + crouch@imminent, release 3 s after alarm off (2 s ramp)"
P_RET6 = "RETURN-6  stand@caution + crouch@imminent, release 6 s after alarm off (2 s ramp)"
P_LATCH = S.CR_NAMES["crouch"]                      # same but never released (cost of never returning)
P_SLOW3 = "SLOW-WALK-3  walking policy at 0.15 m/s @ caution + crouch @ imminent, release 3 s after alarm off"
WSLOW_V = 0.15                                      # m/s: the WALKING policy keeps walking, only its command is capped


class Reflex3(S.Reflex2):
    """Reflex2 + kind 'wslow': the WALKING policy keeps control and only its speed command is capped at WSLOW_V
    (a real slow-down; the safe policy stands still in MuJoCo).  stop / safe (stand still) win over wslow."""

    def update(self, k, on, rose, c3):
        super().update(k, on, rose, c3)
        if self._on("wslow") and self.mode != "zero":
            if self.saved is None:
                self.saved = (np.array(self.sim.cmd_xy, dtype=float), self.sim.heading)
            self.sim.cmd_xy = R.cap_speed(self.saved[0], WSLOW_V)
            self.mode = "wslow"
            if not any(c["active"] for n, c in self.ch.items() if n != "wslow"):
                self.n_active += 1


def all_cells():
    return [(f, s, t) for f in SC_FAULTS for s in SC_LEVELS for t in SC_TERR]


def cell_key(f, s, t):
    return f"{f}|{s:.2f}|{t}"


def scenario_plan(n, seed, cells, healthy_every=10):
    """(plan, scen_table).  Episode k is healthy if (k+1) % healthy_every == 0, else the next cell of a shuffled cycle.
    plan items are (index, terrain, group) as the recorder wants them;  scen_table maps index -> scenario settings."""
    rng = np.random.default_rng(seed)
    order, plan, scen = [], [], {}
    ter = list(dict.fromkeys(t for _, _, t in cells)) or list(SC_TERR)
    nh = 0
    for k in range(n):
        if (k + 1) % healthy_every == 0:
            plan.append((k, ter[nh % len(ter)], ()))
            nh += 1
            continue
        if not order:
            order = [cells[j] for j in rng.permutation(len(cells))]
        f, s, t = order.pop()
        plan.append((k, t, (f,)))
        scen[k] = {"fault": f, "s": float(s), "onset": SC_ONSET, "dur": float(SC_DUR[f]), "ramp": SC_RAMP[f] or 0.5,
                   "vx": SC_CMD[0], "vy": SC_CMD[1]}
    return plan, scen


def speed_windows(pos_xy, dt=0.02, fell=False, full_len=None):
    """v_pre  = speed from 2 s to 5 s (before any fault);  v_last5 = speed over the last 5 s, only for an episode that
    did not fall and lasted the full length (else nan)."""
    p = np.asarray(pos_xy, float)
    n = len(p)
    i0, i1 = int(2.0 / dt), int(5.0 / dt)
    v_pre = float(np.linalg.norm(p[i1] - p[i0]) / (3.0)) if n > i1 else float("nan")
    w = int(round(5.0 / dt))
    ok = (not fell) and n > w and (full_len is None or n >= full_len - 1)
    v_last = float(np.linalg.norm(p[-1] - p[-1 - w]) / 5.0) if ok else float("nan")
    return {"v_pre": v_pre, "v_last5": v_last}


def _f(r, k):
    return S._f(r, k)


def episode_success(r, perm=False, ret=RET_FRAC):
    """1 = no fall AND (for a temporary fault) back at >= ret of the speed before the fault by the last 5 s; 0 = fell or did not
    return;  None = unknown (left the tile / speed not measurable).  Permanent fault: success = no fall."""
    if int(float(r["fell"])) == 1:
        return 0
    if perm:
        return 1
    vp, vl = _f(r, "v_pre"), _f(r, "v_last5")
    if not (vp == vp and vl == vl) or vp < 0.05:
        return None
    return int(vl >= ret * vp)


# ---------------------------------------------------------------- calibration: which cells qualify
def cell_qualification(rows, min_n=4, fall_min=0.7, save_min=0.7):
    """PRE-DECLARED rule.  A cell (fault, strength, terrain) is a TEST scenario if
         at least min_n episodes, at least fall_min of them fall without a reflex, and
         the perfect warning + safe policy saves at least save_min of those falls  (= preventable by THIS safe policy).
    Returns (text, cells list)."""
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    cells = {}
    for d in by.values():
        n = d.get("none")
        if n is None or not n.get("sc_fault"):
            continue
        k = cell_key(n["sc_fault"], float(n["sc_s"]), n["terrain"])
        cells.setdefault(k, []).append(d)
    L = ["== SCENARIO CELLS (calibration seed): which are 'would fall, but preventable by the safe policy'? ==",
         f"  rule: >= {min_n} episodes, >= {fall_min:.0%} fall without a reflex, >= {save_min:.0%} of those saved by a perfect warning + safe policy",
         f"  {'fault':11s} {'s':>5s} {'terrain':11s} {'n':>3s} {'fall':>9s} {'ORACLE saves':>13s}  qualifies"]
    ok = []
    for k in sorted(cells, key=lambda x: (SC_FAULTS.index(x.split("|")[0]), float(x.split("|")[1]), SC_TERR.index(x.split("|")[2]))):
        ds = cells[k]
        falls = [d for d in ds if int(float(d["none"]["fell"])) == 1]
        saved = [d for d in falls if S.ORS in d and int(float(d[S.ORS]["fell"])) == 0]
        n, nf = len(ds), len(falls)
        q = n >= min_n and nf >= fall_min * n and nf > 0 and len(saved) >= save_min * nf
        f, s, t = k.split("|")
        L.append(f"  {f:11s} {float(s):5.2f} {t:11s} {n:3d} {nf:3d}/{n:<3d}{100 * nf / max(n, 1):3.0f}% {len(saved):4d}/{nf:<3d}{100 * len(saved) / max(nf, 1):4.0f}%  {'YES' if q else 'no'}")
        if q:
            ok.append([f, float(s), t])
    L += ["", "  per fault x strength (all terrains pooled):", f"  {'fault':11s} {'s':>5s} {'n':>4s} {'fall':>10s} {'ORACLE saves':>14s}"]
    for f in SC_FAULTS:
        for s in SC_LEVELS:
            ds = [d for k, v in cells.items() for d in v if k.startswith(f"{f}|{s:.2f}|")]
            falls = [d for d in ds if int(float(d["none"]["fell"])) == 1]
            saved = [d for d in falls if S.ORS in d and int(float(d[S.ORS]["fell"])) == 0]
            if ds:
                L.append(f"  {f:11s} {s:5.2f} {len(ds):4d} {len(falls):4d}/{len(ds):<4d}{100 * len(falls) / len(ds):3.0f}% "
                         f"{len(saved):5d}/{len(falls):<3d}{100 * len(saved) / max(len(falls), 1):4.0f}%")
    L.append(f"\n  QUALIFYING CELLS: {len(ok)} of {len(cells)}")
    return "\n".join(L), ok


# ---------------------------------------------------------------- test tables
def scenario_tables(rows, primary=P_RET3, ref=S.R.REF_COMBO):
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    names = []
    for r in rows:
        if r["cond"] != "none" and r["cond"] not in names:
            names.append(r["cond"])
    allc = ["none"] + names
    fault_eps = [d for d in by.values() if "none" in d and d["none"].get("sc_fault")]
    healthy = [d for d in by.values() if "none" in d and not d["none"].get("sc_fault")]
    perm = lambda d: d["none"].get("sc_fault") in PERMANENT

    def succ(d, nm):
        if nm not in d:
            return None
        return episode_success(d[nm], perm(d))

    def line(nm, eps):
        have = [d for d in eps if nm in d]
        F = [d for d in have if int(float(d["none"]["fell"])) == 1]
        pre = sum(1 for d in F if int(float(d[nm]["fell"])) == 0)
        N = [d for d in have if int(float(d["none"]["fell"])) == 0]
        cau = sum(1 for d in N if int(float(d[nm]["fell"])) == 1)
        fell = sum(1 for d in have if int(float(d[nm]["fell"])) == 1)
        ss = [succ(d, nm) for d in have]
        ss = [x for x in ss if x is not None]
        nf = [d for d in have if int(float(d[nm]["fell"])) == 0 and not perm(d)]
        vr = [_f(d[nm], "v_last5") / _f(d[nm], "v_pre") for d in nf
              if _f(d[nm], "v_pre") == _f(d[nm], "v_pre") and _f(d[nm], "v_last5") == _f(d[nm], "v_last5") and _f(d[nm], "v_pre") > 0.05]
        lo, hi = R.wilson(sum(ss), len(ss)) if ss else (np.nan, np.nan)
        return (f"  {nm[:70]:70s} {fell:3d}/{len(have):<3d}{100 * fell / max(len(have), 1):3.0f}% "
                f"{pre:3d}/{len(F):<3d}{100 * pre / max(len(F), 1):3.0f}% {cau:3d}/{len(N):<3d} "
                f"{(np.median(vr) if vr else float('nan')):6.2f} {sum(ss):4d}/{len(ss):<4d}{100 * sum(ss) / max(len(ss), 1):3.0f}% [{lo:3.0f},{hi:3.0f}]")

    head = (f"  {'condition':70s} {'fell':>8s} {'prevented':>10s} {'caused':>8s} {'speed ret.':>6s} {'SUCCESS':>9s}   95% CI")
    L = ["=" * 100, "SCENARIO STUDY", "",
         "  SUCCESS = no fall AND back at >= 80 % of the speed it had before the fault, measured over the last 5 s (permanent fault: no fall).",
         "  prevented = of the episodes that fell without a reflex;  caused = of the ones that did not;  speed ret. = median (last-5-s speed / speed before the fault) of the walkers.",
         "", f"== ALL SCENARIO EPISODES ({len(fault_eps)}) ==", head]
    for nm in allc:
        L.append(line(nm, fault_eps))
    if healthy:
        L += ["", f"== HEALTHY CONTROL EPISODES ({len(healthy)}): does the switch disturb a robot that has no fault? ==", head]
        for nm in allc:
            L.append(line(nm, healthy))
    for f in SC_FAULTS:
        eps = [d for d in fault_eps if d["none"]["sc_fault"] == f]
        if eps:
            L += ["", f"== FAULT: {f}{'  (PERMANENT, contrast: no return expected)' if f in PERMANENT else ''}  ({len(eps)} episodes) ==", head]
            for nm in allc:
                L.append(line(nm, eps))
    # primary paired test
    L += ["", "== PRIMARY (pre-declared): design vs the hand-made COMBO on SUCCESS, temporary faults, paired, McNemar exact =="]
    for a, b in ((primary, ref), (P_SLOW3, ref), (P_SLOW3, primary), (P_RET6, ref), (primary, P_LATCH)):
        oa = ob = 0
        for d in fault_eps:
            if perm(d):
                continue
            sa, sb = succ(d, a), succ(d, b)
            if sa is None or sb is None:
                continue
            oa += int(sa == 1 and sb == 0)
            ob += int(sb == 1 and sa == 0)
        if a in {c for d in by.values() for c in d} and b in {c for d in by.values() for c in d}:
            L.append(f"  {a[:34]:34s} vs {b[:46]:46s} only first {oa:3d}  only second {ob:3d}  p = {R.mcnemar_exact(oa, ob):.4g}")
    # cells
    L += ["", "== PER CELL (appendix, every cell that was run): fell without reflex / fell with the design / SUCCESS of the design =="]
    cells = {}
    for d in fault_eps:
        n = d["none"]
        cells.setdefault(cell_key(n["sc_fault"], float(n["sc_s"]), n["terrain"]), []).append(d)
    L.append(f"  {'cell':32s} {'n':>3s} {'none fell':>10s} {'design fell':>12s} {'SUCCESS':>9s} {'COMBO SUCCESS':>14s}")
    for k in sorted(cells):
        ds = cells[k]
        nn = sum(1 for d in ds if int(float(d["none"]["fell"])) == 1)
        nd = sum(1 for d in ds if primary in d and int(float(d[primary]["fell"])) == 1)
        sd = [succ(d, primary) for d in ds if primary in d]
        sd = [x for x in sd if x is not None]
        sc_ = [succ(d, ref) for d in ds if ref in d]
        sc_ = [x for x in sc_ if x is not None]
        L.append(f"  {k:32s} {len(ds):3d} {nn:4d}/{len(ds):<4d} {nd:5d}/{len(ds):<5d} {sum(sd):3d}/{len(sd):<3d}  {sum(sc_):4d}/{len(sc_):<4d}")
    L.append("\nExploratory unless marked PRIMARY.  [lo,hi] = 95 % Wilson interval.  Impact numbers are simulation proxies.")
    return "\n".join(L)


# ---------------------------------------------------------------- conditions
def build_scen_conds(variant):
    if variant == "scen_calib":
        C = [dict(name=S.ORS, chans={"safe": "oracle"}, lead=50, pol="v3")]
    else:
        C = [dict(name=R.REF_COMBO, chans=dict(S.HAND_CH)),
             dict(name=S.P3, chans=dict(S.COMBO_CH), pol="v3"),
             dict(name=S.L_STAND, chans={"safe": "caution"}, pol="v3", off_hold=S.LATCH),
             dict(name=P_LATCH, chans={"safe": "caution", "brace": "imminent"}, pol="v3", off_hold=S.LATCH, pose="crouch"),
             dict(name=P_RET3, chans={"safe": "caution", "brace": "imminent"}, pol="v3", off_hold=150, pose="crouch", ramp_out=100),
             dict(name=P_SLOW3, chans={"wslow": "caution", "brace": "imminent"}, off_hold=150, pose="crouch", ramp_out=100),
             dict(name=P_RET6, chans={"safe": "caution", "brace": "imminent"}, pol="v3", off_hold=300, pose="crouch", ramp_out=100),
             dict(name=S.always_slow_name(0.2), chans={"slow": "always"}, pol="v3", vmax=0.2),
             dict(name=S.ORS, chans={"safe": "oracle"}, lead=50, pol="v3")]
    for c in C:
        c.setdefault("lat", 0)
    return C


# ---------------------------------------------------------------- simulation (needs MuJoCo)
DEF_RAMP_OUT = R.RAMP_OUT


def _wrap_speed():
    inner = R.rm.run_episode

    def wrapped(item):
        kind, row = inner(item)
        if kind == "ok":
            try:
                z = np.load(os.path.join(R.rm.A.out, row["file"]), allow_pickle=True)
                fell = int(row["fell"]) == 1
                S.LAST["imp"] = dict(S.LAST.get("imp", {}),
                                     **speed_windows(z["pos_xy"], R.g.DT, fell, full_len=R.rm.T_STEPS))
            except Exception:                                                  # noqa: BLE001
                pass
        return kind, row
    R.rm.run_episode = wrapped


def job_scen(item):
    i, terrain, group = item
    sc = R.rm.SCEN.get(i)
    meta = {"episode": i, "terrain": terrain, "group": "+".join(group) or "none", "n_causes": len(group),
            "sc_fault": sc["fault"] if sc else "", "sc_s": sc["s"] if sc else ""}
    R.SAFE = S.POLS["v3"]
    R.OFF_HOLD, R.RAMP_OUT, R.SLOW_V = S.DEF_OFF_HOLD, DEF_RAMP_OUT, S.DEF_SLOW_V
    base = R.simulate(i, terrain, group)
    if base["kind"] != "ok":
        return []
    bimp = dict(S.LAST.get("imp", {}))
    meta["mu0"] = S.LAST.get("row", {}).get("mu0", "")
    rows = [dict(meta, cond="none", **base, **bimp)]
    for c in S.CONDS2:
        cc = dict(c, chans=c["chans"])
        imp = bimp
        if c.get("pol"):
            R.SAFE = S.POLS[c["pol"]]
        R.OFF_HOLD = c.get("off_hold", S.DEF_OFF_HOLD)
        R.RAMP_OUT = c.get("ramp_out", DEF_RAMP_OUT)
        R.SLOW_V = c.get("vmax", S.DEF_SLOW_V)
        R.A_BRACE = (np.asarray(S.POSE_OFFS[c.get("pose", "brace")]) / R.g.ACTION_SCALE)
        levels = list(cc["chans"].values())
        if "oracle" in levels:
            if not base["fell"]:
                continue
            ks = int(round(float(base["fall_time"]) / R.g.DT)) - c["lead"]
            if ks < R.PRED.win:
                continue
            r = R.simulate(i, terrain, group, cc, oracle_step=ks)
            imp = dict(S.LAST.get("imp", {}))
        elif "always" in levels:
            r = R.simulate(i, terrain, group, cc)
            imp = dict(S.LAST.get("imp", {}))
        elif all(base[f"first_{lv}"] is None for lv in levels):
            r = dict(base, n_trig=0, trig_t="", active_s=0.0)
        else:
            r = R.simulate(i, terrain, group, cc)
            imp = dict(S.LAST.get("imp", {}))
        if r["kind"] == "ok":
            rows.append(dict(meta, cond=c["name"], **r, **imp))
    return rows


def tables(rows_path, outd, stem, variant):
    rows = list(csv.DictReader(open(rows_path)))
    if variant == "scen_calib":
        txt, ok = cell_qualification(rows)
        cj = os.path.join(outd, f"{stem}_cells.json")
        json.dump(ok, open(cj, "w"))
        txt += f"\n  saved {cj}  (use it with --cells for the test run)"
    else:
        txt = scenario_tables(rows) + "\n\n" + S.triage_table(rows) + "\n\n" + S.impact_table(rows)
    print(txt)
    with open(os.path.join(outd, f"{stem}_tables.txt"), "w") as fh:
        fh.write(txt + "\n")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variants", choices=["scen_calib", "scen_test"], default="scen_calib")
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--rec_seed", type=int, default=SC_CALIB_SEED)
    ap.add_argument("--cells", default="", help="json list of [fault, s, terrain] from the calibration (required for scen_test)")
    ap.add_argument("--model", default="lstm21")
    ap.add_argument("--policy_v3", default=os.path.join(HERE, "policy_safe_final_model17750.npz"))
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--ep_s", type=float, default=EP_S)
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--faults", default="", help="comma list, e.g. push  (default: push,slip,delay,weak_motor)")
    ap.add_argument("--levels", default="", help="comma list of strengths, e.g. 0.15,0.25  (default: 0.35,0.65,1.0)")
    ap.add_argument("--terrains", default="", help="comma list (default: flat,rough,slope_up,slope_down)")
    ap.add_argument("--tag", default="", help="extra name in the output files (for a second grid)")
    ap.add_argument("--final", action="store_true", help="required for the final scenario seed 9304 (run once)")
    ap.add_argument("--force", action="store_true")
    return ap


def set_grid(faults="", levels="", terrains=""):
    """change the scenario grid (module globals) from comma lists; empty = keep the default."""
    global SC_FAULTS, SC_LEVELS, SC_TERR
    if faults:
        SC_FAULTS = tuple(x.strip() for x in faults.split(",") if x.strip())
        assert all(f in SC_DUR for f in SC_FAULTS), SC_FAULTS
    if levels:
        SC_LEVELS = tuple(float(x) for x in levels.split(",") if x.strip())
    if terrains:
        SC_TERR = tuple(x.strip() for x in terrains.split(",") if x.strip())


def main(argv=None):
    a = build_parser().parse_args(argv)
    set_grid(a.faults, a.levels, a.terrains)
    if a.rec_seed in SEEN:
        raise SystemExit(f"seed {a.rec_seed} was already used and seen. Calibration {SC_CALIB_SEED}, test {SC_FINAL_SEED}, smoke {SC_SMOKE_SEED}.")
    if a.rec_seed == SC_FINAL_SEED and not a.final and not a.summary_only:
        raise SystemExit(f"{SC_FINAL_SEED} is the FINAL scenario seed: run once, add --final to confirm.")
    if a.variants == "scen_test" and not a.cells and not a.summary_only:
        raise SystemExit("scen_test needs --cells <json from the calibration run>")
    outd = os.path.join(ROOT, "results", "reflex")
    os.makedirs(outd, exist_ok=True)
    stem = f"scenario_{a.model}_seed{a.rec_seed}_{a.variants}" + (f"_{a.tag}" if a.tag else "") + f"_{a.ep_s:.0f}s"
    rows_path = os.path.join(outd, f"{stem}_rows.csv")
    if a.summary_only:
        S.R.CONDS = build_scen_conds(a.variants)
        tables(rows_path, outd, stem, a.variants)
        return
    if os.path.exists(rows_path) and not a.force:
        raise SystemExit(f"{rows_path} exists. Not overwriting (use --summary_only, or --force).")
    cells = [tuple(c) for c in json.load(open(a.cells))] if a.cells else all_cells()
    if not cells:
        raise SystemExit("no qualifying cells in the cells file")
    plan, scen = scenario_plan(a.n, a.rec_seed, cells)
    # the scenario recorder replaces record_mujoco for this process (same code, plus the default-off hook)
    tmp0 = tempfile.mkdtemp(prefix="go2scen_")
    argv0 = sys.argv
    sys.argv = [argv0[0], "--out", tmp0, "--rec_seed", str(a.rec_seed), "--workers", "1"]
    import record_mujoco_scen as rms
    sys.argv = argv0
    sys.modules["record_mujoco"] = rms
    S.CONDS2 = build_scen_conds(a.variants)
    R.CONDS, R.PRIMARY = S.CONDS2, P_RET3
    R.Reflex = Reflex3
    a.safe_policy = a.policy_v3
    tmp = R.setup(a)
    assert R.rm is rms
    rms.SCEN.update(scen)
    rms.T_STEPS = int(round(a.ep_s / R.g.DT))
    S.POLS["v3"] = R.SAFE
    S._wrap_run_episode()
    _wrap_speed()
    print(f"SCENARIO STUDY {a.variants}: {a.n} episodes (seed {a.rec_seed}), {len(cells)} cells, {a.ep_s:.0f} s each, "
          f"{len(S.CONDS2)} conditions, {a.workers} workers")
    t0, rows, done = time.time(), [], 0
    with get_context("fork").Pool(a.workers) as pool:
        item = next(p for p in plan if p[2])
        same, detail = pool.apply(R.check, (item,))
        print(f"determinism check (episode {item[0]} run twice): {'IDENTICAL - paired test is valid' if same else 'DIFFERENT'}")
        if not same:
            print("  ", detail)
            sys.exit("stopping: the simulation is not repeatable")
        for res in pool.imap_unordered(job_scen, plan):
            rows += res
            done += 1
            if done % 10 == 0 or done == len(plan):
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
    tables(rows_path, outd, stem, a.variants)


if __name__ == "__main__":
    main()
