"""cautious_study.py - CAUTIOUS RETURN: a fix for the main open problem (short vs lasting faults).   EXPLORATORY.

RETURN-3 goes back to FULL speed 3 s after the alarm stops.  If the fault is still there (a lasting fault: the alarm is
quiet while the robot stands), the robot walks straight into it and falls.  The latch never falls back into it, but never
walks again.  CAUTIOUS RETURN sits between them:

    caution alarm   -> safe policy, stand still            (as RETURN-3)
    imminent alarm  -> crouch                              (as RETURN-3)
    alarm off 3 s   -> walk SLOWLY (walking policy, 0.15 m/s) for 5 s: a probe
    alarm again     -> stop again (safe policy)
    probe passed    -> back to full speed
    3rd alarm IN A ROW -> stay stopped (give up walking: the fault is lasting)     [variant without this step too]
                      "in a row" = during the test walk or within 10 s after full speed; an alarm after a longer normal
                      walk is a new event and the count starts again.  The alarm works ALL the time, also in normal walking.

Re-runs EXISTING episodes (same seeds, same robots, paired with the saved results) - nothing new is drawn:
    --variant map     the map's slow faults (delay, extra load, weak motor; 2 / 5 / 10 s; all terrains), seed 9409
    --variant final   the big test with LASTING faults (300 robots, 40 s), seed 9303

    python3 mujoco/cautious_study.py --variant map   --n_limit 12      (smoke test, a few minutes)
    python3 mujoco/cautious_study.py --variant map                     (about 1.5-2 h)
    python3 mujoco/cautious_study.py --variant final                   (about 1.5 h)
    python3 mujoco/cautious_study.py --variant map --summary_only
"""
import argparse
import csv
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
RES = os.path.join(ROOT, "results", "reflex")
CAUT = "CAUTIOUS-RETURN (stays stopped after the 3rd alarm in a row)"
CAUT_NL = "CAUTIOUS-RETURN (never gives up)"
SAVED = {"map": "map_lstm21_seed9409_n1140_30s_rows.csv", "final": "reflexstudy2_lstm21_seed9303_final_40s_rows.csv"}
SEED = {"map": 9409, "final": 9303}
SLOW_FAULTS = ("delay", "payload", "weak_motor")
PARAMS = {"on": False, "probe": 250, "v": 0.15, "max_act": 3, "window": 500}   # set per condition before each run
# window: an alarm counts as a REPEAT only if it comes during the test walk or within `window` steps (10 s) after the robot
# went back to full speed.  An alarm after a longer normal walk is a NEW event and resets the count, so a robot on hard
# terrain that gets an occasional alarm over a long walk never gives up because of unrelated alarms.


# ---------------------------------------------------------------- the switch (pure logic, tested without MuJoCo)
class Cautious(SC.Reflex3):
    """Reflex3 + a slow probe after every release of the 'safe' channel, re-stop on a new alarm, and (optionally) a latch
    after the max_act-th activation.  The full walking command is the one before the first activation."""

    def __init__(self, sim, chans, lat, oracle_step, cthr):
        super().__init__(sim, chans, lat, oracle_step, cthr)
        self.full, self.probe_end, self.acts, self.latched, self.was_on = None, None, 0, False, False
        self.full_since = None                                       # step when full speed was resumed after a test walk

    def update(self, k, on, rose, c3):
        ch = self.ch.get("safe")
        if self.latched and ch is not None and ch["active"]:
            ch["off_since"] = None                                   # latched: never released
        super().update(k, on, rose, c3)
        if ch is None or not PARAMS["on"]:
            return
        act = ch["active"]
        if act and not self.was_on:                                  # (re)activation of the safe mode
            repeat = self.probe_end is not None or (self.full_since is not None and k - self.full_since < PARAMS["window"])
            self.acts = self.acts + 1 if repeat else 1               # a new, unrelated event starts the count again
            self.probe_end, self.full_since = None, None
            if self.full is None:
                self.full = np.array(self.saved[0] if self.saved is not None else self.sim.cmd_xy, dtype=float)
            if PARAMS["max_act"] and self.acts >= PARAMS["max_act"]:
                self.latched = True
        if not act and self.was_on:                                  # just released: start the slow probe
            self.probe_end = k + PARAMS["probe"]
        if not act and self.probe_end is not None and self.full is not None:
            if k < self.probe_end:
                self.sim.cmd_xy = R.cap_speed(self.full, PARAMS["v"])
                self.mode = "probe"
                self.n_active += 1
            else:
                self.sim.cmd_xy = np.array(self.full)
                self.probe_end, self.full_since = None, k
        self.was_on = act


def build_conds(variant):
    base = dict(chans={"safe": "caution", "brace": "imminent"}, pol="v3", off_hold=150, pose="crouch", ramp_out=100, lat=0)
    C = [dict(base, name=CAUT, caut=dict(on=True, probe=250, v=0.15, max_act=3, window=500)),
         dict(base, name=CAUT_NL, caut=dict(on=True, probe=250, v=0.15, max_act=None, window=500))]
    if variant == "final":                                           # RETURN-3 was never run on the lasting faults
        C.insert(0, dict(base, name=SC.P_RET3, caut=dict(on=False, probe=250, v=0.15, max_act=None, window=500)))
    return C


# ---------------------------------------------------------------- tables (pure)
def _f(r, k):
    try:
        return float(r.get(k, ""))
    except (TypeError, ValueError):
        return float("nan")


def merge(new_rows, saved_rows):
    """saved rows of conditions NOT in the new run + all new rows (the new 'none' replaces the saved one).
    Returns (rows, number of episodes whose new 'none' outcome differs from the saved one)."""
    new_rows = [dict(r, episode=str(r["episode"])) for r in new_rows]
    new_conds = {r["cond"] for r in new_rows}
    eps = {r["episode"] for r in new_rows}
    saved_none = {str(r["episode"]): r for r in saved_rows if r["cond"] == "none"}
    diff = sum(1 for r in new_rows if r["cond"] == "none" and r["episode"] in saved_none
               and int(float(r["fell"])) != int(float(saved_none[r["episode"]]["fell"])))
    keep = [r for r in saved_rows if str(r["episode"]) in eps and r["cond"] not in new_conds]
    return keep + new_rows, diff


def map_compare(rows, factors=None):
    import map_study as M
    import rescore_success as RS
    rows = RS.rescore(rows, "paired+factor", factors or RS.terrain_factors(RS._by(rows)))
    recs = M.map_tables(rows)[1]
    label = {(x["fault"], x["strength"], x["dur_s"], x["terrain"]): x["label"] for x in recs if x["terrain"] != "ALL"}
    by = RS._by(rows)
    conds = [M.BEST, M.DESIGN, CAUT, CAUT_NL]
    L = ["== CAUTIOUS RETURN on the map's slow faults (delay, extra load, weak motor), PREVENTABLE boxes only ==",
         "  prevented = of the falls without the system;  SUCCESS = no fall AND back to normal walking (paired+factor measure)",
         f"  {'duration':9s} {'falls':>5s} | " + " | ".join(f"{c[:22]:>22s}" for c in conds)]
    for dur in (2.0, 5.0, 10.0, None):
        ds = [d for d in by.values() if "none" in d and d["none"].get("sc_fault") in SLOW_FAULTS
              and label.get((d["none"]["sc_fault"], float(d["none"]["sc_s"]), float(d["none"]["sc_dur"]), d["none"]["terrain"])) == "P"
              and (dur is None or float(d["none"]["sc_dur"]) == dur)]
        F = [d for d in ds if int(float(d["none"]["fell"])) == 1]
        cells = []
        for c in conds:
            have = [d for d in F if c in d]
            pv = sum(1 for d in have if int(float(d[c]["fell"])) == 0)
            if c == M.BEST:
                cells.append(f"prev {pv:3d}/{len(have):<3d}{' ' * 9}")
                continue
            ss = [SC.episode_success(d[c]) for d in ds if c in d]
            ss = [x for x in ss if x is not None]
            cells.append(f"prev {pv:3d}/{len(have):<3d} ok {sum(ss):3d}/{len(ss):<3d}")
        L.append(f"  {('all' if dur is None else f'{dur:g} s'):9s} {len(F):5d} | " + " | ".join(f"{x:>22s}" for x in cells))
    L += ["", "  paired (McNemar exact, SUCCESS, PREVENTABLE boxes):"]
    ds = [d for d in by.values() if "none" in d and d["none"].get("sc_fault") in SLOW_FAULTS
          and label.get((d["none"]["sc_fault"], float(d["none"]["sc_s"]), float(d["none"]["sc_dur"]), d["none"]["terrain"])) == "P"]
    for a, b in ((CAUT, M.DESIGN), (CAUT_NL, M.DESIGN), (CAUT, CAUT_NL)):
        oa = ob = 0
        for d in ds:
            if a in d and b in d:
                x, y = SC.episode_success(d[a]), SC.episode_success(d[b])
                if x is None or y is None:
                    continue
                oa += int(x == 1 and y == 0); ob += int(y == 1 and x == 0)
        L.append(f"    {a[:30]:30s} vs {b[:30]:30s}  only first {oa:3d}  only second {ob:3d}  p = {R.mcnemar_exact(oa, ob):.3g}")
    healthy = [d for d in by.values() if "none" in d and not d["none"].get("sc_fault")]
    if healthy:
        L.append("  healthy robots: falls caused  " + "  ".join(
            f"{c[:18]} {sum(1 for d in healthy if c in d and int(float(d[c]['fell'])) == 1)}/{len(healthy)}" for c in (M.DESIGN, CAUT, CAUT_NL)))
    return "\n".join(L)


def final_compare(rows, factors):
    """lasting faults (big test): prevented / caused / speed cost of every condition, and how many saved robots walk at the end."""
    recs, ep_len = S.curve_rows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    show = [R.REF_COMBO, S.P3, S.L_STAND, S.CR_NAMES["crouch"], SC.P_RET3, CAUT, CAUT_NL, S.ORS]
    L = [f"== CAUTIOUS RETURN on LASTING faults (big test, {ep_len:.0f}-s episodes, faults never go away) ==",
         f"  {'condition':58s} {'prevented':>10s} {'caused':>7s} {'speed lost':>10s} {'walking at end*':>16s}"]
    fmt = lambda v, s: (s.format(v) if v == v else "-".rjust(len(s.format(0.0))))
    for nm in show:
        x = [r for r in recs if r["cond"] == nm]
        if not x:
            continue
        x = x[0]
        saved = [d for d in by.values() if "none" in d and nm in d and int(float(d["none"]["fell"])) == 1 and int(float(d[nm]["fell"])) == 0]
        walk = [d for d in saved if _f(d[nm], "v_last5") == _f(d[nm], "v_last5") and _f(d[nm], "v_pre") > 0.05]
        w = sum(1 for d in walk if _f(d[nm], "v_last5") >= 0.8 * _f(d[nm], "v_pre") * factors.get(d["none"]["terrain"], 1.0))
        L.append(f"  {nm[:58]:58s} {fmt(x['prevented_%'], '{:9.1f}%')} {fmt(x.get('caused_%', np.nan), '{:6.1f}%')} "
                 f"{fmt(x.get('speed_lost_all_mps', np.nan), '{:10.3f}')} {(f'{w:4d}/{len(walk):<4d}' if walk else '-'):>16s}")
    L += ["  * of the robots it saved (fell without the system, not with it): walking at >= 80 % of normal speed in the last 5 s",
          "    (own speed before the fault x the terrain factor).  The latch should be ~0 here by design.", "",
          "  paired (McNemar exact, among the falls without the system):"]
    for a, b in ((CAUT, S.CR_NAMES["crouch"]), (CAUT, SC.P_RET3), (CAUT, S.P3), (CAUT_NL, CAUT), (SC.P_RET3, S.P3)):
        if any(a in d for d in by.values()) and any(b in d for d in by.values()):
            oa, ob, p = S.mcnemar_pair(by, a, b)
            L.append(f"    {a[:40]:40s} vs {b[:40]:40s} only first {oa:3d}  only second {ob:3d}  p = {p:.3g}")
    return "\n".join(L)


# ---------------------------------------------------------------- simulation (needs MuJoCo)
def job(item):
    i, terrain, group = item
    sc = getattr(R.rm, "SCEN", {}).get(i)
    meta = {"episode": i, "terrain": terrain, "group": "+".join(group) or "none", "n_causes": len(group),
            "sc_fault": sc["fault"] if sc else "", "sc_s": sc["s"] if sc else "", "sc_dur": sc["dur"] if sc else ""}
    R.SAFE = S.POLS["v3"]
    R.OFF_HOLD, R.RAMP_OUT, R.SLOW_V = S.DEF_OFF_HOLD, SC.DEF_RAMP_OUT, S.DEF_SLOW_V
    PARAMS.update(on=False)
    base = R.simulate(i, terrain, group)
    if base["kind"] != "ok":
        return []
    bimp = dict(S.LAST.get("imp", {}))
    rows = [dict(meta, cond="none", **base, **bimp)]
    for c in S.CONDS2:
        R.SAFE = S.POLS[c.get("pol", "v3")]
        R.OFF_HOLD, R.RAMP_OUT = c.get("off_hold", S.DEF_OFF_HOLD), c.get("ramp_out", SC.DEF_RAMP_OUT)
        R.SLOW_V = c.get("vmax", S.DEF_SLOW_V)
        R.A_BRACE = np.asarray(S.POSE_OFFS[c.get("pose", "brace")]) / R.g.ACTION_SCALE
        PARAMS.update(c["caut"])
        if all(base[f"first_{lv}"] is None for lv in c["chans"].values()):
            rows.append(dict(meta, cond=c["name"], **dict(base, n_trig=0, trig_t="", active_s=0.0), **bimp))
            continue
        r = R.simulate(i, terrain, group, dict(c, chans=dict(c["chans"])))
        if r["kind"] == "ok":
            rows.append(dict(meta, cond=c["name"], **r, **dict(S.LAST.get("imp", {}))))
    return rows


def write_tables(variant, new_path):
    import rescore_success as RS
    saved = list(csv.DictReader(open(os.path.join(RES, SAVED[variant]))))
    new = list(csv.DictReader(open(new_path)))
    rows, diff = merge(new, saved)
    mp = os.path.join(RES, SAVED["map"])
    factors = RS.terrain_factors(RS._by(list(csv.DictReader(open(mp))))) if os.path.exists(mp) else {}
    head = [f"re-run check: {diff} episode(s) whose outcome WITHOUT the system differs from the saved run (should be 0)", ""]
    txt = "\n".join(head) + (map_compare(rows, factors) if variant == "map" else final_compare(rows, factors))
    print(txt)
    with open(new_path.replace("_rows.csv", "_tables.txt"), "w") as fh:
        fh.write(txt + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", choices=["map", "final"], required=True)
    ap.add_argument("--n_limit", type=int, default=0, help="only the first N selected episodes (smoke test)")
    ap.add_argument("--model", default="lstm21")
    ap.add_argument("--policy_v3", default=os.path.join(HERE, "policy_safe_final_model17750.npz"))
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    seed = SEED[a.variant]
    new_path = os.path.join(RES, f"cautious_{a.variant}_seed{seed}" + (f"_first{a.n_limit}" if a.n_limit else "") + "_rows.csv")
    if a.summary_only:
        write_tables(a.variant, new_path)
        return
    if os.path.exists(new_path) and not a.force:
        raise SystemExit(f"{new_path} exists (use --summary_only, or --force).")
    a.rec_seed, a.safe_policy = seed, a.policy_v3
    tmp0 = None
    if a.variant == "map":
        import map_study as M
        tmp0 = tempfile.mkdtemp(prefix="go2caut_")
        argv0 = sys.argv
        sys.argv = [argv0[0], "--out", tmp0, "--rec_seed", str(seed), "--workers", "1"]
        import record_mujoco_scen as rms
        sys.argv = argv0
        sys.modules["record_mujoco"] = rms
        plan_all, scen = M.map_plan(1140, seed, M.map_cells())
        plan = [p for p in plan_all if not p[2] or p[2][0] in SLOW_FAULTS]
        ep_s = 30.0
    tmp = R.setup(a)
    if a.variant == "map":
        R.rm.SCEN.update(scen)
    else:
        plan = R.rm.make_plan(300, seed, R.rm.A.healthy_frac)
        ep_s = 40.0
    R.rm.T_STEPS = int(round(ep_s / R.g.DT))
    if a.n_limit:
        plan = plan[:a.n_limit]
    S.CONDS2 = build_conds(a.variant)
    R.CONDS, R.PRIMARY = S.CONDS2, CAUT
    R.Reflex = Cautious
    S.POLS["v3"] = R.SAFE
    S._wrap_run_episode()
    SC._wrap_speed()
    print(f"CAUTIOUS RETURN ({a.variant}): {len(plan)} episodes re-run (seed {seed}), {ep_s:.0f} s, {len(S.CONDS2)} conditions, "
          f"{a.workers} workers", flush=True)
    t0, rows, done = time.time(), [], 0
    with get_context("fork").Pool(a.workers) as pool:
        for res in pool.imap_unordered(job, plan):
            rows += res
            done += 1
            if done % 20 == 0 or done == len(plan):
                el = time.time() - t0
                print(f"  {done}/{len(plan)} episodes   {el / 60:5.1f} min   (about {el / done * (len(plan) - done) / 60:4.0f} min left)", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("episode", "cond", "terrain", "group", "n_causes"), k))
    with open(new_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    if tmp0:
        shutil.rmtree(tmp0, ignore_errors=True)
    print(f"saved {new_path}  ({len(rows)} rows)\n")
    write_tables(a.variant, new_path)


if __name__ == "__main__":
    main()
