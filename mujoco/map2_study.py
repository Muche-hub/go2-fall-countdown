"""map2_study.py - WIDER preventability map + CROUCH FIX.   NEW FILE (nothing else changes).

Why: (1) in the first map some faults were tested over a range too narrow to show where switching starts and stops helping;
here each fault goes from harmless to overwhelming (as far as the simulator allows).  (2) Short pushes made the imminent alarm
blink and the robot crouched (and sat down) although it would have recovered.  The FIX crouches only if the imminent alarm
stays on for 0.2 s.

Grid (one temporary fault per episode at 5.0 s, then removed; all 6 terrains; ~4 robots per box; 30-s episodes):
    push        70 / 140 / 210 / 280 N            x  0.2 / 0.5 / 1 s
    extra load  6 / 10 / 14 / 18 / 22 kg          x  2 / 5 / 10 s
    motor delay 55 / 85 / 110 / 130 ms            x  2 / 5 / 10 s      (130 ms = the simulator's maximum)
    weak motor  one motor at 30 / 10 / 3 / 0 %    x  2 / 5 / 10 s
    (slippery ground is left out: in the first map it almost never caused a fall, even at friction 0.01)
Runs per episode: none | BEST-CASE (safe policy from the fault onset, held) | RETURN-3 (current design) | RETURN-3 + crouch fix.

    python3 mujoco/map2_study.py --n 12 --workers 4         (smoke test)
    python3 mujoco/map2_study.py                            (about 3.5-4 h)
    python3 mujoco/map2_study.py --summary_only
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
import map_study as M  # noqa: E402

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results", "reflex")
SEED, N_DEFAULT = 9411, 1290
GRID = {  # fault: (strength s values on the recorder's scale, durations in s).  real sizes in real_size().
    "push": ([0.3636, 1.0, 1.6364, 2.2727], [0.2, 0.5, 1.0]),
    "payload": ([-1 / 3, 1 / 3, 1.0, 5 / 3, 7 / 3], [2.0, 5.0, 10.0]),
    "delay": ([0.1875, 0.5625, 0.875, 1.125], [2.0, 5.0, 10.0]),
    "weak_motor": ([-2.0, 0.0, 0.7, 1.0], [2.0, 5.0, 10.0]),
}
FAULTS2 = tuple(GRID)
DESIGN = SC.P_RET3
FIX = "RETURN-3 + crouch fix (imminent must last 0.2 s)"
BEST = M.BEST
CONFIRM = {"steps": 0}                 # crouch confirmation time in control steps (10 = 0.2 s); set per condition


def real_size(f, s):
    if f == "push":
        return f"{30 + 110 * s:.0f} N"
    if f == "payload":
        return f"{8 + 6 * s:.0f} kg"
    if f == "delay":
        return f"{5 * round((40 + 80 * s) / 5):.0f} ms"
    if f == "weak_motor":
        return f"motor at {100 * (0.10 - 0.10 * s):.0f}%"
    return str(s)


def cells2():
    return [(f, round(s, 4), d, t) for f, (ss, ds) in GRID.items() for s in ss for d in ds for t in M.M_TERR]


# ---------------------------------------------------------------- crouch fix (pure logic, tested without MuJoCo)
class Confirm(SC.Reflex3):
    """the 'brace' (crouch) channel switches on only if its alarm stays on for CONFIRM['steps'] control steps."""

    def update(self, k, on, rose, c3):
        c = self.ch.get("brace")
        n = CONFIRM["steps"]
        if c is not None and n > 0 and c["pending"] is not None and not c["active"] and not on.get(c["level"], False):
            c["pending"] = None                                         # the alarm blinked off: no crouch
        super().update(k, on, rose, c3)
        if c is not None and n > 0 and rose.get(c["level"]) and c["pending"] is not None and not c["active"]:
            c["pending"] = k + n


def build_conds():
    base = dict(chans={"safe": "caution", "brace": "imminent"}, pol="v3", off_hold=150, pose="crouch", ramp_out=100, lat=0)
    return [dict(name=BEST, chans={"safe": "oracle"}, at_onset=True, pol="v3", lat=0, confirm=0),
            dict(base, name=DESIGN, confirm=0),
            dict(base, name=FIX, confirm=10)]


# ---------------------------------------------------------------- tables (pure)
def _outcome(row, succ):
    if int(float(row["fell"])) == 1:
        return "sat" if row.get("reason", "") == "contact" else "tipped"
    return "walked" if succ == 1 else "stopped"


def box_stats(rows, factors):
    import rescore_success as RS
    rows = RS.rescore(rows, "paired+factor", factors)
    by = RS._by(rows)
    cells = {}
    for d in by.values():
        n = d.get("none")
        if n and n.get("sc_fault"):
            key = (n["sc_fault"], round(float(n["sc_s"]), 4), float(n["sc_dur"]), n["terrain"])
            cells.setdefault(key, []).append(d)
            cells.setdefault(key[:3] + ("ALL",), []).append(d)
    out = {}
    for key, ds in cells.items():
        falls = [d for d in ds if int(float(d["none"]["fell"])) == 1]
        saved = sum(1 for d in falls if BEST in d and int(float(d[BEST]["fell"])) == 0)
        rec = {"n": len(ds), "label": M.classify(len(ds), len(falls), saved), "falls": len(falls), "best_saved": saved}
        for who in ("none", DESIGN, FIX):
            cnt = dict.fromkeys(("walked", "stopped", "sat", "tipped"), 0)
            for d in ds:
                if who in d:
                    cnt[_outcome(d[who], 1 if who == "none" else SC.episode_success(d[who]))] += 1
            rec[who] = cnt
        out[key] = rec
    healthy = [d for d in by.values() if "none" in d and not d["none"].get("sc_fault")]
    return out, healthy


def tables(stats, healthy):
    L = ["=" * 110, "WIDER PREVENTABILITY MAP + CROUCH FIX  (all 6 terrains together; ~24 robots per box)", "",
         "  box: label  falls without -> design / fix    hard (tipped over) without -> design / fix    walked on design / fix",
         "  label: P preventable (best-case switch saves >= half of the falls), U not preventable by stopping, - robot copes", ""]
    for f in FAULTS2:
        ss, ds = GRID[f]
        L.append(f"== {f} ==")
        for s in ss:
            for d in ds:
                r = stats.get((f, round(s, 4), d, "ALL"))
                if not r:
                    continue
                fl = lambda w: r[w]["sat"] + r[w]["tipped"]
                L.append(f"  {real_size(f, s):>12s} {d:5g} s  {r['label']}  falls {fl('none'):2d} -> {fl(DESIGN):2d} / {fl(FIX):2d}   "
                         f"hard {r['none']['tipped']:2d} -> {r[DESIGN]['tipped']:2d} / {r[FIX]['tipped']:2d}   "
                         f"walked on {r[DESIGN]['walked']:2d} / {r[FIX]['walked']:2d} of {r['n']}")
        L.append("")
    L += ["== DESIGN vs CROUCH FIX by region (per-terrain boxes, all faults) ==",
          f"  {'region':16s} {'boxes':>5s} {'falls none':>10s} {'falls design':>12s} {'falls fix':>9s} {'hard none':>9s} "
          f"{'hard design':>11s} {'hard fix':>8s} {'walked design':>13s} {'walked fix':>10s}"]
    tot = {}
    for lab, nm in (("P", "PREVENTABLE"), ("U", "NOT PREVENTABLE"), ("-", "robot copes")):
        xs = [r for k, r in stats.items() if k[3] != "ALL" and r["label"] == lab]
        g = lambda w, kk: sum(r[w][kk] for r in xs)
        fl = lambda w: g(w, "sat") + g(w, "tipped")
        n = sum(r["n"] for r in xs)
        tot[lab] = dict(n=n, f_none=fl("none"), f_d=fl(DESIGN), f_x=fl(FIX), h_none=g("none", "tipped"), h_d=g(DESIGN, "tipped"),
                        h_x=g(FIX, "tipped"), w_d=g(DESIGN, "walked"), w_x=g(FIX, "walked"))
        t = tot[lab]
        L.append(f"  {nm:16s} {len(xs):5d} {t['f_none']:10d} {t['f_d']:12d} {t['f_x']:9d} {t['h_none']:9d} {t['h_d']:11d} {t['h_x']:8d} "
                 f"{t['w_d']:9d}/{n:<4d}{t['w_x']:6d}/{n:<4d}")
    P, U, C = tot.get("P", {}), tot.get("U", {}), tot.get("-", {})
    ok_a = C and C["f_x"] < C["f_d"]
    ok_b = U and U["h_x"] <= 1.1 * max(U["h_d"], 1)
    ok_c = P and P["f_none"] and (P["f_x"] - P["f_d"]) / P["f_none"] <= 0.03
    L += ["", "  PRE-DECLARED RULE (PREREG_map2.md): the fix becomes the main design if (a) fewer falls in 'robot copes' boxes, "
              "(b) hard falls in 'not preventable' boxes not more than 10 % higher, (c) prevention in 'preventable' boxes not more "
              "than 3 points lower.",
          f"    (a) {'YES' if ok_a else 'no'}   (b) {'YES' if ok_b else 'no'}   (c) {'YES' if ok_c else 'no'}   ->  "
          + ("ADOPT THE FIX" if (ok_a and ok_b and ok_c) else "keep the current design")]
    if healthy:
        L.append(f"  healthy robots: {len(healthy)}; falls caused: design "
                 f"{sum(1 for d in healthy if DESIGN in d and int(float(d[DESIGN]['fell'])) == 1)}, fix "
                 f"{sum(1 for d in healthy if FIX in d and int(float(d[FIX]['fell'])) == 1)}")
    L.append("\n  Preventable boxes per fault and terrain (of the fault's boxes):")
    L.append(f"  {'fault':12s} " + " ".join(f"{t:>11s}" for t in M.M_TERR))
    for f in FAULTS2:
        nb = len(GRID[f][0]) * len(GRID[f][1])
        L.append(f"  {f:12s} " + " ".join(
            "{:>11s}".format(f"{sum(1 for k, r in stats.items() if k[0] == f and k[3] == t and r['label'] == 'P')}P "
                             f"{sum(1 for k, r in stats.items() if k[0] == f and k[3] == t and r['label'] == 'U')}U /{nb}")
            for t in M.M_TERR))
    return "\n".join(L)


def draw(stats, path, who, terrain="ALL"):
    """same simple style as make_map_figure3: one block per fault; box = falls without -> with, hard, walked on."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    BG = {"P": "#cfe8d6", "U": "#f3c9cf", "-": "#e6e8eb", "?": "#ffffff"}
    NAMES = {"push": "Push", "payload": "Extra load on the back", "delay": "Motor delay", "weak_motor": "Weak leg motor"}
    rows_per = [len(GRID[f][0]) for f in FAULTS2]
    fig_h = 0.42 * sum(rows_per) + 0.55 * len(FAULTS2) + 1.0
    fig = plt.figure(figsize=(7.16, fig_h))
    y = 1 - 0.55 / fig_h
    for f in FAULTS2:
        ss, ds = GRID[f]
        h = (0.42 * len(ss)) / fig_h
        y -= 0.42 / fig_h
        fig.text(0.02, y + 0.20 / fig_h, NAMES[f], ha="left", va="center", fontsize=8.5, weight="bold")
        ax = fig.add_axes([0.20, y - h, 0.70, h])
        for i, s in enumerate(ss):
            for j, d in enumerate(ds):
                r = stats.get((f, round(s, 4), d, terrain))
                lab = r["label"] if r else "?"
                ax.add_patch(mp.Rectangle((j + 0.015, i + 0.04), 0.97, 0.92, color=BG[lab], lw=0))
                if not r or not r["n"]:
                    continue
                fn = r["none"]["sat"] + r["none"]["tipped"]
                fo = r[who]["sat"] + r[who]["tipped"]
                ax.text(j + 0.5, i + 0.5, f"falls {fn} → {fo}     hard {r['none']['tipped']} → {r[who]['tipped']}\n"
                        f"walked on {r[who]['walked']}/{sum(r[who].values())}", ha="center", va="center", fontsize=6.6,
                        linespacing=1.35, color="#191919")
        ax.set_xlim(0, len(ds)); ax.set_ylim(0, len(ss))
        ax.set_xticks([j + 0.5 for j in range(len(ds))]); ax.set_xticklabels([f"lasts {d:g} s" for d in ds], fontsize=6.8)
        ax.xaxis.tick_top()
        ax.set_yticks([i + 0.5 for i in range(len(ss))]); ax.set_yticklabels([real_size(f, s) for s in ss], fontsize=6.8)
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        y -= h + 0.13 / fig_h
    hdl = [mp.Patch(color=BG["P"], label="preventable (the best-case switch saves it)"),
           mp.Patch(color=BG["U"], label="not preventable by stopping"), mp.Patch(color=BG["-"], label="robot copes (fewer than half fall)")]
    fig.legend(handles=hdl, loc="lower center", ncol=3, frameon=False, fontsize=6.8)
    which = "current design" if who == DESIGN else "design with the crouch fix"
    fig.text(0.5, 1 - 0.1 / fig_h, f"falls A → B: robots that fell without our system → with it ({which}).   hard: of those, "
             f"how many TIPPED OVER (the others sat down).\nwalked on: no fall and back to normal speed with our system.   "
             + ("All 6 terrains together, about 24 robots per box." if terrain == "ALL" else f"{terrain} only, about 4 robots per box."),
             ha="center", va="top", fontsize=6.8, linespacing=1.45)
    fig.savefig(path + ".png", dpi=250)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def report(rows_path, outd):
    import rescore_success as RS
    m1 = os.path.join(RES, RS.FILES["map"])
    factors = RS.terrain_factors(RS._by(list(csv.DictReader(open(m1))))) if os.path.exists(m1) else {}
    rows = list(csv.DictReader(open(rows_path)))
    stats, healthy = box_stats(rows, factors)
    txt = tables(stats, healthy)
    print(txt)
    with open(rows_path.replace("_rows.csv", "_tables.txt"), "w") as fh:
        fh.write(txt + "\n")
    figd = os.path.join(ROOT, "results", "figures")
    os.makedirs(figd, exist_ok=True)
    for who, tag in ((DESIGN, "design"), (FIX, "fix")):
        draw(stats, os.path.join(figd, f"map2_{tag}"), who)
        for t in M.M_TERR:
            draw(stats, os.path.join(figd, f"map2_{tag}_{t}"), who, terrain=t)
    print(f"\n  figures: {figd}/map2_design.png, map2_fix.png (+ one per terrain)")


# ---------------------------------------------------------------- simulation (needs MuJoCo)
def job(item):
    i, terrain, group = item
    sc = R.rm.SCEN.get(i)
    meta = {"episode": i, "terrain": terrain, "group": "+".join(group) or "none", "n_causes": len(group),
            "sc_fault": sc["fault"] if sc else "", "sc_s": sc["s"] if sc else "", "sc_dur": sc["dur"] if sc else ""}
    R.SAFE = S.POLS["v3"]
    R.OFF_HOLD, R.RAMP_OUT, R.SLOW_V = S.DEF_OFF_HOLD, SC.DEF_RAMP_OUT, S.DEF_SLOW_V
    CONFIRM["steps"] = 0
    base = R.simulate(i, terrain, group)
    if base["kind"] != "ok":
        return []
    bimp = dict(S.LAST.get("imp", {}))
    rows = [dict(meta, cond="none", **base, **bimp)]
    done = {}
    for c in S.CONDS2:
        R.SAFE = S.POLS["v3"]
        R.OFF_HOLD, R.RAMP_OUT = c.get("off_hold", S.DEF_OFF_HOLD), c.get("ramp_out", SC.DEF_RAMP_OUT)
        R.A_BRACE = np.asarray(S.POSE_OFFS[c.get("pose", "brace")]) / R.g.ACTION_SCALE
        CONFIRM["steps"] = c.get("confirm", 0)
        cc = dict(c, chans=dict(c["chans"]))
        if c.get("at_onset"):
            if not sc or not base["fell"]:
                continue
            r = R.simulate(i, terrain, group, cc, oracle_step=int(round(sc["onset"] / R.g.DT)))
        elif all(base[f"first_{lv}"] is None for lv in c["chans"].values()):
            r = dict(base, n_trig=0, trig_t="", active_s=0.0)
            rows.append(dict(meta, cond=c["name"], **r, **bimp))
            continue
        elif c["name"] == FIX and DESIGN in done and done[DESIGN].get("first_imminent") in (None, ""):
            rows.append(dict(done[DESIGN], cond=FIX))                  # no imminent alarm: the fix changes nothing
            continue
        else:
            r = R.simulate(i, terrain, group, cc)
        if r["kind"] == "ok":
            row = dict(meta, cond=c["name"], **r, **dict(S.LAST.get("imp", {})))
            rows.append(row)
            done[c["name"]] = row
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--rec_seed", type=int, default=SEED)
    ap.add_argument("--model", default="lstm21")
    ap.add_argument("--policy_v3", default=os.path.join(HERE, "policy_safe_final_model17750.npz"))
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.rec_seed in M.USED | {9409, 9410}:
        raise SystemExit(f"seed {a.rec_seed} was already used; use {SEED}.")
    rows_path = os.path.join(RES, f"map2_{a.model}_seed{a.rec_seed}_n{a.n}_rows.csv")
    if a.summary_only:
        report(rows_path, RES)
        return
    if os.path.exists(rows_path) and not a.force:
        raise SystemExit(f"{rows_path} exists (use --summary_only, or --force).")
    plan, scen = M.map_plan(a.n, a.rec_seed, cells2())
    tmp0 = tempfile.mkdtemp(prefix="go2map2_")
    argv0 = sys.argv
    sys.argv = [argv0[0], "--out", tmp0, "--rec_seed", str(a.rec_seed), "--workers", "1"]
    import record_mujoco_scen as rms
    sys.argv = argv0
    sys.modules["record_mujoco"] = rms
    S.CONDS2 = build_conds()
    R.CONDS, R.PRIMARY = S.CONDS2, DESIGN
    R.Reflex = Confirm
    a.safe_policy = a.policy_v3
    tmp = R.setup(a)
    rms.SCEN.update(scen)
    rms.T_STEPS = int(round(30.0 / R.g.DT))
    S.POLS["v3"] = R.SAFE
    S._wrap_run_episode()
    SC._wrap_speed()
    print(f"WIDER MAP + CROUCH FIX: {a.n} episodes (seed {a.rec_seed}), {len(cells2())} boxes, {a.workers} workers", flush=True)
    t0, rows, done = time.time(), [], 0
    with get_context("fork").Pool(a.workers) as pool:
        item = next(p for p in plan if p[2])
        same, detail = pool.apply(R.check, (item,))
        print(f"determinism check (episode {item[0]} run twice): {'IDENTICAL' if same else 'DIFFERENT'}")
        if not same:
            sys.exit("stopping: the simulation is not repeatable")
        for res in pool.imap_unordered(job, plan):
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
    report(rows_path, RES)


if __name__ == "__main__":
    main()
