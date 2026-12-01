"""rescore_success.py - SUCCESS under three speed references (reads saved rows, no simulation).

WHY: the pre-declared measure ('own': last-5-s speed >= 80 % of the robot's own speed at 2-5 s, before the fault) is
confounded by the terrain: robots WITHOUT the system that never fell passed it only 4/131 on stairs down and 45/90 downhill
(they reach flat ground and their speed changes).  Two corrected references, decided after seeing this; all three reported:

  paired+median  the same episode without the system if it did not fall, else the median last-5-s speed of the robots
                 without the system that did not fall on that terrain (absolute speed: sensitive to where the robot walks).
  paired+factor  the same episode without the system if it did not fall, else the robot's OWN speed before the fault times
                 the terrain's normal change of speed (median last5/pre of the map's non-falling robots without the system:
                 e.g. stairs down 0.47, uphill 1.45).  Recommended: uses the robot's own speed and corrects only for terrain.

    python3 mujoco/rescore_success.py
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results", "reflex")
FILES = {"scenario": "scenario_lstm21_seed9304_scen_test_30s_rows.csv", "map": "map_lstm21_seed9409_n1140_30s_rows.csv"}
MODES = ("own", "paired+median", "paired+factor")


def _f(r, k):
    try:
        return float(r.get(k, ""))
    except (TypeError, ValueError):
        return float("nan")


def _by(rows):
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    return by


def _walkers(by):
    for d in by.values():
        n = d.get("none")
        if n and int(float(n["fell"])) == 0 and _f(n, "v_last5") == _f(n, "v_last5") and _f(n, "v_pre") > 0.05:
            yield n


def terrain_refs(by):
    out = {}
    for n in _walkers(by):
        out.setdefault(n["terrain"], []).append(_f(n, "v_last5"))
    return {t: float(np.median(v)) for t, v in out.items()}


def terrain_factors(by):
    out = {}
    for n in _walkers(by):
        out.setdefault(n["terrain"], []).append(_f(n, "v_last5") / _f(n, "v_pre"))
    return {t: float(np.median(v)) for t, v in out.items()}


def rescore(rows, mode="paired+factor", factors=None):
    """new rows whose v_pre holds the reference speed, so scenario_study.episode_success() applies the chosen measure.
    The original is kept in v_pre_orig.  mode 'own' returns the rows unchanged (the pre-declared measure)."""
    rows = [dict(r) for r in rows]
    if mode == "own":
        return rows
    by = _by(rows)
    refs = terrain_refs(by)
    factors = factors or terrain_factors(by)
    for d in by.values():
        n = d.get("none")
        if not n:
            continue
        own = _f(n, "v_last5")
        paired = int(float(n["fell"])) == 0 and own == own
        for r in d.values():
            r["v_pre_orig"] = r.get("v_pre", "")
            if paired:
                ref = own
            elif mode == "paired+median":
                ref = refs.get(n["terrain"], float("nan"))
            else:
                ref = _f(r, "v_pre_orig") * factors.get(n["terrain"], float("nan"))
            r["v_pre"] = ref
    return rows


def success_counts(rows, cond, keep=lambda d: True):
    import scenario_study as SC
    by = _by(rows)
    s = [SC.episode_success(d[cond]) for d in by.values() if cond in d and "none" in d and keep(d)]
    s = [x for x in s if x is not None]
    return sum(s), len(s)


def main():
    import map_study as M
    import scenario_study as SC
    raw = {k: list(csv.DictReader(open(os.path.join(RES, f)))) for k, f in FILES.items() if os.path.exists(os.path.join(RES, f))}
    factors = terrain_factors(_by(raw["map"])) if "map" in raw else None          # the big sample sets the terrain factors
    L = ["== terrain speed factor (median last-5-s / before-fault speed of robots WITHOUT the system that did not fall, map) ==",
         "  " + ", ".join(f"{t} {v:.2f}" for t, v in sorted((factors or {}).items())), ""]
    pct = lambda k, n: f"{k:4d}/{n:<4d}{100 * k / max(n, 1):4.0f}%"
    if "scenario" in raw:
        R0 = raw["scenario"]
        conds = [c for c in dict.fromkeys(r["cond"] for r in R0) if c != "none" and "ORACLE" not in c and "ALWAYS" not in c]
        fault = lambda d: bool(d["none"].get("sc_fault"))
        L += ["== SCENARIO (motor delay, 360 episodes): SUCCESS under the three measures ==",
              f"  {'condition':58s} " + " ".join(f"{m:>16s}" for m in MODES)]
        R = {m: rescore(R0, m, factors) for m in MODES}
        for c in conds:
            L.append(f"  {c[:58]:58s} " + " ".join(f"{pct(*success_counts(R[m], c, fault)):>16s}" for m in MODES))
        L.append("  healthy robots, RETURN-3:                                   " +
                 " ".join(f"{pct(*success_counts(R[m], SC.P_RET3, lambda d: not fault(d))):>16s}" for m in MODES))
        L += ["", "  PRIMARY (RETURN-3 vs COMBO, temporary faults, McNemar exact) under each measure:"]
        for m in MODES:
            by = _by(R[m])
            oa = ob = 0
            for d in by.values():
                if "none" in d and fault(d) and SC.P_RET3 in d and SC.R.REF_COMBO in d:
                    a, b = SC.episode_success(d[SC.P_RET3]), SC.episode_success(d[SC.R.REF_COMBO])
                    if a is None or b is None:
                        continue
                    oa += int(a == 1 and b == 0); ob += int(b == 1 and a == 0)
            L.append(f"    {m:14s} only design {oa:3d}  only COMBO {ob:3d}  p = {SC.R.mcnemar_exact(oa, ob):.3g}")
        L += ["", "  per cell, RETURN-3 SUCCESS under the three measures:"]
        cells = sorted({(r["sc_fault"], r["sc_s"], r["terrain"]) for r in R0 if r["cond"] == "none" and r.get("sc_fault")})
        for f, s, t in cells:
            keep = lambda d, f=f, s=s, t=t: d["none"].get("sc_fault") == f and d["none"]["sc_s"] == s and d["none"]["terrain"] == t
            L.append(f"    {f} {float(s):.2f} {t:11s} " + " ".join(f"{pct(*success_counts(R[m], SC.P_RET3, keep)):>16s}" for m in MODES))
        L.append("")
    if "map" in raw:
        L += ["== MAP: the design's SUCCESS inside each region, under the three measures ==",
              f"  {'region':16s} " + " ".join(f"{m:>16s}" for m in MODES)]
        recs = {m: M.map_tables(rescore(raw["map"], m, factors))[1] for m in MODES}
        for lab, nm in (("P", "PREVENTABLE"), ("U", "UNPREVENTABLE"), ("-", "robot copes")):
            cells = lambda m: [x for x in recs[m] if x["terrain"] != "ALL" and x["label"] == lab]
            L.append(f"  {nm:16s} " + " ".join(f"{pct(sum(x['design_succ'] for x in cells(m)), sum(x['design_n'] for x in cells(m))):>16s}" for m in MODES))
        L += ["", "  inside the PREVENTABLE region, per terrain (paired+factor):"]
        P = [x for x in recs["paired+factor"] if x["label"] == "P" and x["terrain"] != "ALL"]
        for t in M.M_TERR:
            xs = [x for x in P if x["terrain"] == t]
            L.append(f"    {t:12s} cells {len(xs):2d}  falls {sum(x['falls'] for x in xs):3d}  best-case saved {sum(x['best_saved'] for x in xs):3d}"
                     f"  design prevented {sum(x['design_prev'] for x in xs):3d}  SUCCESS {pct(sum(x['design_succ'] for x in xs), sum(x['design_n'] for x in xs))}")
        out_map = M.map_tables(rescore(raw["map"], "paired+factor", factors))[0]
        with open(os.path.join(RES, FILES["map"].replace("_rows.csv", "_rescored_factor.txt")), "w") as fh:
            fh.write(out_map + "\n")
        L.append(f"\n  full map with the recommended measure: {FILES['map'].replace('_rows.csv', '_rescored_factor.txt')}")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(RES, "rescore_summary.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
