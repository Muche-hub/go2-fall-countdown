"""analyze_terrain_prev.py - WHY are falls on flat / downhill less often preventable?  Reads the rows file of a finished
run (no simulation, a second of CPU).  For every terrain, among the falls without a reflex:
  how strong were the faults (max strength s of the episode), which faults, how many causes, tipping vs sinking,
  walking speed - and the same split by PREVENTABLE (perfect warning + safe policy saved it) vs UNPREVENTABLE.

    python3 mujoco/analyze_terrain_prev.py                       (final run, seed 9303)
    python3 mujoco/analyze_terrain_prev.py --rows results/reflex/<file>_rows.csv
"""
import argparse
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ORS = "v3 ORACLE SAFE 1.0 s before"
FAULTS = ["push", "slip", "weak_motor", "delay", "payload"]
TERR = ["flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down"]


def f(r, k):
    v = r.get(k, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def summarize(rows):
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    E = []
    for d in by.values():
        n = d.get("none")
        if not n or int(float(n["fell"])) != 1 or ORS not in d:
            continue
        s = [f(n, f"s_{c}") for c in FAULTS]
        act = [c for c, v in zip(FAULTS, s) if v == v]
        E.append(dict(terrain=n["terrain"], prev=int(float(d[ORS]["fell"])) == 0, faults=act,
                      smax=max([v for v in s if v == v], default=np.nan), ncause=len(act),
                      tip=n.get("reason", "") == "tilt", speed=f(n, "speed"), ft=f(n, "fall_time")))
    return E


def table(E):
    L = ["== falls without a reflex, per terrain (P = preventable by perfect warning + safe policy, U = not) ==",
         f"  {'terrain':12s} {'falls':>5s} {'P':>3s} {'P %':>5s} | {'max s P':>7s} {'max s U':>7s} | {'tipping %':>9s} {'causes':>6s} "
         f"{'speed':>6s} {'fall t':>6s} | share of falls with each fault: " + " ".join(f"{c[:5]:>6s}" for c in FAULTS)]
    for t in TERR:
        xs = [e for e in E if e["terrain"] == t]
        if not xs:
            continue
        P, U = [e for e in xs if e["prev"]], [e for e in xs if not e["prev"]]
        m = lambda ys, k: np.nanmean([y[k] for y in ys]) if ys else float("nan")
        share = " ".join(f"{100 * np.mean([c in e['faults'] for e in xs]):5.0f}%" for c in FAULTS)
        L.append(f"  {t:12s} {len(xs):5d} {len(P):3d} {100 * len(P) / len(xs):4.0f}% | {m(P, 'smax'):7.2f} {m(U, 'smax'):7.2f} | "
                 f"{100 * np.mean([e['tip'] for e in xs]):8.0f}% {m(xs, 'ncause'):6.1f} {m(xs, 'speed'):6.2f} {m(xs, 'ft'):6.1f} | {share}")
    L += ["", "  per fault (an episode with 2 faults counts in both): share preventable on each terrain",
          f"  {'fault':12s} " + " ".join(f"{t:>12s}" for t in TERR)]
    for c in FAULTS:
        cells = []
        for t in TERR:
            xs = [e for e in E if e["terrain"] == t and c in e["faults"]]
            cells.append(f"{sum(e['prev'] for e in xs):4d}/{len(xs):<3d}{100 * sum(e['prev'] for e in xs) / max(len(xs), 1):3.0f}%")
        L.append(f"  {c:12s} " + " ".join(f"{x:>12s}" for x in cells))
    L += ["", "  How to read it:",
          "   * if flat falls have a HIGHER max s than rough / uphill falls, flat falls come from stronger faults only",
          "     (on flat the ground itself is easy, so only a strong fault knocks the robot over) -> selection effect;",
          "   * if the speeds or fault mixes differ a lot between terrains, that explains part of the gap instead.",
          "  Small groups (about 20 falls per terrain): read as hints, not as tests."]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=os.path.join(ROOT, "results", "reflex", "reflexstudy2_lstm21_seed9303_final_40s_rows.csv"))
    a = ap.parse_args()
    print(table(summarize(list(csv.DictReader(open(a.rows))))))
