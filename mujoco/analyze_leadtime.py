"""analyze_leadtime.py - how much warning does the REAL alarm give before a fall, and how much does the switch
prevent for each amount of warning?  (reads a saved rows file; no simulation; takes seconds)  NEW FILE.

    python3 mujoco/analyze_leadtime.py                                   (Study 1 final rows, seed 9302)
    python3 mujoco/analyze_leadtime.py --rows results/reflex/reflexstudy2_lstm21_seed9402_rows.csv \
        --switch "v3 SAFE-COMBO slow@caution+stand@imminent"

lead = fall time - time of the first CAUTION alarm, for every episode that fell WITHOUT a reflex.
The perfect-warning rows of the test (ORACLE ... 1.0 s before) assume a lead of 1.0 s.  If the real alarm gives less than
that for most falls, the alarm and not the policy limits the result.  Exploratory description only.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DT = 0.02
BINS = ["none/<0.2 s", "0.2-0.5 s", "0.5-1 s", ">=1 s"]


def lead_of(r, key="first_caution"):
    fc, ft = r.get(key, ""), r.get("fall_time", "")
    if fc in ("", "None", None) or ft in ("", "None", None):
        return None
    return float(ft) - float(fc) * DT


def bin_of(lead):
    if lead is None or lead < 0.2:
        return BINS[0]
    return BINS[1] if lead < 0.5 else BINS[2] if lead < 1.0 else BINS[3]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def analyze(path, switch="SAFE-COMBO slow@caution+stand@imminent", oracle="ORACLE SAFE 1.0 s before"):
    rows = list(csv.DictReader(open(path)))
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {})[r["cond"]] = r
    falls = [d for d in by.values() if "none" in d and int(d["none"]["fell"]) == 1]
    L = [f"WARNING LEAD TIME  ({len(falls)} falls without a reflex out of {len(by)} episodes)", ""]
    leads = [lead_of(d["none"]) for d in falls]
    have = [x for x in leads if x is not None and x >= 0]
    L.append(f"  with a caution alarm before the fall: {len(have)}/{len(falls)} = {100 * len(have) / max(len(falls), 1):.0f} %"
             + (f"   median lead {np.median(have):.2f} s   (25th-75th pct {np.percentile(have, 25):.2f}-{np.percentile(have, 75):.2f} s)" if have else ""))
    imm = [lead_of(d["none"], "first_imminent") for d in falls]
    imm = [x for x in imm if x is not None and x >= 0]
    L.append(f"  with an imminent alarm before the fall: {len(imm)}/{len(falls)} = {100 * len(imm) / max(len(falls), 1):.0f} %"
             + (f"   median lead {np.median(imm):.2f} s" if imm else ""))
    L += ["", f"  switch = '{switch}'   (prevented = no fall until the end)", "",
          f"  {'caution lead time':16s} {'falls':>6s} {'share':>6s} {'switch prevented':>22s}"]
    for b in BINS:
        ds = [d for d, x in zip(falls, leads) if bin_of(x) == b]
        kk = sum(1 for d in ds if switch in d and int(d[switch]["fell"]) == 0)
        nn = sum(1 for d in ds if switch in d)
        lo, hi = wilson(kk, nn)
        L.append(f"  {b:16s} {len(ds):6d} {100 * len(ds) / max(len(falls), 1):5.0f}% {kk:6d}/{nn:<4d} {100 * kk / max(nn, 1):4.0f}% [{lo:3.0f},{hi:3.0f}]")
    L += ["", "  by cause (episodes with that cause; a mix counts in each cause):",
          f"  {'cause':12s} {'falls':>6s} {'alarm before fall':>18s} {'median lead s':>14s} {'lead >= 1 s':>12s} {'lead < 0.5 s or none':>22s}"]
    for c in ("push", "slip", "weak_motor", "delay", "payload"):
        ds = [(d, lead_of(d["none"])) for d in falls if c in d["none"]["group"].split("+")]
        if not ds:
            continue
        ok = [x for _, x in ds if x is not None and x >= 0]
        L.append(f"  {c:12s} {len(ds):6d} {len(ok):10d} ({100 * len(ok) / len(ds):3.0f}%) "
                 f"{(np.median(ok) if ok else float('nan')):14.2f} {100 * sum(1 for x in ok if x >= 1.0) / len(ds):11.0f}% "
                 f"{100 * sum(1 for _, x in ds if x is None or x < 0.5) / len(ds):21.0f}%")
    L += ["", "  by terrain:", f"  {'terrain':12s} {'falls':>6s} {'alarm before fall':>18s} {'median lead s':>14s} {'lead >= 1 s':>12s}"]
    for t in ("flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down"):
        ds = [(d, lead_of(d["none"])) for d in falls if d["none"]["terrain"] == t]
        if not ds:
            continue
        ok = [x for _, x in ds if x is not None and x >= 0]
        L.append(f"  {t:12s} {len(ds):6d} {len(ok):10d} ({100 * len(ok) / len(ds):3.0f}%) "
                 f"{(np.median(ok) if ok else float('nan')):14.2f} {100 * sum(1 for x in ok if x >= 1.0) / len(ds):11.0f}%")
    kinds = {}
    for d in falls:
        kinds.setdefault(d["none"]["reason"], []).append(lead_of(d["none"]))
    L += ["", "  by fall type (tilt = tipping, contact = sinking):"]
    for k_, ls in kinds.items():
        ok = [x for x in ls if x is not None and x >= 0]
        L.append(f"  {k_:12s} {len(ls):6d} falls, alarm before fall {100 * len(ok) / len(ls):3.0f}%, "
                 f"median lead {(np.median(ok) if ok else float('nan')):.2f} s")
    L += ["", "Exploratory description.  A short or missing lead means no policy could have been switched in time by THIS alarm."]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=os.path.join(ROOT, "results", "reflex", "reflexsafe_lstm21_seed9302_rows.csv"))
    ap.add_argument("--switch", default="SAFE-COMBO slow@caution+stand@imminent")
    a = ap.parse_args()
    txt = analyze(a.rows, a.switch)
    print(txt)
    out = os.path.splitext(a.rows)[0].replace("_rows", "") + "_leadtime.txt"
    open(out, "w").write(txt + "\n")
    print(f"\nsaved {out}")
