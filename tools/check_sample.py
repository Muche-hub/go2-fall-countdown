"""check_sample.py - look at a recorded (sample) folder BEFORE collecting everything.

Prints and plots:
 1. fall rate per cause group, per number of causes, and per terrain
 2. time from the FIRST cause to the fall (we need plenty of falls 2-3 s or more after the cause)
 3. push force profiles (do they last 0.5-3 s and ramp smoothly?)
 4. healthy robots that fell (must be 0) and robots that fell before their cause
 5. example label rows for falling and surviving robots
 6. terrain check: does the healthy robot really go up / down on *_up / *_down tiles?
Read-only for the data folder. Plots go to --report (default <data>_report).

Usage:
    python3 tools/check_sample.py ~/go2_fall_countdown/data/sample
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labels import make_labels, row_str  # noqa: E402

SINGLE = ["push", "slip", "weak_motor", "delay", "payload"]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def pct(a, b):
    return f"{100.0 * a / b:5.1f}%" if b else "    -"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    src = os.path.expanduser(a.data).rstrip("/")
    rep = os.path.expanduser(a.report) if a.report else src + "_report"
    os.makedirs(rep, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(src, "episodes.csv"))))
    for r in rows:
        r["fell"] = int(r["fell"]); r["n_causes"] = int(r["n_causes"]); r["pre_cause_fall"] = int(r["pre_cause_fall"])
        r["lead"] = num(r["lead_s"])
    n = len(rows)
    terrains = sorted({r["terrain"] for r in rows}, key=lambda x: ["flat", "rough", "slope_up", "slope_down", "stairs_up",
                                                                  "stairs_down"].index(x) if x in
                      ["flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down"] else 99)
    print(f"Episodes: {n}   falls: {sum(r['fell'] for r in rows)}   folder: {src}\n")

    # ---------- 1. fall rates ----------
    print("=== 1. Fall rate by number of causes (target for fault runs: 50-80%) ===")
    for k in (0, 1, 2, 3, 5):
        g = [r for r in rows if r["n_causes"] == k]
        if g:
            print(f"  {k} cause(s): {len(g):>5} runs   fell {pct(sum(r['fell'] for r in g), len(g))}")
    print("\n=== 1b. Fall rate and lead per group ===")
    print(f"  {'group':<34}{'runs':>5}{'fell':>8}{'lead med':>10}{'>=1s':>7}{'>=2s':>7}{'>=3s':>7}")
    groups = sorted({r["group"] for r in rows}, key=lambda g: (g.count("+"), g))
    for gname in groups:
        g = [r for r in rows if r["group"] == gname]
        ld = np.array([r["lead"] for r in g if not np.isnan(r["lead"])])
        med = f"{np.median(ld):.2f}s" if len(ld) else "-"
        f = lambda th: pct((ld >= th).sum(), len(ld)) if len(ld) else "    -"
        print(f"  {gname:<34}{len(g):>5}{pct(sum(r['fell'] for r in g), len(g)):>8}{med:>10}{f(1):>7}{f(2):>7}{f(3):>7}")
    print("\n=== 1c. Per terrain ===")
    for tn in terrains:
        g = [r for r in rows if r["terrain"] == tn]
        fg = [r for r in g if r["n_causes"] > 0]
        print(f"  {tn:<12} runs {len(g):>4}   fault runs fell {pct(sum(r['fell'] for r in fg), len(fg))}")

    # ---------- 2. lead ----------
    ld_all = np.array([r["lead"] for r in rows if not np.isnan(r["lead"]) and not r["pre_cause_fall"]])
    print("\n=== 2. Time from first cause to fall (all fault falls) ===")
    if len(ld_all):
        bins = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 100]
        hst, _ = np.histogram(ld_all, bins=bins)
        for i, c in enumerate(hst):
            lab = f"{bins[i]:.1f}-{bins[i + 1]:.1f} s" if bins[i + 1] < 100 else f">{bins[i]:.0f} s"
            print(f"  {lab:<11}{c:>6}  " + "#" * int(50 * c / max(hst.max(), 1)))
        print(f"  median {np.median(ld_all):.2f} s;  >=2 s: {pct((ld_all >= 2).sum(), len(ld_all))};  "
              f">=3 s: {pct((ld_all >= 3).sum(), len(ld_all))}")

    if rows and "onset_type" in rows[0]:
        print("\n=== 2b. Sudden vs gradual onset ===")
        for ot in ("gradual", "sudden"):
            g = [r for r in rows if r.get("onset_type") == ot]
            l2 = np.array([r["lead"] for r in g if not np.isnan(r["lead"])])
            if g:
                print(f"  {ot:<8} runs {len(g):>4}   fell {pct(sum(r['fell'] for r in g), len(g))}"
                      + (f"   lead median {np.median(l2):.2f} s, <1 s {pct((l2 < 1).sum(), len(l2))}, >=3 s {pct((l2 >= 3).sum(), len(l2))}"
                         if len(l2) else ""))

    # ---------- 4. healthy and pre-cause falls ----------
    print("\n=== 4. Rule check: only a cause may make the robot fall ===")
    for tn in terrains:
        hg = [r for r in rows if r["terrain"] == tn and r["n_causes"] == 0]
        hf = [r for r in hg if r["fell"]]
        flag = "OK" if not hf else "PROBLEM"
        print(f"  {tn:<12} healthy fell {len(hf)}/{len(hg)}   {flag}")
    skp = os.path.join(src, "skipped.csv")
    sk = list(csv.DictReader(open(skp))) if os.path.exists(skp) else []
    early = [r for r in sk if r["why"] != "left_tile" and (r["n_causes"] == "0" or num(r["time_s"]) < num(r["first_cause_time"]))]
    print(f"  skipped robots (too short): {len(sk)};  of these fell BEFORE any cause: {len(early)}"
          + ("  OK" if not early else "  <- PROBLEM"))
    for r in early[:10]:
        print(f"    batch {r['batch']} env {r['env']}  {r['group']}  {r['why']} at {r['time_s']} s  {r['terrain']}")
    pre = [r for r in rows if r["pre_cause_fall"] and r["n_causes"] > 0]
    print(f"  fault runs that fell BEFORE their first cause: {len(pre)}" + ("" if not pre else "  <- check these:"))
    for r in pre[:10]:
        print(f"    {r['file']}  {r['group']}  first cause {r['first_cause_time']} s  fall {r['fall_time']} s  {r['terrain']}")

    # ---------- 6. terrain direction ----------
    print("\n=== 6. Terrain check: healthy height change over the run (up > 0, down < 0) ===")
    for tn in terrains:
        hc = [num(r["height_change_m"]) for r in rows if r["terrain"] == tn and r["n_causes"] == 0 and not r["fell"]]
        if hc:
            print(f"  {tn:<12} mean {np.nanmean(hc):+.2f} m")

    # ---------- 3. push profiles + 5. label examples (need the npz files) ----------
    push_rows = [r for r in rows if r["push_start"] != ""]
    durs, prof = [], []
    for r in push_rows:
        d = np.load(os.path.join(src, r["file"]), allow_pickle=True)
        pf = d["push_force"]
        on = pf > 1.0
        if on.any():
            durs.append(on.sum() * 0.02)
            if len(prof) < 12:
                prof.append((d["t"], pf, r["group"]))
    print("\n=== 3. Push duration (force above 1 N) ===")
    if durs:
        durs = np.array(durs)
        print(f"  {len(durs)} pushes: min {durs.min():.2f} s, median {np.median(durs):.2f} s, max {durs.max():.2f} s;  "
              f"<= 0.2 s: {pct((durs <= 0.2).sum(), len(durs))}")
    print("\n=== 5. Example label rows (30 boxes x 0.1 s; 1 = fall box, 0 = no fall, . = skip) ===")
    ex_f = [r for r in rows if r["fell"] and r["n_causes"] > 0 and not r["pre_cause_fall"]][:2]
    ex_s = [r for r in rows if not r["fell"]][:1]
    for r in ex_f + ex_s:
        d = np.load(os.path.join(src, r["file"]), allow_pickle=True)
        ft = float(d["fall_time"]); et = float(d["end_time"])
        y = make_labels(d["t"], ft, et)
        print(f"  {r['file']}  {r['group']}  {'fall at %.2f s' % ft if np.isfinite(ft) else 'survived, run ends %.2f s' % et}")
        times = [ft - 3.5, ft - 2.0, ft - 0.75, ft - 0.25] if np.isfinite(ft) else [5.0, et - 1.55, et - 0.35]
        for tm in times:
            i = int(np.clip(round(tm / 0.02), 0, len(y) - 1))
            print(f"    t={i * 0.02:6.2f} s  {row_str(y[i])}")

    # ---------- plots ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for c in SINGLE:
            l = [r["lead"] for r in rows if r["group"] == c and not np.isnan(r["lead"])]
            if l:
                ax[0].hist(np.clip(l, 0, 8), bins=np.arange(0, 8.25, 0.25), histtype="step", linewidth=1.5, label=c)
        l = [r["lead"] for r in rows if r["n_causes"] > 1 and not np.isnan(r["lead"])]
        if l:
            ax[0].hist(np.clip(l, 0, 8), bins=np.arange(0, 8.25, 0.25), histtype="step", linewidth=1.5, linestyle="--",
                       color="gray", label="mixes")
        ax[0].axvline(3.0, color="k", linestyle=":", linewidth=1)
        ax[0].set_xlabel("time from first cause to fall (s), clipped at 8"); ax[0].set_ylabel("falls")
        ax[0].set_title("Lead time per cause"); ax[0].legend(frameon=False, fontsize=8)
        for t_, pf, g in prof:
            on = np.where(pf > 1.0)[0]
            if len(on):
                s0 = max(on[0] - 10, 0); s1 = min(on[-1] + 10, len(pf))
                ax[1].plot(t_[s0:s1] - t_[on[0]], pf[s0:s1], linewidth=1)
        ax[1].set_xlabel("time from push start (s)"); ax[1].set_ylabel("push force (N)")
        ax[1].set_title("Example hand pushes")
        fig.tight_layout()
        fig.savefig(os.path.join(rep, "sample_check.png"), dpi=130)
        print(f"\nPlot saved: {os.path.join(rep, 'sample_check.png')}")
    except Exception as ex:
        print(f"\n(plot skipped: {ex})")


if __name__ == "__main__":
    main()
