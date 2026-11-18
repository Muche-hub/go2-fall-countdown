"""
analyze_old_data.py  -  READ-ONLY summary of an old fall-data folder.

It opens every episode .npz file, reads only the small items
(cause, terrain, onset time, fall time, push flag, time axis),
and prints tables that tell us what to improve in the new dataset.

It never writes into the data folder.

Usage:
    python3 analyze_old_data.py ~/fall_data_v2
    python3 analyze_old_data.py ~/fall_data_v2 --out ~/go2_fall_countdown/old_data_report
"""
import argparse
import glob
import os
import sys

import numpy as np


def scalar(d, key, default=None):
    """Read a 0-d item from an npz file as a plain Python value."""
    if key not in d.files:
        return default
    v = d[key]
    try:
        return v.item()
    except Exception:
        return v


def load_episode(path):
    d = np.load(path, allow_pickle=True)
    t = d["t"]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    onset = scalar(d, "onset_time", np.nan)
    fall = scalar(d, "fall_time", np.nan)
    push_dur = np.nan
    if "pushing" in d.files:
        p = d["pushing"] > 0
        if p.any():
            push_dur = float(p.sum()) * dt
    return {
        "file": os.path.basename(path),
        "cause": str(scalar(d, "cause", "?")),
        "active": str(scalar(d, "active_causes", "?")),
        "terrain": str(scalar(d, "terrain", "?")),
        "onset": float(onset) if onset is not None else np.nan,
        "fall": float(fall) if fall is not None else np.nan,
        "t_end": float(t[-1]),
        "dt": dt,
        "push_dur": push_dur,
    }


def pct(a, b):
    return f"{100.0 * a / b:5.1f}%" if b else "   - "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default=None, help="folder to save CSV/PNG (optional)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(os.path.expanduser(args.folder), "*.npz")))
    if not files:
        sys.exit(f"No .npz files in {args.folder}")
    print(f"Reading {len(files)} episodes from {args.folder} ...")

    eps = []
    for i, f in enumerate(files):
        try:
            eps.append(load_episode(f))
        except Exception as e:
            print(f"  could not read {f}: {e}")
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1} done")

    n = len(eps)
    for e in eps:
        e["fell"] = not np.isnan(e["fall"])
        e["lead"] = e["fall"] - e["onset"] if (e["fell"] and not np.isnan(e["onset"])) else np.nan
        e["watched_after_onset"] = (e["t_end"] - e["onset"]) if not np.isnan(e["onset"]) else np.nan

    dts = sorted({round(e["dt"], 4) for e in eps})
    ends = np.array([e["t_end"] for e in eps])
    print(f"\nStep size(s): {dts}   Episode length: min {ends.min():.1f} s, median {np.median(ends):.1f} s, max {ends.max():.1f} s")
    print(f"Total episodes: {n}   Falls: {sum(e['fell'] for e in eps)} ({pct(sum(e['fell'] for e in eps), n)})")

    # ---------- per cause ----------
    print("\n=== Per cause: fall rate and TIME FROM CAUSE START TO FALL (lead) ===")
    print(f"{'cause':<14}{'runs':>6}{'falls':>7}{'fall%':>8}{'lead med':>10}{'>=1s':>8}{'>=2s':>8}{'>=3s':>8}")
    causes = sorted({e["cause"] for e in eps})
    rows = []
    for c in causes:
        g = [e for e in eps if e["cause"] == c]
        f = [e for e in g if e["fell"]]
        leads = np.array([e["lead"] for e in f if not np.isnan(e["lead"])])
        med = f"{np.median(leads):.2f}s" if len(leads) else "-"
        k1 = (leads >= 1).sum() if len(leads) else 0
        k2 = (leads >= 2).sum() if len(leads) else 0
        k3 = (leads >= 3).sum() if len(leads) else 0
        print(f"{c:<14}{len(g):>6}{len(f):>7}{pct(len(f), len(g)):>8}{med:>10}"
              f"{pct(k1, len(leads)):>8}{pct(k2, len(leads)):>8}{pct(k3, len(leads)):>8}")
        rows.append((c, len(g), len(f), med, k1, k2, k3, len(leads)))
    print("  (>=1s / >=2s / >=3s = share of that cause's falls that came at least 1/2/3 s after the cause started)")

    # ---------- lead histogram ----------
    leads_all = np.array([e["lead"] for e in eps if not np.isnan(e["lead"])])
    print("\n=== Lead histogram, all causes (falls only) ===")
    bins = [0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 100]
    h, _ = np.histogram(leads_all, bins=bins)
    for i in range(len(h)):
        lo, hi = bins[i], bins[i + 1]
        lab = f"{lo:.2f}-{hi:.2f} s" if hi < 100 else f">{lo:.0f} s"
        bar = "#" * int(60 * h[i] / max(h.max(), 1))
        print(f"  {lab:<13}{h[i]:>6}  {bar}")
    neg = (leads_all < 0).sum()
    if neg:
        print(f"  WARNING: {neg} falls happened BEFORE the cause started (lead < 0)")

    # ---------- per terrain ----------
    print("\n=== Per terrain ===")
    print(f"{'terrain':<14}{'runs':>6}{'falls':>7}{'fall%':>8}{'healthy falls':>15}")
    for tname in sorted({e["terrain"] for e in eps}):
        g = [e for e in eps if e["terrain"] == tname]
        f = [e for e in g if e["fell"]]
        hf = [e for e in f if e["cause"] == "none"]
        print(f"{tname:<14}{len(g):>6}{len(f):>7}{pct(len(f), len(g)):>8}{len(hf):>15}")

    # ---------- mixes ----------
    print("\n=== Cause mixes (active_causes) ===")
    mixes = {}
    for e in eps:
        mixes.setdefault(e["active"], [0, 0])
        mixes[e["active"]][0] += 1
        mixes[e["active"]][1] += int(e["fell"])
    for m, (cnt, fl) in sorted(mixes.items(), key=lambda x: -x[1][0])[:25]:
        print(f"  {m:<30}{cnt:>6} runs  {pct(fl, cnt)} fell")
    if len(mixes) > 25:
        print(f"  ... and {len(mixes) - 25} more")

    # ---------- healthy ----------
    healthy = [e for e in eps if e["cause"] == "none"]
    hf = [e for e in healthy if e["fell"]]
    print(f"\n=== Healthy runs: {len(healthy)} ({pct(len(healthy), n)} of all), of which fell: {len(hf)} ({pct(len(hf), len(healthy))})")

    # ---------- survivors ----------
    surv = [e for e in eps if (not e["fell"]) and e["cause"] != "none"]
    w = np.array([e["watched_after_onset"] for e in surv if not np.isnan(e["watched_after_onset"])])
    print(f"\n=== Fault-but-survived runs: {len(surv)}")
    if len(w):
        print(f"  time watched after the cause started: min {w.min():.1f} s, median {np.median(w):.1f} s")
        print(f"  share watched >= 3 s after cause: {pct((w >= 3).sum(), len(w))}  (needed for clean 0-labels over 3 s)")

    # ---------- push duration ----------
    pd_ = np.array([e["push_dur"] for e in eps if not np.isnan(e["push_dur"])])
    print("\n=== Push duration (from the 'pushing' flag) ===")
    if len(pd_):
        print(f"  runs with a push: {len(pd_)}   min {pd_.min():.2f} s, median {np.median(pd_):.2f} s, max {pd_.max():.2f} s")
        print(f"  share of pushes <= 0.2 s: {pct((pd_ <= 0.2 + 1e-6).sum(), len(pd_))}")
    else:
        print("  no pushes found")

    # ---------- onset ----------
    on = np.array([e["onset"] for e in eps if not np.isnan(e["onset"])])
    if len(on):
        print(f"\n=== Cause start time: min {on.min():.1f} s, median {np.median(on):.1f} s, max {on.max():.1f} s")

    # ---------- save ----------
    if args.out:
        out = os.path.expanduser(args.out)
        os.makedirs(out, exist_ok=True)
        import csv
        with open(os.path.join(out, "old_episodes_summary.csv"), "w", newline="") as fh:
            keys = ["file", "cause", "active", "terrain", "onset", "fall", "lead", "t_end", "push_dur", "fell"]
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            for e in eps:
                wr.writerow({k: e[k] for k in keys})
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 4))
            for c in causes:
                l = [e["lead"] for e in eps if e["cause"] == c and not np.isnan(e["lead"])]
                if l:
                    ax.hist(np.clip(l, 0, 6), bins=np.arange(0, 6.25, 0.25), histtype="step", linewidth=1.5, label=c)
            ax.axvline(3.0, color="k", linestyle="--", linewidth=1)
            ax.set_xlabel("time from cause start to fall (s)  [clipped at 6]")
            ax.set_ylabel("falls")
            ax.set_title("Old data: lead time per cause")
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out, "old_lead_hist.png"), dpi=130)
            print(f"\nSaved CSV and plot in {out}")
        except Exception as ex:
            print(f"\nSaved CSV in {out} (plot skipped: {ex})")


if __name__ == "__main__":
    main()
