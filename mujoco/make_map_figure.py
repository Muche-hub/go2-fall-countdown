"""make_map_figure.py - the preventability map as figures (reads saved rows, no simulation).

  map_pooled.png   one panel per fault: strength (rows) x duration (columns), all terrains together.
                   colour = region (green preventable, red unpreventable by stopping, grey robot copes);
                   text   = falls without the system, and the design's success.      (for slides and the paper)
  map_full.png     faults (rows) x terrains (columns), each a 3 x 3 strength x duration grid.   (appendix)

SUCCESS uses the recommended 'paired+factor' speed reference (see rescore_success.py).

    python3 mujoco/make_map_figure.py
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
import map_study as M  # noqa: E402
import rescore_success as RS  # noqa: E402

COL = {"P": "#2e8b57", "U": "#d1495b", "-": "#d1d5db", "?": "#ffffff"}
NAMES = {"push": "Push", "slip": "Slippery ground", "delay": "Motor delay", "payload": "Extra load (8-14 kg)",
         "weak_motor": "Weak motor"}
TNAMES = {"flat": "flat", "rough": "rough", "slope_up": "uphill", "slope_down": "downhill", "stairs_up": "stairs up",
          "stairs_down": "stairs down"}


def records(rows):
    rows = RS.rescore(rows, "paired+factor", RS.terrain_factors(RS._by(rows)))
    return M.map_tables(rows)[1]


def _grid(ax, recs, fault, terrain, small=False):
    import matplotlib.patches as mp
    for i, s in enumerate(M.M_LEVELS):
        for j, d in enumerate(M.M_DURS[fault]):
            x = [r for r in recs if r["fault"] == fault and r["strength"] == s and r["dur_s"] == d and r["terrain"] == terrain]
            r = x[0] if x else {"label": "?", "n": 0}
            ax.add_patch(mp.Rectangle((j, i), 0.96, 0.96, color=COL[r["label"]], lw=0))
            if r.get("n"):
                txt = (f"{r['design_succ']}/{r['design_n']}" if small else
                       f"fall {r['falls']}/{r['n']}\nsuccess\n{r['design_succ']}/{r['design_n']}")
                ax.text(j + 0.48, i + 0.48, txt, ha="center", va="center", fontsize=7 if small else 9,
                        color="white" if r["label"] in "PU" else "#1f2328")
    ax.set_xlim(0, 3); ax.set_ylim(0, 3)
    ax.set_xticks([0.48, 1.48, 2.48]); ax.set_xticklabels([f"{d:g} s" for d in M.M_DURS[fault]], fontsize=8)
    ax.set_yticks([0.48, 1.48, 2.48]); ax.set_yticklabels(["weak", "medium", "strong"], fontsize=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)


def legend(fig):
    import matplotlib.patches as mp
    h = [mp.Patch(color=COL["P"], label="preventable by switching"), mp.Patch(color=COL["U"], label="not preventable by stopping"),
         mp.Patch(color=COL["-"], label="robot copes without help")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=10)


def pooled(recs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(M.M_FAULTS), figsize=(17, 4.4))
    for ax, f in zip(axs, M.M_FAULTS):
        _grid(ax, recs, f, "ALL")
        ax.set_title(NAMES[f], fontsize=12, weight="bold")
        ax.set_xlabel("how long the fault lasts", fontsize=9)
    axs[0].set_ylabel("fault strength", fontsize=10)
    fig.suptitle("Where is a fall preventable?  (all 6 terrains together; 'success' = no fall and back to normal walking with our design)",
                 fontsize=12)
    legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def full(recs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(M.M_FAULTS), len(M.M_TERR), figsize=(15, 13))
    for a, f in enumerate(M.M_FAULTS):
        for b, t in enumerate(M.M_TERR):
            ax = axs[a, b]
            _grid(ax, recs, f, t, small=True)
            if a == 0:
                ax.set_title(TNAMES[t], fontsize=12, weight="bold")
            if b == 0:
                ax.set_ylabel(NAMES[f], fontsize=10, weight="bold")
            else:
                ax.set_yticklabels([])
    fig.suptitle("Preventability map per terrain (about 4 robots per box; number = our design's success / robots)", fontsize=13)
    legend(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    rows = list(csv.DictReader(open(os.path.join(RS.RES, RS.FILES["map"]))))
    recs = records(rows)
    outd = os.path.join(ROOT, "results", "figures")
    os.makedirs(outd, exist_ok=True)
    pooled(recs, os.path.join(outd, "map_pooled.png"))
    full(recs, os.path.join(outd, "map_full.png"))
    print(f"saved {outd}/map_pooled.png and map_full.png")


if __name__ == "__main__":
    main()
