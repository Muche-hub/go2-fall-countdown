"""make_paper_figs3.py - COMPACT figure set for the paper: only no system, OUR design and the references (perfect warning /
best case).  Former reflexes (stop + brace, release 1 s, governor, always slow, slow walk) are left out.

    fig_ours_results   2 x 2: (a) motor-delay scenarios  (b) wider map by region  (c) longer temporary faults
                              (d) faults that never go away
    fig_ours_timing    1 x 3: (a) warning time of the real alarm  (b) perfect warning vs ours  (c) switch delay
    (fig_system from make_paper_figs2.py is unchanged)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, NONE = "#191919", "#666666", "#e5e5e5", "#9a9a9a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "pdf.fonttype": 42, "legend.frameon": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)


def pair_bars(ax, groups, labels=("no system", "ours"), cols=(NONE, BLUE), fmt="{}", ymax=None):
    x = np.arange(len(groups)); w = 0.36
    for j in range(2):
        v = [g[1][j] for g in groups]
        ax.bar(x + (j - 0.5) * w, v, width=w - 0.03, color=cols[j], edgecolor="white", linewidth=1, label=labels[j])
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * w, vi + (ymax or max(v)) * 0.02, fmt.format(vi), ha="center", fontsize=6.2, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=6.6)
    ax.grid(axis="x", visible=False)
    if ymax:
        ax.set_ylim(0, ymax)


fig, axs = plt.subplots(2, 2, figsize=(7.16, 4.1))
# (a) motor-delay scenarios, seed 9304: 360 robots with a temporary delay
ax = axs[0, 0]
pair_bars(ax, [("fell", (340, 32)), ("tipped over", (177, 3)), ("walked on at\nnormal speed", (20, 324))], ymax=400)
ax.set_ylabel("robots (of 360)")
ax.set_title("(a) Temporary motor delay (seed 9304, 360 robots)", fontsize=7.4, loc="left")
ax.legend(fontsize=6.4, loc="upper center", ncol=2)
# (b) wider map, seed 9411, per region (falls / tip-overs)
ax = axs[0, 1]
G = [("preventable\n(89 boxes)", (279, 88), (159, 19)), ("not preventable\nby stopping (67)", (257, 227), (163, 110)),
     ("robot copes\n(150)", (37, 82), (26, 16))]
x = np.arange(len(G)); w = 0.2
specs = [(0, 0, NONE, "falls, no system"), (0, 1, BLUE, "falls, ours"), (1, 0, "#cfcfcf", "tip-overs, no system"),
         (1, 1, "#9cc3f0", "tip-overs, ours")]
for k, (m, j, col, lab) in enumerate(specs):
    v = [g[1 + m][j] for g in G]
    ax.bar(x + (k - 1.5) * w, v, width=w - 0.02, color=col, edgecolor="white", linewidth=0.8, label=lab)
    for xi, vi in zip(x, v):
        ax.text(xi + (k - 1.5) * w, vi + 6, str(vi), ha="center", fontsize=5.4, color=INK)
ax.set_xticks(x); ax.set_xticklabels([g[0] for g in G], fontsize=6.4); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 400); ax.set_ylabel("count")
ax.set_title("(b) Wider map by region (seed 9411, per-terrain boxes)", fontsize=7.4, loc="left")
ax.legend(fontsize=5.9, loc="upper right", ncol=2)
# (c) longer temporary slow faults (map, preventable boxes): ours vs best case by duration
ax = axs[1, 0]
dur, falls = [2, 5, 10], [37, 87, 100]
for nm, v, col in (("best case (stop at the fault, stay stopped)", [36, 80, 93], AQUA), ("ours (walk again 3 s after the alarm)", [30, 73, 69], BLUE)):
    p = [100 * a / b for a, b in zip(v, falls)]
    ax.plot(dur, p, color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1, label=nm)
    for d_, pi in zip(dur, p):
        ax.text(d_, pi + (2.2 if col == AQUA else -5.5), f"{pi:.0f}%", ha="center", fontsize=6.2, color=INK)
ax.set_xticks(dur); ax.set_xticklabels(["2 s", "5 s", "10 s"]); ax.set_xlim(1.2, 10.8); ax.set_ylim(55, 105)
ax.set_xlabel("how long the slow fault lasts (delay, load, weak motor)"); ax.set_ylabel("falls prevented (%)")
ax.set_title("(c) Longer faults, walking again (seed 9409)", fontsize=7.4, loc="left")
ax.legend(fontsize=6.2, loc="lower left")
# (d) faults that never go away: main test, seed 9303, 138 falls
ax = axs[1, 1]
B = [("ours (walks\nagain), exploratory", 20.3, BLUE), ("ours, never walks\nagain (pre-declared)", 46.4, "#1a5aa6"), ("perfect warning\n1 s before", 40.6, AQUA)]
for i, (nm, v, col) in enumerate(B):
    ax.bar(i, v, width=0.55, color=col, edgecolor="white")
    ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=6.6, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([b[0] for b in B], fontsize=6.6); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 58); ax.set_ylabel("falls prevented (%)")
ax.set_title("(d) Faults that never go away (seed 9303, 138 falls)", fontsize=7.4, loc="left")
fig.tight_layout(pad=0.4, h_pad=1.0)
save(fig, "fig_ours_results")

# ---------------------------------------------------------------- timing
fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.95), gridspec_kw={"width_ratios": [1, 1, 1]})
ax = axs[0]
Lb = [("< 0.2 s", 4), ("0.2-0.5 s", 4), ("0.5-1 s", 20), ("≥ 1 s", 110)]
ax.bar(range(4), [b[1] for b in Lb], width=0.6, color=BLUE, edgecolor="white")
for i, b in enumerate(Lb):
    ax.text(i, b[1] + 3, str(b[1]), ha="center", fontsize=6.4)
ax.set_xticks(range(4)); ax.set_xticklabels([b[0] for b in Lb], fontsize=6.4); ax.set_ylim(0, 125)
ax.set_ylabel("falls"); ax.set_xlabel("caution alarm before the fall"); ax.grid(axis="x", visible=False)
ax.set_title("(a) Warning time (seed 9303, 138 falls)", fontsize=7.4, loc="left")
ax = axs[1]
lead, prev = [0.5, 1, 2, 3], [33.3, 41.9, 48.6, 47.1]
ax.plot(lead, prev, color=AQUA, lw=2, marker="o", ms=4.5, mec="white", mew=1)
ax.axhline(55.2, color=BLUE, lw=2)
ax.text(3.2, 57, "ours, never walks again (real alarm) 55%", ha="right", fontsize=6.0, color=INK)
ax.text(1.55, 30, "perfect warning", fontsize=6.2, color=INK)
for x_, v in zip(lead, prev):
    ax.text(x_, v - 6.5, f"{v:.0f}%", ha="center", fontsize=6.2)
ax.set_xticks(lead); ax.set_xlim(0.3, 3.3); ax.set_ylim(0, 65)
ax.set_xlabel("warning time before the fall (s)"); ax.set_ylabel("falls prevented (%)")
ax.set_title("(b) How early must it warn? (seed 9407)", fontsize=7.4, loc="left")
ax = axs[2]
lat, pv = [0, 100, 200, 500], [52.2, 51.1, 45.6, 43.3]
ax.plot(lat, pv, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=1)
for x_, v in zip(lat, pv):
    ax.text(x_, v + 3, f"{v:.0f}%", ha="center", fontsize=6.2)
ax.set_xticks(lat); ax.set_xlim(-30, 540); ax.set_ylim(0, 65)
ax.set_xlabel("extra delay before switching (ms)"); ax.set_ylabel("falls prevented (%)")
ax.set_title("(c) Switch delay (seed 9408)", fontsize=7.4, loc="left")
ax.text(510, 58, "ours, never walks again", ha="right", fontsize=6.2, color=INK)
fig.tight_layout(pad=0.3)
save(fig, "fig_ours_timing")
print("saved fig_ours_results, fig_ours_timing")
