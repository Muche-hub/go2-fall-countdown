"""make_paper_figs2.py - more paper figures from the numbers printed by the runs (source named in each block).

    python3 make_paper_figs2.py   -> figs/*.pdf + *.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "pdf.fonttype": 42, "legend.frameon": False})
COL1, COL2 = 3.5, 7.16


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. E  system diagram
fig, ax = plt.subplots(figsize=(COL2, 1.75))
ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")


def box(x, y, w, h, title, sub, fc):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=7.6, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.4, color=INK, linespacing=1.25)


def arrow(x0, y0, x1, y1, txt="", dy=1.6):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, shrinkA=0, shrinkB=0))
    if txt:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, txt, ha="center", va="bottom", fontsize=6.2, color=MUTED)


box(0.5, 10, 15, 11, "Sensors", "IMU, joint angles\nand speeds, 50 Hz", "#eef0f2")
box(21, 10, 17, 11, "LSTM predictor", "chance of a fall\nwithin 1 s and 3 s", "#dbe9fb")
box(45, 19, 24, 9.5, "Caution alarm", "switch to the safe policy:\nstop  (prevent the fall)", "#fde7d6")
box(45, 2, 24, 9.5, "Imminent alarm", "add a crouch pose:\nsit down softly (soften)", "#fbd8d8")
box(76, 10, 23, 11, "Back to walking", "3 s after the alarm ends,\nblend back over 2 s", "#d8f3eb")
arrow(16.3, 15.5, 20.3, 15.5)
arrow(38.8, 17.5, 44.3, 23.5)
ax.text(41.0, 25.6, "3-s chance\nhigh", ha="right", va="center", fontsize=6.2, color=MUTED)
arrow(38.8, 13.5, 44.3, 7)
ax.text(41.0, 4.8, "1-s chance\nhigh", ha="right", va="center", fontsize=6.2, color=MUTED)
arrow(69.8, 23.5, 75.3, 17.5)
arrow(69.8, 7, 75.3, 13.5)
ax.text(1, 27.5, "Walking policy runs normally until an alarm rings; nothing is retrained.", fontsize=6.6, color=MUTED)
fig.tight_layout(pad=0.2)
save(fig, "fig_system")

# ---------------------------------------------------------------- Fig. F  when may the robot walk again?
# sources: cautious_map (seed 9409, slow faults, preventable boxes) and cautious_final (seed 9303, faults never removed)
fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.0), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axs[0]
dur = [2, 5, 10]
falls = [37, 87, 100]
series = [("best case (stop at the fault, stay stopped)", [36, 80, 93], AQUA),
          ("cautious return (slow test walk)", [30, 77, 77], ORANGE),
          ("RETURN-3 (ours, full speed after 3 s)", [30, 73, 69], BLUE)]
for nm, v, col in series:
    p = [100 * a / b for a, b in zip(v, falls)]
    ax.plot(dur, p, color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1)
    ax.text(10.3, p[-1], nm, va="center", fontsize=6.1, color=INK)
ax.set_xlim(1.5, 19); ax.set_ylim(50, 100); ax.set_xticks(dur); ax.set_xticklabels(["2 s", "5 s", "10 s"])
ax.set_xlabel("how long the fault lasts"); ax.set_ylabel("falls prevented (%)")
ax.set_title("Temporary slow faults (map, preventable boxes)", fontsize=7.5, loc="left")
ax = axs[1]
B = [("Safe policy,\nrelease 1 s", 11.6, MUTED), ("RETURN-3", 20.3, BLUE), ("Cautious\nreturn", 25.4, ORANGE),
     ("Latched +\ncrouch", 46.4, AQUA)]
for i, (nm, v, col) in enumerate(B):
    ax.bar(i, v, width=0.6, color=col, edgecolor="white", linewidth=1)
    ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=6.5, color=INK)
ax.set_xticks(range(len(B))); ax.set_xticklabels([b[0] for b in B], fontsize=6.4)
ax.set_ylim(0, 58); ax.set_ylabel("falls prevented (%)"); ax.grid(axis="x", visible=False)
ax.set_title("Faults that never go away (main test, 138 falls)", fontsize=7.5, loc="left")
fig.tight_layout(pad=0.3)
save(fig, "fig_return_dilemma")

# ---------------------------------------------------------------- Fig. G  wider map: outcome by region, design vs crouch fix
# source: map2 seed 9411 (306 boxes x ~4 robots), per-terrain boxes
R = [("Preventable\n(89 boxes)", (279, 88, 96), (159, 19, 35)),
     ("Not preventable\nby stopping (67)", (257, 227, 247), (163, 110, 158)),
     ("Robot copes\n(150 boxes)", (37, 82, 59), (26, 16, 30))]
fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.0))
cols = (MUTED, BLUE, ORANGE)
labs = ("no system", "ours (RETURN-3)", "ours + crouch fix")
for ax, idx, title in ((axs[0], 1, "All falls (sit-downs + tip-overs)"), (axs[1], 2, "Hard falls (tip-overs only)")):
    x = np.arange(len(R)); w = 0.26
    for j in range(3):
        v = [r[idx][j] for r in R]
        ax.bar(x + (j - 1) * w, v, width=w - 0.03, color=cols[j], edgecolor="white", linewidth=1, label=labs[j])
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 1) * w, vi + 4, str(vi), ha="center", fontsize=5.8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in R], fontsize=6.4)
    ax.set_title(title, fontsize=7.5, loc="left"); ax.grid(axis="x", visible=False); ax.set_ylabel("count")
    ax.set_ylim(0, 300)
axs[0].legend(fontsize=6.3, loc="upper right")
fig.tight_layout(pad=0.3)
save(fig, "fig_map2_regions")

# ---------------------------------------------------------------- Fig. H  terrain: walking speed vs preventable share
# source: analyze_terrain_prev.py on the main test (falls without a reflex; preventable = perfect warning 1 s before saves)
T = [("flat", 0.29, 23, 22), ("rough", 0.26, 57, 21), ("uphill", 0.18, 63, 27), ("downhill", 0.43, 17, 23),
     ("stairs up", 0.22, 48, 21), ("stairs down", 0.33, 33, 24)]
fig, ax = plt.subplots(figsize=(COL1, 2.2))
for nm, sp, p, n in T:
    ax.scatter(sp, p, s=30, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    ax.annotate(f"{nm} ({n} falls)", (sp, p), xytext=(5, 3), textcoords="offset points", fontsize=6.3, color=INK)
ax.set_xlim(0.15, 0.5); ax.set_ylim(0, 75)
ax.set_xlabel("robot's real walking speed before the fall (m/s)")
ax.set_ylabel("falls preventable by stopping (%)")
fig.tight_layout(pad=0.3)
save(fig, "fig_terrain_speed")

# ---------------------------------------------------------------- Fig. I  how early did the real alarm come?
# source: final run seed 9303, falls without a reflex, binned by the caution alarm's lead; prevented by ours / perfect warning
Lb = [("no alarm\n(< 0.2 s)", 4, 0, 4), ("0.2 - 0.5 s", 4, 2, 1), ("0.5 - 1 s", 20, 3, 5), ("1 s or more", 110, 59, 46)]
fig, axs = plt.subplots(1, 2, figsize=(COL2, 1.9), gridspec_kw={"width_ratios": [1, 1.2]})
ax = axs[0]
ax.bar(range(4), [b[1] for b in Lb], width=0.6, color=BLUE, edgecolor="white")
for i, b in enumerate(Lb):
    ax.text(i, b[1] + 2, str(b[1]), ha="center", fontsize=6.5)
ax.set_xticks(range(4)); ax.set_xticklabels([b[0] for b in Lb], fontsize=6.3)
ax.set_ylabel("falls"); ax.set_title("Warning time of the real caution alarm (138 falls)", fontsize=7.5, loc="left")
ax.grid(axis="x", visible=False); ax.set_ylim(0, 125)
ax = axs[1]
x = np.arange(4); w = 0.36
for j, (k, col, lab) in enumerate(((2, BLUE, "ours"), (3, AQUA, "perfect warning 1 s before"))):
    v = [100 * b[k] / b[1] for b in Lb]
    ax.bar(x + (j - 0.5) * w, v, width=w - 0.03, color=col, edgecolor="white", label=lab)
    for xi, (vi, b) in enumerate(zip(v, Lb)):
        ax.text(xi + (j - 0.5) * w, vi + 2, f"{b[k]}/{b[1]}", ha="center", fontsize=5.6)
ax.set_xticks(x); ax.set_xticklabels([b[0] for b in Lb], fontsize=6.3)
ax.set_ylabel("falls prevented (%)"); ax.set_ylim(0, 125); ax.grid(axis="x", visible=False)
ax.set_title("Prevented, by warning time", fontsize=7.5, loc="left"); ax.legend(fontsize=6.3, loc="upper center", ncol=2)
fig.tight_layout(pad=0.3)
save(fig, "fig_lead_bins")
print(sorted(f for f in os.listdir(OUT) if f.endswith(".png")))
