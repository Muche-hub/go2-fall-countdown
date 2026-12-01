"""make_map_figure2.py - the preventability map with REAL fault sizes and the OUTCOME of every box, with and without our system.

Each box = one fault size x duration (all 6 terrains together, about 24 robots).
  background (and the word in the box) = what kind of box it is:
        preventable           the best-case switch saves the robot
        not preventable       the robot falls even with the best-case switch (stopping is not enough)
        robot copes           fewer than half fall without any help
  two bars = what happened to the robots in that box:
        top bar    without our system
        bottom bar with our system (RETURN-3: safe policy at caution, crouch at imminent, walk again)
     colours: walked on (no fall, normal speed) | stopped, no fall | sat down (soft fall) | tipped over (hard fall)
So the not-preventable boxes still show what the crouch did (tip-overs -> sit-downs), and the "copes" boxes show whether the
system disturbs a robot that did not need help.

    python3 mujoco/make_map_figure2.py          -> results/figures/map_outcomes.png / .pdf   and   map_outcomes.csv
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
import scenario_study as SC  # noqa: E402

# ---- real fault sizes (record_mujoco.py ranges; strength s = 0.35 / 0.65 / 1.0 of the range) ----
MU_LEVELS = [0.8, 0.6, 0.45, 0.35, 0.25, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01]
lerp = lambda r, s: r[0] + s * (r[1] - r[0])


def real_size(fault, s):
    if fault == "push":
        return f"{lerp((30.0, 140.0), s):.0f} N"
    if fault == "slip":
        mu = lerp((0.08, 0.01), s)
        return f"friction {MU_LEVELS[int(np.argmin(np.abs(np.array(MU_LEVELS) - mu)))]:g}"
    if fault == "delay":
        return f"{5 * round(lerp((40.0, 120.0), s) / 5):.0f} ms delay"
    if fault == "payload":
        return f"{lerp((8.0, 14.0), s):.1f} kg"
    if fault == "weak_motor":
        return f"one motor at {100 * lerp((0.10, 0.0), s):.1f}%"
    return f"s={s}"


NAMES = {"push": "Push", "slip": "Slippery ground", "delay": "Motor delay", "payload": "Extra load on the back",
         "weak_motor": "Weak leg motor"}
OUT_KEYS = ("walked", "stopped", "sat", "tipped")
OUT_LABEL = {"walked": "walked on (no fall, normal speed)", "stopped": "stopped safely (no fall, slower)",
             "sat": "sat down (soft fall)", "tipped": "tipped over (hard fall)"}
OUT_COL = {"walked": "#257de0", "stopped": "#00b894", "sat": "#f2a600", "tipped": "#ec4647"}     # validated, adjacent order
REGION = {"P": ("preventable", "#e3f1e6"), "U": ("not preventable", "#f6dfe2"), "-": ("robot copes", "#eef0f2"),
          "?": ("no data", "#ffffff")}


def outcome(row, success):
    if int(float(row["fell"])) == 1:
        return "sat" if row.get("reason", "") == "contact" else "tipped"
    return "walked" if success == 1 else "stopped"


def box_stats(rows):
    """per (fault, s, dur, terrain or 'ALL'): region label and outcome counts without / with our system."""
    rows = RS.rescore(rows, "paired+factor", RS.terrain_factors(RS._by(rows)))
    labels = {(x["fault"], x["strength"], x["dur_s"], x["terrain"]): x["label"] for x in M.map_tables(rows)[1]}
    by, cells = M.group_rows(rows)
    out = {}
    for (f, s, d, t), ds in cells.items():
        for key in ((f, s, d, t), (f, s, d, "ALL")):
            rec = out.setdefault(key, {"none": dict.fromkeys(OUT_KEYS, 0), "ours": dict.fromkeys(OUT_KEYS, 0), "n": 0,
                                       "label": labels.get(key, "?")})
            for dd in ds:
                rec["n"] += 1
                rec["none"][outcome(dd["none"], 1)] += 1
                if M.DESIGN in dd:
                    rec["ours"][outcome(dd[M.DESIGN], SC.episode_success(dd[M.DESIGN]))] += 1
    return out


def draw(stats, path, terrain="ALL", title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    nf = len(M.M_FAULTS)
    fig, axs = plt.subplots(nf, 1, figsize=(7.16, 1.25 * nf + 0.9))
    for ax, f in zip(axs, M.M_FAULTS):
        col = 0
        for s in M.M_LEVELS:
            for j, d in enumerate(M.M_DURS[f]):
                x0 = col + 0.35 * (col // 3)                         # small gap between strength groups
                rec = stats.get((f, s, d, terrain))
                lab = rec["label"] if rec else "?"
                ax.add_patch(mp.Rectangle((x0, 0), 0.94, 1.0, color=REGION[lab][1], lw=0))
                ax.text(x0 + 0.47, 0.90, f"{d:g} s", ha="center", va="center", fontsize=6.6, weight="bold", color="#191919")
                ax.text(x0 + 0.47, 0.77, REGION[lab][0], ha="center", va="center", fontsize=5.6, color="#444444")
                if rec and rec["n"]:
                    for yy, who in ((0.50, "none"), (0.22, "ours")):
                        n = sum(rec[who].values())
                        left = x0 + 0.05
                        for k in OUT_KEYS:
                            w = 0.84 * rec[who][k] / max(n, 1)
                            if w > 0:
                                ax.add_patch(mp.Rectangle((left, yy), w, 0.17, color=OUT_COL[k], lw=0))
                                left += w
                        if col == 0:
                            ax.text(x0 - 0.03, yy + 0.085, "without" if who == "none" else "ours", ha="right", va="center",
                                    fontsize=5.8, color="#444444")
                    w_on = rec["ours"]["walked"]; tot = sum(rec["ours"].values())
                    ax.text(x0 + 0.47, 0.07, f"walked on {w_on}/{tot}", ha="center", va="center", fontsize=5.6, color="#191919")
                col += 1
            ax.text(col - 1.5 + 0.35 * ((col - 1) // 3) - 0.03, 1.12, real_size(f, s), ha="center", va="center", fontsize=6.6,
                    color="#191919")
        ax.set_xlim(-0.55, 9 + 0.7); ax.set_ylim(0, 1.22)
        ax.axis("off")
        ax.text(-0.55, 0.5, NAMES[f], rotation=90, ha="center", va="center", fontsize=7.5, weight="bold")
    h = [mp.Patch(color=OUT_COL[k], label=OUT_LABEL[k]) for k in OUT_KEYS]
    h += [mp.Patch(facecolor=REGION[k][1], edgecolor="#999999", lw=0.5, label=REGION[k][0] + " box") for k in ("P", "U", "-")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.5)
    fig.suptitle(title or "What happens in every box: without our system (top bar) and with it (bottom bar); all 6 terrains, about 24 robots per box",
                 fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97), h_pad=0.6)
    fig.savefig(path + ".png", dpi=250)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def write_csv(stats, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fault", "size", "strength_s", "dur_s", "terrain", "region", "n"] +
                   [f"none_{k}" for k in OUT_KEYS] + [f"ours_{k}" for k in OUT_KEYS])
        for (f, s, d, t), r in sorted(stats.items(), key=lambda kv: (M.M_FAULTS.index(kv[0][0]), kv[0][1], kv[0][2], kv[0][3])):
            w.writerow([f, real_size(f, s), s, d, t, REGION[r["label"]][0], r["n"]] + [r["none"][k] for k in OUT_KEYS] +
                       [r["ours"][k] for k in OUT_KEYS])


def main():
    rows = list(csv.DictReader(open(os.path.join(RS.RES, RS.FILES["map"]))))
    stats = box_stats(rows)
    outd = os.path.join(ROOT, "results", "figures")
    os.makedirs(outd, exist_ok=True)
    draw(stats, os.path.join(outd, "map_outcomes"))
    for t in M.M_TERR:
        draw(stats, os.path.join(outd, f"map_outcomes_{t}"), terrain=t,
             title=f"{t}: without our system (top bar) and with it (bottom bar); about 4 robots per box")
    write_csv(stats, os.path.join(outd, "map_outcomes.csv"))
    print(f"saved {outd}/map_outcomes.png (all terrains), map_outcomes_<terrain>.png (one per terrain), map_outcomes.csv")


if __name__ == "__main__":
    main()
