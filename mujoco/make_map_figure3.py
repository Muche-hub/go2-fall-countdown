"""make_map_figure3.py - preventability map, simple version: real fault sizes, and in EVERY box three numbers
(without our system -> with our system), all 6 terrains together (about 24 robots per box):

    falls  21 -> 1        robots that fell
    hard   12 -> 0        of those, robots that TIPPED OVER (the rest sat down: the crouch's job)
    walked on 23/24       with our system: no fall and back to normal speed

background: green = preventable, red = not preventable by stopping, grey = robot copes without help.

    python3 mujoco/make_map_figure3.py      -> results/figures/map_simple.png / .pdf
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
import map_study as M  # noqa: E402
import make_map_figure2 as F2  # noqa: E402
import rescore_success as RS  # noqa: E402

BG = {"P": "#cfe8d6", "U": "#f3c9cf", "-": "#e6e8eb", "?": "#ffffff"}
WORD = {"P": "preventable", "U": "not preventable", "-": "robot copes", "?": ""}


def draw(stats, path, terrain="ALL"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    nf = len(M.M_FAULTS)
    fig_h = 1.75 * nf + 1.0
    fig = plt.figure(figsize=(7.16, fig_h))
    top = 1 - 0.55 / fig_h                                       # room for the header
    ph = (top - 0.45 / fig_h) / nf                               # height of one fault block (figure fraction)
    for k, f in enumerate(M.M_FAULTS):
        y0 = top - (k + 1) * ph
        ax = fig.add_axes([0.20, y0 + 0.10 * ph, 0.70, 0.72 * ph])
        for i, s in enumerate(M.M_LEVELS):
            for j, d in enumerate(M.M_DURS[f]):
                r = stats.get((f, s, d, terrain))
                lab = r["label"] if r else "?"
                ax.add_patch(mp.Rectangle((j + 0.015, i + 0.03), 0.97, 0.94, color=BG[lab], lw=0))
                if not r or not r["n"]:
                    continue
                fn = r["none"]["sat"] + r["none"]["tipped"]
                fo = r["ours"]["sat"] + r["ours"]["tipped"]
                txt = (f"falls {fn} \u2192 {fo}     hard {r['none']['tipped']} \u2192 {r['ours']['tipped']}\n"
                       f"walked on {r['ours']['walked']}/{sum(r['ours'].values())}")
                ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=6.8, linespacing=1.4, color="#191919")
        ax.set_xlim(0, 3); ax.set_ylim(0, 3)
        ax.set_xticks([0.5, 1.5, 2.5]); ax.set_xticklabels([f"lasts {d:g} s" for d in M.M_DURS[f]], fontsize=6.8)
        ax.xaxis.tick_top()
        ax.set_yticks([0.5, 1.5, 2.5])
        ax.set_yticklabels([F2.real_size(f, s).replace("one motor at ", "motor at ") for s in M.M_LEVELS], fontsize=6.8)
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.text(0.02, y0 + 0.88 * ph, F2.NAMES[f], ha="left", va="center", fontsize=8.5, weight="bold")
    h = [mp.Patch(color=BG["P"], label="preventable (the best-case switch saves it)"),
         mp.Patch(color=BG["U"], label="not preventable by stopping"),
         mp.Patch(color=BG["-"], label="robot copes (fewer than half fall)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=6.8)
    head = ("falls A \u2192 B: robots that fell without our system \u2192 with it.   hard: of those, how many TIPPED OVER "
            "(the others sat down).\nwalked on: with our system, no fall and back to normal speed.   "
            + ("All 6 terrains together, about 24 robots per box." if terrain == "ALL" else f"{terrain} only, about 4 robots per box."))
    fig.text(0.5, 1 - 0.12 / fig_h, head, ha="center", va="top", fontsize=6.9, linespacing=1.45)
    fig.savefig(path + ".png", dpi=250)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    rows = list(csv.DictReader(open(os.path.join(RS.RES, RS.FILES["map"]))))
    stats = F2.box_stats(rows)
    outd = os.path.join(ROOT, "results", "figures")
    os.makedirs(outd, exist_ok=True)
    draw(stats, os.path.join(outd, "map_simple"))
    for t in M.M_TERR:
        draw(stats, os.path.join(outd, f"map_simple_{t}"), terrain=t)
    F2.write_csv(stats, os.path.join(outd, "map_outcomes.csv"))
    print(f"saved {outd}/map_simple.png (all terrains) and map_simple_<terrain>.png")


if __name__ == "__main__":
    main()
