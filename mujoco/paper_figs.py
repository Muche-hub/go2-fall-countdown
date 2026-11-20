"""paper_figs.py - items 1-4: four new paper figures (new files only, nothing old is overwritten).

    python3 ~/go2_fall_countdown/mujoco/paper_figs.py                 (all four, about 1-3 min)
    python3 ~/go2_fall_countdown/mujoco/paper_figs.py --only 2 --episode 1234     (one figure, your own example)

  fig15_method_overview      1  the whole method in one picture (data -> model -> countdown -> alarm -> tests)
  fig16_anatomy_prediction   2  one real MuJoCo fall, step by step: sensors -> chance curves -> alarms -> countdown
  fig17_fall_types           3  tipping vs sinking falls: tilt and height at the fall moment, Isaac vs MuJoCo
  fig18_sim2sim_summary      4  Isaac -> MuJoCo in one figure: AUROC, C-index, imminent alarm by cause

Reads only existing results / recordings: no training, no thresholds changed, no locked data opened
(the Isaac test numbers come from the saved stats_test.json / metrics_test.json files).
Output: paper/figures/v2/<name>.png and .pdf
"""
import argparse
import csv
import json
import os
import sys
import traceback

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_eval as ce  # noqa: E402
from np_predictor import NumpyLSTM  # noqa: E402

ROOT, R = ce.ROOT, os.path.join(ce.ROOT, "results")
OUT = os.path.join(ROOT, "paper", "figures", "v2")
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#1f1f1f", "#5a5a5a", "#e3e3e3"
BLUE, ORANGE, VERM, GREEN, PURPLE = "#0072B2", "#E69F00", "#D55E00", "#009E73", "#6A3D9A"   # Okabe-Ito (colour-blind safe)
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False})


def tidy(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.7)
        ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved paper/figures/v2/{name}.png / .pdf")


def letter(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK, ha="right", va="bottom")


# =============================================================================== 1  method overview
def fig_method(a):
    fig = plt.figure(figsize=(14, 6.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 140); ax.set_ylim(0, 62); ax.axis("off")

    def box(x, y, w, h, title, lines, fc="#f4f7fb", ec=BLUE, tsize=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6", fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.4, "\n".join(lines), ha="center", va="top", fontsize=8.6, color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1, col=INK2, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=14))

    ax.text(2, 60, "Method overview: a continuous fall countdown for the Unitree Go2", fontsize=14, fontweight="bold", color=INK, va="top")
    ax.text(2, 56.3, "Top: how the predictor is built and used at every 20-ms step.   Bottom: how it is tested.",
            fontsize=9.5, color=INK2, va="top")

    W, H, Y = 17.6, 27, 22
    xs = [2 + i * 19.6 for i in range(7)]
    box(xs[0], Y, W, H, "1  Simulation data", ["Isaac Lab, Go2 +", "RL walking policy", "6 terrains", "5 fault causes:", "push, slip, weak motor,", "payload, delay", "(alone or mixed)"])
    box(xs[1], Y, W, H, "2  Body sensors", ["50 Hz, on the robot", "gyro, accelerometer,", "tilt (gravity dir.),", "12 joint angles", "(+12 joint speeds in", "the 33-input model)", "+ realistic noise"])
    box(xs[2], Y, W, H, "3  Last 2 s window", ["100 time steps", "standardised with", "training statistics", "", "causal: only the", "past is used"])
    box(xs[3], Y, W, H, "4  LSTM", ["2 layers x 64 units", "about 57 k weights", "", "loss: masked BCE", "on survival labels", "3 ms per prediction", "(laptop CPU, 1 thread)"], fc="#eef6f1", ec=GREEN)
    box(xs[4], Y, W, H, "5  30 hazard boxes", ["box k = 0.1 s:", "chance to fall in box k", "if still standing", "", "", "", ""], fc="#eef6f1", ec=GREEN)
    box(xs[5], Y, W, H, "6  Countdown", ["chance of a fall", "within 0.1 ... 3.0 s", "", "", "", "", ""], fc="#eef6f1", ec=GREEN)
    box(xs[6], Y, W, H, "7  Two-level alarm", ["CAUTION:", "fall within 3 s likely", "IMMINENT:", "fall within 1 s likely", "", "thresholds chosen on", "validation only"], fc="#fbf3ec", ec=VERM)
    for i in range(6):
        arrow(xs[i] + W + 0.5, Y + H / 2, xs[i + 1] - 0.5, Y + H / 2)

    # mini drawings inside the boxes
    t = np.linspace(0, 1, 60)
    for k, (col, f) in enumerate(((BLUE, lambda u: 0.5 + 0.3 * np.sin(14 * u)), (ORANGE, lambda u: 0.5 + 0.25 * np.sin(9 * u + 1) + 0.25 * u ** 6))):
        ax.plot(xs[1] + 2.5 + 12.6 * t, Y + 2.2 + 3.2 * f(t) + 0 * k, color=col, lw=1.0)
    ax.plot(xs[2] + 2.5 + 12.6 * t, Y + 4.2 + 2.2 * np.sin(11 * t) * (0.3 + t), color=BLUE, lw=1.0)
    ax.add_patch(plt.Rectangle((xs[2] + 2.3, Y + 1.0), 13, 6.6, fc="none", ec=GREEN, lw=1.2, ls="--"))
    ax.text(xs[2] + 3.0, Y + 7.2, "2 s", ha="left", va="top", fontsize=7.5, color=GREEN, fontweight="bold")
    hz = 0.02 + 0.10 * np.exp(-((np.arange(30) - 6) / 5.0) ** 2)
    for k in range(30):
        ax.add_patch(plt.Rectangle((xs[4] + 2.0 + k * 0.45, Y + 2.0), 0.36, 9 * hz[k] / hz.max(), fc=GREEN, ec="none"))
    ax.text(xs[4] + W / 2, Y + 12.8, "h(k)", ha="center", fontsize=8, color=GREEN, style="italic")
    surv = 1 - np.cumprod(1 - hz)
    ax.plot(xs[5] + 2.0 + 13.5 * np.arange(30) / 29, Y + 2.0 + 9.5 * surv, color=GREEN, lw=1.6)
    ax.plot([xs[5] + 2.0, xs[5] + 15.5], [Y + 2.0 + 4.75] * 2, color=INK2, lw=0.7, ls=":")
    ax.text(xs[5] + W / 2, Y + 15.0, r"$P(T\leq \tau)=1-\prod_{k\leq\tau}(1-h_k)$", ha="center", fontsize=8.6, color=INK)
    ax.text(xs[5] + 15.7, Y + 2.0 + 4.75, "50 %", fontsize=7, color=INK2, va="center")
    for j, (lab, col) in enumerate((("caution", ORANGE), ("imminent", VERM))):
        ax.add_patch(FancyBboxPatch((xs[6] + 1.3 + j * 7.9, Y + 2.0), 7.0, 3.2, boxstyle="round,pad=0.2", fc=col, ec="none"))
        ax.text(xs[6] + 4.8 + j * 7.9, Y + 3.6, lab.upper(), ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
    for k in range(4):                                      # LSTM cells unrolled over time
        cx = xs[3] + 2.4 + k * 3.6
        ax.add_patch(FancyBboxPatch((cx, Y + 3.0), 2.4, 2.4, boxstyle="round,pad=0.15", fc="white", ec=GREEN, lw=1.1))
        if k < 3:
            arrow(cx + 2.6, Y + 4.2, cx + 3.5, Y + 4.2, col=GREEN)
        arrow(cx + 1.2, Y + 1.0, cx + 1.2, Y + 2.8, col=GREEN)

    # survival labels strip under boxes 1 -> 4 (training only)
    ax.add_patch(FancyBboxPatch((xs[0], 13.6), xs[5] + W - xs[0], 5.0, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#ffffff", ec=INK2, lw=0.9, ls="--"))
    ax.text(xs[0] + 1.2, 16.1, "training only:  discrete-time survival labels = 30 boxes x 0.1 s after each time step "
            "(1 = falls in this box, 0 = still standing, unknown boxes masked)", fontsize=8.6, color=INK2, va="center")
    arrow(xs[3] + W / 2, 18.9, xs[3] + W / 2, Y - 0.4, col=INK2, ls="--")

    # evaluation row
    ev = [("Locked Isaac test set", "opened once, 5 seeds; AUROC,\nC-index, alarms, 95 % CIs", BLUE),
          ("MuJoCo sim-to-sim (zero-shot)", "other physics engine, same policy\nno retraining, thresholds unchanged", ORANGE),
          ("Real Go2 (planned)", "shadow mode first, then\nsafe pushes, slips and falls", INK2)]
    for j, (ti, tx, col) in enumerate(ev):
        x = 12 + j * 41
        ax.add_patch(FancyBboxPatch((x, 0.6), 36, 10.4, boxstyle="round,pad=0.35,rounding_size=1.4", fc="white", ec=col, lw=1.4,
                                    ls="-" if j < 2 else "--"))
        ax.text(x + 18, 9.6, ti, ha="center", va="top", fontsize=10, fontweight="bold", color=INK)
        ax.text(x + 18, 6.2, tx, ha="center", va="top", fontsize=8.4, color=INK2, linespacing=1.3)
    ax.text(2, 6.0, "tests", fontsize=10, color=INK2, rotation=90, va="center", fontweight="bold")
    save(fig, "fig15_method_overview")


# =============================================================================== 2  anatomy of one prediction
def fig_anatomy(a):
    pred = NumpyLSTM(os.path.join(HERE, "predictors", f"{a.model}.npz"))
    X, ep, meta = ce.load_cache("mujoco_cache")
    reason = ce.fall_reasons()
    DT = ce.DT
    if a.episode is not None:
        e = a.episode
    else:                                           # a TYPICAL example, chosen by rule (not cherry-picked by eye)
        cand = []
        for i, m in enumerate(meta):
            fct = float(m["first_cause_time"]) if m["first_cause_time"] not in ("", "nan") else np.nan
            if not (m["fell"] == 1 and m["n_causes"] == 1 and m["group"] in ("slip", "weak_motor", "delay")
                    and reason.get(m["file"]) == "tilt" and m["terrain"] in ("flat", "rough")):
                continue
            if not (m["fall_time"] >= 3.5 and 0.8 <= m["fall_time"] - fct <= 5.0):
                continue
            cand.append(i)
        if not cand:
            raise RuntimeError("no suitable episode found; give one with --episode")
        print(f"  candidate falls for the example (single cause slip / weak motor / delay, tipping, flat or rough ground): {len(cand)}")
        rng = np.random.default_rng(0)
        cand = sorted(rng.choice(cand, min(80, len(cand)), replace=False).tolist())
        leads = []
        for i in cand:
            s, L = int(ep[i]), int(ep[i + 1] - ep[i])
            C = pred.chance_episode(np.asarray(X[s:s + L]))
            al = pred.alarms(C)["caution"]
            jf = int(round(meta[i]["fall_time"] / DT))
            hit = np.flatnonzero(al[:jf + 1])
            leads.append(meta[i]["fall_time"] - hit[0] * DT if len(hit) else np.nan)
        leads = np.array(leads)
        med = np.nanmedian(leads)
        e = cand[int(np.nanargmin(np.abs(leads - med)))]
        print(f"  example: episode {e} (file {meta[e]['file']}), caution lead {leads[cand.index(e)]:.2f} s "
              f"(median of {len(cand)} similar falls: {med:.2f} s)")
    m = meta[e]
    s, L = int(ep[e]), int(ep[e + 1] - ep[e])
    X33 = np.asarray(X[s:s + L], np.float64)
    C = pred.chance_episode(X33)
    al = pred.alarms(C)
    t = np.arange(L) * DT
    ft = m["fall_time"]
    fct = float(m["first_cause_time"]) if m["first_cause_time"] not in ("", "nan") else np.nan
    tilt = np.degrees(np.arccos(np.clip(-X33[:, 8], -1, 1)))
    gyro = np.degrees(np.linalg.norm(X33[:, 0:3], axis=1))
    t0, t1 = max(pred.win * DT, ft - 6.0), min(t[-1], ft + 0.6)
    sel = (t >= t0) & (t <= t1)
    tr = t - ft                                      # time relative to the fall

    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(5, 2, width_ratios=[2.35, 1], height_ratios=[1, 1, 1.35, 0.42, 1.5], hspace=0.38, wspace=0.18)
    axs = [fig.add_subplot(gs[i, 0]) for i in range(5)]
    for ax in axs[1:]:
        ax.sharex(axs[0])
    cause = m["group"].replace("_", " ")
    snaps = [3.0, 1.5, 0.5]
    SNAPC = [PURPLE, BLUE, VERM]

    def marks(ax, text=False):
        ax.axvline(0, color=INK, lw=1.3)
        if np.isfinite(fct):
            ax.axvline(fct - ft, color=INK2, lw=1.0, ls="--")
        for sv, col in zip(snaps, SNAPC):
            ax.axvline(-sv, color=col, lw=0.8, ls=":")
        if text:
            yl = ax.get_ylim()[1]
            ax.text(0.05, yl, " fall", color=INK, fontsize=8.5, va="top")
            if np.isfinite(fct):
                ax.text(fct - ft + 0.05, yl, f" {cause} starts", color=INK2, fontsize=8.5, va="top")
            for sv, col, lab in zip(snaps, SNAPC, "ABC"):
                ax.text(-sv, yl * 1.02, lab, color=col, fontsize=9, ha="center", va="bottom", fontweight="bold")

    ax = axs[0]
    ax.plot(tr[sel], tilt[sel], color=INK, lw=1.4)
    ax.axhline(46, color=INK2, lw=0.8, ls="--")
    ax.text(tr[sel][0] + 0.05, 47.5, "fall rule: 46 deg", color=INK2, fontsize=8, va="bottom")
    ax.set_ylim(0, max(60, np.nanmax(tilt[sel]) * 1.05))
    ax.set_ylabel("body tilt [deg]")
    marks(ax, text=True); tidy(ax); letter(ax, "a")
    ax.set_title(f"Anatomy of one prediction - MuJoCo, {m['terrain']} ground, cause: {cause} (zero-shot, {a.model})", loc="left", pad=14)

    ax = axs[1]
    ax.plot(tr[sel], gyro[sel], color=INK, lw=1.2)
    ax.set_ylabel("rotation speed\n[deg/s]")
    marks(ax); tidy(ax); letter(ax, "b")

    ax = axs[2]
    c3, c1 = C[:, -1], C[:, 9]
    ax.plot(tr[sel], c3[sel], color=ORANGE, lw=2.0, label="chance of a fall within 3 s")
    ax.plot(tr[sel], c1[sel], color=VERM, lw=2.0, label="chance of a fall within 1 s")
    ax.axhline(pred.caution_thr, color=ORANGE, lw=0.9, ls="--")
    ax.axhline(pred.imminent_thr, color=VERM, lw=0.9, ls="--")
    WB = dict(fc="white", ec="none", alpha=0.85, pad=1.0)
    ax.text(0.995, pred.caution_thr, f"caution threshold {pred.caution_thr:.2f}", color=INK2, fontsize=8, ha="right", va="center",
            transform=ax.get_yaxis_transform(), bbox=WB)
    ax.text(0.995, pred.imminent_thr, f"imminent threshold {pred.imminent_thr:.2f}", color=INK2, fontsize=8, ha="right", va="center",
            transform=ax.get_yaxis_transform(), bbox=WB)
    ax.set_ylim(0, 1.02); ax.set_ylabel("predicted chance")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=8.5)
    marks(ax); tidy(ax); letter(ax, "c")

    ax = axs[3]
    for row, (key, col, lab) in enumerate((("imminent", VERM, "IMMINENT"), ("caution", ORANGE, "CAUTION"))):
        on = al[key] & sel
        edges = np.diff(np.r_[0, on.astype(int), 0])
        for st, en in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            ax.broken_barh([(tr[st], (en - st) * DT)], (row + 0.15, 0.7), color=col)
        first = np.flatnonzero(on[:int(round(ft / DT)) + 1])
        txt = f"{lab}: on {ft - t[first[0]]:.2f} s before the fall" if len(first) else f"{lab}: no alarm before the fall"
        ax.text(0.005, row + 0.5, txt, transform=ax.get_yaxis_transform(), fontsize=8.3, va="center", color=INK,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    ax.set_ylim(0, 2); ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["imminent", "caution"])
    marks(ax); tidy(ax, grid=None); letter(ax, "d")

    ax = axs[4]
    seg = np.flatnonzero(sel)
    img = ax.imshow(C[seg].T, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
                    extent=(tr[seg[0]] - DT / 2, tr[seg[-1]] + DT / 2, 0.05, 3.05), interpolation="nearest")
    tt = np.linspace(-3.0, 0, 50)
    ax.plot(tt, -tt, color=VERM, lw=1.6, ls="--", label="true time left before the fall")
    cs = ax.contour(tr[seg], 0.1 * np.arange(1, 31), np.nan_to_num(C[seg].T), levels=[0.5], colors=[INK], linewidths=1.2)
    ax.plot([], [], color=INK, lw=1.2, label="predicted: 50 % chance reached")
    ax.set_ylabel("look-ahead [s]")
    ax.set_xlabel("time relative to the fall [s]   (0 = the robot falls)")
    ax.set_ylim(0.05, 3.05)
    ax.legend(loc="upper left", fontsize=8.5, labelcolor=INK)
    marks(ax); tidy(ax, grid=None); letter(ax, "e")
    cax = ax.inset_axes([1.01, 0.0, 0.015, 1.0])           # colour bar outside, so the time axes stay aligned
    cb = fig.colorbar(img, cax=cax)
    cb.set_label("chance of a fall\nwithin the look-ahead", fontsize=8)

    for ax_ in axs[:-1]:
        plt.setp(ax_.get_xticklabels(), visible=False)
    ax = fig.add_subplot(gs[1:4, 1])
    hs = 0.1 * np.arange(1, 31)
    lab_pos = []
    for sv, col, lab, mk in zip(snaps, SNAPC, "ABC", ("o", "s", "^")):
        j = int(round((ft - sv) / DT))
        if j < 0 or j >= L or not np.isfinite(C[j, 0]):
            continue
        ax.plot(hs, C[j], color=col, lw=1.8, marker=mk, ms=3.5, markevery=3, label=f"{lab}: {sv:g} s before the fall")
        ax.axvline(sv, color=col, lw=0.8, ls=":")
        above = np.flatnonzero(C[j] >= 0.5)
        cd = f"{hs[above[0]]:.1f} s" if len(above) else "> 3 s"
        lab_pos.append([C[j, -1], f" countdown {cd}", col])
    lab_pos.sort(key=lambda r: r[0])
    for i in range(1, len(lab_pos)):                       # keep at least 0.05 between neighbouring labels
        lab_pos[i][0] = max(lab_pos[i][0], lab_pos[i - 1][0] + 0.05)
    for y_, txt_, col_ in lab_pos:
        ax.text(3.02, y_, txt_, color=col_, fontsize=8, va="center")
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xlim(0, 3.0); ax.set_ylim(0, 1.02)
    ax.set_xlabel("look-ahead [s]"); ax.set_ylabel("chance of a fall within the look-ahead")
    ax.set_title("The predicted curve at three moments", loc="left")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.text(0.02, -0.25, "dotted line = the true time left at that moment\n"
            "countdown = look-ahead where the chance first reaches 50 %", transform=ax.transAxes, fontsize=8, color=INK2, va="top")
    tidy(ax, grid="both"); letter(ax, "f")
    save(fig, f"fig16_anatomy_prediction_{a.model}")


# =============================================================================== 3  fall types
def fig_fall_types(a):
    D = os.path.join(ROOT, "data")
    sets = {"Isaac": os.path.join(D, "full"), "MuJoCo": os.path.join(D, "mujoco")}
    single = ["push", "slip", "weak_motor", "delay", "payload"]
    pts, share = {}, {}
    for sim, folder in sets.items():
        rows = list(csv.DictReader(open(os.path.join(folder, "episodes.csv"))))
        f = [r for r in rows if r["fell"] == "1"]
        share[sim] = {}
        for g in single + ["mix"]:
            ff = [r for r in f if (r["group"] == g if g != "mix" else int(r["n_causes"]) >= 2)]
            share[sim][g] = (100 * np.mean([r["fall_reason"] == "contact" for r in ff]) if ff else np.nan, len(ff))
        flat = [r for r in f if r["terrain"] in ("flat", "rough")]
        rng = np.random.default_rng(0)
        if len(flat) > a.n_types:
            flat = [flat[i] for i in sorted(rng.choice(len(flat), a.n_types, replace=False))]
        P = []
        for r in flat:
            z = np.load(os.path.join(folder, r["file"]), allow_pickle=True)
            k = int(np.argmin(np.abs(z["t"] - float(z["fall_time"]))))
            tilt = float(np.degrees(np.arccos(np.clip(-z["proj_grav"][k, 2], -1, 1))))
            P.append((tilt, float(z["base_height"][k]), r["fall_reason"] == "contact"))
        pts[sim] = np.array(P) if P else np.zeros((0, 3))
        print(f"  {sim}: {len(f)} falls, {len(pts[sim])} flat/rough falls read for the scatter")

    fig = plt.figure(figsize=(14, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.28)
    ymax = max(0.45, max(float(np.nanmax(p[:, 1])) for p in pts.values() if len(p)) * 1.05)
    for j, sim in enumerate(sets):
        ax = fig.add_subplot(gs[0, j])
        p = pts[sim]
        for sink, col, mk, lab in ((False, BLUE, "o", "tipping"), (True, VERM, "^", "sinking")):
            q = p[p[:, 2] == sink] if len(p) else p
            ax.scatter(q[:, 0], q[:, 1], s=13, color=col, marker=mk, alpha=0.55, lw=0, label=f"{lab}: {len(q)}")
        ax.axvline(46, color=INK2, lw=0.8, ls="--")
        ax.set_xlim(0, 90); ax.set_ylim(0, ymax)
        ax.set_xlabel("body tilt at the fall moment [deg]")
        if j == 0:
            ax.set_ylabel("trunk height at the fall moment [m]")
        ax.set_title(f"{sim} (flat + rough ground)", loc="left")
        ax.legend(loc="upper right", fontsize=8.5, handletextpad=0.2, markerscale=1.4)
        tidy(ax, grid="both"); letter(ax, "ab"[j])
    ax = fig.add_subplot(gs[0, 2])
    names = ["push", "slip", "weak motor", "delay", "payload", "2+ causes"]
    y = np.arange(len(names))
    for k, (sim, alpha, hatch) in enumerate((("Isaac", 0.45, "////"), ("MuJoCo", 1.0, None))):
        v = [share[sim][g][0] for g in single + ["mix"]]
        ax.barh(y + (k - 0.5) * 0.38, v, height=0.34, color=VERM, alpha=alpha, hatch=hatch, ec="white", lw=0.6, label=sim)
        for yy, vv in zip(y + (k - 0.5) * 0.38, v):
            if np.isfinite(vv):
                ax.text(vv + 1.2, yy, f"{vv:.0f} %", va="center", fontsize=7.8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, 105); ax.set_xlabel("share of falls that are SINKING falls [%]  (all terrains)")
    ax.set_title("Which causes give sinking falls?", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    tidy(ax, grid="x"); letter(ax, "c")
    fig.suptitle("Two ways to fall: tipping over vs legs giving way (sinking)", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.06)
    fig.text(0.01, 0.995, "tipping = body tilted past 46 deg first;  sinking = trunk touched the ground first (dashed line = 46 deg)", fontsize=9, color=INK2, ha="left", va="bottom")
    save(fig, "fig17_fall_types")


# =============================================================================== 4  sim-to-sim summary
def fig_sim2sim(a):
    mj = json.load(open(os.path.join(R, "stats_mujoco.json")))["groups"]
    ip = os.path.join(R, "stats_test.json")
    isa = json.load(open(ip))["groups"] if os.path.exists(ip) else {}
    order = ["LSTM", "LSTM21 robot", "TCN", "MLP", "LogReg", "Tilt rule"]
    order = [g for g in order if g in mj]
    label = {"LSTM": "LSTM (33 inputs)", "LSTM21 robot": "LSTM (21, robot only)"}

    def runs_metric(runs, tag, h):
        vals = []
        for r in runs:
            p = os.path.join(R, r, f"metrics_{tag}.json")
            if os.path.exists(p):
                for row in json.load(open(p)).get("by_lead_time", []):
                    if abs(float(row["h"]) - h) < 1e-6:
                        vals.append(float(row["auroc"]))
        return float(np.mean(vals)) if vals else np.nan

    def get(src, g, k):
        d = src.get(g, {}).get(k)
        if d is None:
            return np.nan, None
        return float(d["mean"]), d.get("ci95")

    fig = plt.figure(figsize=(15.5, 5.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.78)
    panels = [("AUROC 1 s", "AUROC: fall within 1 s?", 1.0), ("AUROC 3 s", "AUROC: fall within 3 s?", 3.0), ("C-index", "C-index (ranking of fall times)", None)]
    y = np.arange(len(order))
    for j, (k, title, h) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        for i, g in enumerate(order):
            vi, ci_i = get(isa, g, k)
            if not np.isfinite(vi) and h is not None and g == "LSTM21 robot":
                vi = runs_metric([f"deploy/lstm21_s{s}" for s in range(5)], "test", h)
            vm, ci_m = get(mj, g, k)
            if np.isfinite(vi) and np.isfinite(vm):
                ax.plot([vi, vm], [i, i], color="#c9c9c9", lw=2.2, zorder=1)
            for v, ci, col, mk in ((vi, ci_i, BLUE, "o"), (vm, ci_m, ORANGE, "s")):
                if np.isfinite(v):
                    if ci:
                        ax.plot(ci, [i, i], color=col, lw=1.2, zorder=2)
                    ax.scatter([v], [i], color=col, marker=mk, s=42, zorder=3, ec="white", lw=0.8)
            if np.isfinite(vm):
                ax.text(1.03, i, f"{vm:.3f}", transform=ax.get_yaxis_transform(), fontsize=7.8, va="center", ha="left", color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([label.get(g, g) for g in order] if j == 0 else [])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10)
        tidy(ax, grid="x"); letter(ax, "abc"[j])
    ax.figure.text(0.01, -0.02, "lines = bootstrap 95 % confidence intervals (where saved); number = MuJoCo value; no Isaac C-index was saved for the 21-input LSTM",
                   fontsize=8, color=INK2)

    ax = fig.add_subplot(gs[0, 3])
    LSTM = ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)]

    def by_cause(tag):
        acc = {}
        for r in LSTM:
            p = os.path.join(R, r, f"metrics_{tag}.json")
            if not os.path.exists(p):
                continue
            for row in json.load(open(p))["two_level"]["by_cause"]:
                acc.setdefault(row["group"], []).append(float(row.get("imm_warned_%", np.nan)))
        return {g: float(np.nanmean(v)) for g, v in acc.items()}
    I, M = by_cause("test"), by_cause("mujoco")
    groups = [g for g in ["push", "slip", "delay", "weak_motor", "payload", "mix of 2", "mix of 3", "mix of 4", "mix of 5"] if g in I or g in M]
    yy = np.arange(len(groups))
    for k, (src, col, lab) in enumerate(((I, BLUE, "Isaac"), (M, ORANGE, "MuJoCo"))):
        v = [src.get(g, np.nan) for g in groups]
        ax.barh(yy + (k - 0.5) * 0.38, v, height=0.34, color=col, label=lab)
        for y0, v0 in zip(yy + (k - 0.5) * 0.38, v):
            if np.isfinite(v0):
                ax.text(v0 + 1, y0, f"{v0:.0f}", fontsize=7.4, va="center", color=INK)
    ax.set_yticks(yy); ax.set_yticklabels([g.replace("_", " ") for g in groups]); ax.invert_yaxis()
    ax.set_xlim(0, 112); ax.set_xlabel("falls warned by the IMMINENT alarm [%]")
    ax.set_title("Imminent alarm by cause (LSTM)", loc="left", fontsize=10)
    tidy(ax, grid="x"); letter(ax, "d")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="", ms=7, label="Isaac (locked test)"),
                        Line2D([], [], color=ORANGE, marker="s", ls="", ms=7, label="MuJoCo (zero-shot)")],
               loc="upper right", bbox_to_anchor=(0.99, 1.06), ncol=2, fontsize=9.5)
    fig.suptitle("Sim-to-sim: Isaac -> MuJoCo, same models and thresholds, no retraining", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.04)
    save(fig, "fig18_sim2sim_summary")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="1,2,3,4")
    ap.add_argument("--model", default="lstm21")
    ap.add_argument("--episode", type=int, default=None, help="MuJoCo episode index for figure 2")
    ap.add_argument("--n_types", type=int, default=700, help="falls read per simulator for the figure 3 scatter")
    a = ap.parse_args()
    todo = {"1": ("method overview", fig_method), "2": ("anatomy of one prediction", fig_anatomy),
            "3": ("fall types", fig_fall_types), "4": ("sim-to-sim summary", fig_sim2sim)}
    for k in [x.strip() for x in a.only.split(",")]:
        name, fn = todo[k]
        print(f"figure {k}: {name}")
        try:
            fn(a)
        except Exception:
            print(f"  FAILED figure {k} - please paste this error:")
            traceback.print_exc()
