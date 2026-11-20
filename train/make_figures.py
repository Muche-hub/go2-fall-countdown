"""make_figures.py - paper figures (PDF for the paper + PNG to look at), all from FINAL, FIXED models.

    python train/make_figures.py

Writes ~/go2_fall_countdown/paper/figures/v1/:
  fig1_lead_time        AUROC and AP vs lead time, LSTM vs logistic regression (locked test, mean +- SD, 5 seeds)
  fig2_calibration      reliability diagrams at 1 s and 3 s (locked test, seed 0)
  fig3_countdown        predicted countdown vs true time to fall, and share called 'safe' (locked test, seed 0)
  fig4_alarms           (a) imminent-level trade-off (validation curve, chosen point, test result)
                        (b) warning-time distribution for caution and imminent (locked test, seed 0)
  fig5_robustness       AUROC vs sensor noise for noise-trained LSTM, clean-trained LSTM, logistic regression
  fig6_examples         example timelines (locked test, LSTM seed 0); episodes picked by a fixed rule
  fig7_subgroups        AUROC at 1 s by cause, terrain and onset (locked test, mean +- SD, 5 seeds)
  figS1_window          input-window length (validation, seed 0)
  table_main.tex        main results table (LaTeX), from final_test.csv
Nothing here changes a model, a threshold or a rule: it only re-reads saved results and re-runs
the saved models on the locked set for the plots that need every step.
"""
import csv
import json
import os
import sys

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402

ROOT = os.path.expanduser("~/go2_fall_countdown")
RES = f"{ROOT}/results"
OUT = f"{ROOT}/paper/figures/v1"
TEST_CACHE, TEST_LABELS = f"{ROOT}/data/locked_cache", "locked_labels"

LSTM_RUNS = ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)]
LR_RUNS = ["tune/logreg"] + [f"seeds/logreg_s{s}" for s in range(1, 5)]
LSTM0, LR0, LSTM_CLEAN = LSTM_RUNS[0], LR_RUNS[0], "tune/h64_d03_wd1e-3"

# colours: validated categorical slots (colour-blind safe as a set of three on white);
# every series also gets its own marker / line style and a direct label, so colour is never alone
C_LSTM, C_LR, C_CLEAN = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
NAME_LSTM, NAME_LR = "LSTM", "Logistic regression"

SINGLE_W, DOUBLE_W = 3.5, 7.16          # inches: one column / two columns


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    print(f"  saved {name}.pdf / .png")


def panel_label(ax, s):
    ax.set_title(s, loc="left", fontsize=9, fontweight="bold", color=INK)


def fit_ylim(ax, values, pad=0.015, step=0.02, top=1.0, bottom=0.0):
    v = np.asarray([x for x in np.ravel(values) if np.isfinite(x)])
    if len(v):
        lo = max(bottom, np.floor((v.min() - pad) / step) * step)
        hi = min(top, np.ceil((v.max() + pad) / step) * step)
        ax.set_ylim(lo, hi)


def load(run, tag):
    p = os.path.join(RES, run, f"metrics_{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def lead_array(ms, key, table="by_lead_time"):
    hs = [r["h"] for r in ms[0][table]]
    return np.array(hs), np.array([[r[key] for r in m[table]] for m in ms])


# ---------------- per-step predictions of a saved model (needed for figs 3, 4b, 6) ----------------
_PRED = {}


def predictions(run, cache_path=TEST_CACHE, labels=TEST_LABELS, split="test"):
    key = (run, cache_path, split)
    if key in _PRED:
        return _PRED[key]
    import argparse
    import torch
    from data import Cache, WindowBatcher, select_signals, standardize, window_ends
    from models import build_model
    rd = os.path.join(RES, run)
    cfg = json.load(open(os.path.join(rd, "config.json")))
    ck = torch.load(os.path.join(rd, "best.pt"), map_location="cpu", weights_only=False)
    cache = Cache(cache_path, labels)
    select_signals(cache, cfg.get("signals", "all"))
    model = build_model(cfg["model"], len(cache.signals), cache.n_box, argparse.Namespace(**cfg))
    model.load_state_dict(ck["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    Z, _ = standardize(cache.X, np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32))
    b = WindowBatcher(Z, cache.Y, cfg["win"], dev, dev)
    eps = cache.episodes(split)
    ends, owner = window_ends(cache, eps, cfg["win"], stride=1, first=cfg.get("score_from_step", 0))
    D = ev.predict(model, b, ends)
    op = json.load(open(os.path.join(rd, "operating.json")))
    del b
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    out = {"D": D, "C": ev.fall_chance(D), "Y": cache.Y[ends], "ends": ends, "owner": owner,
           "t": (ends - cache.ep_start[owner]) * cache.dt, "meta": cache.meta, "eps": eps,
           "box": cache.box, "op": op}
    _PRED[key] = out
    return out


# ---------------- figures ----------------

def fig1(plt):
    L = [load(r, "test") for r in LSTM_RUNS]; R = [load(r, "test") for r in LR_RUNS]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.5))
    for ax, key, title, lab in ((axs[0], "auroc", "AUROC", "a"), (axs[1], "ap", "Average precision", "b")):
        allv = []
        for ms, col, mk, name in ((L, C_LSTM, "o", NAME_LSTM), (R, C_LR, "s", NAME_LR)):
            for table, ls, alpha in (("by_lead_time", "-", 1.0), ("by_lead_time_after_cause", "--", 0.9)):
                h, v = lead_array(ms, key, table)
                mu, sd = v.mean(0), v.std(0, ddof=1)
                allv += list(mu - sd) + list(mu + sd)
                ax.fill_between(h, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
                ax.plot(h, mu, ls=ls, marker=mk if ls == "-" else None, color=col, alpha=alpha,
                        label=f"{name}" + ("" if ls == "-" else " (after cause onset)"))
        if key == "ap":
            h, ps = lead_array(L, "pos_share")
            ax.plot(h, ps[0], ":", color=INK2, lw=1, label="Chance level")
            fit_ylim(ax, allv + [0.0], step=0.1)
        else:
            fit_ylim(ax, allv, step=0.05)
        ax.set(xlabel="Lead time h [s]", ylabel=title, title=f"Fall within h: {title}")
        ax.set_xticks([0.5, 1, 1.5, 2, 2.5, 3])
        panel_label(ax, lab)
    hd, lb = axs[1].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=2.5, rect=(0, 0.13, 1, 1))
    save(fig, "fig1_lead_time")


def fig2(plt):
    L, R = load(LSTM0, "test"), load(LR0, "test")
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE_W * 0.72, 2.75))
    for ax, k, lab in ((axs[0], "1s", "a"), (axs[1], "3s", "b")):
        ax.plot([0, 1], [0, 1], ":", color=INK2, lw=1)
        for m, col, mk, name in ((L, C_LSTM, "o", NAME_LSTM), (R, C_LR, "s", NAME_LR)):
            b = [x for x in m["calibration"][k]["bins"] if x["n"] >= 200]
            ax.plot([x["pred"] for x in b], [x["observed"] for x in b], marker=mk, color=col)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability", ylabel="Observed frequency",
               title=f"Fall within {k[:-1]} s")
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=6.5, handlelength=0, handletextpad=0,
                  labels=[f"ECE: LSTM {L['calibration'][k]['ece']:.3f}, LR {R['calibration'][k]['ece']:.3f}"],
                  handles=[plt.Line2D([], [], ls="none")])
        panel_label(ax, lab)
    hd = [plt.Line2D([], [], color=INK2, ls=":", lw=1), plt.Line2D([], [], color=C_LSTM, marker="o"),
          plt.Line2D([], [], color=C_LR, marker="s")]
    fig.legend(hd, ["Perfect calibration", NAME_LSTM, NAME_LR], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=2, rect=(0, 0.08, 1, 1))
    save(fig, "fig2_calibration")


def fig3(plt):
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.6))
    for run, col, mk, name in ((LSTM0, C_LSTM, "o", NAME_LSTM), (LR0, C_LR, "s", NAME_LR)):
        P = predictions(run)
        H = P["C"].shape[1] * P["box"]
        ft = np.array([m["fall_time"] if m["fell"] else np.nan for m in P["meta"]])[P["owner"]]
        tau = ft - P["t"]
        pred = ev.countdown_from_chance(P["C"], P["box"])
        inside = np.isfinite(tau) & (tau > 0) & (tau <= H)
        edges = np.arange(0, H + 1e-9, 0.2)
        mid, med, q1, q3, safe = [], [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = inside & (tau > lo) & (tau <= hi)
            p = pred[s]
            fin = np.isfinite(p)
            mid.append((lo + hi) / 2); safe.append(100 * (1 - fin.mean()))
            if fin.sum() >= 30:
                med.append(np.median(p[fin])); q1.append(np.percentile(p[fin], 25)); q3.append(np.percentile(p[fin], 75))
            else:
                med.append(np.nan); q1.append(np.nan); q3.append(np.nan)
        axs[0].fill_between(mid, q1, q3, color=col, alpha=0.18, lw=0)
        axs[0].plot(mid, med, marker=mk, ms=3, color=col, label=f"{name} (a: median and IQR)")
        axs[1].plot(mid, safe, marker=mk, ms=3, color=col)
    axs[0].plot([0, 3], [0, 3], ":", color=INK2, lw=1, label="Perfect")
    axs[0].set(xlim=(0, 3), ylim=(0, 3), xlabel="True time to fall [s]", ylabel="Predicted countdown [s]",
               title="Predicted countdown")
    hd, lb = axs[0].get_legend_handles_labels()
    axs[1].set(xlim=(0, 3), ylim=(0, 100), xlabel="True time to fall [s]", ylabel="Steps called 'safe' [%]",
               title="Not yet predicted (P < 0.5)")
    panel_label(axs[0], "a"); panel_label(axs[1], "b")
    fig.legend(hd, lb, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=2.5, rect=(0, 0.09, 1, 1))
    save(fig, "fig3_countdown")


def fig4(plt):
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.5))
    ax = axs[0]
    for run, col, mk, name in ((LSTM0, C_LSTM, "o", NAME_LSTM), (LR0, C_LR, "s", NAME_LR)):
        v, t = load(run, "val")["two_level"], load(run, "test")["two_level"]
        cu = v["imminent_curve"]
        ax.plot([p["survivors_alarmed_%"] for p in cu], [p["fallers_warned_%"] for p in cu], color=col, lw=1.3,
                label=f"{name} (validation, all thresholds)")
        ax.plot(t["imminent"]["survivors_alarmed_%"], t["imminent"]["fallers_warned_%"], marker=mk, ms=6,
                color=col, mec="white", mew=0.8, ls="none", label=f"{name}, chosen threshold (test)")
    bud = load(LSTM0, "val")["two_level"]["budgets"]["survivors_max_%"]
    ax.axvline(bud, color=INK2, ls="--", lw=0.8)
    ax.text(bud + 1.5, 8, f"survivor budget ({bud:g}%)", fontsize=6.5, color=INK2, ha="left", va="center")
    ax.set(xlim=(0, 100), ylim=(0, 102), xlabel="Faulty survivors with an imminent alarm [%]",
           ylabel="Falls warned [%]", title="Imminent level: trade-off")
    hd_a, lb_a = ax.get_legend_handles_labels()
    panel_label(ax, "a")

    ax = axs[1]
    P = predictions(LSTM0)
    k1 = int(round(ev.IMM_H / P["box"]))
    danger = ev.danger_rows(P["t"], P["owner"], P["meta"], P["C"].shape[1] * P["box"])
    for lvl, c, thr, ls in (("caution", P["C"][:, -1], P["op"]["threshold"], "-"),
                            ("imminent", P["C"][:, k1 - 1], P["op"]["imminent_threshold"], "--")):
        a = ev.hysteresis_alarm(c, P["owner"], thr, ev.HYST * thr, ev.HOLD)
        _, rows = ev.level_summary(a, c, P["t"], P["owner"], P["meta"], P["eps"], danger)
        w = np.array([rows[e]["warning_s"] for e in P["eps"] if P["meta"][e]["fell"]])
        w = np.where(np.isfinite(w), w, -1.0)
        xs = np.linspace(0, 3, 301)
        ax.plot(xs, [100 * np.mean(w >= x) for x in xs], ls=ls, color=C_LSTM,
                label=f"{lvl.capitalize()} (median {np.median(w[w >= 0]):.2f} s)")
    ax.set(xlim=(0, 3), ylim=(0, 102), xlabel="Warning time before the fall, at least [s]",
           ylabel="Falls warned [%]", title=f"Warning time ({NAME_LSTM})")
    ax.legend(loc="upper right")
    panel_label(ax, "b")
    fig.legend(hd_a, lb_a, loc="lower center", ncol=2, bbox_to_anchor=(0.27, -0.03), fontsize=6.5)
    fig.tight_layout(w_pad=2.5, rect=(0, 0.14, 1, 1))
    save(fig, "fig4_alarms")


def ensure_clean_test():
    """The clean-trained LSTM was only scored on noisy test data; score it on clean test data too."""
    if load(LSTM_CLEAN, "test") is None and os.path.exists(os.path.join(RES, LSTM_CLEAN, "best.pt")):
        print("  scoring the clean-trained LSTM on the clean locked set (for fig 5) ...")
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate_run(os.path.join(RES, LSTM_CLEAN), TEST_CACHE, "test", labels=TEST_LABELS)


def fig5(plt):
    ensure_clean_test()
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE_W * 0.8, 2.35), sharey=False)
    series = ((LSTM0, C_LSTM, "o", "-", "LSTM, noise-trained"), (LSTM_CLEAN, C_CLEAN, "^", "--", "LSTM, clean-trained"),
              (LR0, C_LR, "s", "-.", NAME_LR))
    for ax, h, lab in ((axs[0], 1.0, "a"), (axs[1], 3.0, "b")):
        allv, ends = [], []
        for run, col, mk, ls, name in series:
            ys = []
            for tag in ("test", "test_noise1", "test_noise2"):
                m = load(run, tag)
                ys.append(np.nan if m is None else [r["auroc"] for r in m["by_lead_time"] if abs(r["h"] - h) < 1e-9][0])
            allv += ys
            ax.plot([0, 1, 2], ys, ls=ls, marker=mk, color=col, label=name)
            ends.append((ys[-1], col))
        ax.set(xticks=[0, 1, 2], xticklabels=["none", "x1", "x2"], xlim=(-0.15, 2.45),
               xlabel="Sensor noise at test time", ylabel="AUROC", title=f"Fall within {h:g} s")
        fit_ylim(ax, allv, step=0.02)
        lo, hi = ax.get_ylim()
        gap = 0.06 * (hi - lo)                      # keep end labels apart
        placed = []
        for y, col in sorted([e for e in ends if np.isfinite(e[0])], key=lambda e: e[0]):
            yl = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
            placed.append(yl)
            ax.annotate(f"{y:.3f}", (2, y), xytext=(2.12, yl), textcoords="data", fontsize=6.5, color=INK2,
                        va="center", annotation_clip=False)
        panel_label(ax, lab)
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=6.8)
    fig.tight_layout(w_pad=2.5, rect=(0, 0.1, 1, 1))
    save(fig, "fig5_robustness")


def pick_examples(P):
    """Fixed rule (no cherry-picking): within each category, the episode whose caution warning time
    (fallers) or peak 3 s chance (others) is the median of that category."""
    C3 = P["C"][:, -1]
    thr = P["op"]["threshold"]
    a = ev.hysteresis_alarm(C3, P["owner"], thr, ev.HYST * thr, ev.HOLD)
    danger = ev.danger_rows(P["t"], P["owner"], P["meta"], P["C"].shape[1] * P["box"])
    _, rows = ev.level_summary(a, C3, P["t"], P["owner"], P["meta"], P["eps"], danger)
    peak = np.full(len(P["meta"]), np.nan)
    np.fmax.at(peak, P["owner"], C3)
    meta, eps = P["meta"], P["eps"]

    def median_of(es, val):
        es = [e for e in es if np.isfinite(val(e))]
        if not es:
            return None
        v = np.array([val(e) for e in es])
        return es[int(np.argsort(v)[len(v) // 2])]
    cats = [("Gradual onset, fell", [e for e in eps if meta[e]["fell"] and meta[e]["onset_type"] == "gradual"],
             lambda e: rows[e]["warning_s"]),
            ("Sudden onset, fell", [e for e in eps if meta[e]["fell"] and meta[e]["onset_type"] == "sudden"],
             lambda e: rows[e]["warning_s"]),
            ("Fault, survived", [e for e in eps if meta[e]["n_causes"] > 0 and not meta[e]["fell"]], lambda e: peak[e]),
            ("Healthy", [e for e in eps if meta[e]["n_causes"] == 0], lambda e: peak[e])]
    return [(name, median_of(es, f)) for name, es, f in cats]


def nice_group(g):
    return {"push": "push", "slip": "slip", "weak_motor": "weak motor", "delay": "delay", "payload": "payload"}.get(
        g, g.replace("+", " + ").replace("weak_motor", "weak motor"))


def fig6(plt):
    P = predictions(LSTM0)
    k1 = int(round(ev.IMM_H / P["box"]))
    ex = pick_examples(P)
    fig, axs = plt.subplots(2, 2, figsize=(DOUBLE_W, 4.0), sharey=True)
    for ax, (name, e), lab in zip(axs.flat, ex, "abcd"):
        if e is None:
            ax.set_visible(False); continue
        m = P["meta"][e]
        s = P["owner"] == e
        t = P["t"][s]
        x0 = max(t[0], (m["fall_time"] if m["fell"] else t[-1]) - 8)
        if m["n_causes"] > 0:
            ax.axvspan(m["first_cause_time"], t[-1] + 0.02, color=GRID, alpha=0.7, lw=0, label="Fault active")
        ax.plot(t, P["C"][s, -1], color=C_LSTM, lw=1.1, label="P(fall within 3 s)")
        ax.plot(t, P["C"][s, k1 - 1], color=INK, lw=0.9, ls="--", label="P(fall within 1 s)")
        ax.axhline(P["op"]["threshold"], color=C_LSTM, lw=0.7, ls=":", label="Caution threshold")
        ax.axhline(P["op"]["imminent_threshold"], color=INK, lw=0.7, ls=":", label="Imminent threshold")
        if m["fell"]:
            ax.axvline(m["fall_time"], color="#d03b3b", lw=1.3, label="Fall")
        ax.set(ylim=(0, 1.0), xlim=(x0, t[-1] + 0.05), xlabel="Time [s]",
               title=f"{name}\n(" + (f"{nice_group(m['group'])}, " if m["n_causes"] > 0 else "") +
               f"{m['terrain'].replace('_', ' ')})")
        if lab in "ac":
            ax.set_ylabel("Probability")
        panel_label(ax, lab)
    hd, lb = [], []
    for ax in axs.flat:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            if l_ not in lb:
                hd.append(h_); lb.append(l_)
    fig.legend(hd, lb, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01), fontsize=6.5)
    fig.tight_layout(h_pad=1.2, w_pad=1.5, rect=(0, 0.06, 1, 1))
    save(fig, "fig6_examples")


def fig7(plt):
    L = [load(r, "test") for r in LSTM_RUNS]; R = [load(r, "test") for r in LR_RUNS]
    order = {"by_cause": ["push", "slip", "weak_motor", "delay", "payload", "mix of 2", "mix of 3", "mix of 5"],
             "by_terrain": ["flat", "rough", "slope_up", "slope_down", "stairs_up", "stairs_down"],
             "by_onset": ["gradual", "sudden"]}
    names = {"mix of 2": "2 causes", "mix of 3": "3 causes", "mix of 5": "all 5 causes", "weak_motor": "weak motor"}
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE_W, 2.8), gridspec_kw={"width_ratios": [8, 6, 2.6]}, sharey=False)
    every = []
    for ax, key, title, lab in ((axs[0], "by_cause", "By cause", "a"), (axs[1], "by_terrain", "By terrain", "b"),
                                (axs[2], "by_onset", "By onset", "c")):
        groups = order[key]
        x = np.arange(len(groups))
        allv = []
        for ms, col, mk, dx, name in ((L, C_LSTM, "o", -0.12, NAME_LSTM), (R, C_LR, "s", 0.12, NAME_LR)):
            v = np.array([[next((r["auroc_1s"] for r in m[key] if r["group"] == g), np.nan) for g in groups] for m in ms])
            mu, sd = np.nanmean(v, 0), np.nanstd(v, 0, ddof=1)
            allv += list(mu - sd) + list(mu + sd)
            every += list(mu - sd) + list(mu + sd)
            ax.errorbar(x + dx, mu, yerr=sd, fmt=mk, color=col, ms=4,
                        elinewidth=0.8, capsize=1.5, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels([names.get(g, g.replace("_", " ")) for g in groups], rotation=35, ha="right")
        ax.set(title=title)
        ax.set_ylim(0.65, 1.0)
        ax.grid(axis="x", visible=False)
        panel_label(ax, lab)
    for a in axs:
        fit_ylim(a, every, step=0.05)
    axs[0].set_ylabel("AUROC, fall within 1 s")
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.07, 1, 1))
    save(fig, "fig7_subgroups")


def figS1(plt):
    wins = [25, 50, 100, 200]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE_W * 0.72, 2.3))
    for ax, h, lab in ((axs[0], 1.0, "a"), (axs[1], 3.0, "b")):
        for pre, col, mk, name in (("lstm", C_LSTM, "o", NAME_LSTM), ("logreg", C_LR, "s", NAME_LR)):
            ys = []
            for w in wins:
                m = load(f"window/{pre}_w{w}", "val")
                ys.append(np.nan if m is None else [r["auroc"] for r in m["by_lead_time"] if abs(r["h"] - h) < 1e-9][0])
            ax.plot([w * 0.02 for w in wins], ys, marker=mk, color=col, label=name)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set(xticks=[0.5, 1, 2, 4], xlabel="Input window [s]", ylabel="AUROC", title=f"Fall within {h:g} s")
        ax.set_xticklabels(["0.5", "1", "2", "4"])
        ax.axvline(2, color=INK2, ls=":", lw=0.8)
        panel_label(ax, lab)
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=2, rect=(0, 0.1, 1, 1))
    save(fig, "figS1_window")


def latex_table():
    p = os.path.join(RES, "final_test.csv")
    if not os.path.exists(p):
        return
    rows = list(csv.DictReader(open(p)))
    keep = ["AUROC 0.5 s", "AUROC 1 s", "AUROC 2 s", "AUROC 3 s", "AP 1 s", "AP 3 s",
            "AUROC 3 s (after cause)", "ECE 1 s", "ECE 3 s", "countdown MAE [s]",
            "Caution: fallers warned [%]", "Caution: warned >= 1 s [%]", "Caution: median warning [s]",
            "Caution: healthy runs alarmed [%]", "Caution: faulty survivors alarmed [%]",
            "Imminent: fallers warned [%]", "Imminent: warned >= 0.5 s [%]", "Imminent: median warning [s]",
            "Imminent: healthy runs alarmed [%]", "Imminent: faulty survivors alarmed [%]"]
    by = {r["metric"]: r for r in rows}
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Results on the locked test set (2{,}816 episodes), mean $\pm$ SD over five training seeds. "
             r"All thresholds were fixed on the validation split.}", r"\label{tab:main}", r"\small",
             r"\begin{tabular}{lcc}", r"\toprule", r"Metric & LSTM & Logistic regression \\", r"\midrule"]
    for k in keep:
        if k in by:
            n = (k.replace("(after cause)", "(after fault onset)").replace("countdown", "Countdown")
                 .replace("%", r"\%").replace(">=", r"$\geq$"))

            def cell(txt, pct=("%" in k)):
                try:
                    mu, sd = [float(x) for x in txt.split("±")]
                except ValueError:
                    return txt
                return (f"{mu:.1f} $\\pm$ {sd:.1f}" if pct else f"{mu:.3f} $\\pm$ {sd:.3f}")
            a, b = cell(by[k]["LSTM"]), cell(by[k]["LogReg"])
            lines.append(f"{n} & {a} & {b} \\\\")
            if k in ("AUROC 3 s (after cause)", "countdown MAE [s]", "Caution: faulty survivors alarmed [%]"):
                lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "table_main.tex"), "w").write("\n".join(lines) + "\n")
    print("  saved table_main.tex")


def main():
    plt = setup()
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, figS1):
        print(f.__name__)
        try:
            f(plt)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print(f"  {f.__name__} FAILED: {ex}")
        plt.close("all")
    latex_table()
    print(f"\nall figures in {OUT}")


if __name__ == "__main__":
    main()
