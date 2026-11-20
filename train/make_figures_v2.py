"""make_figures_v2.py - second set of paper figures (steps 2-6). Writes to paper/figures/v2/ and never
touches the first set in paper/figures/v1/.

    python train/make_figures_v2.py

  fig1v2_lead_time     AUROC and AP vs lead time, all five models (locked test, mean +- SD, 5 seeds)
  fig8_mismatch        (a) trained clean vs trained noisy, each tested clean and noisy (dumbbells)
                       (b) noise sweep: AUROC 3 s vs test noise level 0 ... 2   [computed here, ~20 min, cached]
  fig9_sensors         sensor ablation (LSTM)
  fig10_unseen         leave-one-cause / terrain-out: unseen vs seen
  fig11_corruption     drop in AUROC under realistic sensor problems (heat map)
  fig12_importance     which sensor groups matter, overall and per cause (heat map, LSTM)
  table_main_v2.tex    main results table, all five models
Colour = model family (blue: sequence models, orange: summary-feature models, green: physics rule);
line style / marker = the model within the family; every series is also labelled.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures as mf  # noqa: E402

mf.OUT = os.path.join(mf.ROOT, "paper", "figures", "v2")
RES = mf.RES
BLUE, ORANGE, GREEN, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", mf.INK, mf.INK2, mf.GRID
STYLE = {   # name: (runs, colour, line style, marker)
    "LSTM": (mf.LSTM_RUNS, BLUE, "-", "o"),
    "TCN": ([f"baselines/tcn_s{s}" for s in range(5)], BLUE, "--", "^"),
    "MLP": ([f"baselines/mlp_s{s}" for s in range(5)], ORANGE, "-", "D"),
    "Logistic regression": (mf.LR_RUNS, ORANGE, "--", "s"),
    "Tilt rule": ([f"baselines/tilt_s{s}" for s in range(5)], GREEN, ":", "v"),
}
SEQ_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue", SEQ_RAMP)


def jload(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig1v2(plt):
    fig, axs = plt.subplots(1, 2, figsize=(mf.DOUBLE_W, 2.6))
    for ax, key, title, lab in ((axs[0], "auroc", "AUROC", "a"), (axs[1], "ap", "Average precision", "b")):
        allv = []
        for name, (runs, col, ls, mk) in STYLE.items():
            ms = [m for m in (mf.load(r, "test") for r in runs) if m]
            if not ms:
                continue
            h, v = mf.lead_array(ms, key)
            mu, sd = v.mean(0), v.std(0, ddof=1) if len(ms) > 1 else np.zeros(v.shape[1])
            allv += list(mu - sd) + list(mu + sd)
            ax.fill_between(h, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
            ax.plot(h, mu, ls=ls, marker=mk, ms=3.5, color=col, label=name)
        if key == "ap":
            ms = [m for m in (mf.load(r, "test") for r in mf.LSTM_RUNS) if m]
            h, ps = mf.lead_array(ms, "pos_share")
            ax.plot(h, ps[0], ":", color=INK2, lw=1, label="Chance level")
            mf.fit_ylim(ax, allv + [0.0], step=0.1)
        else:
            mf.fit_ylim(ax, allv, step=0.05)
        ax.set(xlabel="Lead time h [s]", ylabel=title, title=f"Fall within h: {title}", xticks=[0.5, 1, 1.5, 2, 2.5, 3])
        mf.panel_label(ax, lab)
    hd, lb = axs[1].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=2.5, rect=(0, 0.08, 1, 1))
    mf.save(fig, "fig1v2_lead_time")


# ---------------- noise sweep (needs the models; cached) ----------------
SWEEP_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0]
SWEEP_MODELS = {   # label: (runs, colour, line style, marker)
    "LSTM, trained noisy": (mf.LSTM_RUNS, BLUE, "-", "o"),
    "TCN, trained noisy": ([f"baselines/tcn_s{s}" for s in range(5)], BLUE, "--", "^"),
    "LSTM, trained clean": (["tune/h64_d03_wd1e-3"] + [f"fair/lstm_clean_s{s}" for s in range(1, 5)], BLUE, ":", "o"),
    "MLP, trained noisy": ([f"baselines/mlp_s{s}" for s in range(5)], ORANGE, "-", "D"),
    "MLP, trained clean": ([f"fair/mlp_clean_s{s}" for s in range(5)], ORANGE, ":", "D"),
    "Logistic regression": (mf.LR_RUNS, ORANGE, "--", "s"),
}


def noise_sweep():
    path = os.path.join(RES, "noise_sweep_test.json")
    done = json.load(open(path)) if os.path.exists(path) else {}
    import stats as st
    changed = False
    for label, (runs, *_ ) in SWEEP_MODELS.items():
        for lvl in SWEEP_LEVELS:
            key = f"{label}|{lvl:g}"
            if key in done:
                continue
            st.CORRUPT = None if lvl == 0 else f"noise={lvl:g}"
            v1, v3 = [], []
            for r in runs:
                if not os.path.exists(os.path.join(RES, r, "best.pt")):
                    continue
                p = st.predict_cached(r)
                sc = st.scores(p["C"], st.horizon_masks(p["Y"]), np.arange(len(p["owner"])))
                v1.append(sc["AUROC 1 s"]); v3.append(sc["AUROC 3 s"])
            done[key] = {"1s": v1, "3s": v3}
            changed = True
            print(f"  noise sweep: {label}, noise x{lvl:g}  ({len(v3)} runs)")
            json.dump(done, open(path, "w"), indent=1)
    st.CORRUPT = None
    return done


def fig8(plt):
    mm = jload("mismatch_test.json")
    if mm is None:
        print("  (mismatch_test.json missing: run train/mismatch.py first)"); return
    sweep = noise_sweep()
    fig, axs = plt.subplots(1, 2, figsize=(mf.DOUBLE_W, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    models = ["LSTM", "TCN", "MLP", "LogReg", "Tilt rule"]
    cols = {"LSTM": BLUE, "TCN": BLUE, "MLP": ORANGE, "LogReg": ORANGE, "Tilt rule": GREEN}
    mks = {"LSTM": "o", "TCN": "^", "MLP": "D", "LogReg": "s", "Tilt rule": "v"}
    x = 0
    ticks, labels = [], []
    for m in models:
        for tr, dx in (("clean", -0.17), ("noisy", 0.17)):
            a = mm[m][f"train {tr} / test clean"]["3s"][0]
            b = mm[m][f"train {tr} / test noise x1"]["3s"][0]
            xx = x + dx
            ax.plot([xx, xx], [a, b], color=cols[m], lw=1.2, alpha=0.8)
            ax.plot(xx, a, marker=mks[m], color=cols[m], ms=5, ls="none")
            ax.plot(xx, b, marker=mks[m], mfc="white", mec=cols[m], mew=1.2, ms=5, ls="none")
            ax.text(xx, min(a, b) - 0.006, "C" if tr == "clean" else "N", ha="center", va="top", fontsize=6, color=INK2)
        ticks.append(x); labels.append(m if m != "LogReg" else "LogReg")
        x += 1
    ax.set_xticks(ticks); ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="AUROC, fall within 3 s", title="Trained clean (C) or noisy (N)")
    ax.plot([], [], marker="o", color=INK2, ls="none", label="tested clean")
    ax.plot([], [], marker="o", mfc="white", mec=INK2, ls="none", label="tested with noise x1")
    ax.legend(loc="lower left", fontsize=6.5)
    vals = [mm[m][k]["3s"][0] for m in models for k in mm[m]]
    mf.fit_ylim(ax, vals, step=0.02, pad=0.02)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.01, hi)
    mf.panel_label(ax, "a")

    ax = axs[1]
    allv = []
    for label, (runs, col, ls, mk) in SWEEP_MODELS.items():
        ys = [np.mean(sweep[f"{label}|{l:g}"]["3s"]) if sweep.get(f"{label}|{l:g}", {}).get("3s") else np.nan
              for l in SWEEP_LEVELS]
        allv += ys
        ax.plot(SWEEP_LEVELS, ys, ls=ls, marker=mk, ms=3.5, color=col, label=label)
    ax.axvline(1.0, color=INK2, lw=0.7, ls=":")
    ax.text(1.03, 0.02, "training noise", transform=ax.get_xaxis_transform(), fontsize=6, color=INK2)
    ax.set(xlabel="Sensor noise at test time (x standard level)", ylabel="AUROC, fall within 3 s",
           title="Noise sweep", xticks=SWEEP_LEVELS)
    mf.fit_ylim(ax, allv, step=0.02)
    mf.panel_label(ax, "b")
    hd, lb = ax.get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=6.5)
    fig.tight_layout(w_pad=2.5, rect=(0, 0.13, 1, 1))
    mf.save(fig, "fig8_mismatch")


def fig9(plt):
    ex = jload("extras_test.json")
    if not ex or "ablation" not in ex:
        return
    ab = ex["ablation"]
    names = list(ab.keys())
    fig, axs = plt.subplots(1, 2, figsize=(mf.DOUBLE_W * 0.85, 2.2), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, key, title, lab in ((axs[0], "auroc1", "AUROC, fall within 1 s", "a"), (axs[1], "auroc3", "AUROC, fall within 3 s", "b")):
        v = np.array([ab[n][key] for n in names])       # dots, not bars: the axis does not start at zero
        ax.axvline(v[0], color=INK2, lw=0.7, ls=":")
        ax.plot(v, y, "o", color=BLUE, ms=5)
        for yy, vv in zip(y, v):
            ax.text(vv, yy + 0.18, f"{vv:.3f}", va="bottom", ha="center", fontsize=6.5, color=INK2,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        lo = np.floor((v.min() - 0.006) / 0.005) * 0.005
        ax.set_xlim(lo, v.max() + 0.006)
        ax.set_ylim(y.min() - 0.6, y.max() + 0.7)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set(title=title)
        ax.grid(axis="y", visible=False)
        mf.panel_label(ax, lab)
    axs[0].set_yticks(y); axs[0].set_yticklabels(names)
    fig.tight_layout(w_pad=1.5)
    mf.save(fig, "fig9_sensors")


def fig10(plt):
    ex = jload("extras_test.json")
    if not ex or "loo" not in ex:
        return
    loo = ex["loo"]
    names = list(loo.keys())
    nice = [n.split(":")[1].replace("_", " ") for n in names]
    fig, axs = plt.subplots(1, 2, figsize=(mf.DOUBLE_W, 2.9), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, h, lab in ((axs[0], "1", "a"), (axs[1], "3", "b")):
        seen = np.array([loo[n][f"seen{h}"] for n in names]); un = np.array([loo[n][f"unseen{h}"] for n in names])
        for yy, s_, u_ in zip(y, seen, un):
            ax.plot([u_, s_], [yy, yy], color=BLUE, lw=1.2, alpha=0.7)
        ax.plot(seen, y, "o", color=BLUE, ms=4.5, label="seen in training (main LSTM)")
        ax.plot(un, y, "o", mfc="white", mec=BLUE, mew=1.2, ms=4.5, label="left out of training")
        ax.axhline(y[4] - 0.5, color=GRID, lw=0.8)
        ax.set(xlabel="AUROC", title=f"Fall within {h} s")
        ax.grid(axis="y", visible=False)
        mf.panel_label(ax, lab)
    axs[0].set_yticks(y); axs[0].set_yticklabels(nice)
    axs[0].text(-0.42, (y[0] + y[4]) / 2, "causes", transform=axs[0].get_yaxis_transform(), rotation=90,
                va="center", fontsize=7, color=INK2)
    axs[0].text(-0.42, (y[5] + y[-1]) / 2, "terrains", transform=axs[0].get_yaxis_transform(), rotation=90,
                va="center", fontsize=7, color=INK2)
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=1.5, rect=(0, 0.07, 1, 1))
    mf.save(fig, "fig10_unseen")


def heat(ax, M, rows, cols, title, vmax, fmt="{:.3f}"):
    im = ax.imshow(np.clip(M, 0, None), cmap=cmap(), vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.3,
                        color="white" if v > 0.55 * vmax else INK)
    ax.set_title(title)
    return im


def fig11(plt):
    ex = jload("extras_test.json")
    if not ex or "corrupt" not in ex:
        return
    co = ex["corrupt"]
    models = [m for m in co if "3s" in co[m]]
    kinds = [k for k in next(iter(co.values()))["3s"] if k != "clean"]
    fig, axs = plt.subplots(1, 2, figsize=(mf.DOUBLE_W, 2.7), sharey=True)
    for ax, h, lab in ((axs[0], "1s", "a"), (axs[1], "3s", "b")):
        M = np.array([[co[m][h]["clean"] - co[m][h][k] for k in kinds] for m in models])
        im = heat(ax, M, models, kinds, f"Drop in AUROC, fall within {h[:-1]} s", vmax=0.08)
        mf.panel_label(ax, lab)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("AUROC lost vs clean data", fontsize=7); cb.outline.set_visible(False)
    mf.save(fig, "fig11_corruption")


def fig12(plt):
    it = jload("interpret_test.json")
    if not it or "LSTM" not in it:
        return
    d = it["LSTM"]["drop"]
    groups = list(d.keys())
    cols = ["all", "push", "slip", "weak_motor", "delay", "payload"]
    fig, axs = plt.subplots(1, 2, figsize=(mf.DOUBLE_W, 2.5), sharey=True)
    for ax, h, lab in ((axs[0], "1.0", "a"), (axs[1], "3.0", "b")):
        M = np.array([[d[g][c][h] if h in d[g][c] else d[g][c][float(h)] for c in cols] for g in groups])
        im = heat(ax, M, groups, [c.replace("_", " ") for c in cols], f"LSTM, fall within {float(h):g} s", vmax=0.2)
        mf.panel_label(ax, lab)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("AUROC lost when shuffled", fontsize=7); cb.outline.set_visible(False)
    mf.save(fig, "fig12_importance")


def table_v2():
    p = os.path.join(RES, "final_test.csv")
    if not os.path.exists(p):
        return
    rows = list(csv.DictReader(open(p)))
    models = [k for k in rows[0].keys() if k != "metric"]
    keep = ["AUROC 0.5 s", "AUROC 1 s", "AUROC 2 s", "AUROC 3 s", "AP 1 s", "AP 3 s", "AUROC 3 s (after cause)",
            "ECE 1 s", "ECE 3 s", "countdown MAE [s]", "Caution: warned >= 1 s [%]", "Caution: median warning [s]",
            "Caution: healthy runs alarmed [%]", "Imminent: fallers warned [%]", "Imminent: median warning [s]",
            "Imminent: faulty survivors alarmed [%]"]
    by = {r["metric"]: r for r in rows}

    def cell(txt, pct):
        try:
            mu, sd = [float(x) for x in txt.replace(" ", "").split("±")]
        except ValueError:
            return txt
        return f"{mu:.1f}$\\pm${sd:.1f}" if pct else f"{mu:.3f}$\\pm${sd:.3f}"
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Locked test set (2{,}816 episodes), mean $\pm$ SD over five seeds. Neural models trained with sensor "
         r"noise; thresholds fixed on validation.}", r"\label{tab:main_v2}", r"\small",
         r"\begin{tabular}{l" + "c" * len(models) + "}", r"\toprule",
         "Metric & " + " & ".join(m.replace("LogReg", "Log. reg.") for m in models) + r" \\", r"\midrule"]
    for k in keep:
        if k in by:
            n = (k.replace("(after cause)", "(after fault onset)").replace("countdown", "Countdown")
                 .replace("%", r"\%").replace(">=", r"$\geq$"))
            L.append(n + " & " + " & ".join(cell(by[k][m], "%" in k) for m in models) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    os.makedirs(mf.OUT, exist_ok=True)
    open(os.path.join(mf.OUT, "table_main_v2.tex"), "w").write("\n".join(L) + "\n")
    print("  saved table_main_v2.tex")


def main():
    plt = mf.setup()
    for f in (fig1v2, fig8, fig9, fig10, fig11, fig12):
        print(f.__name__)
        try:
            f(plt)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print(f"  {f.__name__} FAILED: {ex}")
        plt.close("all")
    table_v2()
    print(f"\nall v2 figures in {mf.OUT}  (the first set in paper/figures/v1/ is unchanged)")


if __name__ == "__main__":
    main()
