"""R1 cruise vs stick driving on the real Go2 (shadow mode, healthy robot).

Usage (from the repo root):
    python3 real_robot/r1_vs_stick.py \
        --log real_robot/data/20261209/ctrl_20261209_155933.log \
        --day7 "real_robot/data/20261207/*p15998_steady_v06*.csv" \
        --day9 "real_robot/data/20261209/*.csv" \
        --out real_robot/results_20261209

Run alarm_causes.py on the 9 Dec files first (it writes alarm_causes.csv, used for the markers).

R1 hold times come from the go2_ctrl log ("[CRUISE] ON/OFF" lines with a unix time in front),
aligned to each recording by the start time in its file name (local time; about 1 s uncertainty).
Same frozen monitor (lstm21), thresholds, steady rule and speed estimate as alarm_causes.py.

Writes to --out: per_pass_r1_vs_stick.csv, table_r1_vs_stick.csv, table_risk_levels.csv,
table_swap_summary.csv, fig_real_r1_vs_stick.png, and with --photo also fig4_paper_real_go2.png
(the paper's Fig. 4: robot photo as panel a).
"""
import argparse
import glob
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alarm_causes as A  # noqa: E402
from np_predictor import NumpyLSTM  # noqa: E402

DT = A.DT
COL = {"start": "#2a6f97", "stop": "#7b2cbf", "steering": "#e09f3e", "sideways sway": "#c1121f"}
MK = {"start": "o", "stop": "s", "steering": "D", "sideways sway": "^"}


def poisson_upper95(k, seconds):
    """Exact one-sided 95% upper bound on an alarm rate (per hour) for k alarms in `seconds`."""
    from scipy.stats import chi2
    return 3600 * chi2.ppf(0.95, 2 * (k + 1)) / 2 / seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--day7", required=True)
    ap.add_argument("--day9", required=True)
    ap.add_argument("--out", default="results_20261209")
    ap.add_argument("--photo", default=None, help="robot photo for panel a of the paper figure")
    ap.add_argument("--tz-offset-h", type=float, default=None,
                    help="UTC offset of the file-name times; default: this computer's local time")
    a = ap.parse_args()
    p = NumpyLSTM(os.path.join(A.S.REPO, "mujoco", "predictors", "lstm21.npz"))

    lines = [l for l in open(a.log) if "[CRUISE]" in l]
    evt = np.array([float(l.split()[0]) for l in lines])
    evon = np.array(["] ON" in l for l in lines])

    def cruise_at(u):
        k = np.searchsorted(evt, u, side="right") - 1
        return np.where(k >= 0, evon[np.clip(k, 0, None)], False)

    def start_unix(name):
        t = datetime.strptime(name[:15], "%Y%m%d_%H%M%S")
        if a.tz_offset_h is None:
            return t.timestamp()
        return t.replace(tzinfo=timezone(timedelta(hours=a.tz_offset_h))).timestamp()

    rec, rows = {}, []
    for day, pat in (("20261207", a.day7), ("20261209", a.day9)):
        files = sorted((f for f in glob.glob(pat) if f.endswith(".csv")), key=lambda f: os.path.basename(f)[-38:])
        for n, f in enumerate(files, 1):
            b = os.path.basename(f)
            r = A.load_pass(f, p)
            r["cr"] = cruise_at(start_unix(b) + r["t"]) if day == "20261209" else np.zeros(len(r["t"]), bool)
            rec[(day, n)] = r
            st = r["steady"]
            on = np.where(np.diff(np.r_[0, r["al"]["caution"].astype(int)]) == 1)[0]
            onI = np.where(np.diff(np.r_[0, r["al"]["imminent"].astype(int)]) == 1)[0]
            rows.append(dict(day=day, pass_=n, file=b, mode="R1 cruise" if r["cr"].any() else "sticks",
                             duration_s=round(r["t"][-1], 1), r1_held_s=round(r["cr"].sum() * DT, 1),
                             steady_s=round(st.sum() * DT, 1),
                             speed_steady_mps=round(float(np.mean(r["v"][st])), 2) if st.any() else np.nan,
                             side_acc_sd_steady=round(float(np.std(r["liny"][st])), 3) if st.any() else np.nan,
                             yaw_rate_sd_steady=round(float(np.std(r["yaw"][st])), 3) if st.any() else np.nan,
                             caution_all=len(on), imminent_all=len(onI),
                             caution_steady=int(st[on].sum()), imminent_steady=int(st[onI].sum())))
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "per_pass_r1_vs_stick.csv"), index=False)
    print(df.drop(columns="file").to_string(index=False))

    groups = [("R1 cruise, 9 Dec", "20261209", "R1 cruise"), ("sticks, 9 Dec", "20261209", "sticks"),
              ("sticks, 7 Dec", "20261207", "sticks")]
    summ = []
    for label, day, mode in groups:
        ks = [(d, n) for (d, n) in rec if d == day and df[(df.day == d) & (df.pass_ == n)]["mode"].iloc[0] == mode]
        st = np.concatenate([rec[k]["steady"] for k in ks])
        v = np.concatenate([rec[k]["v"] for k in ks])[st]
        ly = np.concatenate([rec[k]["liny"] for k in ks])[st]
        yw = np.concatenate([rec[k]["yaw"] for k in ks])[st]
        f3 = np.concatenate([np.nan_to_num(rec[k]["C"][:, -1]) for k in ks])[st]
        sub = df[(df.day == day) & (df["mode"] == mode)]
        secs = st.sum() * DT
        k_al = int(sub.caution_steady.sum())
        summ.append(dict(group=label, passes=len(ks), steady_s=round(secs, 1),
                         caution_steady=k_al, imminent_steady=int(sub.imminent_steady.sum()),
                         caution_per_h=round(3600 * k_al / secs), caution_per_h_upper95=round(poisson_upper95(k_al, secs)),
                         share_F3_above_caution_pct=round(100 * float(np.mean(f3 >= p.caution_thr)), 1),
                         speed_median_mps=round(float(np.median(v)), 2),
                         side_acc_sd=round(float(np.std(ly)), 3), yaw_rate_sd=round(float(np.std(yw)), 3),
                         caution_all=int(sub.caution_all.sum()), imminent_all=int(sub.imminent_all.sum())))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(a.out, "table_r1_vs_stick.csv"), index=False)
    print(summ.to_string(index=False))

    # risk levels in steady walking: F(3 s) median, 90th percentile and max, per group
    risk = []
    for label, day, mode in groups:
        ks = [(d, n) for (d, n) in rec if d == day and df[(df.day == d) & (df.pass_ == n)]["mode"].iloc[0] == mode]
        f3 = np.concatenate([np.nan_to_num(rec[k]["C"][:, -1])[rec[k]["steady"]] for k in ks])
        risk.append(dict(group=label, steady_s=round(len(f3) * DT, 1), F3_median=round(float(np.median(f3)), 3),
                         F3_p90=round(float(np.percentile(f3, 90)), 3), F3_max=round(float(f3.max()), 3),
                         caution_threshold=round(p.caution_thr, 3)))
    risk = pd.DataFrame(risk)
    risk.to_csv(os.path.join(a.out, "table_risk_levels.csv"), index=False)
    print(risk.to_string(index=False))

    # swap test summary for the 9 Dec alarms: an alarm counts as removed when the swapped probability
    # falls below its own threshold (same rule as alarm_causes.py)
    sw = pd.read_csv(os.path.join(a.out, "alarm_swaps.csv"))
    thr = np.where(sw["kind"] == "CAUTION", p.caution_thr, p.imminent_thr)
    cols = [c for c in sw.columns if c.startswith("swap ")]
    rows_sw = []
    for cause, g in sw.groupby("cause"):
        t = thr[g.index]
        rows_sw.append(dict(alarms=cause, n=len(g), **{c: int((g[c].values < t).sum()) for c in cols}))
    g = sw[sw["cause"] != "sideways sway"]
    t = thr[g.index]
    rows_sw.append(dict(alarms="all but sideways sway", n=len(g), **{c: int((g[c].values < t).sum()) for c in cols}))
    sws = pd.DataFrame(rows_sw)
    sws.to_csv(os.path.join(a.out, "table_swap_summary.csv"), index=False)
    print("alarms removed by each swap:")
    print(sws.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.transforms as mtr
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                         "ytick.direction": "out", "legend.frameon": False, "axes.linewidth": 0.6})
    alc_all = pd.read_csv(os.path.join(a.out, "alarm_causes.csv"))
    pcol = [c for c in alc_all.columns if c.startswith("pass")][0]

    def draw(out_png, photo=None):
        """Without photo: the repository figure. With photo: the paper's Fig. 4 (photo = panel a)."""
        if photo is None:
            fig = plt.figure(figsize=(3.45, 3.05))
            gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 0.8, 0.8, 0.8], hspace=0.14, wspace=0.1,
                                  left=0.19, right=0.98, top=0.82, bottom=0.11)
        else:
            from PIL import Image
            fig = plt.figure(figsize=(3.45, 2.8))
            top = fig.add_gridspec(1, 2, width_ratios=[0.36, 0.64], left=0.07, right=0.99, top=0.995,
                                   bottom=0.80, wspace=0.02)
            axp = fig.add_subplot(top[0, 0]); axp.imshow(Image.open(photo)); axp.axis("off")
            axl = fig.add_subplot(top[0, 1]); axl.axis("off")
            gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 0.7, 0.7, 0.7], hspace=0.13, wspace=0.1,
                                  left=0.19, right=0.98, top=0.725, bottom=0.115)
            fig.text(0.015, 0.99, "a", fontweight="bold", fontsize=9, va="top")
            fig.text(0.015, 0.765, "b", fontweight="bold", fontsize=9, va="top")
        AX = []
        for c, (n, title) in enumerate([(4, "Constant command"), (6, "Manually controlled")]):
            r = rec[("20261209", n)]
            t, legs = r["t"], r["legs"]
            seg = max(r["segs"], key=lambda s: s[1] - s[0])
            x0, x1 = t[seg[0]] - 2, t[min(seg[1], len(t) - 1)] + 1.5
            alc = alc_all[alc_all[pcol] == f"Pass {n}"]
            ax = [fig.add_subplot(gs[i, c]) for i in range(4)]
            for i in range(1, 4):
                ax[i].sharex(ax[0])
            for u, w in A.runs(r["steady"]):
                ax[0].axvspan(t[u], t[w - 1], color="0.92", lw=0, zorder=-1)
            for x in ax:
                for _, row in alc.iterrows():
                    x.axvline(row.time_s, color=COL[row.cause], lw=0.7, alpha=0.45, zorder=0)
            ax[0].plot(t, r["C"][:, 9], lw=0.6, color="0.62")
            ax[0].plot(t, r["C"][:, -1], lw=0.7, color="0.15")
            ax[0].axhline(p.caution_thr, ls="--", lw=0.6, color="0.3")
            ax[0].axhline(p.imminent_thr, ls=":", lw=0.8, color="0.45")
            for _, row in alc.iterrows():
                i = int(np.argmin(np.abs(t - row.time_s)))
                ax[0].scatter(row.time_s, r["C"][i, -1], s=18, marker=MK[row.cause], color=COL[row.cause],
                              edgecolor="white", linewidth=0.4, zorder=3)
            for u, w in A.runs(r["cr"]):
                ax[0].plot([t[u], t[w - 1]], [0.8, 0.8], lw=2.2, color="#2a9d8f", solid_capstyle="butt")
            if r["cr"].any():
                u, w = A.runs(r["cr"])[0]
                ax[0].text((t[u] + t[w - 1]) / 2, 0.84, "0.6 m/s held", fontsize=7, color="#2a9d8f", va="bottom", ha="center")
            ax[0].set_ylim(0, 1.0); ax[0].set_yticks([0, 0.4, 0.8])
            ax[1].plot(t, np.where(legs, r["v"], np.nan), lw=0.8, color="0.15")
            ax[1].set_ylim(-0.05, 0.95); ax[1].set_yticks([0, 0.4, 0.8])
            ax[2].plot(t, np.where(legs, r["yaw"], np.nan), lw=0.8, color=COL["steering"])
            ax[2].axhline(0, lw=0.5, color="0.75"); ax[2].set_ylim(-0.3, 0.3); ax[2].set_yticks([-0.2, 0.2])
            ax[3].plot(t, np.where(legs, r["liny"], np.nan), lw=0.8, color=COL["sideways sway"])
            ax[3].axhline(0, lw=0.5, color="0.75"); ax[3].set_ylim(-1.6, 1.6); ax[3].set_yticks([-1, 1])
            ax[3].set_xlim(x0, x1); ax[3].set_xlabel("time (s)", labelpad=1)
            for x in ax[:3]:
                plt.setp(x.get_xticklabels(), visible=False)
            if c == 1:
                for x in ax:
                    plt.setp(x.get_yticklabels(), visible=False)
            ax[0].set_title(title, fontsize=7.5, pad=3, loc="left")
            AX.append(ax)
        for i, lab in enumerate(["probability", "speed\n(m/s)", "yaw\n(rad/s)", "lat. acc.\n(m/s²)"]):
            AX[0][i].set_ylabel(lab, labelpad=2, fontsize=7)
        fig.align_ylabels(AX[0])
        tr = mtr.blended_transform_factory(AX[0][0].transAxes, AX[0][0].transData)
        AX[0][0].text(0.42, p.caution_thr + 0.02, "CAUTION", transform=tr, ha="center", va="bottom", fontsize=7, color="0.3")
        AX[0][0].text(0.42, p.imminent_thr + 0.02, "IMMINENT", transform=tr, ha="center", va="bottom", fontsize=7, color="0.45")
        hh = [Line2D([], [], lw=0.9, color="0.15", label="F(3 s)"), Line2D([], [], lw=0.9, color="0.62", label="F(1 s)"),
              Patch(color="0.92", label="steady walking")]
        hh += [Line2D([], [], ls="", marker=MK[k], color=COL[k], markeredgecolor="white", markersize=5,
                         label={"sideways sway": "lateral sway"}.get(k, k))
               for k in ("start", "stop", "sideways sway")]
        if photo is None:
            fig.legend(handles=hh, loc="upper center", bbox_to_anchor=(0.58, 1.0), ncol=3, fontsize=7,
                       handlelength=1.0, handletextpad=0.3, columnspacing=0.8, labelspacing=0.15, borderaxespad=0.1)
        else:
            axl.legend(handles=hh, loc="center left", bbox_to_anchor=(0.02, 0.5), ncol=2, fontsize=7, handlelength=1.0,
                       handletextpad=0.3, columnspacing=0.7, labelspacing=0.2, borderaxespad=0)
        fig.savefig(out_png, dpi=400)
        plt.close(fig)

    draw(os.path.join(a.out, "fig_real_r1_vs_stick.png"))
    if a.photo:
        draw(os.path.join(a.out, "fig4_paper_real_go2.png"), photo=a.photo)
    print(f"wrote results to {a.out}")


if __name__ == "__main__":
    main()
