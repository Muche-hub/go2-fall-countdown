#!/usr/bin/env python3
"""alarm_causes.py - WHY did each false alarm happen in the real-Go2 walks of 7 Dec 2026?

    cd ~/go2_fall_countdown
    python3 real_robot/alarm_causes.py real_robot/data/20261207/*.csv --out real_robot/results_20261207

Input: healthy, remote-controlled straight passes recorded with go2_rec (policy 15998, sport mode off).
Same frozen model (lstm21), thresholds and input conversion as score_shadow.py. Nothing is sent to the robot.

For every CAUTION and IMMINENT alarm it measures:
  - timing: seconds after the walk started and before it ended (legs moving = thigh swing >= 0.05 rad),
  - forward speed (estimated from the legs: minus the fore-aft velocity of feet in stance, foot force > 30),
    its change over the last 1.5 s, and the forward body acceleration,
  - yaw rate (largest |value| in the last 1 s) and sideways body acceleration (accelerometer + gravity, 0.5 s mean),
  - swap tests: in the 2 s the monitor saw, one part is replaced by the same part of the calmest 2 s of the same
    pass (lowest F(3 s)); if the alarm's chance falls below its line, that part carried the alarm.
and gives each alarm one cause by fixed rules (in this order):
  start     <= 1 s after the walk started, or <= 4.5 s while the speed was still rising (> +0.1 m/s in 1.5 s)
  stop      <= 1 s before the walk ended while the speed was falling (< -0.1 m/s in 1.5 s)
  steering  |yaw rate| >= 0.15 rad/s in the last 1 s and swapping the gyro removes the alarm
  sway      swapping only the sideways acceleration (newest 0.5 s) removes the alarm
  unexplained otherwise
It also measures, over steady walking only (analyze_shadow.py rule), how often F(3 s) is above the CAUTION line
for different sideways accelerations.

Writes to --out: alarm_causes.csv, alarm_swaps.csv, table_alarm_causes.csv, steady_sideways_dose.csv,
alarm_causes.png (all passes), fig_real_false_alarms.png (3 panels), fig_real_pass1_causes.png (one column).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_shadow as S  # noqa: E402  (puts ~/go2_fall_countdown/mujoco on the path)
from np_predictor import NumpyLSTM  # noqa: E402

DT = 0.02
L1 = L2 = 0.213                  # Go2 thigh and calf lengths (m)
FOOT_FOR_ISAAC = [1, 0, 3, 2]    # Isaac legs FL, FR, RL, RR <- go2_rec foot_0..3 (SDK order FR, FL, RR, RL)


def smooth(x, n):
    k = np.ones(n) / n
    if x.ndim > 1:
        return np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, x)
    return np.convolve(x, k, mode="same")


def runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def load_pass(path, p):
    t, X = S.load(path)
    d = pd.read_csv(path)
    tt = d.t.values
    grid = np.arange(tt[0], tt[-1], DT)[:len(t)]
    idx = np.clip(np.searchsorted(tt, grid, side="right") - 1, 0, len(tt) - 1)
    foot = d[[f"foot_{i}" for i in range(4)]].values[idx][:, FOOT_FOR_ISAAC]
    C = p.chance_episode(X)
    al = p.alarms(C)
    th, ca, dth, dca = X[:, 13:17], X[:, 17:21], X[:, 25:29], X[:, 29:33]
    vxf = -L1 * np.cos(th) * dth - L2 * np.cos(th + ca) * (dth + dca)          # foot fore-aft velocity in body frame
    v = np.nanmean(np.where(foot > 30, -vxf, np.nan), 1)
    v = pd.Series(v).interpolate(limit_direction="both").values
    amp = np.array([X[max(0, i - 25):i + 1, 13:17].std(0).mean() for i in range(len(X))])   # thigh swing, 0.5 s
    lin = X[:, 3:6] + 9.81 * X[:, 6:9]                                          # body acceleration without gravity
    r = dict(t=t, X=X, Xm=X[:, p.cols], C=C, al=al, v=smooth(v, 25), amp=amp, yaw=smooth(X[:, 2], 25),
             liny=smooth(lin[:, 1], 25), linx=smooth(lin[:, 0], 25), legs=amp >= 0.05)
    valid = ~np.isnan(C[:, 0])
    walking = (amp >= 0.12) & (np.abs(r["yaw"]) <= 0.2) & valid               # same steady rule as analyze_shadow.py
    r["steady"] = np.zeros(len(t), bool)
    for a, b in runs(walking):
        s, e = a + 100, b - 25
        if e - s >= 25:
            r["steady"][s:e] = True
    segs = []
    for a, b in runs(r["legs"]):                                                # walks, gaps < 0.3 s merged
        if segs and a - segs[-1][1] < 15:
            segs[-1] = (segs[-1][0], b)
        else:
            segs.append((a, b))
    r["segs"] = segs
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="results_20261207")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = NumpyLSTM(os.path.join(S.REPO, "mujoco", "predictors", "lstm21.npz"))
    W = p.win
    f3 = lambda Wn, col: float((1 - np.cumprod(1 - p.danger(Wn[None])[0]))[col])
    files = sorted((f for f in a.files if f.endswith(".csv")), key=lambda f: os.path.basename(f)[-38:])
    rec, names = {}, {}
    for n, f in enumerate(files, 1):
        k = os.path.basename(f)
        rec[k] = load_pass(f, p)
        names[k] = f"Pass {n}"
    groups = {"fwd acc": [3], "side acc": [4], "vert acc": [5], "gyro": [0, 1, 2], "tilt": [6, 7, 8],
              "joints": list(range(9, 21))}
    rows = []
    for k, r in rec.items():
        Xm, C, n = r["Xm"], r["C"], len(r["t"])
        for kind, col, thr in (("CAUTION", -1, p.caution_thr), ("IMMINENT", 9, p.imminent_thr)):
            al = r["al"][kind.lower()].astype(int)
            for i in np.where(np.diff(np.r_[0, al]) == 1)[0]:
                j = i
                while j < n and al[j]:
                    j += 1
                cc = np.nan_to_num(C[:, col]); s0 = i
                while s0 > 0 and cc[s0 - 1] >= thr:
                    s0 -= 1
                s1 = i
                while s1 < n and cc[s1] >= thr:
                    s1 += 1
                seg = next(((u, w) for u, w in r["segs"] if u - 25 <= i < w + 50), None)
                cand = np.array([c for c in range(W - 1, n) if abs(c - i) > W and not np.isnan(C[c, -1]) and r["legs"][c]])
                kk = int(cand[np.argmin(C[cand, -1])])
                Wa, Wc = Xm[i - W + 1:i + 1], Xm[kk - W + 1:kk + 1]
                d = dict(pass_=names[k], file=k, kind=kind, time_s=round(float(r["t"][i]), 2),
                         peak_chance=round(float(np.nanmax(C[i:j + 1, col])), 2),
                         steps_above_line=int(s1 - s0), in_steady_walking=bool(r["steady"][i]),
                         s_after_walk_start=round((i - seg[0]) * DT, 1) if seg else np.nan,
                         s_before_walk_end=round((seg[1] - i) * DT, 1) if seg else np.nan,
                         speed_mps=round(float(r["v"][i]), 2),
                         speed_change_1p5s=round(float(r["v"][i] - r["v"][max(0, i - 75)]), 2),
                         fwd_acc_mps2=round(float(r["linx"][i]), 2),
                         max_abs_yaw_rate_1s=round(float(np.abs(r["yaw"][i - 50:i + 1]).max()), 2),
                         side_acc_mps2=round(float(r["liny"][i]), 2),
                         chance_as_seen=f3(Wa, col), chance_calmest=f3(Wc, col))
                Wx = Wa.copy(); Wx[:W - 25] = Wc[:W - 25]; d["swap older 1.5 s"] = f3(Wx, col)
                Wx = Wa.copy(); Wx[W - 25:] = Wc[W - 25:]; d["swap newest 0.5 s"] = f3(Wx, col)
                for g, cs in groups.items():
                    Wx = Wa.copy(); Wx[W - 25:, cs] = Wc[W - 25:, cs]; d[f"swap {g}"] = f3(Wx, col)
                ts, te, dv = d["s_after_walk_start"], d["s_before_walk_end"], d["speed_change_1p5s"]
                if ts <= 1.0 or (ts <= 4.5 and dv > 0.1):
                    cause = "start"
                elif te <= 1.0 and dv < -0.1:
                    cause = "stop"
                elif d["max_abs_yaw_rate_1s"] >= 0.15 and d["swap gyro"] < thr:
                    cause = "steering"
                elif d["swap side acc"] < thr:
                    cause = "sideways sway"
                else:
                    cause = "unexplained"
                d["cause"] = cause
                rows.append(d)
    A = pd.DataFrame(rows).sort_values(["file", "time_s", "kind"]).reset_index(drop=True)
    A.insert(0, "alarm", range(1, len(A) + 1))
    A = A.rename(columns={"pass_": "pass"})
    swapcols = [c for c in A.columns if c.startswith("swap") or c.startswith("chance_")]
    A[swapcols] = A[swapcols].round(3)
    A.drop(columns=swapcols).to_csv(os.path.join(a.out, "alarm_causes.csv"), index=False)
    A[["alarm", "pass", "kind", "time_s", "cause", "in_steady_walking"] + swapcols].to_csv(
        os.path.join(a.out, "alarm_swaps.csv"), index=False)
    tab = (A.groupby(["cause", "kind"]).agg(alarms=("alarm", "size"), in_steady_walking=("in_steady_walking", "sum"))
           .reset_index())
    tab.to_csv(os.path.join(a.out, "table_alarm_causes.csv"), index=False)
    ctl = pd.concat([pd.DataFrame(dict(F3=r["C"][r["steady"], -1], side=r["liny"][r["steady"]])) for r in rec.values()])
    bins = [-9, -0.6, -0.3, 0.3, 0.6, 9]
    labels = ["< -0.6 (right)", "-0.6 to -0.3", "-0.3 to 0.3", "0.3 to 0.6", "> 0.6 (left)"]
    ctl["bin"] = pd.cut(ctl.side, bins, labels=labels)
    DR = ctl.groupby("bin", observed=False).agg(seconds=("F3", lambda x: len(x) * DT),
                                                share_above_caution=("F3", lambda x: float((x >= p.caution_thr).mean()))).reset_index()
    DR.to_csv(os.path.join(a.out, "steady_sideways_dose.csv"), index=False)
    tot = sum(len(r["t"]) for r in rec.values()) * DT
    legs = sum(r["legs"].sum() for r in rec.values()) * DT
    steady = sum(r["steady"].sum() for r in rec.values()) * DT
    print(f"{len(rec)} passes: {tot:.1f} s recorded, {legs:.1f} s legs walking, {steady:.1f} s steady walking")
    print(A[["alarm", "pass", "kind", "time_s", "peak_chance", "steps_above_line", "in_steady_walking", "cause"]].to_string(index=False))
    print(tab.to_string(index=False))
    print(DR.round(3).to_string(index=False))
    figures(rec, names, A, DR, p, a.out)
    print(f"wrote results to {a.out}")


def figures(rec, names, A, DR, p, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                         "ytick.direction": "out", "legend.frameon": False, "font.size": 7, "axes.labelsize": 8,
                         "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 300})
    COL = {"start": "#2a6f97", "stop": "#7b2cbf", "steering": "#e09f3e", "sideways sway": "#c1121f", "unexplained": "0.5"}
    MK = {"start": "o", "stop": "s", "steering": "D", "sideways sway": "^", "unexplained": "x"}
    keys = list(rec)
    legend = lambda causes: [Line2D([], [], marker=MK[c], color=COL[c], ls="", markersize=5, label=c) for c in causes]

    # 1) all passes overview
    fig, ax = plt.subplots(2, len(keys), figsize=(7.2, 3.6), sharex="col", gridspec_kw=dict(height_ratios=[1.2, 1]),
                           squeeze=False)
    for c, k in enumerate(keys):
        r = rec[k]; t = r["t"]
        ax[0, c].plot(t, r["C"][:, -1], lw=0.7, color="0.35"); ax[0, c].axhline(p.caution_thr, ls="--", lw=0.6, color="0.5")
        for _, row in A[(A.file == k) & (A.kind == "CAUTION")].iterrows():
            ax[0, c].scatter(row.time_s, row.peak_chance, s=22, marker=MK[row.cause], color=COL[row.cause], zorder=3,
                             edgecolor="white", linewidth=0.4)
        ax[0, c].set_ylim(0, 1); ax[0, c].set_title(names[k])
        ax[1, c].plot(t, np.where(r["legs"], r["v"], np.nan), lw=0.8, color="0.2"); ax[1, c].set_ylim(-0.1, 0.8)
        ax[1, c].set_xlabel("time (s)")
        if c == 0:
            ax[0, c].set_ylabel("fall chance F(3 s)"); ax[1, c].set_ylabel("forward speed\nestimate (m/s)")
        else:
            ax[0, c].set_yticklabels([]); ax[1, c].set_yticklabels([])
    fig.legend(handles=legend(["start", "stop", "steering", "sideways sway"]) +
               [Line2D([], [], ls="--", lw=0.6, color="0.5", label="CAUTION line")], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(out, "alarm_causes.png")); plt.close(fig)

    # 2) three-panel figure: pass 4 timeline, swap grid, steady-walking dose-response
    k4 = keys[-1]; r = rec[k4]; t = r["t"]
    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.3, 1], hspace=0.40, wspace=0.55)
    gt = gs[0, :].subgridspec(3, 1, hspace=0.15, height_ratios=[1.3, 1, 1])
    a0 = fig.add_subplot(gt[0]); a1 = fig.add_subplot(gt[1], sharex=a0); a2 = fig.add_subplot(gt[2], sharex=a0)
    a0.plot(t, r["C"][:, -1], lw=0.7, color="0.3", label="F(3 s)"); a0.plot(t, r["C"][:, 9], lw=0.6, color="0.65", label="F(1 s)")
    a0.axhline(p.caution_thr, ls="--", lw=0.6, color="0.3"); a0.axhline(p.imminent_thr, ls=":", lw=0.7, color="0.5")
    for _, row in A[A.file == k4].iterrows():
        imm = row.kind == "IMMINENT"; i = int(np.argmin(np.abs(t - row.time_s)))
        a0.scatter(row.time_s, r["C"][i, 9 if imm else -1], s=40 if imm else 24, marker=MK[row.cause],
                   color="none" if imm else COL[row.cause], edgecolor=COL[row.cause] if imm else "white",
                   linewidth=0.9 if imm else 0.4, zorder=3)
    a0.text(1, p.caution_thr + 0.03, "CAUTION 0.21", color="0.3"); a0.text(1, p.imminent_thr + 0.03, "IMMINENT 0.50", color="0.5")
    a0.set_ylim(0, 1); a0.set_ylabel("fall chance"); a0.legend(loc=(0.36, 0.55), ncol=2)
    a1.plot(t, np.where(r["legs"], r["v"], np.nan), lw=0.8, color="0.2"); a1.set_ylim(-0.05, 0.95); a1.set_yticks([0, 0.4, 0.8])
    a1.text(1, 0.55, "forward speed (m/s)", color="0.2")
    a2.plot(t, np.where(r["legs"], r["liny"], np.nan), lw=0.8, color=COL["sideways sway"]); a2.axhline(0, lw=0.5, color="0.6")
    a2.set_ylim(-1.7, 1.7); a2.text(1, 0.6, "side acc (m/s²)", color=COL["sideways sway"])
    a2.text(1, -1.3, "negative = toward the right", color="0.4"); a2.set_xlabel(f"time in {names[k4].lower()} (s)")
    a2.set_xlim(0, t[-1] + 0.5)
    plt.setp(a0.get_xticklabels(), visible=False); plt.setp(a1.get_xticklabels(), visible=False)
    a0.text(-0.07, 1.02, "a", transform=a0.transAxes, fontweight="bold", fontsize=9)
    b = fig.add_subplot(gs[1, 0])
    order = A.assign(o=A.cause.map({"start": 0, "stop": 1, "steering": 2, "sideways sway": 3, "unexplained": 4})).sort_values(["o", "alarm"])
    cols = ["chance_as_seen", "swap older 1.5 s", "swap newest 0.5 s", "swap fwd acc", "swap side acc", "swap vert acc",
            "swap gyro", "swap tilt", "swap joints"]
    M = order[cols].values
    im = b.imshow(M, cmap="Greys", vmin=0, vmax=0.9, aspect="auto")
    thr = np.where(order.kind == "CAUTION", p.caution_thr, p.imminent_thr)
    yy, xx = np.where(M[:, 1:] < thr[:, None]); b.scatter(xx + 1, yy, s=7, color="#1b9e77", zorder=3)
    b.set_xticks(range(len(cols)))
    b.set_xticklabels(["as\nseen", "old\n1.5 s", "new\n0.5 s", "fwd\nacc", "side\nacc", "vert\nacc", "gyro", "tilt", "joint"])
    b.set_yticks(range(len(order)))
    b.set_yticklabels([f"{'IMM' if kd == 'IMMINENT' else '#' + str(al)} {ps}" for al, kd, ps in zip(order.alarm, order.kind, order["pass"])])
    for yl, cz in zip(b.get_yticklabels(), order.cause):
        yl.set_color(COL[cz])
    b.axvline(0.5, color="white", lw=1.5); b.axvline(2.5, color="white", lw=1.0)
    b.text(1.5, -0.9, "whole input", ha="center"); b.text(6, -0.9, "one signal group, newest 0.5 s", ha="center")
    cb = fig.colorbar(im, ax=b, fraction=0.04, pad=0.02); cb.ax.set_title("fall\nchance", fontsize=7, loc="left")
    b.tick_params(length=0); [s.set_visible(False) for s in b.spines.values()]
    b.text(-0.2, 1.07, "b", transform=b.transAxes, fontweight="bold", fontsize=9)
    c = fig.add_subplot(gs[1, 1])
    c.bar(range(len(DR)), DR.share_above_caution * 100, color=["#c1121f", "#e5989b", "0.7", "0.7", "0.7"], width=0.7)
    for i_, (s_, v_) in enumerate(zip(DR.seconds, DR.share_above_caution)):
        c.text(i_, v_ * 100 + 0.6, f"{s_:.0f} s", ha="center", color="0.3")
    c.set_xticks(range(len(DR))); c.set_xticklabels(["< −0.6\nright", "−0.6 to\n−0.3", "−0.3 to\n0.3", "0.3 to\n0.6", "> 0.6\nleft"])
    c.set_xlabel("sideways body acceleration\n(m/s², 0.5 s mean)"); c.set_ylabel("steady time above\nCAUTION line (%)")
    c.set_ylim(0, max(27, DR.share_above_caution.max() * 100 + 4))
    c.text(-0.3, 1.07, "c", transform=c.transAxes, fontweight="bold", fontsize=9)
    h = legend(["start", "stop", "steering", "sideways sway"])
    h.append(Line2D([], [], marker="^", color=COL["sideways sway"], markerfacecolor="none", ls="", markersize=6, label="IMMINENT alarm"))
    h.append(Line2D([], [], marker="o", color="#1b9e77", ls="", markersize=3.5, label="swap removes alarm"))
    fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(os.path.join(out, "fig_real_false_alarms.png")); plt.close(fig)

    # 3) one-column figure: pass 1 with every cause, speed, yaw rate and sideways acceleration
    k1 = keys[0]; r = rec[k1]; t = r["t"]
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(4, 1, figsize=(3.5, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1, 1, 1], hspace=0.12))
    al = A[(A.file == k1) & (A.kind == "CAUTION")]
    for x in ax:
        for _, row in al.iterrows():
            x.axvline(row.time_s, color=COL[row.cause], lw=0.7, alpha=0.45, zorder=0)
    for u, w in runs(r["steady"]):                                              # steady walking, light band
        ax[0].axvspan(t[u], t[w - 1], color="0.93", lw=0, zorder=-1)
    ax[0].plot(t, r["C"][:, 9], lw=0.6, color="0.65")
    ax[0].plot(t, r["C"][:, -1], lw=0.7, color="0.2")
    ax[0].axhline(p.caution_thr, ls="--", lw=0.6, color="0.3"); ax[0].axhline(p.imminent_thr, ls=":", lw=0.8, color="0.45")
    for _, row in al.iterrows():
        i = int(np.argmin(np.abs(t - row.time_s)))
        ax[0].scatter(row.time_s, r["C"][i, -1], s=26, marker=MK[row.cause], color=COL[row.cause], edgecolor="white", linewidth=0.4, zorder=3)
    x0 = max(0.0, t[np.argmax(r["legs"])] - 3.0)
    ax[0].set_ylim(0, 0.8); ax[0].set_ylabel("fall chance")
    tr = matplotlib.transforms.blended_transform_factory(ax[0].transAxes, ax[0].transData)
    ax[0].text(1.01, p.caution_thr, "CAUTION\n(F 3 s)", transform=tr, va="center", color="0.3", fontsize=6.5)
    ax[0].text(1.01, p.imminent_thr, "IMMINENT\n(F 1 s)", transform=tr, va="center", color="0.45", fontsize=6.5)
    ax[1].plot(t, np.where(r["legs"], r["v"], np.nan), lw=0.8, color="0.2"); ax[1].set_ylim(-0.05, 0.85)
    ax[1].set_yticks([0, 0.4, 0.8]); ax[1].set_ylabel("speed\n(m/s)")
    ax[2].plot(t, np.where(r["legs"], r["yaw"], np.nan), lw=0.8, color=COL["steering"]); ax[2].axhline(0, lw=0.5, color="0.7")
    ax[2].set_ylim(-0.3, 0.3); ax[2].set_ylabel("yaw rate\n(rad/s)")
    ax[3].plot(t, np.where(r["legs"], r["liny"], np.nan), lw=0.8, color=COL["sideways sway"]); ax[3].axhline(0, lw=0.5, color="0.7")
    ax[3].axhline(-0.6, ls="--", lw=0.5, color=COL["sideways sway"], alpha=0.6)
    ax[3].text(1.01, -0.6, "−0.6", transform=matplotlib.transforms.blended_transform_factory(ax[3].transAxes, ax[3].transData), va="center", color=COL["sideways sway"], fontsize=6.5)
    ax[3].set_ylim(-1.6, 1.6); ax[3].set_ylabel("side acc\n(m/s²)"); ax[3].text(x0 + 0.3, -1.45, "< 0: toward the right", color="0.4")
    x1 = min(t[-1], t[len(r["legs"]) - 1 - np.argmax(r["legs"][::-1])] + 2.0)
    ax[3].set_xlabel("time (s)"); ax[3].set_xlim(x0, x1)
    fig.align_ylabels(ax)
    cz = legend(["start", "steering", "sideways sway", "stop"])
    sg = [Line2D([], [], lw=0.9, color="0.2", label="F(3 s)"), Line2D([], [], lw=0.9, color="0.65", label="F(1 s)"),
          plt.Rectangle((0, 0), 1, 1, color="0.93", label="steady walking")]
    hh = [cz[0], sg[0], cz[1], sg[1], cz[2], sg[2], cz[3]]          # legend fills by column: causes on row 1
    fig.legend(handles=hh, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.0), handletextpad=0.3,
               columnspacing=0.8, handlelength=1.3)
    fig.subplots_adjust(top=0.88, left=0.19, right=0.85, bottom=0.1)
    fig.savefig(os.path.join(out, "fig_real_pass1_causes.png")); plt.close(fig)


if __name__ == "__main__":
    main()
