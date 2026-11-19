"""analyze_mujoco.py - WHY did the imminent level catch fewer MuJoCo falls, and are the differences significant?

    ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/mujoco/analyze_mujoco.py

Part A (fast, existing result files only): LSTM main, mean over 5 seeds, Isaac locked vs MuJoCo, broken down by
          cause, terrain and onset (sudden / gradual). Uses metrics_test.json and metrics_mujoco.json - nothing new
          is computed on the Isaac locked set.
Part B (about 20-30 min): on MuJoCo, the same statistics as train/stats.py (bootstrap 95% CIs over episodes,
          paired tests vs the LSTM, C-index, integrated Brier) for the 6 models. Uses train/stats.py's own
          functions; predictions are cached as pred_mujoco_s5.npz (the Isaac caches are not touched).
          Output: results/stats_mujoco.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.expanduser("~/go2_fall_countdown")
sys.path.insert(0, os.path.join(ROOT, "train"))
R = os.path.join(ROOT, "results")
LSTM = ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)]
MODELS = {"LSTM": LSTM,
          "LSTM21 robot": [f"deploy/lstm21_s{s}" for s in range(5)],
          "TCN": [f"baselines/tcn_s{s}" for s in range(5)],
          "MLP": [f"baselines/mlp_s{s}" for s in range(5)],
          "LogReg": ["tune/logreg"] + [f"seeds/logreg_s{s}" for s in range(1, 5)],
          "Tilt rule": [f"baselines/tilt_s{s}" for s in range(5)]}


def load(r, tag):
    return json.load(open(os.path.join(R, r, f"metrics_{tag}.json")))


def mean_table(runs, tag, section, key_field, fields):
    acc = {}
    for r in runs:
        for row in load(r, tag)[section] if not isinstance(section, tuple) else load(r, tag)[section[0]][section[1]]:
            for f in fields:
                acc.setdefault(row[key_field], {}).setdefault(f, []).append(row.get(f, np.nan))
    return {g: {f: float(np.nanmean(v)) for f, v in d.items()} for g, d in acc.items()}


def part_a():
    print("PART A  LSTM main (mean over 5 seeds): Isaac locked vs MuJoCo\n")
    f2 = ["fallers", "survivors", "imm_warned_%", "imm_median_warning_s", "surv_imminent_%"]
    I = mean_table(LSTM, "test", ("two_level", "by_cause"), "group", f2)
    M = mean_table(LSTM, "mujoco", ("two_level", "by_cause"), "group", f2)
    print("  IMMINENT level by cause      fallers   falls warned %   median warning s   survivors alarmed %")
    print("                               Is / Mj      Is  /  Mj        Is  /  Mj           Is  /  Mj")
    for g in sorted(set(I) | set(M)):
        i, m = I.get(g, {}), M.get(g, {})
        gv = lambda d, k: d.get(k, np.nan)
        print(f"  {g:26s} {gv(i, 'fallers'):5.0f}/{gv(m, 'fallers'):<5.0f}  {gv(i, 'imm_warned_%'):6.1f} / {gv(m, 'imm_warned_%'):5.1f}"
              f"     {gv(i, 'imm_median_warning_s'):5.2f} / {gv(m, 'imm_median_warning_s'):5.2f}"
              f"        {gv(i, 'surv_imminent_%'):5.1f} / {gv(m, 'surv_imminent_%'):5.1f}")
    f1 = ["episodes", "fell_%", "auroc_1s", "auroc_3s", "warned_%", "median_warning_s", "false_alarm_%"]
    for sec, title in (("by_terrain", "terrain"), ("by_onset", "onset"), ("by_cause", "cause (caution level)")):
        I, M = mean_table(LSTM, "test", sec, "group", f1), mean_table(LSTM, "mujoco", sec, "group", f1)
        print(f"\n  by {title:22s} fell %        AUROC 1 s       AUROC 3 s     caution warned %  healthy false alarm %")
        print(f"  {'':25s}Is / Mj        Is  /  Mj       Is  /  Mj        Is  /  Mj         Is  /  Mj")
        for g in sorted(set(I) | set(M)):
            i, m = I.get(g, {}), M.get(g, {})
            gv = lambda d, k: d.get(k, np.nan)
            print(f"  {g:22s} {gv(i, 'fell_%'):5.1f}/{gv(m, 'fell_%'):5.1f}   {gv(i, 'auroc_1s'):.3f}/{gv(m, 'auroc_1s'):.3f}"
                  f"   {gv(i, 'auroc_3s'):.3f}/{gv(m, 'auroc_3s'):.3f}    {gv(i, 'warned_%'):5.1f}/{gv(m, 'warned_%'):5.1f}"
                  f"        {gv(i, 'false_alarm_%'):5.1f}/{gv(m, 'false_alarm_%'):5.1f}")
    thr = [json.load(open(os.path.join(R, r, "operating.json"))) for r in LSTM]
    print(f"\n  thresholds (from Isaac validation, unchanged): caution {np.mean([t['threshold'] for t in thr]):.2f}, "
          f"imminent {np.mean([t['imminent_threshold'] for t in thr]):.2f}")


def part_b(n_boot):
    import stats as st
    st.CACHE, st.LABELS, st.SPLIT = os.path.join(ROOT, "data", "mujoco_cache"), "mujoco_labels", "test"
    orig = st.predict_cached

    def predict_mujoco(run):          # same code as stats.py, but its own cache file name
        path = os.path.join(R, run, f"pred_mujoco_s{st.STRIDE}.npz")
        if os.path.exists(path):
            z = np.load(path); return {k: z[k] for k in z.files}
        tmp_split = st.SPLIT
        real = os.path.join(R, run, f"pred_{tmp_split}_s{st.STRIDE}.npz")
        keep = real + ".isaac_keep"
        moved = os.path.exists(real)
        if moved:
            os.replace(real, keep)                # protect the Isaac prediction cache while stats.py writes
        try:
            out = orig(run)
            os.replace(real, path)
        finally:
            if moved:
                os.replace(keep, real)
        return out

    meta = st.episode_meta()
    groups = {}
    for g, runs in MODELS.items():
        have = [r for r in runs if os.path.exists(os.path.join(R, r, "best.pt"))]
        groups[g] = [predict_mujoco(r) for r in have]
        print(f"  predictions ready: {g} ({len(have)} runs)", flush=True)
    base = groups["LSTM"][0]
    Y, owner, t = base["Y"], base["owner"], base["t"]
    masks = st.horizon_masks(Y)
    eps = np.unique(owner); starts = np.searchsorted(owner, eps); stops = np.r_[starts[1:], len(owner)]
    allr = np.arange(len(owner))
    time, event, kt = st.survival_times(t, owner, meta)
    point = {}
    for g, ps in groups.items():
        per = [st.scores(p["C"], masks, allr) for p in ps]
        point[g] = {k: float(np.mean([x[k] for x in per])) for k in per[0]}
        point[g]["C-index"] = float(np.mean([st.c_index(p["C"][kt, -1].astype(np.float64), time[kt], event[kt]) for p in ps]))
        point[g]["Integrated Brier"] = float(np.mean([st.integrated_brier(p["C"], Y) for p in ps]))
    keys = [k for k in point["LSTM"] if k.startswith(("AUROC", "AP"))]
    rng = np.random.default_rng(0)
    boot = {g: {k: [] for k in keys} for g in groups}
    for b in range(n_boot):
        pick = rng.integers(0, len(eps), len(eps))
        rows = np.concatenate([np.arange(starts[i], stops[i]) for i in pick])
        for g, ps in groups.items():
            per = [st.scores(p["C"], masks, rows) for p in ps]
            for k in keys:
                boot[g][k].append(np.mean([x[k] for x in per]))
        if (b + 1) % 20 == 0:
            print(f"  bootstrap {b + 1}/{n_boot}", flush=True)
    isaac = json.load(open(os.path.join(R, "stats_test.json")))["groups"] if os.path.exists(os.path.join(R, "stats_test.json")) else {}
    out = {"n_episodes": int(len(eps)), "n_boot": n_boot, "groups": {}}
    print(f"\nPART B  MuJoCo zero-shot: {len(eps)} episodes, {n_boot} bootstrap resamples (Isaac locked in brackets)")
    for k in keys + ["C-index", "Integrated Brier"]:
        print(f"\n{k}")
        for g in groups:
            d = {"mean": point[g][k]}
            s = f"  {g:13s} {d['mean']:.3f}"
            if k in keys:
                v = np.array(boot[g][k]); d["ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                s += f" [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"
                if g != "LSTM":
                    diff = np.array(boot["LSTM"][k]) - v
                    d["diff_vs_LSTM"] = point["LSTM"][k] - d["mean"]
                    d["diff_ci95"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
                    d["p"] = float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))
                    s += f"  LSTM-{g}: {d['diff_vs_LSTM']:+.3f} [{d['diff_ci95'][0]:+.3f}, {d['diff_ci95'][1]:+.3f}] p {'<' + format(2 / n_boot, '.3f') if d['p'] == 0 else '=' + format(d['p'], '.3f')}"
            ig = {"LSTM21 robot": None}.get(g, g)
            if ig and ig in isaac and k in isaac[ig]:
                s += f"   (Isaac {isaac[ig][k]['mean']:.3f})"
            out["groups"].setdefault(g, {})[k] = d
            print(s)
    with open(os.path.join(R, "stats_mujoco.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nsaved results/stats_mujoco.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--only_a", action="store_true")
    a = ap.parse_args()
    part_a()
    if not a.only_a:
        print()
        part_b(a.boot)
