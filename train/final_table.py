"""final_table.py - the paper table: mean +- spread over seeds, for each model.

    python train/final_table.py              (validation)
    python train/final_table.py --split test (locked test set, at the very end)

Runs used (same settings, seeds 0-4):
    LSTM   : results/tune/h64_d03_wd1e-3_n1 (seed 0) + results/seeds/lstm_s1..4
    LogReg : results/tune/logreg (seed 0)            + results/seeds/logreg_s1..4
Writes results/final_<split>.csv and prints a table.
"""
import argparse
import csv
import json
import os

import numpy as np

R = os.path.expanduser("~/go2_fall_countdown/results")
RUNS = {"LSTM": ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)],
        "LogReg": ["tune/logreg"] + [f"seeds/logreg_s{s}" for s in range(1, 5)],
        "MLP": [f"baselines/mlp_s{s}" for s in range(5)],
        "TCN": [f"baselines/tcn_s{s}" for s in range(5)],
        "Tilt rule": [f"baselines/tilt_s{s}" for s in range(5)]}


def lead(rows, h, k):
    for r in rows:
        if abs(r["h"] - h) < 1e-9:
            return r[k]
    return float("nan")


def metrics(m):
    out = {}
    for h in (0.5, 1.0, 2.0, 3.0):
        out[f"AUROC {h:g} s"] = lead(m["by_lead_time"], h, "auroc")
    for h in (0.5, 1.0, 2.0, 3.0):
        out[f"AP {h:g} s"] = lead(m["by_lead_time"], h, "ap")
    for h in (1.0, 3.0):
        out[f"AUROC {h:g} s (after cause)"] = lead(m["by_lead_time_after_cause"], h, "auroc")
        out[f"AP {h:g} s (after cause)"] = lead(m["by_lead_time_after_cause"], h, "ap")
    out["ECE 1 s"] = m["calibration"]["1s"]["ece"]
    out["ECE 3 s"] = m["calibration"]["3s"]["ece"]
    out["countdown MAE [s]"] = m["countdown"]["summary"]["mae_s"]
    tl = m["two_level"]
    for lvl, name in (("caution", "Caution"), ("imminent", "Imminent")):
        a = tl[lvl]
        out[f"{name}: fallers warned [%]"] = a["fallers_warned_%"]
        out[f"{name}: warned >= 0.5 s [%]"] = a["warned_>=0.5s_%"]
        out[f"{name}: warned >= 1 s [%]"] = a["warned_>=1s_%"]
        out[f"{name}: median warning [s]"] = a["median_warning_s"]
        out[f"{name}: healthy runs alarmed [%]"] = a["healthy_alarmed_%"]
        out[f"{name}: faulty survivors alarmed [%]"] = a["survivors_alarmed_%"]
        out[f"{name}: false alarms / h (healthy)"] = a["false_alarms_per_hour_healthy"]
    out["Caution threshold"] = tl["caution_threshold"]
    out["Imminent threshold"] = tl["imminent_threshold"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    table, missing = {}, []
    for model, runs in RUNS.items():
        vals = []
        for r in runs:
            p = os.path.join(R, r, f"metrics_{a.split}.json")
            if not os.path.exists(p):
                missing.append(p); continue
            vals.append(metrics(json.load(open(p))))
        if vals:
            table[model] = {k: np.array([v[k] for v in vals], float) for k in vals[0]}
            table[model]["_n"] = len(vals)
    if missing:
        print(f"missing (not scored yet): {len(missing)} run(s)")
    if not table:
        return
    models = list(table)
    keys = [k for k in table[models[0]] if k != "_n"]

    def f(x):
        x = x[np.isfinite(x)]
        if not len(x):
            return "nan"
        mu, sd = x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0
        return f"{mu:.3f}±{sd:.3f}" if abs(mu) < 10 else f"{mu:.1f}±{sd:.1f}"
    w = max(len(k) for k in keys)
    print(f"\n{a.split} split, mean ± spread over seeds  (" + ", ".join(f"{m}: {table[m]['_n']} seeds" for m in models) + ")")
    print(f"{'':{w}s}  " + "  ".join(f"{m:>13s}" for m in models))
    rows = []
    for k in keys:
        print(f"{k:{w}s}  " + "  ".join(f"{f(table[m][k]):>13s}" for m in models))
        rows.append({"metric": k, **{m: f(table[m][k]) for m in models}})
    out = os.path.join(R, f"final_{a.split}.csv")
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["metric"] + models); wr.writeheader(); wr.writerows(rows)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
