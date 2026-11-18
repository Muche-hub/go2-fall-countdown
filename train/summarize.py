"""summarize.py - one table comparing finished runs (validation results only).

    python train/summarize.py                        (all runs under results/)
    python train/summarize.py results/tune           (only the tuning runs)

Runs are sorted by validation log-loss, the selection rule fixed BEFORE tuning
(a proper scoring rule: it rewards both ranking and honest chances).
Writes summary.csv in the folder given.
"""
import csv
import glob
import json
import os
import sys

ROOT = os.path.expanduser("~/go2_fall_countdown/results")


def get(rows, h, key):
    for r in rows:
        if abs(r["h"] - h) < 1e-9:
            return r.get(key, float("nan"))
    return float("nan")


def main():
    top = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    out = []
    for cfg_path in sorted(glob.glob(os.path.join(top, "**", "config.json"), recursive=True)):
        d = os.path.dirname(cfg_path)
        mp = os.path.join(d, "metrics_val.json")
        if not os.path.exists(mp) or "_smoke" in d:
            continue
        cfg = json.load(open(cfg_path))
        m = json.load(open(mp))
        with open(os.path.join(d, "train_log.csv")) as fh:
            log = list(csv.DictReader(fh))
        vl = [float(r["val_loss"]) for r in log]
        best_ep = vl.index(min(vl)) + 1
        H = m["window_s"]
        lt = m["by_lead_time"]
        al = m["alarms"]
        out.append({
            "run": os.path.relpath(d, top),
            "model": cfg["model"], "H_s": H, "win_s": cfg["win"] * cfg.get("dt", 0.02),
            "hidden": cfg["hidden"] if cfg["model"] == "lstm" else "",
            "layers": cfg["layers"] if cfg["model"] == "lstm" else "",
            "dropout": cfg["dropout"] if cfg["model"] == "lstm" else "",
            "wd": cfg["wd"], "noise": cfg.get("noise", 0.0), "seed": cfg["seed"],
            "params": cfg.get("n_params", ""),
            "val_loss": min(vl), "best_epoch": best_ep, "epochs": len(vl),
            "auroc_1s": get(lt, 1.0, "auroc"), "auroc_3s": get(lt, 3.0, "auroc"),
            "ap_1s": get(lt, 1.0, "ap"), "ap_3s": get(lt, 3.0, "ap"),
            "best_f1_3s": get(lt, 3.0, "best_f1"),
            "ece_1s": m["calibration"].get("1s", {}).get("ece", float("nan")),
            "countdown_mae_s": m["countdown"]["summary"]["mae_s"],
            "thr": m.get("operating_threshold", float("nan")),
            "warned_1s_%": al["warned_>=1s_%"], "median_warning_s": al["median_warning_s"],
            "healthy_FA_%": al["healthy_with_false_alarm_%"],
            "FA_h_healthy": al.get("false_alarms_per_hour_healthy", float("nan")),
            "FA_h_fault": al.get("false_alarms_per_hour_fault_runs", float("nan")),
        })
    if not out:
        sys.exit(f"no finished runs with metrics_val.json under {top}")
    out.sort(key=lambda r: (r["H_s"], r["val_loss"]))
    cols = ["run", "model", "H_s", "win_s", "hidden", "dropout", "wd", "noise", "val_loss", "best_epoch",
            "auroc_1s", "auroc_3s", "ap_1s", "ap_3s", "best_f1_3s", "ece_1s", "countdown_mae_s",
            "warned_1s_%", "median_warning_s", "healthy_FA_%", "FA_h_healthy", "FA_h_fault"]

    def f(v):
        if isinstance(v, float):
            return "nan" if v != v else f"{v:.5f}" if 0 < abs(v) < 0.05 else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
        return str(v)
    w = {c: max(len(c), max(len(f(r[c])) for r in out)) for c in cols}
    print("  ".join(c.rjust(w[c]) for c in cols))
    for r in out:
        print("  ".join(f(r[c]).rjust(w[c]) for c in cols))
    with open(os.path.join(top, "summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        wr.writeheader(); wr.writerows(out)
    print(f"\nsaved {os.path.join(top, 'summary.csv')}")


if __name__ == "__main__":
    main()
