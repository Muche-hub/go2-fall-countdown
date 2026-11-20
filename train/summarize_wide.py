"""summarize_wide.py - the morning table of the "more sensors" study.

    python3 train/summarize_wide.py            -> prints, and writes results/wide_summary.txt / .json

Mean +- sd over the seeds that finished. Isaac numbers are VALIDATION (the locked test set stays closed);
MuJoCo numbers are zero-shot (no retraining, thresholds from Isaac validation).
"""
import json
import os

import numpy as np

ROOT = os.path.expanduser("~/go2_fall_countdown")
R = os.path.join(ROOT, "results")
LSTM33 = ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)]
GROUPS = [("21  robot IMU+joints (existing)", [f"deploy/lstm21_s{s}" for s in range(5)]),
          ("33  main model (existing)", LSTM33),
          ("33  control, rebuilt cache", ["wide/s33_s0"]),
          ("45  + torque", [f"wide/s45_s{s}" for s in range(3)]),
          ("49  + torque + foot contact", [f"wide/s49_s{s}" for s in range(3)]),
          ("64  all robot-side signals", [f"wide/all64_s{s}" for s in range(5)]),
          ("52  64 without torque", ["wide/all64-torque_s0"]),
          ("60  64 without foot contact", ["wide/all64-foot_s0"]),
          ("52  64 without action", ["wide/all64-action_s0"]),
          ("61  64 without command", ["wide/all64-cmd_s0"]),
          ("68  ORACLE (+ body speed, height)", [f"wide/oracle68_s{s}" for s in range(3)])]


def lead(m, h):
    for r in m.get("by_lead_time", []):
        if abs(float(r["h"]) - h) < 1e-6:
            return float(r["auroc"])
    return np.nan


def cause(m, g):
    for r in m.get("two_level", {}).get("by_cause", []):
        if r["group"] == g:
            return float(r.get("imm_warned_%", np.nan))
    return np.nan


COLS = [("AUROC 1s", lambda m: lead(m, 1.0), 3), ("AUROC 3s", lambda m: lead(m, 3.0), 3),
        ("caution warned%", lambda m: m["two_level"]["caution"]["fallers_warned_%"], 1),
        ("caution healthy alarm%", lambda m: m["two_level"]["caution"]["healthy_alarmed_%"], 1),
        ("imminent warned%", lambda m: m["two_level"]["imminent"]["fallers_warned_%"], 1),
        ("imminent survivors alarm%", lambda m: m["two_level"]["imminent"]["survivors_alarmed_%"], 1),
        ("imminent payload warned%", lambda m: cause(m, "payload"), 1)]

out, lines = {}, []
for tag, title in (("val", "ISAAC VALIDATION"), ("mujoco", "MUJOCO ZERO-SHOT")):
    lines += ["", f"=== {title} ===  (mean +- sd over finished seeds; n = runs)",
              f"  {'inputs':36s} {'n':>2s} " + " ".join(f"{c[0]:>24s}" for c in COLS)]
    for name, runs in GROUPS:
        ms = []
        for r in runs:
            p = os.path.join(R, r, f"metrics_{tag}.json")
            if os.path.exists(p):
                try:
                    ms.append(json.load(open(p)))
                except ValueError:
                    pass
        if not ms:
            lines.append(f"  {name:36s}  0   (not run / not finished)")
            continue
        cells, rec = [], {"n": len(ms)}
        for cname, f, d in COLS:
            v = np.array([f(m) for m in ms], float)
            mu, sd = np.nanmean(v), (np.nanstd(v) if len(v) > 1 else np.nan)
            rec[cname] = [float(mu), float(sd)]
            cells.append(f"{mu:.{d}f}" + (f" +-{sd:.{d}f}" if np.isfinite(sd) else "").rjust(8 + d))
        out.setdefault(tag, {})[name] = rec
        lines.append(f"  {name:36s} {len(ms):2d} " + " ".join(f"{c:>24s}" for c in cells))
lines += ["", "Reading guide:",
          "  * '33 control' must be close to '33 main' - otherwise the rebuilt cache or pipeline differs (do not trust the rest).",
          "  * a gain counts only if it is larger than the seed-to-seed spread (+-).",
          "  * 'payload warned' is the sinking-fall test: payload falls are mostly sinking falls in MuJoCo.",
          "  * ORACLE uses signals a real robot cannot measure directly: an upper bound, not a robot model.",
          "  * torque / foot contact in MuJoCo come from a different physics engine: a drop there = signal does not transfer."]
txt = "\n".join(lines)
print(txt)
open(os.path.join(R, "wide_summary.txt"), "w").write(txt + "\n")
json.dump(out, open(os.path.join(R, "wide_summary.json"), "w"), indent=1)
print(f"\nsaved {R}/wide_summary.txt and .json")
