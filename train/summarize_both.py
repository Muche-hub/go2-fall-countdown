"""summarize_both.py - item 11 table: Isaac-only vs trained on both simulators.

    python3 train/summarize_both.py     -> prints, writes results/both_summary.txt / .json
"""
import json
import os

import numpy as np

R = os.path.join(os.path.expanduser("~/go2_fall_countdown"), "results")
GROUPS = [("33  Isaac only (existing)", ["tune/h64_d03_wd1e-3_n1"] + [f"seeds/lstm_s{s}" for s in range(1, 5)]),
          ("33  both, 10 % MuJoCo train", [f"both/both33_f10_s{s}" for s in range(3)]),
          ("33  both, 25 % MuJoCo train", [f"both/both33_f25_s{s}" for s in range(3)]),
          ("33  both, 100 % MuJoCo train", [f"both/both33_s{s}" for s in range(5)]),
          ("21  Isaac only (existing, robot)", [f"deploy/lstm21_s{s}" for s in range(5)]),
          ("21  both, 100 % (robot)", [f"both/both21_s{s}" for s in range(5)]),
          ("33  MuJoCo only (reverse)", [f"both/mjonly33_s{s}" for s in range(3)])]


def lead(m, h):
    for r in m.get("by_lead_time", []):
        if abs(float(r["h"]) - h) < 1e-6:
            return float(r["auroc"])
    return np.nan


def tl(lvl, key):
    return lambda m: float(m["two_level"][lvl][key])


A1, A3 = (lambda m: lead(m, 1.0)), (lambda m: lead(m, 3.0))
TABLES = [("ISAAC VALIDATION (Isaac episodes only)", "isaacval",
           [("AUROC 1s", A1, 3), ("AUROC 3s", A3, 3), ("caution warned%", tl("caution", "fallers_warned_%"), 1),
            ("caution healthy%", tl("caution", "healthy_alarmed_%"), 1), ("imminent warned%", tl("imminent", "fallers_warned_%"), 1)]),
          ("MUJOCO HELD-OUT HALF (never trained on)", "mjhold",
           [("AUROC 1s", A1, 3), ("AUROC 3s", A3, 3), ("caution warned%", tl("caution", "fallers_warned_%"), 1),
            ("caution healthy%", tl("caution", "healthy_alarmed_%"), 1), ("imminent warned%", tl("imminent", "fallers_warned_%"), 1),
            ("imm. survivors%", tl("imminent", "survivors_alarmed_%"), 1)]),
          ("MUJOCO HELD-OUT: SINKING falls (vs all non-falls)", "mjhold_sink",
           [("AUROC 1s", A1, 3), ("AUROC 3s", A3, 3), ("caution warned%", tl("caution", "fallers_warned_%"), 1),
            ("imminent warned%", tl("imminent", "fallers_warned_%"), 1), ("imm. median lead s", tl("imminent", "median_warning_s"), 2)]),
          ("MUJOCO HELD-OUT: TIPPING falls (vs all non-falls)", "mjhold_tip",
           [("AUROC 1s", A1, 3), ("AUROC 3s", A3, 3), ("caution warned%", tl("caution", "fallers_warned_%"), 1),
            ("imminent warned%", tl("imminent", "fallers_warned_%"), 1), ("imm. median lead s", tl("imminent", "median_warning_s"), 2)])]

out, lines = {}, []
for title, tag, cols in TABLES:
    lines += ["", f"=== {title} ===   mean +- sd over seeds",
              f"  {'model':34s} {'n':>2s} " + " ".join(f"{c[0]:>19s}" for c in cols)]
    for name, runs in GROUPS:
        ms = [json.load(open(p)) for p in (os.path.join(R, r, f"metrics_{tag}.json") for r in runs) if os.path.exists(p)]
        if not ms:
            lines.append(f"  {name:34s}  0   (not run)")
            continue
        cells, rec = [], {"n": len(ms)}
        for cn, f, d in cols:
            v = []
            for m in ms:
                try:
                    v.append(f(m))
                except (KeyError, TypeError, ValueError):
                    v.append(np.nan)
            v = np.array(v, float)
            mu = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            sd = float(np.nanstd(v)) if np.isfinite(v).sum() > 1 else np.nan
            rec[cn] = [mu, sd]
            cells.append((f"{mu:.{d}f}" + (f" +-{sd:.{d}f}" if np.isfinite(sd) else "")).rjust(19))
        out.setdefault(tag, {})[name] = rec
        lines.append(f"  {name:34s} {len(ms):2d} " + " ".join(cells))
lines += ["", "Reading guide:",
          "  * MuJoCo held-out half: no model (old or new) ever trained on these episodes or chose thresholds on them.",
          "  * the main question: does 'imminent warned%' on SINKING falls rise for the 'both' models?",
          "  * and the price: Isaac validation should stay about the same (no forgetting).",
          "  * 10 % / 25 % rows = how little new-simulator data is enough (useful for a real robot).",
          "  * thresholds: Isaac-only models use Isaac validation; 'both' models use Isaac + MuJoCo validation."]
txt = "\n".join(lines)
print(txt)
open(os.path.join(R, "both_summary.txt"), "w").write(txt + "\n")
json.dump(out, open(os.path.join(R, "both_summary.json"), "w"), indent=1)
print(f"\nsaved {R}/both_summary.txt and .json")
