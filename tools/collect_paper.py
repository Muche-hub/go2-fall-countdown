"""collect_paper.py - copy the result summaries the paper quotes from results/ (local working folder, not in git)
into paper/numbers/ (organised, in git). Run it after any experiment that changes a summary.

    python3 tools/collect_paper.py

Nothing in results/ is changed. Missing files are listed, not an error.
"""
import glob
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "numbers")
GROUPS = {
    "isaac": ["stats_test.json", "stats_test_*.json", "extras_test.json", "interpret_test.json", "mismatch_test.json",
              "noise_sweep_test.json", "final_test.csv", "final_val.csv"],
    "mujoco": ["stats_mujoco.json", "mujoco_zero_shot.txt", "mujoco_zero_shot.json", "mujoco_fall_type.json",
               "warning_time_*.json", "speed_test_*.json", "threshold_retune_*.json", "importance_time_*.json"],
    "studies": ["wide_summary.txt", "wide_summary.json", "both_summary.txt", "both_summary.json"],
    "reflex": ["reflex/reflex_*_summary.txt", "reflex/reflex_*_summary.json",
               "reflex/reflex_*_mcnemar.txt", "reflex/reflex_*_mcnemar.json"],
}
n, missing = 0, []
for group, patterns in GROUPS.items():
    os.makedirs(os.path.join(OUT, group), exist_ok=True)
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(RES, pat)))
        if not hits:
            missing.append(pat)
        for src in hits:
            shutil.copy2(src, os.path.join(OUT, group, os.path.basename(src)))
            n += 1
print(f"copied {n} files into paper/numbers/")
if missing:
    print("not found in results/ (fine if that experiment was not run):", ", ".join(missing))
