#!/usr/bin/env bash
# rescore.sh - score the 10 final runs again on VALIDATION with the new scoring
# (two-level alarm, after-cause scores). No retraining. Then print the paper table.
#   bash ~/go2_fall_countdown/train/experiments/rescore.sh
set -u
cd ~/go2_fall_countdown
PY=~/isaaclab/IsaacLab/isaaclab.sh
RUNS="tune/h64_d03_wd1e-3_n1 seeds/lstm_s1 seeds/lstm_s2 seeds/lstm_s3 seeds/lstm_s4 tune/logreg seeds/logreg_s1 seeds/logreg_s2 seeds/logreg_s3 seeds/logreg_s4"
for r in $RUNS; do
  echo "===== $r  $(date +%H:%M:%S) ====="
  $PY -p train/evaluate.py --run results/$r --cache data/full_cache --split val 2>&1 \
    | grep -v "^\[WARNING\]\|^\[INFO\]" > results/$r/log_rescore.txt
  grep -E "Traceback|Error" results/$r/log_rescore.txt
  grep -A16 "^6) Two-level" results/$r/log_rescore.txt | head -16
done
$PY -p train/final_table.py --split val 2>&1 | grep -v "^\[WARNING\]\|^\[INFO\]"
