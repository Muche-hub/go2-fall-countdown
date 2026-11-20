#!/usr/bin/env bash
# sweep.sh - LSTM tuning runs on the VALIDATION split (3 s labels, 2 s window). Locked set is never touched.
# Selection rule, fixed before looking at results: lowest validation log-loss.
#
#   bash ~/go2_fall_countdown/train/experiments/sweep.sh
#
# Each line: run tag, then the settings that differ from the defaults
# (defaults: hidden 64, layers 2, dropout 0.1, weight decay 1e-4, no noise).
set -u
cd ~/go2_fall_countdown
PY=~/isaaclab/IsaacLab/isaaclab.sh
mkdir -p results/tune

RUNS=(
  "tune/h64_d01            "
  "tune/h64_d03            --dropout 0.3"
  "tune/h64_d03_wd1e-3     --dropout 0.3 --wd 1e-3"
  "tune/h32_d01            --hidden 32"
  "tune/h128_d03_wd1e-3    --hidden 128 --dropout 0.3 --wd 1e-3"
  "tune/h64_d01_n1         --noise 1"
  "tune/h64_d03_n1         --dropout 0.3 --noise 1"
  "tune/h64_d03_wd1e-3_n1  --dropout 0.3 --wd 1e-3 --noise 1"
  "tune/h128_d03_wd1e-3_n1 --hidden 128 --dropout 0.3 --wd 1e-3 --noise 1"
  "tune/h32_d03_n1         --hidden 32 --dropout 0.3 --noise 1"
  "tune/logreg             --model logreg"
)

for line in "${RUNS[@]}"; do
  read -r tag extra <<< "$line"
  if [ -f "results/$tag/metrics_val.json" ]; then echo "skip $tag (already done)"; continue; fi
  model=lstm
  [[ "$extra" == *"--model logreg"* ]] && model=logreg && extra="${extra/--model logreg/}"
  echo "===== $tag  $(date +%H:%M) ====="
  mkdir -p "results/$tag"
  $PY -p train/train.py --model $model --tag "$tag" $extra 2>&1 | grep -v "^\[WARNING\]\|^\[INFO\]" | tee "results/$tag/log.txt"
done
echo "===== sweep done $(date +%H:%M) ====="
$PY -p train/summarize.py results/tune 2>&1 | grep -v "^\[WARNING\]\|^\[INFO\]"
