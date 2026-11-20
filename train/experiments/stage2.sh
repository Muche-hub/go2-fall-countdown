#!/usr/bin/env bash
# stage2.sh - after tuning (validation split only; the locked set is never touched).
#   A) finish the tuning grid (the two 128-unit runs that ran out of GPU memory)
#   B) window length test: 0.5, 1, 2, 4 s, for the chosen LSTM and for logistic regression
#   C) repeat the chosen LSTM and logistic regression with seeds 1-4 (seed 0 = the tuning run)
#   D) robustness: score models on validation data with added sensor noise (x1, x2)
#   E) the chosen LSTM with the 5 s labels
#
#   bash ~/go2_fall_countdown/train/experiments/stage2.sh
#
# Chosen LSTM (lowest validation loss in the sweep, rule fixed beforehand):
#   hidden 64, 2 layers, dropout 0.3, weight decay 1e-3, training noise x1
set -u
cd ~/go2_fall_countdown
PY=~/isaaclab/IsaacLab/isaaclab.sh
BEST="--dropout 0.3 --wd 1e-3 --noise 1"

run () {   # run <tag> <model> <extra args...>
  local tag=$1 model=$2; shift 2
  if [ -f "results/$tag/metrics_val.json" ]; then echo "skip $tag (already done)"; return; fi
  echo "===== $tag  $(date +%H:%M) ====="
  mkdir -p "results/$tag"
  $PY -p train/train.py --model $model --tag "$tag" "$@" 2>&1 | grep -v "^\[WARNING\]\|^\[INFO\]" | tee "results/$tag/log.txt" | grep -E "^epoch|stopping|Error|error"
}

# A) finish tuning
run tune/h128_d03_wd1e-3     lstm --hidden 128 --dropout 0.3 --wd 1e-3
run tune/h128_d03_wd1e-3_n1  lstm --hidden 128 --dropout 0.3 --wd 1e-3 --noise 1

# B) window length; all four lengths are SCORED on the same steps (from 3.98 s on, where the
#    longest window first fits; causes start at 4 s or later, so no fall is missed)
for w in 25 50 100 200; do
  run window/lstm_w$w   lstm   $BEST --win $w --score_from_step 199
  run window/logreg_w$w logreg       --win $w --score_from_step 199
done

# C) seeds
for s in 1 2 3 4; do
  run seeds/lstm_s$s   lstm   $BEST --seed $s
  run seeds/logreg_s$s logreg       --seed $s
done

# D) robustness to sensor noise (same validation episodes, threshold kept from clean validation)
for r in tune/h64_d03_wd1e-3_n1 tune/h64_d03_wd1e-3 tune/logreg; do
  for n in 1 2; do
    if [ -f "results/$r/metrics_val_noise$n.json" ]; then echo "skip $r noise $n"; continue; fi
    echo "===== noise x$n on $r  $(date +%H:%M) ====="
    $PY -p train/evaluate.py --run results/$r --cache data/full_cache --split val --eval_noise $n 2>&1 \
      | grep -v "^\[WARNING\]\|^\[INFO\]" > "results/$r/log_noise$n.txt"
    grep -A9 "Will it fall" "results/$r/log_noise$n.txt" | head -9
  done
done

# E) 5 s labels with the chosen LSTM
run h5s/lstm_best lstm $BEST --labels full_labels_5s

echo "===== stage 2 done $(date +%H:%M) ====="
for d in tune window seeds h5s; do
  echo; echo "########## $d ##########"
  $PY -p train/summarize.py results/$d 2>&1 | grep -v "^\[WARNING\]\|^\[INFO\]"
done
