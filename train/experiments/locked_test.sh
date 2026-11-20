#!/usr/bin/env bash
# locked_test.sh - the ONE-TIME final test on the locked set (seed 3001, never looked at before).
# Everything (model, settings, window, thresholds, alarm rules) was fixed on validation and is
# tagged in git as 'final-val' BEFORE this runs. Thresholds come unchanged from each run's operating.json.
#
#   bash ~/go2_fall_countdown/train/experiments/locked_test.sh
set -u
cd ~/go2_fall_countdown
PY=~/isaaclab/IsaacLab/isaaclab.sh
q () { grep -v "^\[WARNING\]\|^\[INFO\]"; }

# 0) freeze: prove all choices were made before the test
if ! git rev-parse -q --verify refs/tags/final-val >/dev/null; then
  git tag -a final-val -m "All choices fixed on validation, before the locked test" && git push -q origin final-val
fi
echo "code frozen at: $(git describe --tags --always)"

# 1) labels and cache for the locked set (same tools as for training data)
[ -d data/locked_labels ] || $PY -p tools/build_labels.py data/locked 2>&1 | q
[ -f data/locked_cache/X.npy ] || $PY -p train/prepare.py --data data/locked --labels locked_labels \
    --out data/locked_cache --all_split test 2>&1 | q

# 2) the clean-trained LSTM needs its validation thresholds for the noise comparison
[ -f results/tune/h64_d03_wd1e-3/metrics_val.json ] && \
  ! grep -q imminent_threshold results/tune/h64_d03_wd1e-3/operating.json && \
  $PY -p train/evaluate.py --run results/tune/h64_d03_wd1e-3 --cache data/full_cache --split val 2>&1 | q > /dev/null

# 3) score the 10 final runs on the locked set
RUNS="tune/h64_d03_wd1e-3_n1 seeds/lstm_s1 seeds/lstm_s2 seeds/lstm_s3 seeds/lstm_s4 tune/logreg seeds/logreg_s1 seeds/logreg_s2 seeds/logreg_s3 seeds/logreg_s4"
for r in $RUNS; do
  echo "===== test: $r  $(date +%H:%M:%S) ====="
  $PY -p train/evaluate.py --run results/$r --cache data/locked_cache --split test --labels locked_labels 2>&1 | q > results/$r/log_test.txt
  grep -E "Traceback|Error|operating threshold" results/$r/log_test.txt
done

# 4) robustness on the locked set: sensor noise x1 and x2 (seed-0 runs)
for r in tune/h64_d03_wd1e-3_n1 tune/h64_d03_wd1e-3 tune/logreg; do
  for n in 1 2; do
    echo "===== test + noise x$n: $r ====="
    $PY -p train/evaluate.py --run results/$r --cache data/locked_cache --split test --labels locked_labels \
        --eval_noise $n 2>&1 | q > results/$r/log_test_noise$n.txt
    grep -A8 "Will it fall" results/$r/log_test_noise$n.txt | head -8 | awk 'NR==1 || /auroc/ || /^ +(1\.000|3\.000) /'
  done
done

# 5) the paper table
$PY -p train/final_table.py --split test 2>&1 | q
echo; echo "validation table for comparison:"; cat results/final_val.csv
