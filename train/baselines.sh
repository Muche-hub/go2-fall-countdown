#!/usr/bin/env bash
# baselines.sh - Step 2: three extra baselines, trained and scored exactly like the LSTM.
#   MLP  : the same 198 window summaries as logistic regression, but a small neural network (no step order)
#   TCN  : causal 1-D convolutions over the same 2 s window (another sequence model)
#   Tilt : physics rule from current tilt angle + tilt rate (threshold chosen on validation)
# MLP and TCN get the LSTM's regularisation (dropout 0.3, weight decay 1e-3, training noise x1) and a
# small width sweep on VALIDATION (lowest validation loss wins, same rule as for the LSTM).
#   bash ~/go2_fall_countdown/train/baselines.sh
set -u
cd ~/go2_fall_countdown
PY=~/isaaclab/IsaacLab/isaaclab.sh
REG="--dropout 0.3 --wd 1e-3 --noise 1"
q () { grep -v "^\[WARNING\]\|^\[INFO\]"; }

run () {   # run <tag> <model> <extra args...>
  local tag=$1 model=$2; shift 2
  if [ -f "results/$tag/metrics_val.json" ]; then echo "skip $tag (already done)"; return; fi
  echo "===== $tag  $(date +%H:%M) ====="
  mkdir -p "results/$tag"
  $PY -p train/train.py --model $model --tag "$tag" "$@" 2>&1 | q | tee "results/$tag/log.txt" | grep -E "^model|^epoch|stopping|Error|error"
}
best_width () {   # lowest validation loss among results/baselines/sweep/<prefix>_h*
  python3 - "$1" <<'PYEOF'
import csv, glob, sys, os
best = None
for d in glob.glob(f"results/baselines/sweep/{sys.argv[1]}_h*"):
    f = os.path.join(d, "train_log.csv")
    if not os.path.exists(f):
        continue
    v = min(float(r["val_loss"]) for r in csv.DictReader(open(f)))
    h = int(d.rsplit("_h", 1)[1])
    if best is None or v < best[0]:
        best = (v, h)
print(best[1])
PYEOF
}

# A) width sweep, seed 0 (validation only)
for h in 64 128 256; do run baselines/sweep/mlp_h$h mlp --hidden $h $REG; done
for h in 24 40 64;   do run baselines/sweep/tcn_h$h tcn --hidden $h $REG; done
MLP_H=$(best_width mlp); TCN_H=$(best_width tcn)
echo "chosen on validation: MLP hidden $MLP_H, TCN channels $TCN_H"

# B) five seeds of each chosen baseline
for s in 0 1 2 3 4; do
  run baselines/mlp_s$s  mlp  --hidden $MLP_H $REG --seed $s
  run baselines/tcn_s$s  tcn  --hidden $TCN_H $REG --seed $s
  run baselines/tilt_s$s tilt --seed $s
done

# C) locked test set: thresholds reused unchanged from validation
for s in 0 1 2 3 4; do
  for m in mlp tcn tilt; do
    r=baselines/${m}_s$s
    [ -f "results/$r/metrics_test.json" ] && continue
    echo "===== test: $r ====="
    $PY -p train/evaluate.py --run results/$r --cache data/locked_cache --split test --labels locked_labels 2>&1 | q > results/$r/log_test.txt
    grep -E "Traceback|Error" results/$r/log_test.txt
  done
done

# D) tables: final table (all models) and statistics (CIs, paired tests vs LSTM)
$PY -p train/final_table.py --split val 2>&1 | q
$PY -p train/final_table.py --split test 2>&1 | q
$PY -p train/stats.py 2>&1 | q | sed -n '/^locked test/,$p'
