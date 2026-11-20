#!/usr/bin/env bash
# fair.sh - (A) fair comparison under MATCHED conditions and (B) the model for the real robot. ~3 hours.
#   cd ~/go2_fall_countdown && systemd-inhibit --what=sleep:idle --why="training" bash train/experiments/fair.sh
# A) clean -> clean : every model trained without noise, tested on clean data
#    noisy -> noisy : every model trained with noise x1, tested with the same noise x1 (fixed seed, same for all)
#    New runs needed: clean LSTM seeds 1-4, clean MLP and TCN (5 seeds), noise-trained LogReg and tilt rule (5 seeds).
#    MLP/TCN keep the widths chosen on validation in step 2.
# B) deployment model: LSTM, IMU + joint positions (21 inputs), robust-trained (noise, bias, delay, drops), 5 seeds;
#    plus an IMU-only backup (3 seeds). Scored on the locked set clean and with all sensor problems together.
set -u
cd ~/go2_fall_countdown
exec > >(tee -a results/fair_log.txt) 2>&1
PY=~/isaaclab/IsaacLab/isaaclab.sh
q () { grep -v "^\[WARNING\]\|^\[INFO\]"; }
REG_CLEAN="--dropout 0.3 --wd 1e-3"
ROBUST="--dropout 0.3 --wd 1e-3 --noise 1 --augment bias=1,delay=2,drop=0.05"
COMBO="bias=1,delay=2,drop=0.05,noise=1"
T0=$(date +%s)
stamp () { echo; echo "######## $1   $(date '+%H:%M')   (elapsed $(( ($(date +%s) - T0) / 60 )) min) ########"; }
run () {
  local tag=$1 model=$2; shift 2
  if [ -f "results/$tag/metrics_val.json" ]; then echo "skip $tag"; return; fi
  echo "===== $tag  $(date +%H:%M) ====="
  mkdir -p "results/$tag"
  $PY -p train/train.py --model $model --tag "$tag" "$@" 2>&1 | q > "results/$tag/log.txt"
  grep -E "stopping|Error|Traceback" "results/$tag/log.txt" | tail -2
}
score () {
  local r=$1; shift
  $PY -p train/evaluate.py --run results/$r --cache data/locked_cache --split test --labels locked_labels "$@" 2>&1 | q > /tmp/score_log.txt
  grep -E "Traceback|Error" /tmp/score_log.txt && echo "  ^ scoring failed: $r $*"
  return 0
}
MLP_H=$(python3 -c "import json;print(json.load(open('results/baselines/mlp_s0/config.json'))['hidden'])")
TCN_H=$(python3 -c "import json;print(json.load(open('results/baselines/tcn_s0/config.json'))['hidden'])")
echo "widths from step 2: MLP $MLP_H, TCN $TCN_H   free disk: $(df --output=avail -BG ~ | tail -1)"

stamp "A1) clean-trained models"
for s in 1 2 3 4; do run fair/lstm_clean_s$s lstm $REG_CLEAN --seed $s; done
for s in 0 1 2 3 4; do
  run fair/mlp_clean_s$s mlp --hidden $MLP_H $REG_CLEAN --seed $s
  run fair/tcn_clean_s$s tcn --hidden $TCN_H $REG_CLEAN --seed $s
done

stamp "A2) noise-trained LogReg and tilt rule"
for s in 0 1 2 3 4; do
  run fair/logreg_noise_s$s logreg --noise 1 --seed $s
  run fair/tilt_noise_s$s tilt --noise 1 --seed $s
done

stamp "B) deployment model (21 inputs, robust) + IMU-only backup"
for s in 0 1 2 3 4; do run deploy/lstm21_s$s lstm $ROBUST --signals gyro,acc,grav,jpos --seed $s; done
for s in 0 1 2; do run deploy/lstm9_s$s lstm $ROBUST --signals gyro,acc,grav --seed $s; done
for r in deploy/lstm21_s0 deploy/lstm21_s1 deploy/lstm21_s2 deploy/lstm21_s3 deploy/lstm21_s4 deploy/lstm9_s0 deploy/lstm9_s1 deploy/lstm9_s2 \
         tune/h64_d03_wd1e-3_n1 seeds/lstm_s1 seeds/lstm_s2 seeds/lstm_s3 seeds/lstm_s4; do
  [ -f results/$r/metrics_test.json ] || score $r
  [ -f results/$r/metrics_test_corrupt_bias1_delay2_drop0p05_noise1.json ] || score $r --corrupt $COMBO
done

stamp "statistics: matched conditions"
{
  echo "FAIR COMPARISON + DEPLOYMENT MODEL   $(date)"
  echo; echo "=== Condition 1: all trained clean, tested clean ==="
  $PY -p train/stats.py --set clean 2>&1 | q | sed -n '/^locked test/,$p'
  echo; echo "=== Condition 2: all trained with noise x1, tested with noise x1 ==="
  $PY -p train/stats.py --set noisy --corrupt noise=1 2>&1 | q | sed -n '/^locked test/,$p'
  echo; $PY -p train/deploy_table.py 2>&1 | q
} > results/fair_summary.txt 2>&1
cat results/fair_summary.txt
stamp "ALL DONE"
