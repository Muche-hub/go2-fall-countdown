#!/usr/bin/env bash
# overnight.sh - runs steps 2-6 one after the other (about 7-8 hours). Nothing here records new data,
# changes the main models, or re-chooses their thresholds; the locked test set only scores fixed models.
#
#   cd ~/go2_fall_countdown && systemd-inhibit --what=sleep:idle --why="overnight training" bash train/experiments/overnight.sh
#
# Everything is logged to results/overnight_log.txt; the final tables go to results/overnight_summary.txt.
# If one part fails, the others still run. Safe to restart: finished runs are skipped.
set -u
cd ~/go2_fall_countdown
mkdir -p results
exec > >(tee -a results/overnight_log.txt) 2>&1
PY=~/isaaclab/IsaacLab/isaaclab.sh
BEST="--dropout 0.3 --wd 1e-3 --noise 1"
q () { grep -v "^\[WARNING\]\|^\[INFO\]"; }
T0=$(date +%s)
stamp () { echo; echo "################ $1   $(date '+%H:%M')   (elapsed $(( ($(date +%s) - T0) / 60 )) min) ################"; }

run () {   # run <tag> <model> <extra args...>   (train + score on validation)
  local tag=$1 model=$2; shift 2
  if [ -f "results/$tag/metrics_val.json" ]; then echo "skip $tag (already done)"; return; fi
  echo "===== $tag  $(date +%H:%M) ====="
  mkdir -p "results/$tag"
  $PY -p train/train.py --model $model --tag "$tag" "$@" 2>&1 | q > "results/$tag/log.txt"
  grep -E "^epoch|stopping|Error|Traceback" "results/$tag/log.txt" | tail -3
}
score () {   # score <run> [extra evaluate args...]   (locked test set)
  local r=$1; shift
  $PY -p train/evaluate.py --run results/$r --cache data/locked_cache --split test --labels locked_labels "$@" 2>&1 | q > /tmp/score_log.txt
  grep -E "Traceback|Error" /tmp/score_log.txt && echo "  ^ scoring failed: $r $*"
  return 0
}

# ---------------- 0) checks ----------------
stamp "0) checks"
FREE=$(df --output=avail -BG ~ | tail -1 | tr -dc '0-9')
echo "free disk space: ${FREE} GB (need >= 8 GB)"
[ "$FREE" -lt 8 ] && { echo "NOT ENOUGH DISK SPACE - stopping"; exit 1; }
free -g | head -2
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
for f in data/full_cache/X.npy data/locked_cache/X.npy results/tune/h64_d03_wd1e-3_n1/best.pt; do
  [ -e "$f" ] || { echo "missing $f - stopping"; exit 1; }
done
echo "data and main model found"

# ---------------- smoke tests: one tiny run per new code path ----------------
stamp "smoke tests"
ok () {   # ok <name> <command...>
  local n=$1; shift
  if "$@" > /tmp/smoke_$n.txt 2>&1 && ! grep -q "Traceback" /tmp/smoke_$n.txt; then echo "  smoke $n: OK"; return 0
  else echo "  smoke $n: FAILED"; grep -A3 "Traceback" /tmp/smoke_$n.txt | tail -6; return 1; fi
}
S_BASE=1; S_ABL=1; S_LOO=1; S_AUG=1; S_EVAL=1
for m in mlp tcn tilt; do ok $m $PY -p train/train.py --model $m --smoke --tag smoke/$m || S_BASE=0; done
ok imu  $PY -p train/train.py --model lstm --smoke --signals gyro,acc,grav --tag smoke/imu || S_ABL=0
ok loo  $PY -p train/train.py --model lstm --smoke --exclude cause:push --tag smoke/loo || S_LOO=0
ok aug  $PY -p train/train.py --model lstm --smoke --noise 1 --augment bias=1,delay=2,drop=0.05 --tag smoke/aug || S_AUG=0
ok only $PY -p train/evaluate.py --run results/smoke/loo --cache data/locked_cache --split test --labels locked_labels --only cause:push || S_EVAL=0
ok corr $PY -p train/evaluate.py --run results/smoke/imu --cache data/locked_cache --split test --labels locked_labels --corrupt bias=1,delay=2,drop=0.05,noise=1 || S_EVAL=0
echo "smoke summary: baselines=$S_BASE ablation=$S_ABL leave-one-out=$S_LOO robust=$S_AUG scoring=$S_EVAL"

# ---------------- 1) step 2: baselines ----------------
stamp "step 2: baselines (MLP, TCN, tilt rule)"
if [ $S_BASE = 1 ]; then bash train/experiments/baselines.sh 2>&1 | grep -E "=====|chosen|Error|Traceback|^epoch +[0-9]+ .*best" | grep -v "^epoch" ; else echo "skipped (smoke test failed)"; fi

# ---------------- 2) step 3: sensor ablation ----------------
stamp "step 3: sensor ablation"
if [ $S_ABL = 1 ]; then
  for pair in imu:gyro,acc,grav imu_jpos:gyro,acc,grav,jpos imu_jvel:gyro,acc,grav,jvel joints:jpos,jvel; do
    name=${pair%%:*}; sig=${pair#*:}
    for s in 0 1 2; do
      run ablation/${name}_s$s lstm $BEST --signals $sig --seed $s
      [ -f results/ablation/${name}_s$s/metrics_test.json ] || score ablation/${name}_s$s
    done
  done
else echo "skipped (smoke test failed)"; fi

# ---------------- 3) step 4: leave one cause / terrain out ----------------
stamp "step 4: leave-one-out"
if [ $S_LOO = 1 ] && [ $S_EVAL = 1 ]; then
  for spec in cause:push cause:slip cause:weak_motor cause:delay cause:payload \
              terrain:flat terrain:rough terrain:slope_up terrain:slope_down terrain:stairs_up terrain:stairs_down; do
    t=loo/${spec/:/_}
    run $t lstm $BEST --exclude $spec
    [ -f results/$t/metrics_test_only_${spec/:/_}.json ] || score $t --only $spec
    [ -f results/tune/h64_d03_wd1e-3_n1/metrics_test_only_${spec/:/_}.json ] || score tune/h64_d03_wd1e-3_n1 --only $spec
  done
else echo "skipped (smoke test failed)"; fi

# ---------------- 4) step 6: realistic sensor problems ----------------
stamp "step 6: robust training + realistic sensor problems"
if [ $S_AUG = 1 ]; then
  for s in 0 1 2; do
    run robust/lstm_s$s lstm $BEST --augment bias=1,delay=2,drop=0.05 --seed $s
    [ -f results/robust/lstm_s$s/metrics_test.json ] || score robust/lstm_s$s
  done
else echo "robust training skipped (smoke test failed)"; fi
if [ $S_EVAL = 1 ]; then
  for r in tune/h64_d03_wd1e-3_n1 robust/lstm_s0 tune/h64_d03_wd1e-3 baselines/tcn_s0 baselines/mlp_s0 tune/logreg baselines/tilt_s0; do
    [ -f results/$r/best.pt ] || continue
    [ -f results/$r/metrics_test.json ] || score $r
    for c in delay=2 drop=0.1 bias=1 noise=1 bias=1,delay=2,drop=0.05,noise=1; do
      tagc=$(echo "$c" | sed 's/=//g; s/,/_/g; s/\./p/g')
      [ -f results/$r/metrics_test_corrupt_$tagc.json ] || { echo "  $r  +  $c"; score $r --corrupt $c; }
    done
  done
fi

# ---------------- 5) step 5: interpretability ----------------
stamp "step 5: which sensors matter (permutation importance)"
$PY -p train/interpret.py 2>&1 | q | grep -v "done$" | tee results/interpret_log.txt

# ---------------- 6) all tables ----------------
stamp "final tables"
{
  echo "OVERNIGHT SUMMARY  $(date)"
  echo; echo "=== Main table: validation ==="; $PY -p train/final_table.py --split val 2>&1 | q
  echo; echo "=== Main table: locked test ==="; $PY -p train/final_table.py --split test 2>&1 | q
  echo; echo "=== Statistics: 95% CIs and paired tests vs LSTM (locked test) ==="
  $PY -p train/stats.py 2>&1 | q | sed -n '/^locked test/,$p'
  echo; $PY -p train/extras_table.py 2>&1 | q
  echo; echo "=== Sensor importance ==="; cat results/interpret_log.txt
} > results/overnight_summary.txt 2>&1
cat results/overnight_summary.txt
stamp "ALL DONE"
