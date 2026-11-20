#!/usr/bin/env bash
# overnight_wide.sh - "more sensors" study: does the predictor get better with 45 / 49 / 64 signals than with 33?
#
#   cd ~/go2_fall_countdown && systemd-inhibit --what=sleep:idle --why="overnight training" bash train/experiments/overnight_wide.sh
#
# * New files only: data/full_cache68, data/mujoco_cache68, results/wide/*.  Nothing old is changed or re-scored.
# * Isaac numbers = validation; MuJoCo = zero-shot.  The LOCKED test set is NOT opened.
# * Runs in order of importance, so if time runs out the important parts are done.  It stops starting new
#   trainings after DEADLINE minutes (default 450 = 7.5 h).  Safe to restart: finished parts are skipped.
# * Log: results/wide_log.txt     Morning table: results/wide_summary.txt
set -u
cd ~/go2_fall_countdown
mkdir -p results/wide
exec > >(tee -a results/wide_log.txt) 2>&1
PY=~/isaaclab/IsaacLab/isaaclab.sh
BEST="--dropout 0.3 --wd 1e-3 --noise 1"          # the same settings as the main 33-input LSTM
DEADLINE=${DEADLINE:-450}
q () { grep -v "^\[WARNING\]\|^\[INFO\]"; }
T0=$(date +%s)
mins () { echo $(( ($(date +%s) - T0) / 60 )); }
stamp () { echo; echo "################ $1   $(date '+%H:%M')   (elapsed $(mins) min) ################"; }

train_run () {   # train_run <tag> <signal set> <seed>
  local tag=wide/$1 sig=$2 seed=$3
  if [ -f "results/$tag/metrics_val.json" ]; then echo "skip $tag (already trained)"
  elif [ "$(mins)" -ge "$DEADLINE" ]; then echo "skip $tag (time is up)"; return
  else
    echo "===== train $tag  ($sig, seed $seed)  $(date +%H:%M) ====="
    mkdir -p "results/$tag"
    $PY -p train/train_wide.py --model lstm --cache data/full_cache68 --signals $sig --seed $seed --tag $tag $BEST 2>&1 | q > "results/$tag/log.txt"
    if grep -qi "out of memory" "results/$tag/log.txt"; then
      echo "  GPU memory full - trying again with the data in normal memory (slower)"
      $PY -p train/train_wide.py --model lstm --cache data/full_cache68 --signals $sig --seed $seed --tag $tag $BEST --data_on_gpu 0 2>&1 | q > "results/$tag/log.txt"
    fi
    grep -E "^epoch|stopping|Error|Traceback" "results/$tag/log.txt" | tail -2
  fi
  if [ -f "results/$tag/metrics_val.json" ] && [ ! -f "results/$tag/metrics_mujoco.json" ]; then
    $PY -p train/train_wide.py score results/$tag data/mujoco_cache68 mujoco_labels mujoco 2>&1 | q > "results/$tag/log_mujoco.txt"
    grep -E "Traceback|Error" "results/$tag/log_mujoco.txt" && echo "  ^ MuJoCo scoring failed: $tag"
  fi
  return 0
}

# ---------------- 0) checks ----------------
stamp "0) checks"
FREE=$(df --output=avail -BG ~ | tail -1 | tr -dc '0-9')
echo "free disk space: ${FREE} GB (need >= 10 GB)"
[ "$FREE" -lt 10 ] && { echo "NOT ENOUGH DISK SPACE - stopping"; exit 1; }
free -g | head -2
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
for f in data/full_cache/X.npy data/mujoco_cache/X.npy data/full_labels data/mujoco_labels; do
  [ -e "$f" ] || { echo "missing $f - stopping"; exit 1; }
done

# ---------------- 1) the two 68-signal caches ----------------
stamp "1) building the 68-signal caches"
if [ ! -f data/full_cache68/info.json ]; then
  $PY -p train/prepare_wide.py --data data/full --out data/full_cache68 2>&1 | q | grep -v "^  read "
fi
if [ ! -f data/mujoco_cache68/info.json ]; then
  $PY -p train/prepare_wide.py --data data/mujoco --labels mujoco_labels --out data/mujoco_cache68 --all_split test 2>&1 | q | grep -v "^  read "
fi
python3 train/check_wide.py data/full_cache data/full_cache68 || { echo "Isaac cache check failed - stopping"; exit 1; }
python3 train/check_wide.py data/mujoco_cache data/mujoco_cache68 || { echo "MuJoCo cache check failed - stopping"; exit 1; }

# ---------------- 2) smoke test ----------------
stamp "2) smoke test (tiny run, 2 epochs)"
if [ ! -f results/wide/_smoke/metrics_val.json ]; then
  $PY -p train/train_wide.py --model lstm --cache data/full_cache68 --signals all64 --smoke --tag wide/_smoke $BEST 2>&1 | q > /tmp/wide_smoke.txt
fi
if [ ! -f results/wide/_smoke/metrics_val.json ] || grep -q Traceback /tmp/wide_smoke.txt 2>/dev/null; then
  echo "SMOKE TEST FAILED - stopping. Last lines:"; tail -15 /tmp/wide_smoke.txt; exit 1
fi
$PY -p train/train_wide.py score results/wide/_smoke data/mujoco_cache68 mujoco_labels mujoco 2>&1 | q > /tmp/wide_smoke_mj.txt
grep -q Traceback /tmp/wide_smoke_mj.txt && { echo "SMOKE MuJoCo SCORING FAILED - stopping"; tail -15 /tmp/wide_smoke_mj.txt; exit 1; }
echo "smoke test OK (train + validation + MuJoCo scoring)"

# ---------------- 3) round 1: one seed of everything (most important first) ----------------
stamp "3) round 1: one seed per input set"
train_run s33_s0 s33 0              # control: must match the existing 33-input model
train_run all64_s0 all64 0
train_run s49_s0 s49 0
train_run s45_s0 s45 0
train_run oracle68_s0 oracle68 0
for g in torque foot action cmd; do train_run all64-${g}_s0 all64-$g 0; done
python3 train/summarize_wide.py > /dev/null 2>&1

# ---------------- 4) round 2: more seeds, so differences can be trusted ----------------
stamp "4) round 2: more seeds"
for s in 1 2; do
  train_run all64_s$s all64 $s
  train_run s49_s$s s49 $s
  train_run s45_s$s s45 $s
  train_run oracle68_s$s oracle68 $s
done
for s in 3 4; do train_run all64_s$s all64 $s; done

# ---------------- 5) morning table ----------------
stamp "5) summary"
python3 train/summarize_wide.py
stamp "ALL DONE"
