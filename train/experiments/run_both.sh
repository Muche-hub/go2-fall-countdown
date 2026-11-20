#!/usr/bin/env bash
# run_both.sh - item 11: train on BOTH simulators, test on a held-out MuJoCo half (about 1.5-2 h)
#
#   cd ~/go2_fall_countdown && systemd-inhibit --what=sleep:idle --why="training" bash train/experiments/run_both.sh
#
# New files only: data/both_cache, results/both/*, and new metrics_<tag>.json files next to the old models
# (old metrics files are never changed).  Isaac locked test set: NOT opened.
# Log: results/both_log.txt    Table: results/both_summary.txt
set -u
cd ~/go2_fall_countdown
mkdir -p results/both
exec > >(tee -a results/both_log.txt) 2>&1
PY=~/isaaclab/IsaacLab/isaaclab.sh
BEST="--dropout 0.3 --wd 1e-3 --noise 1"                                   # main 33-input LSTM settings
ROBUST="--dropout 0.3 --wd 1e-3 --noise 1 --augment bias=1,delay=2,drop=0.05 --signals gyro,acc,grav,jpos"   # robot 21-input settings
C=data/both_cache
q () { grep -v "^\[WARNING\]\|^\[INFO\]"; }
T0=$(date +%s)
stamp () { echo; echo "################ $1   $(date '+%H:%M')   (elapsed $(( ($(date +%s) - T0) / 60 )) min) ################"; }

score_all () {   # score_all <run folder under results>  -> 4 new metrics files
  local r=results/$1
  [ -f $r/best.pt ] || { echo "  missing $r/best.pt"; return; }
  for spec in "test mjhold" "test mjhold_sink reason:contact" "test mjhold_tip reason:tilt" "val isaacval sim:isaac"; do
    set -- $spec
    [ -f $r/metrics_$2.json ] && continue
    $PY -p train/train_both.py score $r $C $1 $2 ${3:-} 2>&1 | q > /tmp/both_score.txt
    grep -q Traceback /tmp/both_score.txt && { echo "  scoring FAILED: $r $2"; grep -A4 Traceback /tmp/both_score.txt | tail -5; }
  done
  return 0
}
train_run () {   # train_run <tag> <env> <args...>
  local tag=both/$1 envs=$2; shift 2
  if [ ! -f results/$tag/metrics_val.json ]; then
    echo "===== train $tag  ($envs)  $(date +%H:%M) ====="
    mkdir -p results/$tag
    env $envs $PY -p train/train_both.py --model lstm --cache $C --tag $tag "$@" 2>&1 | q > results/$tag/log.txt
    grep -E "^epoch|stopping|set aside|Error|Traceback" results/$tag/log.txt | tail -3
  else echo "skip $tag (already trained)"; fi
  score_all $tag
}

stamp "0) build the two-simulator cache"
FREE=$(df --output=avail -BG ~ | tail -1 | tr -dc '0-9'); echo "free disk space: ${FREE} GB (need >= 4 GB)"
[ "$FREE" -lt 4 ] && { echo "NOT ENOUGH DISK SPACE - stopping"; exit 1; }
if [ ! -f $C/info.json ]; then python3 train/build_both.py || { echo "build failed - stopping"; exit 1; }
else echo "both_cache exists"; fi

stamp "1) smoke test"
if [ ! -f results/both/_smoke/metrics_val.json ]; then
  $PY -p train/train_both.py --model lstm --cache $C --smoke --tag both/_smoke $BEST 2>&1 | q > /tmp/both_smoke.txt
fi
[ -f results/both/_smoke/metrics_val.json ] || { echo "SMOKE FAILED - stopping"; tail -15 /tmp/both_smoke.txt; exit 1; }
$PY -p train/train_both.py score results/both/_smoke $C test _t reason:contact 2>&1 | q > /tmp/both_smoke2.txt
grep -q Traceback /tmp/both_smoke2.txt && { echo "SMOKE SCORING FAILED - stopping"; tail -15 /tmp/both_smoke2.txt; exit 1; }
echo "smoke test OK"

stamp "2) old Isaac-only models on the held-out MuJoCo half"
for r in tune/h64_d03_wd1e-3_n1 seeds/lstm_s1 seeds/lstm_s2 seeds/lstm_s3 seeds/lstm_s4 \
         deploy/lstm21_s0 deploy/lstm21_s1 deploy/lstm21_s2 deploy/lstm21_s3 deploy/lstm21_s4; do
  echo "  $r"; score_all $r
done

stamp "3) train on both simulators (all MuJoCo training episodes)"
for s in 0 1 2 3 4; do train_run both33_s$s "MJ_FRAC=1" $BEST --seed $s; done
for s in 0 1 2 3 4; do train_run both21_s$s "MJ_FRAC=1" $ROBUST --seed $s; done

stamp "4) how much MuJoCo data is needed? (25 % and 10 % of the MuJoCo training episodes)"
for s in 0 1 2; do train_run both33_f25_s$s "MJ_FRAC=0.25" $BEST --seed $s; done
for s in 0 1 2; do train_run both33_f10_s$s "MJ_FRAC=0.10" $BEST --seed $s; done

stamp "5) reverse direction: MuJoCo only -> scored on Isaac validation"
for s in 0 1 2; do train_run mjonly33_s$s "ONLY_SIM=mujoco" $BEST --seed $s; done

stamp "6) summary"
python3 train/summarize_both.py
stamp "ALL DONE"
