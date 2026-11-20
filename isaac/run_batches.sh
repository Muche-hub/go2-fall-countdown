#!/usr/bin/env bash
# run_batches.sh - record N batches, each one in a FRESH start of Isaac Lab
# (some simulator state stays stuck to a robot after a hard batch; a fresh start avoids it).
#
# Usage:  bash ~/go2_fall_countdown/isaac/run_batches.sh <out_folder> <rec_seed> <n_batches> [first_batch] [extra args...]
# Example (sample):  bash ~/go2_fall_countdown/isaac/run_batches.sh ~/go2_fall_countdown/data/sample_v2 1001 4
# To continue an interrupted run from batch 2:  ... sample_v2 1001 4 2
set -e
OUT=${1:?give the output folder}
SEED=${2:?give the rec_seed}
NB=${3:?give the number of batches}
FIRST=${4:-0}
shift $(( $# < 4 ? $# : 4 ))
CKPT=~/go2_fall_countdown/checkpoint/model_15998.pt
[ -f "$CKPT" ] || CKPT=${GO2_POLICY_CKPT:-$HOME/unitree_rl_lab/logs/rsl_rl/unitree_go2_final/2026-10-25_10-00-28/model_15998.pt}
mkdir -p "$OUT"
LOG="$OUT/record_log.txt"
cd ~/unitree_rl_lab
for (( b=FIRST; b<NB; b++ )); do
  echo "=== batch $b of $((NB-1))  ($(date +%H:%M:%S)) ===" | tee -a "$LOG"
  START=$(wc -l < "$LOG")
  ~/isaaclab/IsaacLab/isaaclab.sh -p ~/go2_fall_countdown/isaac/record_countdown.py \
      --checkpoint "$CKPT" --num_envs 256 --out "$OUT" --rec_seed "$SEED" \
      --first_batch "$b" --batches 1 "$@" 2>&1 | tee -a "$LOG" | grep -E "^REC|Error|Traceback" || true
  if ! tail -n +"$((START+1))" "$LOG" | grep -q "REC saved"; then
    echo "batch $b did not finish - stopping. Look at $LOG" ; exit 1
  fi
done
echo "=== all batches done: $OUT ===" | tee -a "$LOG"
