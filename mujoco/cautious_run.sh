#!/bin/bash
# cautious_run.sh - tonight: cautious return on the map's slow faults, then on the big test's lasting faults (about 3-4 h).
#    cd ~/go2_fall_countdown && systemd-inhibit --what=sleep:idle:handle-lid-switch --why=cautious bash mujoco/cautious_run.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p ~/night
S=~/night/CAUTIOUS_SUMMARY.txt
echo "cautious runs started $(date)" | tee "$S"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_cautious.py tests/test_map.py tests/test_rescore.py \
  || { echo "tests failed: stopping" | tee -a "$S"; exit 1; }
sha256sum mujoco/cautious_study.py mujoco/map_study.py mujoco/scenario_study.py mujoco/record_mujoco_scen.py \
  mujoco/reflex_test_study2.py mujoco/reflex_test_safe.py mujoco/policy_safe_final_model17750.npz mujoco/predictors/lstm21.npz \
  > results/PREREG_cautious.sha256
for v in map final; do
  echo "START $v $(date +%H:%M)" | tee -a "$S"
  if python3 mujoco/cautious_study.py --variant $v > ~/night/cautious_$v.txt 2>&1; then
    echo "OK    $v $(date +%H:%M)" | tee -a "$S"
  else
    echo "FAIL  $v $(date +%H:%M)  (see ~/night/cautious_$v.txt)" | tee -a "$S"
  fi
done
echo "finished $(date)" | tee -a "$S"
