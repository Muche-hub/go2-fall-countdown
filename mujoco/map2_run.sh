#!/bin/bash
# map2_run.sh - tests, hashes, then the wider map + crouch fix (about 3.5-4 h), figures at the end.
#   cd ~/go2_fall_countdown && systemd-inhibit --what=sleep:idle:handle-lid-switch --why=map2 bash mujoco/map2_run.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p ~/night
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_map2.py tests/test_map.py || { echo "tests failed"; exit 1; }
sha256sum mujoco/map2_study.py mujoco/map_study.py mujoco/scenario_study.py mujoco/record_mujoco_scen.py \
  mujoco/reflex_test_study2.py mujoco/reflex_test_safe.py mujoco/policy_safe_final_model17750.npz mujoco/predictors/lstm21.npz \
  | tee results/PREREG_map2.sha256
python3 mujoco/map2_study.py 2>&1 | tee ~/night/map2_9411.txt
echo "finished $(date)" | tee -a ~/night/map2_9411.txt
