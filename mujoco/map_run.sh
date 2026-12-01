#!/bin/bash
# map_run.sh - tests, hashes, then the preventability map (about 3-4 h).   cd ~/go2_fall_countdown && bash mujoco/map_run.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p ~/night
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_map.py tests/test_scenario.py || { echo "tests failed"; exit 1; }
sha256sum mujoco/map_study.py mujoco/scenario_study.py mujoco/record_mujoco_scen.py mujoco/reflex_test_study2.py \
  mujoco/reflex_test_safe.py mujoco/policy_safe_final_model17750.npz mujoco/predictors/lstm21.npz | tee results/PREREG_map.sha256
python3 mujoco/map_study.py --n 1140 --rec_seed 9409 2>&1 | tee ~/night/map_9409.txt
