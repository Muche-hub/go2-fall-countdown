#!/bin/bash
# night_runs.sh - about 7 hours of simulations, one after the other.  Start it, leave the laptop plugged in, go to sleep.
#     cd ~/go2_fall_countdown && bash mujoco/night_runs.sh
# Every step writes its own log in ~/night/.  A step that fails does NOT stop the others.  A step whose result already
# exists is skipped (so you can start the script again after a crash).  In the morning:  cat ~/night/SUMMARY.txt
cd "$(dirname "$0")/.." || exit 1
L=~/night; mkdir -p "$L"
S="$L/SUMMARY.txt"
R=results/reflex
echo "night runs started $(date)" | tee "$S"

step () {   # step <name> <result file that proves it is done> <command...>
  local name="$1" done_file="$2"; shift 2
  if [ -n "$done_file" ] && [ -e "$done_file" ]; then echo "SKIP  $name  (already done: $done_file)" | tee -a "$S"; return 0; fi
  echo "START $name  $(date +%H:%M)" | tee -a "$S"
  "$@" > "$L/$name.txt" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "OK    $name  $(date +%H:%M)" | tee -a "$S"; else echo "FAIL  $name  $(date +%H:%M)  (exit $rc, see $L/$name.txt)" | tee -a "$S"; fi
  return $rc
}

# 0. tests + frozen hashes (if the tests fail, nothing runs)
step 0_tests "" env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_scenario.py tests/test_study2.py tests/test_reflex_safe.py \
  || { echo "tests failed: stopping" | tee -a "$S"; exit 1; }
sha256sum mujoco/scenario_study.py mujoco/record_mujoco_scen.py mujoco/extra_runs.py mujoco/reflex_test_study2.py mujoco/reflex_test_safe.py \
  mujoco/policy_safe_final_model17750.npz mujoco/predictors/lstm21.npz > results/PREREG_night.sha256

# 1. MAIN: scenario test on the 5 preventable motor-delay cells (pre-declared, seed 9304, once)   ~2.5 h
step 1_scen_test "$R/scenario_lstm21_seed9304_scen_test_30s_rows.csv" \
  python3 mujoco/scenario_study.py --variants scen_test --n 400 --rec_seed 9304 \
  --cells "$R/scenario_lstm21_seed9404_scen_calib_30s_cells.json" --final

# 2. how early must the warning come? (perfect warning 0.5/1/2/3 s)   ~1 h
step 2_leads "$R/reflexstudy2_lstm21_seed9407_leads_40s_rows.csv" \
  python3 mujoco/extra_runs.py --variants leads --n 200 --rec_seed 9407 --ep_s 40

# 3. are weaker pushes preventable?  calibration of push 0.15/0.25/0.35, same rule   ~15 min
step 3_push_calib "$R/scenario_lstm21_seed9406_scen_calib_pushlow_30s_rows.csv" \
  python3 mujoco/scenario_study.py --variants scen_calib --n 140 --rec_seed 9406 --tag pushlow \
  --faults push --levels 0.15,0.25,0.35

# 4. if some push cells qualify: test the design on them (exploratory, seed 9306)   ~1 h
PC="$R/scenario_lstm21_seed9406_scen_calib_pushlow_30s_cells.json"
if [ -e "$PC" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$PC')) else 1)"; then
  step 4_push_test "$R/scenario_lstm21_seed9306_scen_test_pushlow_30s_rows.csv" \
    python3 mujoco/scenario_study.py --variants scen_test --n 200 --rec_seed 9306 --tag pushlow \
    --faults push --levels 0.15,0.25,0.35 --cells "$PC"
else
  echo "SKIP  4_push_test  (no push cell qualified: weak pushes are not preventable either, or do not cause falls)" | tee -a "$S"
fi

# 5. what if the real robot switches late? (0/100/200/500 ms)   ~1.5 h
step 5_latency "$R/reflexstudy2_lstm21_seed9408_latency_40s_rows.csv" \
  python3 mujoco/extra_runs.py --variants latency --n 200 --rec_seed 9408 --ep_s 40

echo "night runs finished $(date)" | tee -a "$S"
