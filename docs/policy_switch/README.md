# Policy switch: what the robot does when the alarm rings (simulation only)

The fall predictor (lstm21) tells the robot a fall is coming. This part of the repo tests what the robot can **do**
about it, in MuJoCo, without retraining the predictor or the walking policy. No real-robot result.

## The design
| Event | Action |
|---|---|
| Caution alarm | blend to the **safe policy** (`mujoco/policy_safe_final_model17750.npz`, "v3"); walking command zero, the robot stands still |
| Imminent alarm | also blend in a fixed **crouch** pose |
| Alarm off for 3 s | blend back to the walking policy over 2 s |

- **"Ours"** = the design above (walks again).
- **"Ours, never walks again"** = the same, but the safe mode is never released (latched).
- Reference: **stop + brace** = the hand-made reflex of `mujoco/reflex_test.py` (walking policy, same alarms).
- In MuJoCo the safe policy barely moves (0.01 to 0.03 m/s), so "slow" means "stand".

## Main results (all simulation; Wilson 95% CI; paired McNemar exact tests)
| Test | Seed | Result |
|---|---|---|
| Main test, faults that never go away (written before the run; plan dated 29 Nov, committed 1 Dec) | 9303, 300 episodes, 138 falls | Ours, never walks again prevents **46.4% [38.3, 54.7]** (43.5% strict); causes 6.8% new falls; 64 prevented vs 11 caused, p = 3e-10; vs stop + brace 48 vs 5, p = 7e-10 |
| Temporary motor delay (written before the run; plan dated 29 Nov, committed 1 Dec) | 9304, 360 + 40 healthy | Ours: falls 340 to 32, **90.6% [87.0, 93.3]** prevented, success 83.1% (the plan's reference) / 90.0% (corrected reference); healthy robots 0 falls |
| Wider preventability map (exploratory) | 9411, 1290 episodes | falls 573 to 397, tip-overs 348 to 145; short pushes the robot would survive become soft sit-downs (82 vs 37 falls in "robot copes" boxes) |

Everything else (warning lead, switch delay, cautious return, weak pushes) is exploratory and labelled so.
Exact tables: `docs/policy_switch/paper_compact/tables_ours.tex`. Plans written before the runs: `prereg/`.

## Limits
- Simulation only. The switch must happen within about 100 ms.
- Latching stops the robot for good; 28.6% of healthy robots in the main test got a caution alarm and stood still.
- While standing, the predictor cannot tell whether the fault is gone, so the robot cannot know when to walk again.
- Strong or long pushes are not preventable by stopping. The success measure was corrected after seeing data (both shown).
- `scenario_study.py` was edited once after its first hash was recorded and before the seed 9304 test; see
  `docs/policy_switch/NOTE_seed9303_plans.md`.

## Reproduce
1. Clone to `~/go2_fall_countdown` (many scripts use this path).
2. MuJoCo needs Unitree's scene file at `~/unitree_mujoco/unitree_robots/go2/scene.xml` (clone `unitree_mujoco`).
3. The predictor for these scripts is `mujoco/predictors/lstm21.npz` (same file as `models/lstm21.npz`).
4. Quick check on a new seed (not the final one; the scripts refuse seeds that were already used):
   `python3 mujoco/reflex_test_study2.py --n 10 --rec_seed 9500 --variants final --ep_s 40`
5. The final test (seed 9303) was run once and its script refuses to overwrite: `--final` is required.
6. Unit tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_study2.py tests/test_scenario.py tests/test_map.py tests/test_map2.py tests/test_cautious.py tests/test_rescore.py tests/test_reflex_safe.py tests/test_design_video.py`

## Files
`mujoco/`: reflex_test_safe.py (Study 1), reflex_test_study2.py (main test), scenario_study.py, map_study.py,
map2_study.py, cautious_study.py, extra_runs.py, rescore_success.py, record_mujoco_scen.py, make_map_figure*.py,
design_video.py. `isaac/safe_policy/`: how the safe policy was fine-tuned. `prereg/`: plans and file hashes.
The raw per-episode result files are not in the repo (about 9 GB); they stay on the authors' computer.
