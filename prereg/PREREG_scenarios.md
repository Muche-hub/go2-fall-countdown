# Pre-declaration: controlled scenario study (written BEFORE any scenario run)

**Question.** If ONE moderate fault would normally make the robot fall, do the alarm and our two existing policies (walking, safe) prevent the fall, and does the robot return to its normal speed afterwards? No retraining. Impact at the imminent alarm = fixed crouch posture on top of the safe policy.

**Faults (one per episode, starts at 5.0 s, fixed command 0.35 m/s, 30-s episodes):** push (1.0 s), slippery patch (4 s, 0.5 s ramp, then friction restored), motor-delay burst (4 s, 0.5 s ramp, then restored), weak motor (permanent, contrast only: no return expected). Strength levels s = 0.35 / 0.65 / 1.0 of the recorder's range. Terrains: flat, rough, slope_up, slope_down. 10 % healthy control episodes.

**Step 1: calibration (seed 9404).** Only the no-reflex run and the perfect-warning run (ORACLE SAFE: switch 1.0 s before the fall, safe policy held). A cell (fault, s, terrain) becomes a TEST scenario if: >= 4 episodes, >= 70 % fall without a reflex, and >= 70 % of those falls are saved by the perfect warning (= preventable by THIS safe policy). Rule fixed here; cells are listed with all numbers, qualifying or not.

**Step 2: test (seed 9304, run once, `--final`).** Only qualifying cells, fresh episodes. Conditions: hand-made COMBO; Study 1 SAFE-COMBO (release 1 s); latched safe mode; latched + crouch; **RETURN-3 (primary design)** = safe policy (stand) at caution + crouch at imminent, released 3 s after the alarm is off, 2 s blend back to the walking policy; RETURN-6 (6 s); **SLOW-WALK-3 (added before the calibration results, 29 Nov 22:00)** = the WALKING policy keeps walking with its command capped at 0.15 m/s at caution + crouch at imminent, released 3 s after the alarm is off (a true slow-down: the safe policy stands still in MuJoCo); always-slow; ORACLE SAFE.

**Primary outcome.** SUCCESS = no fall AND last-5-s speed >= 80 % of the speed before the fault (permanent fault: no fall only). Primary test: RETURN-3 vs hand-made COMBO, paired McNemar exact, temporary faults only. Secondary named test: SLOW-WALK-3 vs COMBO and SLOW-WALK-3 vs RETURN-3 (does a real slow-down beat standing still?). Secondary: prevented / caused counts, speed-return ratio, healthy-control disturbance, triage table, impact proxies, per-fault and per-cell tables (all cells reported).

**Expectations (written before):** the latch prevents most falls but never returns (SUCCESS low); COMBO / Study 1 return but lose saves because the faults persist while the alarm is quiet; RETURN-3 sits between: most of the latch's prevention for temporary faults of 1-4 s, with a return to speed. Delay burst and strong pushes may be unpreventable. Weak motor shows the limit of switching.

**Failure criteria:** RETURN-3 is not better than COMBO on SUCCESS, or causes falls in healthy controls. Reported as is.

**Limitations:** simulation only; the safe policy stands still in MuJoCo, so "slow" = "stand"; crouch is a fixed pose, not trained; preventable means preventable by this safe policy; calibration and test cells share the grid, not the episodes.

**Frozen files:** `sha256sum mujoco/scenario_study.py mujoco/record_mujoco_scen.py mujoco/reflex_test_study2.py mujoco/reflex_test_safe.py mujoco/policy_safe_final_model17750.npz mujoco/predictors/lstm21.npz | tee results/PREREG_scenarios.sha256`

## Addendum (29 Nov 22:30, after the calibration, before any test run): overnight runs
- **Calibration result (seed 9404):** 5 of 48 cells qualify, all motor delay (0.65 slope_up; 1.00 flat, rough, slope_up, slope_down). Strong pushes are not preventable (perfect warning saves 0–9 %); slippery patches rarely cause falls (8–17 %); weak motor does not reach the rule. The test (seed 9304) runs on these 5 cells exactly as declared above.
- **Exploratory 1, warning lead (seed 9407, 200 recipe episodes, 40 s):** perfect warning + safe policy held, 0.5 / 1 / 2 / 3 s before the fall, next to the real-alarm design. Question: how early must the warning come? Expectation: more lead saves more; the real alarm (often > 1 s early) sits between the 1-s and 3-s references.
- **Exploratory 2, weak pushes (calibration seed 9406, test seed 9306):** push at 0.15 / 0.25 / 0.35 on the same 4 terrains, same qualification rule; the test runs only if a cell qualifies. Expectation: few or none qualify (pushes act faster than any warning).
- **Exploratory 3, switching delay (seed 9408, 200 recipe episodes, 40 s):** the design with the switch 0 / 100 / 200 / 500 ms late. Question for the real robot: how much latency can it afford? Expectation: little loss up to 200 ms.
- No decision depends on the exploratory runs; all are reported.
