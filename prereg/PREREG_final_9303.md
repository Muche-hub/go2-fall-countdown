# Pre-declaration: final test of the latched safe-stop with crouch (seed 9303)

Written on 2026-11-29, BEFORE seed 9303 was run. Seeds 9301, 9302, 9401 (Study 1) and 9402 (dev) have been seen. Seed 9303 has not.

## What is tested
A fall-prediction alarm (LSTM `lstm21`, two levels) switches the Unitree Go2's walking policy to a safe policy (`policy_safe_final_model17750.npz`, "v3", unchanged, NOT retrained).
- **Design under test ("the design")**: at the CAUTION alarm, switch to the safe policy and keep it on until the end of the episode (latch). At the IMMINENT alarm, additionally blend in a lowering posture ("crouch": thigh +0.40 rad, calf -0.55 rad, hips as in the first test). Script condition: `v3 SAFE LATCH + CROUCH @ imminent`.
- Simulator: MuJoCo, same episode recipe as `record_mujoco.py`, 40 s episodes, 300 fresh episodes, seed 9303, command:
  `python3 mujoco/reflex_test_study2.py --n 300 --rec_seed 9303 --variants final --ep_s 40 --final`
- Run ONCE. If it crashes before a rows file exists, the same command is repeated unchanged. Nothing is changed after seeing results.

## Conditions in the run
no reflex; COMBO (hand-made stop at caution + brace at imminent); LIMIT speed governor; Study 1 rule (SAFE-COMBO, released ~1 s after the alarm stops); ALWAYS-SLOW (safe policy all the time); release after 20 s; LATCH (safe policy only, no crouch); the design (latch + crouch); ORACLE SAFE (perfect warning 1.0 s before the fall, safe policy: a ceiling for the safe policy, not for the design).

## Primary tests (McNemar exact, two-sided, alpha 0.05, no correction needed: two tests, both reported)
- **A (prevention vs the best hand-made reflex):** the design vs COMBO, among the episodes that fell without a reflex.
- **B (net benefit):** the design vs no reflex, over all episodes: falls prevented minus falls caused.

## The aim of the study, and how the run answers it (TRIAGE table, pre-declared)
Aim: a policy switch that prevents as many falls as possible, shown to work where falls are preventable, plus impact reduction for the falls that cannot be prevented.
After the run, every episode that fell without a reflex is sorted by the perfect-warning run (ORACLE SAFE) of the SAME episode:
- **PREVENTABLE** = the perfect warning plus the safe policy saved it. Block A of the triage table: how many of these does each rule (above all the design) prevent? Because the subset is defined by an outcome, this is reported as a share of the ceiling, not as an independent test.
- **UNPREVENTABLE** = the perfect warning plus the safe policy still fell. Block B: does the design (i) still prevent some, (ii) delay the fall (>= 0.2 s later, mean gain in s), (iii) soften the fall (paired median change of `imp_acc_g`, bootstrap 95% CI, among falls that happened in both runs)?
- "Preventable" means preventable BY THIS SAFE POLICY. The robot cannot tell the two kinds apart while walking; only the terrain hypothesis below is a candidate clue.

## Pre-declared secondary analyses (reported whatever the outcome; all labelled exploratory)
1. Latch vs Study 1 rule; latch vs release after 20 s; latch vs ALWAYS-SLOW; the design vs latch (does the crouch change prevention?).
2. **Impact:** among episodes that fell both without a reflex and with the design, the paired median change of peak accelerometer reading (`imp_acc_g`, in g) with a bootstrap 95% CI. Second measure: `imp_down_mps`. These are simulation proxies at 50 Hz, not contact forces. Negative = softer.
3. **Cost:** speed lost (m/s), time in safe mode, healthy robots that start the reflex (false-stop rate), robots that fall because of the reflex ("caused"), robots that leave the terrain tile ("left tile", reported with and without counting them as prevented).
4. **Ceiling:** share of the ORACLE SAFE saves reached by the real alarm.
5. **Terrain hypothesis (written before the run):** the latch saves a larger share of falls on P = {rough, slope_up, stairs_up} than on H = {flat, slope_down, stairs_down}; the crouch narrows the gap, mainly on stairs down. Reported with counts and Wilson intervals; not a decision rule.
6. Per cause, per number of causes, per terrain, per warning lead time, as in the dev tables.

## Definitions
- A fall = the recorder's fall rule (unchanged). "Prevented" = no fall until the end of the episode (40 s) among episodes that fell without a reflex. "Full length" counts only robots still on the 26 m tile at the end; "incl. unknown" counts robots that walked off the tile as prevented. Both are reported.
- "Preventable" always means preventable BY THIS SAFE POLICY (or design), never by any controller.

## What is expected (not a promise)
Prevention lower than on the dev seed 9402 (the perfect warning saved 55% there and 37% on seed 9302). A realistic range for the latch is about 30-45%. The crouch's extra prevention may not reach significance.

## What would count as a failure of the idea
- Design not better than COMBO in test A, or no net benefit in test B. Then the paper reports a negative result.
- Impact CI including zero: reported as "no demonstrated impact reduction".

## Known limitations (to be stated in the paper)
Simulation only. Latching stops the robot for the rest of the run and about a third of healthy robots start the reflex. Automatic return to walking was tested (release after 1-60 s) and loses saves because the faults persist; it is future work. The design was chosen after looking at the dev seed 9402. The safe policy was fine-tuned on milder faults than the test uses.

## Frozen files (hashes to be recorded before the run)
`mujoco/reflex_test_study2.py`, `mujoco/reflex_test_safe.py`, `mujoco/policy_safe_final_model17750.npz`, `mujoco/predictors/lstm21.npz`. Command to record them:
`sha256sum mujoco/reflex_test_study2.py mujoco/reflex_test_safe.py mujoco/policy_safe_final_model17750.npz mujoco/predictors/lstm21.npz | tee results/PREREG_final_9303.sha256`
