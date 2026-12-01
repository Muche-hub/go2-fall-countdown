# Response to the review of the handoff (1 Dec 2026)

Thank you, the review is correct on every substantive point. What was changed, and the missing numbers:

## Fixed in this updated bundle (`paper/compact/`)

| Point | Change |
|---|---|
| **A** timing figure mislabelled | `fig_ours_timing` (b) and (c) now say **"ours, never walks again"** (extra_runs.py used `CR_NAMES["crouch"]`, the latched design). Panel titles carry the seeds (9303 / 9407 / 9408). |
| **B** "Ours (walks again)" on 9303 is exploratory | Table I: row marked with a dagger, footnote "exploratory: added later as a re-run of the same episodes; not part of the pre-declared plan". Caption states the pre-declared design for 9303 is "ours, never walks again". `fig_ours_results` (d) labels: "ours (walks again), exploratory" / "ours, never walks again (pre-declared)". |
| **C** success measure | Table II now has **two rows**: pre-declared reference (ours 83.1% [78.8, 86.6]) and terrain-corrected (90.0% [86.5, 92.7]); the median-reference value (77.2%) and why the measure changed are in the footnote. Primary test passes under both (p = 5e-19 / 3e-21). |
| **D** COMBO hidden | Table I has its own row: stop + brace (walking policy, same alarms) 15.2% [10.2, 22.1] (strict 13.8%); primary test A in the footnote (48 vs 5, p = 7.1e-10). Table II also has a stop + brace column (it was the pre-declared comparator there). |
| **E** missing pre-declared results | Table II has a **slow walk** column (SLOW-WALK-3) and the secondary tests in the footnote. Impact CIs added to Tables I and II. Latching cost added to Table I. (Numbers below.) |
| Strict count | Table I shows the strict counts in parentheses (46.4 → 43.5; 15.2 → 13.8; 40.6 → 39.1). |
| Captions / seeds | Every `fig_ours_results` panel title names its seed (9304, 9411, 9409, 9303); Table III caption explains per-terrain boxes vs the pooled map figure and keeps the robot-copes cost (70 N for 0.5 s: 2 → 16 falls, tip-overs 2 → 1). Panel (c) renamed "Longer faults, walking again" (y-axis is falls prevented). |
| Rounding | The prevented count is **308**/340 (scenario output: RETURN-3 "308/340 91%"), so [87.0, 93.3] is correct; 309 would be [87, 94]. Table II now uses one decimal everywhere to avoid rounding questions. |

All three tables compile in a two-column IEEE-sized page without overflow.

## Answers to the questions

1. **Deadline / venue**: the user told this session "Friday 4 Dec, IEEE conference format" (answer to a multiple-choice question; page limit not given). Please confirm with the user whether IROS 2027 is still the target and which page limit applies.
2. **Latching cost, seed 9303**: 28.6% of healthy robots got a caution alarm (and with the latched design stood still for the rest of the 40-s episode); among all 162 robots that did not fall without the system, 44.4% got an alarm. Speed lost averaged over those 162: 0.097 m/s (their speed 0.29 m/s).
3. **Impact, bootstrap 95% CI of the median change** (falls that happened with and without the system):
   - main test, ours never walks again: peak accelerometer −2.39 g [−3.66, −0.34]; peak downward speed −0.11 m/s [−0.21, +0.00]
   - scenario test, ours: −2.99 g [−4.81, −1.57]; downward speed +0.11 [−0.04, +0.24]
4. **SLOW-WALK-3** (scenario test, seed 9304, 360 fault episodes): fell 155/360; prevented 187/340 (55.0% [49.7, 60.2]); tip-overs 50; success 188/360 = 52.2% (pre-declared reference), 169/360 = 46.9% (median), 204/360 = 56.7% (corrected); healthy 0 falls.
   Secondary tests (McNemar exact, success): vs stop + brace 47 vs 66, p = 0.090 (pre-declared ref.) / 51 vs 69, p = 0.12 (median ref.); vs ours 4 vs 115, p = 2.5e-29 (pre-declared ref.) / 15 vs 124, p = 1.6e-22 (median ref.).
5. **Isaac fall rule on stairs**: not verifiable from this session — the Isaac recorder (`isaac/record_countdown.py`) is not in the files available here; only `record_mujoco.py` (comment "same as Isaac": `use_contact = not terrain.startswith("stairs")`). Please check it in the repo.

## Agreed, for the merge (no file change needed here)

- **F** add one sentence: trunk contact is not used as a fall criterion on stairs (tilt > 46° only).
- **G** keep one sentence for the old Study 1 result (seed 9302: releasing the safe policy 1 s after the alarm did not beat the hand-made reflex), delete the section and Figure 20.
- **H** add the repo note that the earlier Study 2 plan for seed 9303 (v4 policy / hold test) was replaced before running.
- **I** rewrite abstract and conclusion around the two-mode story (ours for temporary faults; never walks again for lasting faults; open problem: the robot cannot tell which mode is right while standing).
