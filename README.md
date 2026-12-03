# Go2 Fall Countdown

**A continuous fall countdown for the Unitree Go2 quadruped: every 20 ms, the chance of a fall within the next 0.1 … 3.0 s, from the robot's own body sensors.**

<p align="center">
  <img src="paper/figures/v2/fig15_method_overview.png" width="900" alt="Method overview">
</p>

Instead of a single "about to fall: yes / no" classifier with one fixed warning window, the model predicts a
**discrete-time survival curve**: one hazard per 0.1 s box over the next 3 s. From that curve we build a
**two-level alarm** (CAUTION: fall within 3 s likely; IMMINENT: fall within 1 s likely) and test whether an
**alarm-triggered reflex** can actually prevent falls.

**What to trust most.** The main outputs are the **chance curve** (fall within 1 s and within 3 s) and the **two alarms**.
The "countdown" (a time to fall) is a rough extra: it exists only when the 3 s chance crosses 50 %, which happens
reliably only in the last ≈ 0.5 s before a fall. Everything is **simulation** (Isaac Lab, MuJoCo), plus one
exploratory real-robot shadow session that checks false alarms only
([docs/REAL_ROBOT_SHADOW_RESULT.md](docs/REAL_ROBOT_SHADOW_RESULT.md)).

## Demo videos

**Demo videos (simulation only):** 24 side-by-side videos, no system vs ours, are in the [demo-videos-v1 release](https://github.com/Muche-hub/go2-fall-countdown/releases/tag/demo-videos-v1).

## Start here

**Who and what.** A team running a Go2 on slippery, rough or unfamiliar ground gets, from the robot's own body sensors,
the chance of a fall within the next 3 s and two alarms (CAUTION and IMMINENT), so the robot can react before it falls.
Each rubric criterion is mapped to its evidence in [EVIDENCE.md](EVIDENCE.md).

**One command** (numpy only, no Docker, a few seconds) runs the served model, with the serving layer's code, on three
MuJoCo test runs and compares each with `tests/data/runs.csv`. Setup as in [serving/README.md](serving/README.md#run-it-without-docker):
```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
PYTHONPATH=src:mujoco .venv/bin/python scripts/start_here.py
```
Expected: three MATCH lines, then 3 of 3 MATCH.
Without Python 3.14 (the script needs only numpy; run here only with Python 3.14.10 and numpy 2.3.5):
```bash
python3 -m venv .venv-min
.venv-min/bin/pip install numpy
.venv-min/bin/python scripts/start_here.py
```
- **Example case, m02125** (push on rough ground): the robot falls at 7.02 s; CAUTION comes at 6.12 s and
  IMMINENT at 6.32 s, 0.90 s and 0.70 s before the fall. Among the ten test falls its IMMINENT warning is the longest
  (the six others with one: 0.02 to 0.18 s; three have none), and its CAUTION warning, 0.90 s, is in the middle of
  the ten (median 1.11 s, range 0.16 to 3.00 s); `scripts/start_here.py` prints all ten.
  Baseline: no per-run tilt-rule result is in the repository;
  over all MuJoCo runs the tilt rule's median warning is 0.604 s at CAUTION and 0.094 s at IMMINENT, against 1.56 s
  and 0.38 s for the served model, but the tilt rule's CAUTION alarms fewer healthy runs: 12.5 % (mean of its 5 seeds)
  against 26.4 % (`paper/numbers/mujoco/mujoco_zero_shot.json`).
- **Difficult cases.** m02226 (payload, falls at 8.18 s): CAUTION 2.16 s before the fall, no IMMINENT. Falls with no
  IMMINENT warning are the known weak spot: IMMINENT warns 36.5 % of sinking falls against 96.8 % of tipping falls
  (`paper/numbers/mujoco/warning_time_lstm21.json`). m00005 (healthy): a CAUTION false alarm at 5.06 s; CAUTION alarms
  26.4 % of healthy MuJoCo runs and 12.0 % of healthy Isaac runs ([model card](serving/README.md#results-on-a-second-simulator-mujoco)).
- **Strongest claim.** At CAUTION the main model (lstm33, an LSTM (Long Short-Term Memory network), 5 seeds) warns
  66.2 % of falls at least 1 s ahead, the tilt rule 46.8 % (Isaac locked test, `paper/numbers/isaac/final_test.csv:19`).
  With the served model (lstm21, seed 0), a safe policy switched on at its CAUTION alarm prevented 64 falls and caused
  11 (MuJoCo; `docs/policy_switch/README.md:21`, `docs/policy_switch/paper_compact/tables_ours.tex:28`).
- **Check it yourself.** `tests/test_reference.py` compares the served numpy model with the research code's saved alarm
  traces on 30 runs. The page (`docker compose up -d --build`, http://127.0.0.1:8501) takes a fresh `.npz` run.
- **m02125 end to end.** Today nothing warns: the walking controller reacts only once balance is lost, and the robot
  falls at 7.02 s. With the predictor, CAUTION at 6.12 s is the decision point: switch to the safe policy and stand
  still; IMMINENT at 6.32 s adds a crouch. In the policy-switch main test (300 new runs) this prevented 46.4 % of the
  falls (`docs/policy_switch/README.md:21`), and 28.6 % of healthy robots stood still for the rest of the run
  (`docs/policy_switch/README.md:30`). m02125 was not in that test, so its own outcome there is not measured.
- **Real robot.** One exploratory shadow session on a real Go2 checked false alarms only (18.2 min of walking with no
  fault; nothing acted on the alarms): no alarm in 30 s of steady walking, but 669 CAUTION alarms per hour with starts,
  stops and turns (`real_robot/results/analyze_shadow.txt`, `real_robot/results/shadow_report.txt`,
  [docs/REAL_ROBOT_SHADOW_RESULT.md](docs/REAL_ROBOT_SHADOW_RESULT.md)).

## The problem and who it is for

A legged robot like the Go2 usually reacts to a fall only once balance is already lost: the walking controller tries
to recover, and if it cannot, the robot goes down. Falls damage motors and legs, interrupt work, and a robot walking near
people should not fall without warning. Our goal is to warn *before* balance is lost, early enough for the robot or its
operator to do something about it.

**How it is handled today.** The operator judges the risk by eye: the Go2 manual tells users to slow the robot down on
slippery ground so it does not slip and fall [1]. After a fall, the controller only protects the robot: Unitree's manual
for its larger B1 robot says the controller switches into a self-protection state [2], and the operator then makes the
robot stand up from the remote. A university lab that runs a Go2 notes that its automatic recovery does not always work
[3]. At the DARPA (Defense Advanced Research Projects Agency) Robotics Challenge most humanoid robots fell, and none of
the two-legged ones that fell got back up on their own [4]. How often a Go2 falls in normal use is not well documented.
A mature controller can go a whole competition without falling (four ANYmal robots in the DARPA Subterranean Challenge
final [5]), and in a 2026 study that ran 392 motions five times each on a real Go2 on a flat floor, 3.3 % of the trials
ended in a fall or a manual rescue [6]. Published work treats falls as unavoidable under unknown disturbances [7];
disturbances and faults are what our simulated episodes contain.

- **Who would use it.** The robot's own control stack, which acts on the alarms, and the team running a Go2 or a similar
  quadruped on slippery, rough or unfamiliar ground, which supervises it. CAUTION goes off too often for a person to keep
  responding to, and IMMINENT comes too late for a person to react, so the alarms are meant for the robot (see
  [What counts as success](#what-counts-as-success)). The predictor sits on top of any walking controller: it only reads
  the robot's sensors and changes nothing in the controller. Dr. Hussein Hussein (Department of Mechanical Engineering,
  AUB) pointed out a possible benefit: the predictor judges the risk from the robot's own body sensors alone, so warning
  of a fall does not depend on a camera or a scan of the terrain. It cannot replace them for planning where to step,
  because it sees how the robot is already moving, not the ground ahead.
- **Why not a simple rule.** A tilt-angle rule is the obvious alternative, and we test it as a baseline. It warns of
  most falls, but late: at the CAUTION level it warns 46.8 % of falls at least 1 s ahead, against 66.2 % for the LSTM,
  and its IMMINENT warnings come a median of 0.10 s before the fall, against 0.40 s. Looking at how the motion develops
  over the last 2 s, not only at the current tilt, is what gives the extra time. This matches earlier work on a humanoid
  robot, where learned fall predictors gave both fewer false alarms and more warning time than hand-written rules [8].
- **Today's practice, where it can be tested.** Today's practice has two parts: the operator's judgement by eye, and
  the walking controller's own reaction once balance is already lost. The second part is tested directly: the "no
  system" arm of the policy-switch main test is the walking controller alone (the RL walking policy of all our tests,
  standing in for the Go2's own controller), on the same 300 MuJoCo episodes, faults and terrains as the switch, and
  138 of them fell (`docs/policy_switch/paper_compact/tables_ours.tex`, Table I caption). With the alarm and the safe
  policy, 64 of those falls were prevented and 11 new ones caused (same table). The operator's judgement cannot be
  run in simulation, so it is not tested. The tilt rule is the simplest automatic rule a team could add today, not a
  model of the operator. It gets the same treatment as the LSTM: its threshold set on validation, the same alarm rule
  and the same locked Isaac test episodes. At equal false-alarm budgets the LSTM still warns earlier (post hoc,
  `docs/MATCHED_ALARM_RESULT.md`), so the threshold settings do not explain the gap.
- **Switching to a safer policy, tested.** Dr. Hussein suggested
  using the alarm to switch the robot's walking policy: when the chance of a fall passes the CAUTION threshold, the
  robot switches to a safer, more conservative policy, and goes back to the normal one once the risk drops. A similar
  idea has been published: predicting slips from the robot's own sensors and switching to a more careful gait [9]. We
  built and tested it in MuJoCo ([docs/policy_switch/README.md](docs/policy_switch/README.md)): at CAUTION a safe
  policy, fine-tuned in Isaac Lab (`isaac/safe_policy/`), takes over and the robot stands still, and at IMMINENT it
  also crouches. In the main test, planned before it was run (plan dated 29 Nov, committed 1 Dec; 300 new runs, 138
  falls), keeping the safe policy on prevented 46.4 % of the falls (95 % CI (confidence interval) 38.3 – 54.7 %;
  43.5 %, and 60 prevented against 11 caused, if the robots that walked off the 26 m tile, whose outcome is
  unknown, count as not prevented; `docs/policy_switch/paper_compact/tables_ours.tex`, lines 9-10 and 20;
  `scripts/checks/recount_reflex.py`) and made 6.8 % of the robots that would have stayed up fall: 64 falls
  prevented against 11 caused. The hand-made
  stop-and-brace reflex prevented 15.2 %. With a temporary motor delay instead of a lasting fault, the version that
  walks again 3 s after the alarm ends prevented 90.6 % of the falls, and no healthy robot fell. These were the five
  settings that a separate calibration run (seed 9404) had found preventable by the safe policy
  (`docs/policy_switch/paper_compact/tables_ours.tex`, Table II caption; `prereg/PREREG_scenarios.md`, addendum), so
  90.6 % holds for those settings only. The cost: 28.6 % of healthy robots got a CAUTION alarm and stood
  still for the rest of the run. Standing still, the robot cannot tell when a fault is over, so walking again on its
  own is still an open problem.

## What counts as success

The predictor is worth using if a reaction triggered by its alarms prevents clearly more falls than it causes, and if
it rarely alarms a robot that would have stayed up. The table turns this into conditions that can be checked in the
result files.

| Condition | Why it matters | Served model, Isaac locked test | Served model, MuJoCo |
|---|---|---|---|
| IMMINENT alarms at most 2 % of healthy runs | a reflex on a healthy robot costs a stop, or even a fall | 0.0 % (met; 0 of 1,128, 95 % CI 0 to 0.33 %) | 0.0 % (met; 0 of 1,134, 95 % CI 0 to 0.32 %) |
| IMMINENT alarms at most 20 % of faulty robots that stay up | the same cost on a robot that would have recovered | 19.7 % (met; 117 of 593, 95 % CI 16.6 to 23.2 %) | 23.1 % (not met; 105 of 455, 95 % CI 19.3 to 27.2 %) |
| CAUTION warns more than half of the falls at least 0.5 s ahead | in the reflex test, bracing with a perfect warning 0.5 s ahead prevents about as many falls as 1 s ahead (28.3 % and 26.9 %), so 0.5 s is enough for that reaction | 90.8 % (met) | not computed with the served rule |
| An alarm-triggered reaction prevents more falls than it causes | this is the outcome a user cares about | not run | combined reflex: 53 prevented, 21 caused, p < 0.001; safe-policy switch: 64 prevented, 11 caused, p < 0.001 (met) |
| The reaction wired to CAUTION prevents at least as many falls as the healthy robots it stops for the rest of the run | on a supervised robot a false stop costs a restart by the operator, a fall costs damage and a restart; so if the switch prevents at least as many falls as healthy robots it stops, it is worth using even when a stop is counted as costly as a fall | not run | safe-policy switch: 64 falls prevented, 34 of 119 healthy robots stopped (28.6 %): met at the test's mix (181 of 300 robots with a fault); it holds only while at least 44.7 % of the robots have a fault; with rarer faults the stops outnumber the falls prevented |

Rows 1 and 2 give exact 95 % confidence intervals (Clopper-Pearson). The MuJoCo result file stores percentages only, so
its counts (1,134 healthy runs, 455 faulty runs that stayed up) are recovered from the five seeds' percentages and
checked against the 2,879 MuJoCo episodes. Both intervals of row 2 contain the 20 % budget, so "met" (Isaac) and "not
met" (MuJoCo) are not firm. Row 5's break-even keeps the test's rates per robot: 34 of 119 healthy robots stopped, and
64 falls prevented among 181 robots with a fault. The intervals, the counts and the break-even come from
`scripts/checks/success_numbers.py`, which prints each input with its file and line.

On the real robot, row 1 is not met in the one shadow session: IMMINENT went off in 11.3 % of the 20 s pieces of
walking with no fault (pieces, not runs; `real_robot/results/shadow_report.txt`). The other rows need faults or falls,
which that session did not have.

The first two rows are the IMMINENT budget written into the code before the locked test was opened (`IMM_HEALTHY_MAX`
and `IMM_SURV_MAX` in `train/evaluate.py` at tag `final-val`). The third was written down at the end of the project
from the reflex test, so it is a check, not a target fixed in advance. Its reason comes from bracing, which
[Responsible use](#responsible-use) rules out at CAUTION. For the safe-policy switch the 0.5 s condition was not
re-derived: the only number is an exploratory run reported in a note, not a result file
(`docs/policy_switch/HANDOFF.md`, seed 9407), where a perfect warning 0.5 s ahead let the switch prevent 33 % of
falls, against 42 % with 1 s, so it does not support 0.5 s for the switch. The fourth was also fixed in advance for the
policy-switch test: its plan (`prereg/PREREG_final_9303.md`, tests A and B) is dated 29 Nov, before that test was run,
but it was only committed on 1 Dec, in the same pull request as the results, so git cannot show that it was written
before the run. The fifth was written on 2 Dec, after the results, so it is a check, not a target fixed in advance, as
for the third. It counts healthy robots only: a faulty robot that would have stayed up still has a fault, so stopping
it for a check is not clearly a cost. Counting all 162 robots that would have stayed up, 72 were stopped (44.4 %),
more than the 64 falls prevented, so the condition is not met on that count. The test had 119 healthy robots, and
28.6 % of them were stopped: 34 of 119 (`results/reflex/reflexstudy2_lstm21_seed9303_final_40s_summary.txt`, lines 3
and 24; the "20-s end" in its reading guide, line 48, is fixed text that the script prints in every summary
(`mujoco/reflex_test_safe.py`, line 426), and this run is 40 s: Muche, 3 Dec, and `docs/policy_switch/HANDOFF.md`,
line 92); the per-episode rows give the same 34 and 72 (`scripts/checks/recount_reflex.py`). Sources:
- Isaac: [`serving/numbers/lstm21_s0/report_test.txt`](serving/numbers/lstm21_s0/report_test.txt), section 6 (also in
  the model card in [`serving/README.md`](serving/README.md));
- MuJoCo: `paper/numbers/mujoco/mujoco_zero_shot.json` (index 0);
- reflex test: `paper/numbers/reflex/`;
- policy switch: `docs/policy_switch/paper_compact/tables_ours.tex`, Table I;
- stand-still row: `docs/policy_switch/paper_compact/tables_ours.tex`, Table I (64 prevented, the 162 robots that
  stayed up, 28.6 % in the footnote) and `docs/policy_switch/REVIEW_RESPONSE.md` (44.4 % of the 162).

**Who acts on the alarm.** A person needs about 0.7 s to react to a signal they expect and about 1.5 s to a surprise
[10], longer than IMMINENT's median warning of 0.38 s. Process-plant alarm guidelines treat about 12 alarms per hour as
the most an operator can handle over time [11], and CAUTION gives 29.4 false alarms per healthy hour (Isaac locked
test, `serving/numbers/lstm21_s0/report_test.txt`, section 6). So both alarms are meant for the robot's control stack;
the operator supervises and decides which reactions are wired to them. The two guidelines come from driving and process
plants, not robots, so we use them only as rough limits.

## Which model is which

| Name | Inputs | Seeds | Used for |
|---|---|---|---|
| **lstm33** (main model) | 33 signals: gyro, accelerometer, projected gravity, 12 joint positions, 12 joint velocities | 5 (mean ± SD) | all headline numbers below, the paper figures |
| **lstm21** (robot model) | 21 signals (IMU and the 12 joint positions): no joint velocities. A sensor ablation showed they add almost nothing (Isaac validation, 5 seeds: AUROC 1 s 0.953 vs 0.955, 3 s 0.864 vs 0.865; `paper/numbers/studies/wide_summary.txt`) | 5 for the studies; **seed 0 is served** | the API and web page (see [Serving](#serving-api-and-web-page)), the real-robot shadow session ([docs/REAL_ROBOT_SHADOW_RESULT.md](docs/REAL_ROBOT_SHADOW_RESULT.md)) |

The served model is `lstm21_s0`, the first of five seeds. The five seeds were all trained and scored before it was
exported, and seed 0 was **not** picked for its results: it is the weakest of the five on IMMINENT (91.3 % of falls
warned against 93.4 – 94.2 % for the others; Isaac locked test, `paper/numbers/mujoco/mujoco_zero_shot.json`, the Isaac
values of "LSTM 21 inputs, robust (robot)"; seed 0's 91.3 % is also in `serving/numbers/lstm21_s0/report_test.txt`,
section 6). The five-seed averages in this README are therefore slightly more favourable than what the API serves; the
model card in [`serving/README.md`](serving/README.md) gives seed 0's own numbers.

## Highlights

Every alarm number comes with its cost in the same cell. Source files are in `paper/numbers/`.

| | Result |
|---|---|
| Ranking quality (locked Isaac test, 2,816 episodes, lstm33, 5 seeds) | AUROC **0.955** (fall within 1 s), **0.861** (within 3 s), C-index **0.791** |
| CAUTION alarm (fall within 3 s likely) | warns **99.9 %** of falls, **66.2 %** at least 1 s ahead (median 1.5 s). **Cost:** **10.0 %** of healthy runs are alarmed (23.9 false alarms per healthy hour) and **89.6 %** of faulty robots that stayed up. A tilt rule also warns 99.8 % of falls, so this number alone does not separate models: lead time does (66.2 % vs 46.8 % warned ≥ 1 s ahead). |
| IMMINENT alarm (fall within 1 s likely) | warns **93.2 %** of falls, but "warned" means the alarm was on at *some* time in the last 3 s: only **36.8 %** are warned ≥ 0.5 s ahead and **15.7 %** ≥ 1 s ahead (median 0.40 s). **Cost:** 0.0 % of healthy runs, 19.2 % of faulty survivors (budget ≤ 20 %). |
| Calibration | ECE **0.004** (1 s) and **0.014** (3 s), averaged over all steps, of which only ≈ 10 % are within 3 s of a fall. Near a fall the model *under*-predicts: with a fall 0.5 – 1 s away, the 3 s chance stays below 50 % in 53 % of steps (lstm21 seed 0, `serving/numbers/lstm21_s0/report_test.txt` section 3). The tilt rule has a similar ECE (0.017), so ECE alone does not show the benefit of the LSTM. |
| Baselines | See [Baselines and their costs](#baselines-and-their-costs). In our main setting (neural nets trained with sensor noise) LSTM ≈ TCN, and both beat MLP, logistic regression and the tilt rule. Under matched training the MLP is as good or better **in distribution**; the sequence model's argument is robustness under a shift (below). |
| Sim-to-sim, zero-shot (MuJoCo, 2,879 episodes scored, nothing retrained or re-tuned; 2,880 were recorded and one healthy run, m02068 on stairs up, fell without a fault and is left out, as in the Isaac data) | AUROC 0.955 → **0.940** (1 s). The alarms degrade more than AUROC: IMMINENT warns **93.2 % → 69.2 %** of falls; CAUTION alarms **10.0 % → 14.8 %** of healthy runs (lstm33; lstm21: 12.6 % → 22.1 %, seed 0: 12.0 % → 26.4 %). The MLP drops 0.936 → 0.873 and alarms **47.1 %** of healthy runs. |
| Sensors | 21, 33 and 64 signals have the same AUROC (0.953 / 0.955 / 0.955 on validation). More signals do lower CAUTION false alarms: healthy runs alarmed 9.2 % / 8.2 % / 5.3 % (Isaac validation), 22.1 % / 14.8 % / 13.6 % (MuJoCo). So the 21-signal choice costs false alarms (`paper/numbers/studies/wide_summary.txt`). |
| Speed | ≈ **3 ms** for the model alone on one 2 s window (NumPy, 1 thread, Intel i7-14650HX laptop CPU: median 2.94 ms for lstm21, 3.01 ms for lstm33; `paper/numbers/mujoco/speed_test_1.json`); the budget is 20 ms. Through the HTTP API in Docker on a laptop: median 7.77 and 7.80 ms, p99 8.98 and 9.44 ms in the two committed 2,000-call runs ([`serving/latency.txt`](serving/latency.txt), [`serving/README.md#latency`](serving/README.md#latency)). |
| Closed loop (MuJoCo, 600 paired episodes, 279 falls without a reflex) | STOP at CAUTION + BRACE at IMMINENT prevents **19.0 %** of falls (95 % CI 14.8 – 24.0), about 62 % of the best perfect-warning reflex (30.5 %), and delays another 36 % by ≈ 2 s. **Cost:** the reflex starts on 24.3 % of healthy robots and makes **21 of 321** robots fall that would not have fallen (6.5 %). Net: 53 falls prevented − 21 caused = **+32**. BRACE at CAUTION alone is net harmful (prevents 62 falls, causes 72). COMBO vs STOP-only: 23 vs 8 falls prevented only by one of them, McNemar exact p = 0.011 (`mujoco/reflex_mcnemar.py`). A 0.1 s extra delay cuts the gain to +5. |
| Known limit | "sinking" falls (legs give way, trunk drops) are hard: IMMINENT catches ≈ **40 %** in MuJoCo (37.5 % on the held-out half, 48.9 % after training on both simulators) against ≈ **96 %** of tipping falls (lstm33, all MuJoCo runs, `mujoco_fall_type.json`; the lstm21 model card gives 36.5 % and 96.8 % for seed 0). |

<p align="center">
  <img src="paper/figures/v2/fig18_sim2sim_summary.png" width="900" alt="Isaac vs MuJoCo">
</p>

### Baselines and their costs

Locked Isaac test, 5 seeds, mean. Every model's alarm thresholds are its own, chosen on validation (CAUTION: max F1;
IMMINENT: most falls caught with ≤ 2 % healthy and ≤ 20 % faulty-survivor alarms), so the realised costs differ. A
comparison at the same false-alarm rate (2, 5 and 10 % of healthy runs, thresholds set on validation, post hoc) is in
`docs/MATCHED_ALARM_RESULT.md`: LSTM and TCN are about equal and both warn earlier than logistic regression and the
tilt rule. Sources: AUROC 1 s, AP 1 s (average precision) and C-index from `paper/numbers/isaac/stats_test.json`, which
scores every 5th step (`paper/numbers/isaac/final_test.csv` scores every step and gives the tilt rule an AUROC 1 s of
0.841); the Isaac alarm columns from `paper/numbers/isaac/final_test.csv`.

| Model | AUROC 1 s | AP 1 s | C-index | CAUTION: healthy alarmed | CAUTION: false alarms / h | IMMINENT: falls warned | MuJoCo: AUROC 1 s | MuJoCo: healthy alarmed (CAUTION) |
|---|---|---|---|---|---|---|---|---|
| LSTM (lstm33) | 0.955 | 0.620 | 0.791 | 10.0 % | 23.9 | 93.2 % | 0.940 | 14.8 % |
| TCN | 0.956 | 0.625 | 0.791 | 4.3 % | 9.5 | 94.5 % | 0.940 | 16.3 % |
| MLP | 0.936 | 0.596 | 0.735 | 4.5 % | 10.9 | 96.1 % | 0.873 | 47.1 % |
| Logistic regression | 0.896 | 0.424 | 0.696 | 17.3 % | 55.4 | 81.3 % | 0.888 | 33.2 % |
| Tilt rule (2 features) | 0.840 | 0.332 | 0.603 | 9.7 % | 42.4 | 86.2 % | 0.833 | 12.5 % |
| lstm21 (robot) | 0.954 | — | — | 12.6 % | — | 93.3 % | 0.939 | 22.1 % |

How to read it:
- **LSTM and TCN are statistically tied** (AUROC 1 s: difference −0.001, p = 0.12). The TCN has fewer CAUTION false
  alarms at its own validation threshold, so the choice of the LSTM as main model is not forced by these numbers.
- **Training condition matters for the MLP.** In the table above all neural networks are trained with sensor noise and
  tested clean: the LSTM beats the MLP (0.955 vs 0.936, p < 0.01). If **all** models are trained *and* tested clean
  (`stats_test_clean.json`), the MLP is better: AUROC 1 s 0.961 vs 0.956, C-index 0.793 vs 0.787. If all are trained
  and tested with noise (`stats_test_noisy_noise1.json`), they tie (0.956 vs 0.955, p = 0.11).
- **The argument for a sequence model is robustness**, not in-distribution ranking: under the shift to MuJoCo the MLP
  falls to 0.873 and alarms 47 % of healthy runs. The logistic-regression and tilt-rule baselines are clearly worse everywhere.
- For the robot-only LSTM (lstm21), paired tests against the main LSTM are saved for MuJoCo only
  (`paper/numbers/mujoco/stats_mujoco.json`, 5 seeds each, 200 bootstrap draws of episodes): AUROC 1 s 0.939 vs 0.940
  (p = 0.43), but AP 1 s 0.556 vs 0.571 (p < 0.01: none of the 200 draws). No paired test on the Isaac test set is
  saved.

## How it works

1. **Data (Isaac Lab).** A frozen RL walking policy (checkpoint 15998) walks on 6 terrains (flat, rough, slopes ±14°,
   stairs up/down 8 cm). In fault episodes, one or more of 5 causes start after 4–6 s: a hand-like push (30–140 N),
   slip (friction → 0.08…0.01), one weak or dead knee/thigh motor, a 40–120 ms control delay, or an 8–14 kg payload,
   alone or in mixes of 2, 3 or all 5; 80 % gradual, 20 % sudden. 40 % of episodes are healthy. A healthy robot
   never falls. Fall = roll or pitch > 46° or trunk on the ground (the trunk-contact rule is not used on stairs
   tiles). 16,128 training/validation episodes (seed 2001) and a **locked test set** of 2,816 episodes (seed 3001).
2. **Labels.** For every 20-ms step: 30 boxes of 0.1 s, `1` = falls in this box, `0` = watched, no fall,
   `skip` = unknown (after the fall or after the recording ends: censoring).
3. **Model.** 2-layer LSTM (64 units; 60,574 weights for lstm33, 57,502 for lstm21) reads the last 2 s (100 steps) and
   outputs 30 hazards; trained with masked binary cross-entropy (= the survival log-likelihood of a discrete-time
   survival output, with censored rows masked [16]), dropout 0.3, weight decay 1e-3 and sensor-noise augmentation.
   `P(fall within k boxes) = 1 − ∏(1 − h_j)`.
4. **Alarm.** CAUTION threshold = max-F1 on validation; IMMINENT threshold = most falls caught with ≤ 2 % healthy
   and ≤ 20 % faulty-survivor alarms on validation; on after 0.1 s, off below 0.7 × threshold. Two levels rather than
   one: in a study of alarms for people, a warning stage plus an alarm stage led to fewer wrong decisions than one
   yes/no alarm, mainly through fewer false alarms [17].
5. **Evaluation.** Locked test, 5 seeds, episode-level bootstrap 95 % CIs, paired significance tests; then the
   same frozen models in a **second physics engine (MuJoCo)**; then a closed-loop reflex test.

### Model selection

All choices were made on the validation split (`paper/numbers/isaac/summary.csv`, `window_summary.csv`, `seeds_summary.csv`).
- **Hidden size.** At matched sensor noise (1.0) the 64-unit LSTM has a lower validation loss than the 128-unit one
  (0.016941 vs 0.016957) with 3.6 × fewer weights (60,574 vs 219,422).
- **Window.** Validation loss favours shorter windows (0.5 s: 0.015349, 1 s: 0.015959, 2 s: 0.016941, 4 s: 0.017905) and so
  do healthy false alarms (4.0 % at 0.5 s, 6.5 % at 2 s), while AUROC at 3 s favours longer ones (0.867, 0.875, 0.888,
  0.893). Validation losses of different windows are not strictly comparable. We use 2 s.
  We chose 2 s because it gains 0.013 AUROC at 3 s over 1 s (0.875 to 0.888), while 4 s adds only 0.005 more (0.893) at twice the sequence length and compute per step.
- **Why the LSTM and not the TCN.** The LSTM was fixed as the main model on validation before the TCN was trained; the
  TCN is a baseline added afterwards. The two are tied on AUROC in every training condition we tested. At the same
  false-alarm rate, the TCN warns slightly earlier (66.3 % vs 62.7 % of falls warned at least 1 s ahead at a 5 %
  budget) but also alarms more faulty robots that stay up (91.3 % vs 83.9 %), and in MuJoCo the LSTM has a slightly
  higher average precision (by 0.007 to 0.009 at 1 to 3 s). So we keep the LSTM and do not claim it is better. The
  matched comparison is post hoc: `docs/MATCHED_ALARM_RESULT.md`.
- **Survival head or plain yes/no classifier.** Post hoc, on the already-used locked test set (same LSTM, same data,
  5 seeds), the survival head was compared with a plain classifier that has one yes/no output per horizon. The survival
  head ranks risk slightly better at every horizon: AUROC +0.001 at 0.5 s, +0.002 at 1 s, +0.007 at 2 s, +0.015 at
  3 s. Calibration is the same. The plain classifier's outputs are not monotone in 49.9 % of rows, but a running max
  fixes that at no cost, so monotone output is not a reason for the survival head. The survival head follows the
  discrete-time survival model of [16]. Details: [`docs/PLAIN_CLASSIFIER_RESULT.md`](docs/PLAIN_CLASSIFIER_RESULT.md).
- **What the design adds.** The LSTM was fixed as the main model on validation at tag `final-val` (18 Nov), before the
  TCN existed: the TCN first appears in commit 818e0f5, after that tag. The survival head ranks risk slightly better
  than a plain classifier at every look-ahead: all four AUROC differences have 95 % intervals above zero
  (`docs/PLAIN_CLASSIFIER_RESULT.md`). Under the change of simulator, the MLP (multilayer perceptron) alarms 47.1 % of
  healthy MuJoCo runs at CAUTION, against 14.8 % for the LSTM (`paper/numbers/mujoco/mujoco_zero_shot.txt`, 5 seeds
  each). lstm21 against lstm33 (5 seeds each; the same file for these numbers and the false alarms below): the same
  ranking on the locked Isaac test (AUROC at 1 s 0.954 vs 0.955; for lstm21 not a first look, see below). Why lstm21
  is served: lstm21 is the robot model, built for the planned real-robot test: it reads the IMU and the 12 joint
  positions but no joint velocities. On validation the velocities added almost nothing to the ranking (AUROC at 1 s
  0.953 vs 0.955, wide_summary.txt), and joint velocities are expected to be noisier on real hardware (not measured
  here). On the 2 Dec real-robot recordings, lstm33, which reads them, gave fewer false alarms than lstm21 (365.9
  against 669 CAUTION alarms per hour, and no IMMINENT alarm; `docs/shadow_report_lstm33.txt`). The joint
  velocities' means matched training there (input check, all |z| below 2 training standard deviations), which says
  little, because they average about zero.
  The cost is more CAUTION false alarms (12.6 vs 10.0 % Isaac, 22.1 vs 14.8 % MuJoCo). The sensor-ablation
  results on the locked test set already existed when lstm21 was designed (see Locked test set below). Seed 0 is the
  first of the five seeds, not picked for its results; it is the weakest of the five on IMMINENT (91.3 % of falls
  warned against 93.4 – 94.2 %, Isaac locked test; `paper/numbers/mujoco/mujoco_zero_shot.json`, the Isaac values of
  "LSTM 21 inputs, robust (robot)").
- **Baselines.** Logistic regression has one configuration (no sweep); MLP and TCN widths were swept on validation.

### Locked test set: what "locked" means here

The locked test set (seed 3001) was never used for training or tuning. Leakage between training and test data, for
example test data used in model selection or train and test data that are not independent, affected at least 294
papers across 17 fields [18]. So the data are split by whole episodes (`train/prepare.py`, line 11), the test set is a
separate recording, and every reuse of it is listed below. A check of the recorded episodes (`tools/leakage_check.py`,
output in `docs/leakage_check.txt`) counts 12,884 training, 3,244 validation and 2,816 locked-test episodes, finds no
file name in both training and validation, and finds that all 18,944 episodes differ in content (SHA-256 (Secure Hash
Algorithm) of the raw rows). The two recordings reuse file names by batch and robot index, but same-named pairs hold
different episodes.
- The **main LSTM and logistic regression were scored once**, at the git tag `locked-test-done`, with every choice
  (thresholds, hyper-parameters) fixed on validation first (tag `final-val`). Git cannot show this order, because the
  first commits came after the work was done (the first six, from the first code to the test results, within 3 h 13 min
  on 18 Nov; the two tags 14 min apart); it does show that the results table committed with the test results held only
  the LSTM and logistic regression (`git show 5af7d8d:paper_results/final_test.csv`).
- **Every other model was trained afterwards and scored on the same set**: MLP, TCN, tilt rule, the sensor ablation,
  leave-one-out, robust-training, sensor-corruption and matched-condition runs, and the deployment models including
  lstm21. Their choices were made on validation only, but their test numbers are **not first looks**.
- The sensor-ablation results on the test set already existed when the 21-input model was designed, so that design
  choice may have been informed by them. The validation-set ablation is in the local `results/` folder.
- Two later runs scored it again, both reported as post hoc: the matched false-alarm comparison
  (`docs/MATCHED_ALARM_RESULT.md`) and the plain classifier (`docs/PLAIN_CLASSIFIER_RESULT.md`).
- For lstm21, the MuJoCo zero-shot test is a first look: the model and its thresholds were fixed on Isaac data before the
  MuJoCo test was set up (lstm21's code is commit 301ce0f, 19 Nov; the MuJoCo recorder and the frozen scoring script,
  tag `mujoco-frozen`, came that evening), and nothing in the served model was tuned on MuJoCo data.
- The MuJoCo test was set up and its scoring frozen (tag `mujoco-frozen`, 19 Nov 18:24) before any MuJoCo result was
  committed: the first MuJoCo results in git came later (commit d0f4f29, 19 Nov 23:41; the result files in ab4eba4,
  20 Nov), and the scoring code (`mujoco/score_mujoco.py`, `train/evaluate.py`) has not changed since the tag. Git
  cannot show what was seen on the computer before the tag; the tag's message says "all models/thresholds fixed before
  any MuJoCo scoring". So it is the check of the reuse risk. What survives: the ranking (AUROC 0.955 → 0.940),
  sequence models over the MLP under the shift, LSTM ≈ TCN, the tilt rule being worse. What does not: the alarm
  thresholds; false alarms rise and IMMINENT catches fewer falls (`paper/numbers/mujoco/mujoco_zero_shot.txt`).

## Real-world constraint

Our constraint is the gap between simulation and the real robot, together with the cost of false alarms and the 20 ms
time budget of a 50 Hz control loop. Apart from simulation, we have one exploratory real-robot shadow session, which
checks false alarms only; whether real falls are warned in time is not measured. What we measured:

- **A real Go2, one exploratory shadow session** ([docs/REAL_ROBOT_SHADOW_RESULT.md](docs/REAL_ROBOT_SHADOW_RESULT.md)).
  On 2 Dec the served model (seed 0) ran in shadow mode (predictions only, nothing acted on them) on a real Go2 that
  walked with no fault, driven by remote, so every alarm was a false alarm. The check was not planned in advance. In
  steady walking no alarm came (20 stretches, 30 s in total; `real_robot/results/analyze_shadow.txt`). With
  walk-stop-turn driving, CAUTION went off 669 times per hour (in 86.8 % of 20 s pieces) and IMMINENT 19.8 times per
  hour (in 11.3 % of pieces; `real_robot/results/shadow_report.txt`). In simulation the same model alarms 12.0 % of
  healthy Isaac runs and 26.4 % of healthy MuJoCo runs at CAUTION, and none at IMMINENT; those are whole runs, not
  20 s pieces (`serving/numbers/lstm21_s0/report_test.txt`; `paper/numbers/mujoco/mujoco_zero_shot.json`, index 0).
  In MuJoCo, the same walking policy driven the same way gave 662 CAUTION alarms per hour, and none in
  steady walking or when turning on the spot (`real_robot/results/stopstart_mujoco.txt`). The cause: each training
  episode has one constant command (forward 0.25 – 0.6 m/s, no standing; `isaac/record_countdown.py`, lines 57 and
  213-215), so starts and stops are outside the training data. MuJoCo with the same driving gave no IMMINENT alarms,
  so the 19.8 IMMINENT alarms per hour on the real robot are not explained by the command pattern alone
  (`docs/REAL_ROBOT_SHADOW_RESULT.md` says the real robot is somewhat harsher), and they depend on the model: lstm33
  gave none on the same recordings. In those 18.2 min, one lstm33 model (with joint velocities and its own frozen
  thresholds: CAUTION 0.246) gave 365.9 CAUTION alarms per hour (in 79.2 % of the 53 pieces) and no IMMINENT alarm,
  against 669 and 19.8 for lstm21 (`docs/shadow_report_lstm33.txt`). It is seed 0, the same seed as the served
  lstm21, so the two rates compare seed 0 with seed 0 (Muche, 3 Dec). The report itself does not print the seed, and
  the model file is not in the repository; the one check from the repository is the threshold: 0.246 is seed 0's
  (0.2459, `paper/numbers/isaac/summary.csv`, line 3: run `h64_d03_wd1e-3_n1`, which `mujoco/export_predictor.py`,
  line 24, exports as lstm33), and the other four seeds have 0.212 to 0.238 (`paper/numbers/isaac/seeds_summary.csv`).
  lstm21's alarms came mostly at starts, stops and turns (`real_robot/results/analyze_shadow.txt`); no such breakdown is
  committed for lstm33. lstm21 was chosen and frozen before the real-robot test (`models/lstm21.npz` has one commit,
  of 23 Nov), and the served model was not changed after seeing it, so the choice is not tuned on this test.
  Limits: one session of 18.2 min; only 30 s of steady walking; false alarms only; the robot's speed was not logged;
  and the step time on the robot's computer was not measured, because everything ran on a laptop connected by
  Ethernet and the recordings were scored afterwards (`real_robot/README.md`).
- **Shift to a new simulator.** The models were trained in Isaac Lab and tested in MuJoCo with nothing retrained or
  re-tuned. Ranking quality barely moves (AUROC at 1 s: 0.955 → 0.940 for lstm33), but the alarms degrade: IMMINENT
  warns 69 % of falls instead of 93 %, and the served model's CAUTION alarms 26.4 % of healthy runs instead of 12.0 %.
  Re-tuning the thresholds on about 100 healthy walks brought CAUTION's false alarms down, but this was measured only
  with a coarser alarm check (every 0.1 s, on after one check), never with the served rule, and IMMINENT alarms on
  faulty robots that stayed up rose slightly (29.0 % to 31.6 %, `paper/numbers/mujoco/threshold_retune_lstm21.json`).
  So it is a plan for the real robot, not a tested fix (see Responsible use). Testing in a second simulator is the
  usual step before a real robot: Unitree's own training pipeline goes Train, Play, Sim2Sim (MuJoCo), Sim2Real [12],
  and Humanoid-Gym checks policies the same way, from Isaac Gym to MuJoCo [13]. It is still not the real robot.
- **False-alarm cost.** The alarm results in the Highlights and Baselines tables are given with their cost: healthy runs
  alarmed, false alarms per healthy hour, and faulty robots that stayed up. In the reflex test the cost is counted in
  falls caused.
- **Latency.** On a laptop, one prediction step takes about 4 ms when the model runs inside the program (the model on
  5 windows plus the alarm rule, on an Apple M3 Pro), against ≈ 3 ms in Highlights for the model alone on one window
  (on an Intel i7, `paper/numbers/mujoco/speed_test_1.json`). A full HTTP call to the API in Docker takes a median of
  7.77 and 7.80 ms and a p99 of 8.98 and 9.44 ms in the two committed 2,000-call runs, after limiting numpy to one
  thread ([`serving/latency.txt`](serving/latency.txt)). Shorter probes during our review gave a p99 of up to 11.68 ms
  and one call of 30.9 ms, but their script and output are not in the repository
  ([`serving/README.md`](serving/README.md#latency)). It has not been timed on the Go2's own computer.
  In the policy-switch study, delaying the switch by 100 ms barely changed the falls prevented (52 % to 51 %), while
  500 ms lowered it to 43 % (52, 51, 46 and 43 % at 0, 100, 200 and 500 ms), so the 20 ms step leaves a wide margin.
  This is an exploratory run reported only in a committed note (`docs/policy_switch/HANDOFF.md`, line 33); no result
  file for it is in the repository.
- **Where the system stays useful.** From these trade-offs, it is useful:
  - as a warning layer on a supervised Go2 at 50 Hz;
  - on a real robot, for now only in steady walking: in the shadow session no false alarm came in 30 s of steady
    walking, but many came with starts and stops (above);
  - with the model running on the robot (about 4 ms per step, measured on a laptop) or behind the HTTP API (p99 8.98
    and 9.44 ms in the committed runs, inside the 20 ms step, measured on one laptop's loopback, never over a network);
  - with CAUTION wired to a gentle action, such as the safe policy, switched within about 100 ms;
  - on a new robot or floor only after the thresholds are re-tuned in shadow mode.

  IMMINENT warns 36.5 % of sinking falls against 96.8 % of tipping falls
  (`paper/numbers/mujoco/warning_time_lstm21.json`), and a heavy load should not be left to the alarm. It is not enough
  on its own anywhere the alarm would be the only protection.

## Responsible use

The predictor is a warning layer for a robot that is already supervised, not a safety system on its own. Everything
below comes from simulation, except the false alarms on the real robot, which come from one exploratory shadow session.

A fall can damage the robot and its surroundings and injure operators and bystanders, as Boston Dynamics warns for its
own quadruped [14]. These are the people a missed fall affects; a false alarm mostly affects the operator and the work
the robot is doing.

- **Distribution shift.** The model was trained in Isaac Lab only. In a simulator it never saw (MuJoCo), the served
  model's CAUTION alarm goes off in 26.4 % of healthy runs instead of 12.0 %, and IMMINENT warns 68.1 % of falls
  instead of 91.3 % (Isaac: `serving/numbers/lstm21_s0/report_test.txt`, section 6). On the real Go2, starts
  and stops, which are not in the training data, raised many false alarms (see below). Before trusting the alarms on a
  new robot or floor, run the model in shadow mode (predictions only, no actions) and re-tune the two thresholds on
  about 100 healthy walks.
  In MuJoCo this brought CAUTION's false alarms from 38 % to about 16 %, but IMMINENT alarms on faulty robots that
  stayed up rose slightly, from 29.0 % to 31.6 %. Both were measured with a coarser alarm check (every 0.1 s, on after
  one check), never with the served rule (`paper/numbers/mujoco/threshold_retune_lstm21.json`, 100 healthy runs).
- **Missed falls.** "Sinking" falls, where the legs give way and the trunk drops, are the weak spot: the served model's
  IMMINENT warns 36.5 % of them, against 96.8 % of tipping falls. A heavy load should not be left to the alarm.
- **False alarms and what they trigger.** CAUTION alarms 12.0 % of healthy runs (29.4 false alarms per healthy hour;
  Isaac, `serving/numbers/lstm21_s0/report_test.txt`, section 6).
  In the closed-loop test, a reflex triggered by the alarms prevents 53 falls but causes 21 in robots that would have
  stayed up, and bracing at every CAUTION causes more falls (72) than it prevents (62). So CAUTION should trigger
  gentle actions such as slowing down, not aggressive ones. Many false alarms also teach people to respond slower or to
  ignore alarms (the "cry-wolf" effect [15]), so CAUTION should not be used as an alarm that a person has to respond to.
  The web page shows it so a run can be inspected, not to call an operator.
  With the safe-policy switch, a false alarm stops the robot: in the main test 28.6 % of healthy robots stood still
  for the rest of the run. Letting the robot walk again 3 s after the alarm ended prevented only 20.3 % of the falls
  instead of 46.4 % (exploratory), because many faults were still there.
- **False alarms on the real robot.** In the one shadow session on a real Go2 that walked with no fault, CAUTION went
  off 669 times per hour and IMMINENT 19.8 times per hour (`real_robot/results/shadow_report.txt`). For an operator,
  this means that a reaction wired to CAUTION, such as the safe-policy switch, would stop a healthy robot in 86.8 % of
  20 s pieces of walk-stop-turn driving by remote, and the operator would have to restart it each time. So on a real
  robot the alarms should only be logged (shadow mode) until the model is retrained with varied commands.
- **Wrong inputs.** The model expects 21 sensor values in a fixed order and fixed units. Joint angles sent as offsets,
  or gravity in m/s², produce a warning, and a rate other than 50 Hz is rejected. Joints in the wrong order cannot be
  detected while walking: with the front legs swapped left and right, no warning appears and 33 of 60 first-alarm times
  change in our 30 test runs. So the order should be checked once at start-up, with the robot standing, where it is
  easy to see ([serving/README.md](serving/README.md#reliability)).
- **Missing sensor samples.** A missing sample sent as NaN is refused, which leaves the robot without a prediction for
  2.08 s; in our 10 test falls that lost every IMMINENT warning. Holding the last value, as in training, lost no warning
  for gaps up to 0.1 s, but from 0.5 s on warnings were lost, so longer gaps should be handed over to the operator. The
  full record is `serving/reliability.txt` (see [serving/README.md](serving/README.md#reliability)).
- **Human oversight.** An operator stays responsible for stopping the robot. Each alarm comes with its chance of a
  fall, so the operator can see how sure the model is.

## Recommendation

- **Use it** as a warning layer on a Go2 that is already supervised, at 50 Hz, after re-tuning the two thresholds in
  shadow mode (predictions only, no actions) on about 100 healthy walks. Wire CAUTION to a gentle action, such as
  switching to the safe policy and standing still, and keep stronger reactions, such as the crouch, for IMMINENT.
  The stop is only worth it where a stop is cheap, as on a supervised robot: in the main test it stopped 34 of 119
  healthy robots (28.6 %) for the rest of the run, against 64 falls prevented, which meets the stand-still condition
  at the test's mix (181 of 300 robots with a fault); counting faulty robots too, it stopped 72 of the 162 robots
  that would have stayed up. So switch to the safe policy where faults are likely (rough ground or a known weak
  motor) or where a stop costs much less than a fall; with faults as rare as in normal use, most stops would hit
  healthy robots. On a real robot this holds for now only in steady walking (next point).
- **Do not wire the alarms to an action on a robot driven with starts and stops** until the model is retrained with
  varied commands (standing, starts, stops and speed changes). On the real Go2 such driving gave 669 CAUTION and 19.8
  IMMINENT false alarms per hour. In steady walking no false alarm was seen, but in 30 s only. Re-tuning alone would
  need a CAUTION line of 0.719 instead of 0.208 for 12.0 % of the 20 s pieces to be alarmed; 12.0 % is seed 0's own
  rate on healthy Isaac runs (`serving/numbers/lstm21_s0/report_test.txt`, section 6). This is preliminary: it rests
  on 53 pieces, and about 100 are needed (`real_robot/results/shadow_report.txt`).
- **Next step:** serve lstm33 in place of lstm21 once a new shadow session confirms its lower false-alarm rate on the
  real robot (the 53 pieces are preliminary; `docs/shadow_report_lstm33.txt`).
- **Keep the current practice** (the operator's judgement and recovery after a fall) for heavy loads, which should not
  be left to the alarm: IMMINENT warns 36.5 % of sinking falls against 96.8 % of tipping falls. Keep it also on a real
  robot driven with starts and stops, and on a new robot or floor until the re-tuning is done.
- **Withdraw the recommendation** if, after re-tuning on the real robot, IMMINENT alarms more than 2 % of healthy walks
  or more than 20 % of faulty robots that stay up, or if the reaction wired to the alarms causes as many falls as it
  prevents. These are the conditions in [What counts as success](#what-counts-as-success). The 20 % budget already
  fails in MuJoCo before re-tuning (23.1 %), and in the re-tuning experiment, which uses a coarser alarm check, the
  share rose from 29.0 % to 31.6 % (`paper/numbers/mujoco/threshold_retune_lstm21.json`), so this condition may fail.

**How we got to "gentle actions only".** The first version of the reflex test (commit 63d2b25) tried two reactions at
CAUTION:
- **Bracing** (a wide, slightly crouched stance) prevented 62 falls but made 72 robots fall that would have stayed up;
  it was scored on 269 of the 279 falls, and counting the other 10 as not prevented gives 22.2 % instead of 23.0 %
  ([docs/NOTE_brace_269.md](docs/NOTE_brace_269.md)).
- **Stopping** was much safer (5.9 % of those robots fell) but prevented fewer falls (13.6 %).

As a follow-up (commit 6b248a4) we combined them: stop at CAUTION, and brace only if IMMINENT also turns on. On the same
600 paired episodes, the combined reflex:
- prevented 53 falls and caused 21 (p < 0.001 against no reflex);
- prevented more falls than stopping alone: 23 episodes were saved only by the combined reflex and 8 only by stopping
  (p = 0.011).

The second follow-up replaced the hand-made reaction with a trained one, as Dr. Hussein had suggested: a safe policy
fine-tuned in Isaac Lab (`isaac/safe_policy/`). A first rule that let the robot walk again 1 s after the alarm did not
beat the hand-made reflex (seed 9302; a note only, no result file: `docs/policy_switch/REVIEW_RESPONSE.md`, point G),
so the final design keeps the safe policy on. Tested once on a new seed, with a
plan written before the run (dated 29 Nov, committed 1 Dec), it prevented 64 falls and caused 11, and it saved more
falls than the combined reflex (48 episodes saved only by the switch, 5 only by the reflex; p < 0.001).

This is why the recommendation keeps CAUTION for gentle actions. Sources:
`paper/numbers/reflex/reflex_lstm21_summary.txt`, `reflex_lstm21_mcnemar.txt` and `docs/policy_switch/README.md`.

## Serving: API and web page

A small serving layer makes lstm21, the 21-input model (no joint velocities), usable from other
programs: a FastAPI web API and a Streamlit page, both in Docker. The model runs in plain numpy
(`mujoco/np_predictor.py`), so no PyTorch is needed.

```bash
docker compose up -d --build
```

The API is at http://127.0.0.1:8000 and the page at http://127.0.0.1:8501. The API takes the four
sensor groups at 50 Hz and returns, at every step, the chance of a fall within 1 s and within 3 s,
the CAUTION and IMMINENT alarms, and a rough countdown. The guide, the model card, the tests and
the latency are in [serving/README.md](serving/README.md).

## Repository layout

```
go2-fall-countdown/
├── README.md
├── requirements.txt         research code (MuJoCo part)
├── isaac/                   1. record the data in Isaac Lab
├── tools/                   2. survival labels, data checks, collect_paper.py
├── train/                   3. data cache, models, training, scoring, statistics, tables, figures
│   └── experiments/            experiment scripts (tuning, baselines, ablation, leave-one-out, locked test, ...)
├── mujoco/                  4. second simulator: zero-shot test, demos, warning time, speed, reflex, figures 15-18
│   └── dev/                    diagnostics used while porting to MuJoCo
├── paper/                   everything the paper uses
│   ├── figures/                v2/ current figures and LaTeX table; the first set (v1) is in archive/paper_figures_v1/
│   └── numbers/                result summaries: isaac/ mujoco/ studies/ reflex/
├── docs/                    result write-ups (matched alarm, plain classifier), effort, review log, sources, policy_switch/
├── prereg/                  study plans and hashes of the study files (*.sha256)
├── real_robot/              real-robot shadow test: recorder, scoring scripts, results (raw recordings not in git)
├── archive/old_project/     reference copies from the earlier fall-prediction project
├── serving/                 5. API (FastAPI), model card, latency
├── src/go2countdown/        serving: input checks and output logic
├── ui/                      serving: Streamlit page
├── tests/                   89 serving tests (163 in all) and 30 test episodes
├── scripts/                 serving: container checks, latency measurement, test-fixture builder
├── models/lstm21.npz        the served predictor (md5 42624dbb076dc2318a160e8432cd000d)
├── Dockerfile.api, Dockerfile.ui, docker-compose.yml, requirements-*.txt, pyproject.toml
└── CLAUDE.md                notes for the AI coding assistant used on the serving layer
```

The research folders (`isaac/`, `tools/`, `train/`, `mujoco/`, `paper/`, `archive/`) each have their own README listing
their files; the serving code is documented in [`serving/README.md`](serving/README.md). **Looking for a number from the
paper?** It is in `paper/numbers/` (see `paper/README.md` for which file holds what).

## Data and models: what is and is not here

| Item | In this repository? |
|---|---|
| Result summaries behind every table and figure | yes: `paper/numbers/` |
| Served predictor lstm21 (seed 0) | yes: `models/lstm21.npz` |
| 30 MuJoCo test episodes with expected alarm times | yes: `tests/data/` |
| Recorded episodes (Isaac, MuJoCo), caches | no (size). Re-record with the seeds in [Reproducing](#reproducing). |
| Walking-policy checkpoint `model_15998.pt`, lstm33 and baseline checkpoints | no. Ask the authors. |
| Per-run outputs (`results/`) | no: local working folder, except three files in `results/reflex/`: the seed 9303 summary (`reflexstudy2_lstm21_seed9303_final_40s_summary.txt`), added on 2 Dec, and the per-episode rows of the two closed-loop tests (`reflex_lstm21_rows.csv`, `reflexstudy2_lstm21_seed9303_final_40s_rows.csv`), added on 3 Dec; `tools/collect_paper.py` copies the summaries into `paper/numbers/` |

## Reproducing

Requirements: Ubuntu, an NVIDIA GPU, [Isaac Lab](https://github.com/isaac-sim/IsaacLab) with
[unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (recording and training), and a separate
Python with the packages in `requirements.txt` (MuJoCo part; tested with MuJoCo 3.9.0, NumPy 1.26; Isaac Lab and
unitree_rl_lab versions are not pinned). **Clone into `~/go2_fall_countdown`**: the research scripts use that path.
`PY=~/isaaclab/IsaacLab/isaaclab.sh`; the walking-policy checkpoint is found through `GO2_POLICY_CKPT` /
`GO2_POLICY_PT` (defaults under `~/unitree_rl_lab/logs/`).

```bash
git clone https://github.com/Muche-hub/go2-fall-countdown.git ~/go2_fall_countdown

# 1. record (Isaac Lab): training set and locked test set
bash isaac/run_batches.sh data/full   2001 63
bash isaac/run_batches.sh data/locked 3001 11

# 2. labels and cache
$PY -p tools/build_labels.py data/full
$PY -p tools/build_labels.py data/full --horizon 5
$PY -p train/prepare.py --data data/full --labels full_labels,full_labels_5s --out data/full_cache

# 3. train and compare (each script trains, then scores on validation)
bash train/experiments/sweep.sh             # LSTM tuning (validation only)
bash train/experiments/stage2.sh            # window length, seeds 1-4, sensor-noise robustness
bash train/experiments/baselines.sh         # TCN, MLP, tilt rule
bash train/experiments/fair.sh              # equal-footing comparison, robot-only 21-signal model
bash train/experiments/overnight.sh         # sensor ablation, leave-one-out, realistic sensor corruption

# 4. the locked test (see "Locked test set" above for what was scored when), statistics and figures
bash train/experiments/locked_test.sh

# 5. MuJoCo sim-to-sim (zero-shot)
$PY -p mujoco/export_policy.py              # walking policy -> NumPy
$PY -p mujoco/export_predictor.py           # predictors -> NumPy (checked against PyTorch)
python3 mujoco/check_terrain.py             # healthy robots must not fall
python3 mujoco/record_mujoco.py --out data/mujoco --n 2880 --rec_seed 7002
$PY -p mujoco/score_mujoco.py && $PY -p mujoco/analyze_mujoco.py

# 6. extra studies
python3 mujoco/warning_time.py; python3 mujoco/speed_test.py --threads 1; python3 mujoco/retune_thresholds.py
bash train/experiments/overnight_wide.sh    # 33 vs 64 signals
bash train/experiments/run_both.sh          # train on both simulators
python3 mujoco/reflex_test.py               # alarm-triggered reflex, paired episodes
python3 mujoco/reflex_mcnemar.py            # paired tests on the reflex episodes; needs the per-episode rows
                                            # (results/reflex/reflex_lstm21_rows.csv)
python3 scripts/checks/recount_reflex.py    # recounts falls prevented and caused from the rows of both closed-loop
                                            # tests, next to the stored counts (standard library only)
python3 mujoco/paper_figs.py                # figures 15-18
python3 tools/collect_paper.py              # copy the summaries into paper/numbers/

# demos
python3 mujoco/demo_video.py                # narrated video of 7 scenarios
python3 mujoco/live_demo.py                 # interactive: P push, W weight, S slip, M weak motor, D delay
```

## Status

- [x] Isaac data, survival model, two-level alarm, locked test with baselines and statistics
- [x] Sensor ablation, leave-one-out, sensor corruption, interpretability
- [x] MuJoCo zero-shot sim-to-sim, fall-type analysis, training on both simulators
- [x] Warning time, CPU speed, alarm-triggered reflex
- [x] Serving layer: API, web page, Docker, tests, model card
- [x] Real-robot shadow session: one exploratory session, false alarms only
      ([docs/REAL_ROBOT_SHADOW_RESULT.md](docs/REAL_ROBOT_SHADOW_RESULT.md))
- [ ] Real-robot test of the warnings (safe pushes, slips and falls), after retraining with varied commands.
      **Not measured:** whether real falls are warned, and the step time on the Go2's own computer.
- [ ] Paper

## References

1. Unitree Robotics. *Go2 User Manual* (2023). https://www.manualslib.com/manual/3351578/Unitree-Go2.html?page=2
2. Unitree Robotics. *B1 User Manual*, "Self-protection after falling down". https://manualslib.com/manual/2912283/Unitree-B1.html?page=33
3. NExT Lab, University of Melbourne. Robot Dog (Unitree Go2): advanced operations. https://ms-kb.msd.unimelb.edu.au/next-lab/robotics/robotic-dog/advanced-operations
4. C. G. Atkeson et al. What happened at the DARPA Robotics Challenge finals. In *The DARPA Robotics Challenge Finals: Humanoid Robots to the Rescue*, Springer Tracts in Advanced Robotics 121, 2018.
5. M. Tranzatto et al. Team CERBERUS wins the DARPA Subterranean Challenge: technical overview and lessons learned. arXiv:2207.04914, 2022.
6. Y. Liu, L. Gao, Y. Qian, L. Liu, Y. Cai, Z. Li. Unleashing infinite motion: scaling expressive quadrupedal motion via generative video priors. arXiv:2606.28237, 2026.
7. H. Sun, J. Yang, Y. Jia, C. Zhang, X. Yu, C. Wang. Fall prediction, control, and recovery of quadruped robots. *ISA Transactions* 151:86–102, 2024. doi:10.1016/j.isatra.2024.05.039
8. S. Kalyanakrishnan, A. Goswami. Predicting falls of a humanoid robot through machine learning. *AAAI* 2010. doi:10.1609/aaai.v24i2.18815
9. S. Dey et al. PrePARE: predictive proprioception for agile failure event detection in robotic exploration of extreme terrains. *IROS* 2022. arXiv:2208.00322
10. M. Green. "How long does it take to stop?" Methodological analysis of driver perception-brake times. *Transportation Human Factors* 2(3):195–216, 2000.
11. EEMUA 191, ANSI/ISA-18.2 and IEC 62682 (alarm management), as summarised in "Alarm management by the numbers", *Chemical Engineering*. https://www.chemengonline.com/alarm-management-numbers/
12. Unitree Robotics. unitree_rl_gym (Train, Play, Sim2Sim, Sim2Real). https://github.com/unitreerobotics/unitree_rl_gym
13. X. Gu, Y.-J. Wang, J. Chen. Humanoid-Gym: reinforcement learning for humanoid robot with zero-shot sim2real transfer. arXiv:2404.05695, 2024.
14. Boston Dynamics. *Spot User Guide*, release 2.0, safety section. https://www.generationrobots.com/media/spot-boston-dynamics/spot-user-guide-r2.0-va.pdf
15. J. P. Bliss, R. D. Gilson, J. E. Deaton. Human probability matching behaviour in response to alarms of varying reliability. *Ergonomics* 38(11):2300–2312, 1995.
16. M. F. Gensheimer, B. Narasimhan. A scalable discrete-time survival model for neural networks. *PeerJ* 7:e6257, 2019. doi:10.7717/peerj.6257
17. R. Wiczorek, D. Manzey, A. Zirk. Benefits of decision-support by likelihood versus binary alarm systems: does the number of stages make a difference? *Proceedings of the Human Factors and Ergonomics Society Annual Meeting* 58(1):380–384, 2014.
18. S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9):100804, 2023. doi:10.1016/j.patter.2023.100804

## Who did what

| Part | Muche Abere Workie | Rakan Bou Hatoum Hamadeh |
|---|---|---|
| Data recording (Isaac Lab, MuJoCo), labels, survival model, training, baselines | ✔ | |
| Statistics, sensor studies, MuJoCo sim-to-sim, reflex test, figures and tables | ✔ | |
| Proposal poster | ✔ | ✔ |
| Serving layer: API, web page, Docker, 89 serving tests (163 in all), model card, latency | | ✔ |
| Reliability record (R1–R16), expected result written before each run: missing samples, restarts, a front-leg swap that cannot be detected while walking | | ✔ |
| Independent review: README numbers rechecked against the result files; problems reported, with their fixes and documented limits in [docs/review_log.md](docs/review_log.md) | | ✔ |
| Background research and the README's 18 references ([docs/sources.md](docs/sources.md)) | | ✔ |
| Policy-switch results in the README: success checks, cost of a false alarm, switch delay, recommendation | | ✔ |
| Problem and intended use, what counts as success, real-world constraint, responsible use, recommendation (README) | | ✔ |
| README and report | ✔ (research) | ✔ (serving) |

Each author answers questions about their own half and has read the other's.

## Authors

- **Muche Abere Workie**, American University of Beirut
- **Rakan Bou Hatoum Hamadeh**, American University of Beirut

Parts of the code and analysis were developed with the help of Claude (Anthropic). `CLAUDE.md` is the assistant's
working log, and the paper will say it too.
