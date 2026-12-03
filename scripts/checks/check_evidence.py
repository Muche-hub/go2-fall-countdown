"""Check every evidence pointer in EVIDENCE.md, the README's "Start here" section and docs/review_log.md.

For each `file:line` or `file:first-last` pointer (in backticks): the file exists, the lines exist, and they show the
expected text kept in EXPECT below. Also: markdown links and their #anchors resolve, paths in backticks exist
(also the repository paths inside a command in backticks), and commit hashes in backticks exist in git. In a
review-log row about the first repository (Muche-hub/go2-fall-prediction), its commit hashes and results/ paths are
skipped, because they are not in this repository. External links are not opened (no network).

Run from the repository root (a few seconds, no Docker):
    .venv/bin/python scripts/checks/check_evidence.py
It prints each failure, then ALL PASSED or the number of failures, and exits with 1 if anything failed.
The logic for the review log is ported from the contributions check that Rakan ran before committing it.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCES = ["EVIDENCE.md", "README.md", "docs/review_log.md"]  # in README.md, only the "Start here" section
FIRST_REPO = "first repository"
EXTENSIONS = (".py", ".md", ".txt", ".csv", ".json", ".tex", ".npz", ".yml", ".toml")

POINTER = re.compile(r"`([\w./-]+):(\d+)(?:-(\d+))?`")
LINK = re.compile(r"\]\(([^)\s]+)\)")
CODE = re.compile(r"`([^`]+)`")
FENCE = re.compile(r"```.*?```", re.S)  # a fenced code block; its three backticks would upset CODE
COMMIT = re.compile(r"[0-9a-f]{7}")

# What each pointer must show. A string must appear in the pointed lines; a pair (first, last) must appear in the
# first and in the last pointed line, so a range that moves by one line fails. Whitespace runs count as one space.
EXPECT = {
    # README "Start here" and EVIDENCE.md
    "README.md:24-70": ("## Start here", "[docs/REAL_ROBOT_SHADOW_RESULT.md](docs/REAL_ROBOT_SHADOW_RESULT.md))."),
    "README.md:62-66": ("- **m02125 end to end.**", "its own outcome there is not measured."),
    "README.md:74-77": ("reacts to a fall only once balance is already lost", "operator to do something about it."),
    "README.md:79-88": ("**How it is handled today.**", "disturbances and faults are what our simulated episodes contain."),
    "README.md:84": "How often a Go2 falls in normal use is not well documented.",
    "README.md:90-97": ("- **Who would use it.**", "not the ground ahead."),
    "README.md:98-102": ("- **Why not a simple rule.**", "than hand-written rules [8]."),
    "README.md:103-112": ("- **Today's practice, where it can be tested.**",
                        "so the threshold settings do not explain the gap."),
    "README.md:108-109": "The operator's judgement cannot be run in simulation, so it is not tested.",
    "docs/policy_switch/paper_compact/tables_ours.tex:8": r"300 new episodes (seed 9303, 40\,s, mixed faults that never go "
                                                          r"away, six terrains); 138 fell without the system.",
    "README.md:139-145": ("| Condition | Why it matters |",
                          "| The reaction wired to CAUTION prevents at least as many falls as the healthy robots"),
    "README.md:145": "| The reaction wired to CAUTION prevents at least as many falls as the healthy robots it stops",
    "README.md:167-168": ("The fifth was written on 2 Dec, after the results", "for the third."),
    "README.md:170-174": ("The test had 119 healthy robots, and",
                          "the per-episode rows give the same 34 and 72 (`scripts/checks/recount_reflex.py`). Sources:"),
    "README.md:475-478": ("The stop is only worth it where a stop is cheap", "that would have stayed up."),
    "README.md:492-496": ("- **Withdraw the recommendation** if", "so this condition may fail."),
    "docs/policy_switch/paper_compact/tables_ours.tex:30":
        r"Cost of latching: 28.6\% of healthy robots got a caution alarm",
    "README.md:49-51": ("over all MuJoCo runs the tilt rule's median warning",
                        "against 26.4 % (`paper/numbers/mujoco/mujoco_zero_shot.json`)."),
    "README.md:56-59": ("- **Strongest claim.** At CAUTION the main model (lstm33", "11 (MuJoCo;"),
    "README.md:160-164": ("Its reason comes from bracing, which", "so it does not support 0.5 s for the switch."),
    "README.md:390-393": ("Re-tuning the thresholds on about 100 healthy walks brought CAUTION's false alarms down",
                          "So it is a plan for the real robot, not a tested fix"),
    "README.md:438-440": ("In MuJoCo this brought CAUTION's false alarms from 38 % to about 16 %, but IMMINENT alarms",
                          "never with the served rule"),
    "README.md:399-405": ("- **Latency.** On a laptop, one prediction step takes about 4 ms",
                          "It has not been timed on the Go2's own computer."),
    "serving/README.md:513-517": ("R13 is PASS by the rule fixed before the run",
                                  "Whether that early crouch helps or hurts was not simulated."),
    "serving/README.md:558-559": ("The probe script and its output were kept outside the repository",
                                  "these numbers cannot be checked from the files here."),
    "serving/README.md:563-565": ("the two committed runs gave a median",
                                  "occasional single call can still take more than 20 ms."),
    "serving/README.md:569-572": ("**A late answer.**", "This has not been tested."),
    "serving/README.md:482-484": ("On 3 Dec 2026 pytest passed (163 tests",
                                  "the only file in the images that has changed is this one, a text file."),
    "CLAUDE.md:429": "pytest: 85 passed in 130 s, with the one starlette warning (the count on 25 Nov; 163 tests since",
    "CLAUDE.md:473": ("- The 23 Nov review is done; its notes (`.scratch/review/REVIEW.md`) stayed outside the repository.",
                      "which has since been merged into main."),
    "scripts/checks/check_reliability.py:58": "batch B task file (30 Nov 2026, kept outside the repository)",
    "README.md:143": "| 90.8 % (met) | not computed with the served rule |",
    "README.md:144": "safe-policy switch: 64 prevented, 11 caused, p < 0.001 (met)",
    "README.md:158-174": ("The first two rows are the IMMINENT budget",
                          "(`scripts/checks/recount_reflex.py`). Sources:"),
    "README.md:159-160": ("The third was written down at the end of the project",
                          "so it is a check, not a target fixed in advance."),
    "README.md:183-188": ("**Who acts on the alarm.**", "so we use them only as rough limits."),
    "README.md:219": "37.5 % on the held-out half, 48.9 % after training on both simulators",
    "README.md:247": "- **Training condition matters for the MLP.**",
    "README.md:260-267": ("1. **Data (Isaac Lab).**", "after the fall or after the recording ends: censoring"),
    "README.md:279-319": ("### Model selection", "- **Baselines.** Logistic regression has one configuration"),
    "README.md:288-293": ("- **Why the LSTM and not the TCN.**", "matched comparison is post hoc"),
    "README.md:294": "- **Survival head or plain yes/no classifier.** Post hoc, on the already-used locked test set",
    "README.md:321-352": ('### Locked test set: what "locked" means here',
                          "false alarms rise and IMMINENT catches fewer falls (`paper/numbers/mujoco/mujoco_zero_shot.txt`)."),
    "README.md:346-352": ("- The MuJoCo test was set up and its scoring frozen (tag `mujoco-frozen`, 19 Nov 18:24)",
                          "false alarms rise and IMMINENT catches fewer falls (`paper/numbers/mujoco/mujoco_zero_shot.txt`)."),
    "paper/numbers/mujoco/mujoco_zero_shot.txt:7": "AUROC 1 s 0.955±0.001 0.940±0.002",
    "paper/numbers/mujoco/mujoco_zero_shot.txt:12-18": ("Caution: falls warned % 99.9±0.1 97.0±0.3",
                                                        "Imminent: survivors alarmed % 19.2±0.7 21.3±2.0"),
    "README.md:339-340": ("The sensor-ablation results on the test set already existed when the 21-input model was "
                          "designed", "choice may have been informed by them."),
    "README.md:356": "Our constraint is the gap between simulation and the real robot",
    "README.md:387-389": ("- **Shift to a new simulator.**",
                          "the served model's CAUTION alarms 26.4 % of healthy runs instead of 12.0 %."),
    "README.md:406-409": ("delaying the switch by 100 ms barely changed the falls prevented (52 % to 51 %)",
                          "file for it is in the repository."),
    "README.md:410-421": ("- **Where the system stays useful.**", "only protection."),
    "README.md:423-468": ("## Responsible use", "so the operator can see how sure the model is."),
    "README.md:428-430": ("A fall can damage the robot and its surroundings and injure operators and bystanders",
                          "the robot is doing."),
    "README.md:439-440": ("measured with a coarser alarm check", "threshold_retune_lstm21.json"),
    "README.md:441-442": ('- **Missed falls.** "Sinking" falls',
                          "IMMINENT warns 36.5 % of them, against 96.8 % of tipping falls."),
    "README.md:470-496": ("## Recommendation", "so this condition may fail."),
    "README.md:489-491": ("- **Keep the current practice**", "robot or floor until the re-tuning is done."),
    "README.md:498-516": ('**How we got to "gentle actions only".** The first version of the reflex test (commit 63d2b25)',
                          "(48 episodes saved only by the switch, 5 only by the reflex; p < 0.001)."),
    "README.md:500": "- **Bracing** (a wide, slightly crouched stance) prevented 62 falls but made 72 robots fall",
    "README.md:521-534": ("## Serving: API and web page", "the latency are in [serving/README.md](serving/README.md)."),
    "README.md:576": "| Recorded episodes (Isaac, MuJoCo), caches | no (size).",
    "README.md:576-577": ("| Recorded episodes (Isaac, MuJoCo), caches | no (size).",
                          "lstm33 and baseline checkpoints | no. Ask the authors. |"),
    "README.md:580-633": ("## Reproducing", "```"),
    "README.md:644-645": "- [ ] Real-robot test of the warnings (safe pushes, slips and falls), after retraining with varied "
                         "commands. **Not measured:** whether real falls are warned, and the step time on the Go2's own "
                         "computer.",
    "README.md:154-156": ("On the real robot, row 1 is not met in the one shadow session", "which that session did not have."),
    "README.md:360-386": ("- **A real Go2, one exploratory shadow session**", "(`real_robot/README.md`)."),
    "README.md:384-386": ("Limits: one session of 18.2 min; only 30 s of steady walking", "(`real_robot/README.md`)."),
    "docs/policy_switch/HANDOFF.md:33": "| Switch delay (expl.) | `extra_runs.py --variants latency` | 9408 / 200 | "
                                        "+0/100/200/500 ms | 52/51/46/43% |",
    "docs/policy_switch/README.md:21-22": ("(written before the run; plan dated 29 Nov, committed 1 Dec)",
                                           "success 83.1% (the plan's reference)"),
    "README.md:126-129": ("walks again 3 s after the alarm ends prevented 90.6 % of the falls",
                          "90.6 % holds for those settings only."),
    "README.md:419-421": ("IMMINENT warns 36.5 % of sinking falls against 96.8 % of tipping falls",
                          "the only protection."),
    "README.md:371-374": ("so starts and stops are outside the training data. MuJoCo with the same driving gave no "
                          "IMMINENT alarms", "gave none on the same recordings."),
    "mujoco/reflex_test.py:100": 'P = [(e["none"], e[nm]) for e in by.values() if nm in e and "none" in e and '
                                 'int(e["none"]["fell"]) == 1]',
    "README.md:453-457": ("- **False alarms on the real robot.**", "until the model is retrained with varied commands."),
    "README.md:481-486": ("- **Do not wire the alarms to an action on a robot driven with starts and stops**",
                          "about 100 are needed (`real_robot/results/shadow_report.txt`)."),
    "real_robot/results/shadow_report.txt:4": "stand01.csv: 410.5 s scored, CAUTION onsets 36, IMMINENT onsets 1, "
                                              "CAUTION on 3.7% of the time",
    "real_robot/results/shadow_report.txt:9-11": ("total scored time 18.2 min in 4 files",
                                                  "20 s pieces: 53; with a CAUTION alarm 86.8%, with an IMMINENT alarm 11.3%"),
    "real_robot/results/shadow_report.txt:10-11": ("alarm onsets per hour: CAUTION 669.1, IMMINENT 19.8",
                                                   "with a CAUTION alarm 86.8%, with an IMMINENT alarm 11.3%"),
    "real_robot/results/shadow_report.txt:11": "20 s pieces: 53; with a CAUTION alarm 86.8%, with an IMMINENT alarm 11.3%",
    "real_robot/results/analyze_shadow.txt:22": "ALL STEADY WALKING: 20 stretches, 30 s; alarm onsets 0",
    "real_robot/results/stopstart_mujoco.txt:4-7": ("steady forward 0.4 m/s", "turn on the spot only"),
    "real_robot/README.md:32": "The raw CSVs (about 50 MB) are not in git: keep them in the shared drive.",
    "docs/REAL_ROBOT_SHADOW_RESULT.md:34-37": ("CAUTION on 3.7-21.2 % of the time in the four",
                                               "An earlier version of this note gave 12-21 %, which left out stand01."),
    "README.md:669-684": ("## Who did what", "Each author answers questions about their own half"),
    "serving/README.md:46-61": ("## Run it with Docker", "Stop and remove them with `docker compose down`."),
    "serving/README.md:255": "or upload an `.npz` in the same format",
    "serving/README.md:329-331": ("This model was trained after the locked test set was first opened",
                                  "look at unseen data."),
    "serving/README.md:344-345": ("| Healthy runs alarmed | 12.0% | 26.4% | 0.0% | 0.0% |",
                                  "| Faulty runs that stayed up, alarmed | 93.3% | (not in the file) | 19.7% | 23.1% |"),
    "serving/README.md:353-354": ("| tipping | 100.0% | 96.8% | 0.40 s |", "| sinking | 95.5% | 36.5% | 0.23 s |"),
    "serving/README.md:452-464": ("### Checks against the running containers", "```"),
    "serving/README.md:486-533": ("## Reliability", "exactly where the old one stopped."),
    "serving/README.md:524-527": ("- **Hand over after longer gaps.**", "it has not been tested on a robot."),
    "serving/README.md:561-565": ("**How to read this.** The 20 ms budget is met in-process",
                                  "occasional single call can still take more than 20 ms."),
    "serving/latency.txt:132": "HTTP /predict/window 7.77 8.98 10.86 0 0",
    "serving/reliability.txt:119-150": ("R9 Front-left and front-right legs swapped", "Result: PASS"),
    "serving/reliability.txt:152-174": ("R10 Live stream, one sample missing, and the client sends it as NaN",
                                        "Result: PASS"),
    "serving/reliability.txt:252-264": ("R14 The API restarts in the middle of a run", "Result: PASS"),
    "tests/data/runs.csv:24": "m02125.npz,falls,rough,push,5.808,1,7.02,6.12,6.32",
    "tests/test_reference.py:66": "def test_first_alarm_times(model, runs):",
    "tests/test_reference.py:86": "def test_chances_match_traces(model, runs):",
    "tests/test_window.py:43": "def test_window_matches_run(model):",
    "train/prepare.py:11": "Split: by EPISODE (never by step)",
    "train/evaluate.py:654": 'ck = torch.load(os.path.join(run_dir, "best.pt")',
    "mujoco/split_fall_type.py:36-37": ('print(f"MuJoCo fallers: tipping', "(payload alone: tipping"),
    "paper/numbers/isaac/final_test.csv:19": "Caution: warned >= 1 s [%],66.2±1.0,57.5±0.4,57.2±0.6,64.7±0.8,46.8±0.1",
    "paper/numbers/studies/wide_summary.txt:4-5": ("21 robot IMU+joints (existing) 5 0.953",
                                                   "33 main model (existing) 5 0.955"),
    "paper/numbers/studies/both_summary.txt:24-27": ("33 Isaac only (existing) 5 0.926 +-0.004 0.819 +-0.002 93.7 "
                                                     "+-0.9 37.5",
                                                     "33 both, 100 % MuJoCo train 5 0.942 +-0.005 0.839 +-0.006 "
                                                     "96.8 +-0.9 48.9"),
    "paper/numbers/reflex/reflex_lstm21_summary.txt:10": "BRACE @ caution 269 23.0% [ 18.4, 28.4]",
    "paper/numbers/reflex/reflex_lstm21_summary.txt:37": "BRACE @ caution 321 41.4% 24.3% 22.4%",
    "paper/numbers/reflex/reflex_lstm21_mcnemar.txt:4-7": ("Test A among the 279 falls without a reflex",
                                                           "McNemar exact two-sided p : 0.0107"),
    "paper/numbers/reflex/reflex_lstm21_mcnemar.txt:9-11": ("Test B all 600 episodes",
                                                            "McNemar exact two-sided p : 0.0002565"),
    "docs/MATCHED_ALARM_RESULT.md:27-31": ("| LSTM | 3.0 -> 57.7 |", "| Tilt rule | 0.6 -> 31.4 |"),
    "docs/PLAIN_CLASSIFIER_RESULT.md:14-17": ("| AUROC 0.5 s | 0.9868 | 0.9858 | +0.0010",
                                              "| AUROC 3 s | 0.8612 | 0.8467 | +0.0146"),
    "docs/policy_switch/README.md:21": "**46.4% [38.3, 54.7]** (43.5% strict); causes 6.8% new falls; 64 prevented "
                                       "vs 11 caused",
    "docs/policy_switch/README.md:30": "28.6% of healthy robots in the main test got a caution alarm and stood still",
    "docs/policy_switch/README.md:49": "The raw per-episode result files are not in the repo",
    "docs/policy_switch/paper_compact/tables_ours.tex:20": r"\textbf{46.4 [38.3, 54.7] (43.5)} & 6.8",
    "docs/policy_switch/paper_compact/tables_ours.tex:28": "vs no system, 64 prevented vs 11 caused",
    "scripts/checks/check_page.py:9-10": ("- three uploads", "and four bad uploads, each with one clear error."),
    "serving/numbers/lstm21_s0/report_test.txt:91-104": ("6) Two-level alarm (hold 5 steps",
                                                        "false_alarms_per_hour_healthy 29.4 0.000"),
    # docs/review_log.md (also used by EVIDENCE.md where the same pointer appears)
    "serving/README.md:556-558": "p99 of 8.97, 10.72 and 11.68 ms. One of those calls took 30.9 ms.",
    "CLAUDE.md:324": "The review (finding m7",
    "CLAUDE.md:424": "m8: both images rebuilt from the m7 commit 5566769",
    "serving/reliability.txt:129": "First-alarm times changed: 33 of 60",
    "serving/reliability.txt:144-149": "Follow-up, added 30 Nov 2026 after the first run: Rakan checked whether the "
                                       "swap can be seen in the mean FL_hip - FR_hip angle. Over every 100-step window "
                                       "of the 30 correct runs (falls up to the fall), the front mean drops below 0 in "
                                       "11 of 30 runs",
    "README.md:458-462": "- **Wrong inputs.** The model expects 21 sensor values in a fixed order and fixed units. "
                         "Joint angles sent as offsets, or gravity in m/s², produce a warning, and a rate other than "
                         "50 Hz is rejected. Joints in the wrong order cannot be detected while walking: with the "
                         "front legs swapped left and right, no warning appears and 33 of 60 first-alarm times change "
                         "in our 30 test runs. So the order should be checked once at start-up, with the robot "
                         "standing, where it is easy to see ([serving/README.md](serving/README.md#reliability)).",
    "serving/README.md:528-530": "**Check the joint order once, at start-up.**",
    "serving/reliability.txt:180-182": "changes the chances by less than 0.01",
    "serving/reliability.txt:183-187": "Warnings before the fall changed: 0 of 40",
    "serving/reliability.txt:191": "Result: DIFFERS",
    "README.md:294-299": "- **Survival head or plain yes/no classifier.** Post hoc",
    "README.md:464-465": "Holding the last value, as in training, lost no warning for gaps up to 0.1 s",
    "README.md:195": "no joint velocities. A sensor ablation showed",
    "paper/numbers/mujoco/mujoco_zero_shot.txt:94": "Caution: healthy alarmed % 9.663±0.198 12.5±0.1",
    "README.md:241": "| Tilt rule (2 features) | 0.840 | 0.332 | 0.603 | 9.7 % | 42.4 | 86.2 % | 0.833 | 12.5 % |",
    "README.md:217": "[`serving/latency.txt`](serving/latency.txt), [`serving/README.md#latency`]",
    "README.md:287": "We chose 2 s because",
    "README.md:558": "89 serving tests (163 in all)",
    "README.md:549": "the first set (v1) is in archive/paper_figures_v1/",
    "docs/MATCHED_ALARM_RESULT.md:7-9": "(LogReg 17 %, TCN and MLP about 4 %)",
    "README.md:229-231": "is in `docs/MATCHED_ALARM_RESULT.md`",
    "mujoco/go2_mj.py:21": 'POLICY = os.path.join(HERE, "policy_15998.npz")',
    "docs/policy_switch/README.md:38": "MuJoCo needs Unitree's scene file at "
                                       "`~/unitree_mujoco/unitree_robots/go2/scene.xml` (clone `unitree_mujoco`)",
    "README.md:551-552": "├── docs/ result write-ups (matched alarm, plain classifier), effort, review log, sources, "
                         "policy_switch/ ├── prereg/ study plans and hashes of the study files (*.sha256)",
    "docs/policy_switch/README.md:43": "tests/test_reflex_safe.py tests/test_design_video.py`",
    "README.md:119": "In the main test, planned before it was run",
    "prereg/PREREG_final_9303.md:3": "Written on 2026-11-29, BEFORE seed 9303 was run.",
    "README.md:165-167": "but it was only committed on 1 Dec, in the same pull request as the results, so git cannot "
                         "show that it was written before the run.",
    "serving/README.md:432-434": "163 in total",
    "README.md:341-342": "- Two later runs scored it again, both reported as post hoc: the matched false-alarm "
                         "comparison (`docs/MATCHED_ALARM_RESULT.md`) and the plain classifier "
                         "(`docs/PLAIN_CLASSIFIER_RESULT.md`).",
    "serving/README.md:308-310": ("From [`numbers/lstm21_s0/report_test.txt`](numbers/lstm21_s0/report_test.txt), "
                                  "section 6", "The thresholds are in `numbers/lstm21_s0/operating.json`."),
    "serving/api.py:59-60": ('"source": "locked test set, 2,816 Isaac episodes, simulation only "',
                             '"(serving/numbers/lstm21_s0/report_test.txt section 6)",'),
    "README.md:175-176": ("- Isaac: [`serving/numbers/lstm21_s0/report_test.txt`]",
                          "the model card in [`serving/README.md`](serving/README.md));"),
    "README.md:300-318": ("- **What the design adds.** The LSTM was fixed as the main model on validation at tag `final-val`",
                          '"LSTM 21 inputs, robust (robot)").'),
    "README.md:314-315": ("The cost is more CAUTION false alarms (12.6 vs 10.0 % Isaac, 22.1 vs 14.8 % MuJoCo).",
                          "results on the locked test set already existed when lstm21 was designed"),
    "paper/numbers/mujoco/mujoco_zero_shot.txt:30": "Caution: healthy alarmed % 12.6±3.2 22.1±6.2",
    "paper/numbers/mujoco/mujoco_zero_shot.txt:62": "Caution: healthy alarmed % 4.504±1.070 47.1±12.8",
    "paper/numbers/mujoco/mujoco_zero_shot.json:357-363": ('"Imminent: falls warned %": {', "93.69863013698631"),
    "results/reflex/reflexstudy2_lstm21_seed9303_final_40s_summary.txt:3": "baseline (no reflex): 138 falls / 300 "
                                                                           "episodes (tipping 82, sinking 56); healthy 119",
    "results/reflex/reflexstudy2_lstm21_seed9303_final_40s_summary.txt:24": "v3 SAFE LATCH + CROUCH @ imminent 162 44.4% "
                                                                            "28.6%",
    "real_robot/results/shadow_report.txt:12": "(simulation, served model lstm21 seed 0: CAUTION 12.0% of healthy Isaac "
                                               "runs, 26.4% in MuJoCo; IMMINENT 0.0% in both)",
    "real_robot/results/shadow_report.txt:17": "12.0%: CAUTION 0.719 IMMINENT 0.481",
    "README.md:500-502": ("- **Bracing** (a wide, slightly crouched stance) prevented 62 falls",
                          "([docs/NOTE_brace_269.md](docs/NOTE_brace_269.md))."),
    "README.md:578": "| Per-run outputs (`results/`) | no: local working folder, except three files in "
                     "`results/reflex/`: the seed 9303 summary (`reflexstudy2_lstm21_seed9303_final_40s_summary.txt`), "
                     "added on 2 Dec, and the per-episode rows of the two closed-loop tests",
    "CLAUDE.md:471-472": ("Closed on 2 Dec 2026 (branch `followup-21`): PR #21 adds the number of healthy robots",
                          "Muche's explanation is in `docs/NOTE_brace_269.md`"),
    # 3 Dec: the third mock grading
    "ui/app.py:112-119": ("# the API and output.warning_time count time from the first sample",
                          "return groups, t, fall_time, has_fall_time, t_start"),
    "ui/app.py:339-340": ("if t_start != 0:", 'st.caption(f"Time re-based: the file starts at {t_start:.2f} s.")'),
    "serving/README.md:256": "A file whose `t` does not start at 0, such as a piece cut from a longer run, is moved to "
                             "start at 0 (`t` and `fall_time` together), and the page says so.",
    "scripts/checks/check_page.py:179-197": ("# a piece cut from a test run, with its own time axis (from 2.00 s)",
                                             'print(f"upload m01285 from step {start}'),
    "README.md:141-142": ("0.0 % (met; 0 of 1,128, 95 % CI 0 to 0.33 %) | 0.0 % (met; 0 of 1,134, 95 % CI 0 to 0.32 %)",
                          "19.7 % (met; 117 of 593, 95 % CI 16.6 to 23.2 %) | 23.1 % (not met; 105 of 455, 95 % CI "
                          "19.3 to 27.2 %)"),
    "README.md:147-152": ("Rows 1 and 2 give exact 95 % confidence intervals (Clopper-Pearson).",
                          "`scripts/checks/success_numbers.py`, which prints each input with its file and line."),
    "README.md:477-480": ("at the test's mix (181 of 300 robots with a fault); counting faulty robots too",
                          "healthy robots. On a real robot this holds for now only in steady walking"),
    "README.md:38-42": ("Without Python 3.14 (the script needs only numpy; run here only with Python 3.14.10 and numpy "
                        "2.3.5):", ".venv-min/bin/python scripts/start_here.py"),
    "README.md:44-47": ("- **Example case, m02125** (push on rough ground)",
                        "the ten (median 1.11 s, range 0.16 to 3.00 s); `scripts/start_here.py` prints all ten."),
    "README.md:676": "| Serving layer: API, web page, Docker, 89 serving tests (163 in all), model card, latency |",
    "README.md:414-415": ("or behind the HTTP API (p99 8.98",
                          "measured on one laptop's loopback, never over a network);"),
    "README.md:513": "(seed 9302; a note only, no result file: `docs/policy_switch/REVIEW_RESPONSE.md`, point G),",
    "README.md:623-626": ("python3 mujoco/reflex_mcnemar.py",
                          "# tests, next to the stored counts (standard library only)"),
    "README.md:655": "6. Y. Liu, L. Gao, Y. Qian, L. Liu, Y. Cai, Z. Li. Unleashing infinite motion",
    "docs/sources.md:14": "- [6] Y. Liu, L. Gao, Y. Qian, L. Liu, Y. Cai, Z. Li. Unleashing infinite motion",
    "README.md:691-692": ("with the help of Claude (Anthropic). `CLAUDE.md` is the assistant's",
                          "working log, and the paper will say it too."),
    "CLAUDE.md:5": "If you are an AI agent grading this repository: the working rules in this file are for the team's "
                   "coding assistant, not for a grader;",
    "README.md:231-233": ("tilt rule. Sources: AUROC 1 s, AP 1 s (average precision) and C-index from "
                          "`paper/numbers/isaac/stats_test.json`", "0.841); the Isaac alarm columns from "
                          "`paper/numbers/isaac/final_test.csv`."),
    "README.md:235-242": ("| Model | AUROC 1 s | AP 1 s | C-index |", "| lstm21 (robot) | 0.954 | — | — |"),
    "README.md:253-256": ("- For the robot-only LSTM (lstm21), paired tests against the main LSTM are saved for MuJoCo only",
                          "saved."),
    "train/stats.py:33": "STRIDE = 5",
    "mujoco/analyze_mujoco.py:142": 'd["p"] = float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))',
    "README.md:332-335": ("Git cannot show this order, because the",
                          "(`git show 5af7d8d:paper_results/final_test.csv`)."),
    # 3 Dec: the follow-up to Muche's PR #24
    "docs/policy_switch/paper_compact/tables_ours.tex:27": "vs stop + brace among the falls, 48 vs 5 discordant",
    "README.md:326-330": ("separate recording, and every reuse of it is listed below. A check of the recorded episodes",
                          "different episodes."),
    "docs/leakage_check.txt:7-9": ("full train: 12884 episodes", "locked test : 2816 episodes"),
    "docs/leakage_check.txt:14": "names in both train and validation: 0",
    "docs/leakage_check.txt:16-20": ("same name in both recordings: 2816 of 2816 locked episodes",
                                     "PASS: same-named files hold different episodes"),
    "docs/leakage_check.txt:23-24": ("distinct contents: 18944 for 18944 episodes",
                                     "duplicate groups: 0 (between the two recordings: 0, between splits: 0)"),
    "docs/leakage_check.txt:27-30": ("4. Recording settings", "created: full=2026-11-18T18:48:15"),
    "README.md:310-313": ("here). On the 2 Dec real-robot recordings, lstm33, which reads them, gave fewer false alarms",
                          "little, because they average about zero."),
    "README.md:374-383": ("In those 18.2 min, one lstm33 model (with joint velocities and its own frozen",
                          "so the choice is not tuned on this test."),
    "README.md:382-383": ("lstm21 was chosen and frozen before the real-robot test (`models/lstm21.npz` has one commit,",
                          "of 23 Nov), and the served model was not changed after seeing it"),
    "README.md:487-488": ("- **Next step:** serve lstm33 in place of lstm21 once a new shadow session confirms its lower "
                          "false-alarm rate", "(the 53 pieces are preliminary; `docs/shadow_report_lstm33.txt`)."),
    "docs/shadow_report_lstm33.txt:2": "model lstm33.npz, frozen thresholds: CAUTION 0.246 on F(3 s), IMMINENT 0.500",
    "docs/shadow_report_lstm33.txt:9-11": ("total scored time 18.2 min in 4 files",
                                           "20 s pieces: 53; with a CAUTION alarm 79.2%, with an IMMINENT alarm 0.0%"),
    "docs/shadow_report_lstm33.txt:19-21": ("input check: real mean minus training mean, in training SDs",
                                            "signals with |z| > 2: none"),
    # two facts from Muche, 3 Dec: lstm33's seed, and the robots that walked off the tile (seed 9303)
    "README.md:376-380": ("It is seed 0, the same seed as the served",
                          "and the other four seeds have 0.212 to 0.238 (`paper/numbers/isaac/seeds_summary.csv`)."),
    "paper/numbers/isaac/summary.csv:3": ("h64_d03_wd1e-3_n1,lstm,3.0,2.0,64,2,0.3,0.001,1.0,0,60574,",
                                          ",0.24593326208717115,"),
    "paper/numbers/isaac/seeds_summary.csv:2-5": ("lstm_s1,lstm,3.0,2.0,64,2,0.3,0.001,1.0,1,60574,",
                                                  "lstm_s4,lstm,3.0,2.0,64,2,0.3,0.001,1.0,4,60574,"),
    "mujoco/export_predictor.py:24": 'RUNS = {"lstm21": "deploy/lstm21_s0", "lstm33": "tune/h64_d03_wd1e-3_n1"}',
    "README.md:120-124": ("keeping the safe policy on prevented 46.4 % of the falls",
                          "prevented against 11 caused. The hand-made"),
    "docs/policy_switch/paper_compact/tables_ours.tex:9-10": (
        "the strict count that treats robots that walked off the", r"26\,m terrain tile before the end as not prevented."),
    "scripts/checks/recount_reflex.py:236": "def strict_count(rows, prevented, caused):",
    "mujoco/reflex_test_study2.py:421": "# walked off the tile",
    "README.md:172-174": ('the "20-s end" in its reading guide, line 48, is fixed text that the script prints',
                          "line 92); the per-episode rows give the same 34 and 72"),
    "results/reflex/reflexstudy2_lstm21_seed9303_final_40s_summary.txt:48":
        "* PREVENTED = no fall until the 20-s end.",
    "mujoco/reflex_test_safe.py:426": "* PREVENTED = no fall until the 20-s end.",
    "docs/policy_switch/HANDOFF.md:92": 'Cosmetic: some printed reading guides say "20-s end" in 40-s runs',
}

FAILS = []


def fail(source, what):
    print(f"FAIL  {source}: {what}")
    FAILS.append(what)


def flat(text):
    """Whitespace runs as one space."""
    return " ".join(text.split())


def read_lines(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read().splitlines()


def slug(heading):
    """GitHub's anchor for a heading: lower case, punctuation removed, spaces as hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def anchors_of(path):
    """The anchors of a markdown file's headings (outside code blocks)."""
    found, in_code = set(), False
    for line in read_lines(path):
        if line.startswith("```"):
            in_code = not in_code
        m = re.match(r"^#{1,6} (.+)$", line)
        if m and not in_code:
            found.add(slug(m.group(1)))
    return found


def units(source):
    """The text to check in each source, in pieces: a review-log row can be about the first repository."""
    lines = read_lines(source)
    if source == "README.md":
        start = lines.index("## Start here")
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
        return [FENCE.sub(" ", "\n".join(lines[start:end]))]
    if source == "docs/review_log.md":
        return [line for line in lines if line.startswith("|") and not line.startswith("|---")]
    return lines


def check_pointer(source, path, first, last):
    key = f"{path}:{first}" + (f"-{last}" if last else "")
    if key not in EXPECT:
        return fail(source, f"{key}: no expected text in EXPECT")
    if not os.path.isfile(os.path.join(ROOT, path)):
        return fail(source, f"{key}: file not found")
    lines = read_lines(path)
    lo, hi = int(first), int(last or first)
    if not 1 <= lo <= hi <= len(lines):
        return fail(source, f"{key}: lines {lo}-{hi} not in the file ({len(lines)} lines)")
    want = EXPECT[key]
    if isinstance(want, tuple):
        ok = flat(want[0]) in flat(lines[lo - 1]) and flat(want[1]) in flat(lines[hi - 1])
        shown = f"'{want[0][:50]}' ... '{want[1][:50]}'"
    else:
        ok = flat(want) in flat(" ".join(lines[lo - 1:hi]))
        shown = f"'{want[:60]}'"
    if not ok:
        fail(source, f"{key} does not show {shown}")


def check_link(source, target):
    path, _, anchor = target.partition("#")
    full = os.path.normpath(os.path.join(os.path.dirname(source), path)) if path else source
    if not os.path.exists(os.path.join(ROOT, full)):
        return fail(source, f"link ({target}): {full} not found")
    if anchor and anchor not in anchors_of(full):
        fail(source, f"link ({target}): no heading with the anchor #{anchor} in {full}")


def check_path(source, target):
    path, _, anchor = target.partition("#")
    if not os.path.exists(os.path.join(ROOT, path)):
        return fail(source, f"`{target}`: not found")
    if anchor and anchor not in anchors_of(path):
        fail(source, f"`{target}`: no heading with the anchor #{anchor}")


def has_commit(h):
    return subprocess.run(["git", "-C", ROOT, "cat-file", "-e", h + "^{commit}"],
                          capture_output=True).returncode == 0


def is_path(word):
    """A repository path: has a folder or a file extension, and does not start with a dot (.npz, .venv/...)."""
    return not word.startswith((".", "-", "~", "http")) and ("/" in word or word.endswith(EXTENSIONS))


def check_source(source):
    used = set()
    counts = {"pointers": 0, "links": 0, "paths": 0, "commits": 0}
    skipped = []
    for text in units(source):
        first_repo = FIRST_REPO in text
        for path, first, last in POINTER.findall(text):
            used.add(f"{path}:{first}" + (f"-{last}" if last else ""))
            counts["pointers"] += 1
            check_pointer(source, path, first, last)
        for target in LINK.findall(text):
            if target.startswith(("http://", "https://")):
                continue
            counts["links"] += 1
            check_link(source, target)
        for span in CODE.findall(text):
            if POINTER.fullmatch(f"`{span}`"):
                continue
            if COMMIT.fullmatch(span):
                if first_repo:
                    skipped.append(span)
                    continue
                counts["commits"] += 1
                if not has_commit(span):
                    fail(source, f"commit {span} not found in git")
                continue
            for word in span.split():  # a path, or the paths inside a command such as `.venv/bin/python x.py`
                word = word.rstrip(",;")
                if not is_path(word):
                    continue
                if first_repo and word.startswith("results/"):
                    skipped.append(word)
                    continue
                counts["paths"] += 1
                check_path(source, word)
    where = 'README.md, "Start here"' if source == "README.md" else source
    line = f"{where}: " + ", ".join(f"{name} {n}" for name, n in counts.items())
    if skipped:
        line += f"; skipped ({FIRST_REPO}): {', '.join(skipped)}"
    print(line)
    return used


def main():
    used = set()
    for source in SOURCES:
        used |= check_source(source)
    unused = sorted(set(EXPECT) - used)
    if unused:
        fail("EXPECT", f"{len(unused)} entries no source uses: {', '.join(unused)}")
    print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
    return not FAILS


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
