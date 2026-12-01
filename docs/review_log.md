# Review log

The checks Rakan ran on the repository, and what came of them. Paths are from the repository root. A `file:line`
pointer is to the current file; a commit hash is the change itself (`git show <hash>`).

Status:
- **fixed**: changed in the repository;
- **open**: not changed yet;
- **documented limit**: cannot be fixed in the serving layer; the limit and the advice for a client are written down.

| Date | What was checked | What was found | Where it was fixed | Status |
|---|---|---|---|---|
| 17 Nov | The tilt-rule baseline in the first repository (Muche-hub/go2-fall-prediction, not this one): the share of healthy runs alarmed | 12.1 % of healthy runs were alarmed (305 of 2519, 86 % of them in the first 0.1 s): the smoothing over 5 steps ran across the boundary between one run and the next | In the first repository, not this one: commit `2eb870e`, `results/v5_nov15/TILT_CORRECTION.txt`. After the fix, 1.9 % (47 of 2519) | fixed |
| 23 Nov | The HTTP latency in `serving/README.md`, against three shorter probes of 500 timed calls each | The text said the p99 was under 10 ms; the probes gave a p99 of 8.97, 10.72 and 11.68 ms, and one call took 30.9 ms | `5566769`: `serving/README.md:536-538` gives the probes and `serving/README.md:542-543` the spread (median about 7.5 to 7.8 ms, p99 about 9 to 12 ms, an occasional single call over 20 ms); `CLAUDE.md:319` | fixed |
| 23 Nov | Whether the Docker images were built from the committed code | No record showed that both images were built from the last commit | `c56334c`: `CLAUDE.md:419`. Both images rebuilt from `5566769`, every file in them byte-identical to that commit (md5), and every container check and pytest rerun | fixed |
| 30 Nov | Reliability record, R9 follow-up: can a left-right swap of the front legs be detected while walking? | The swap gives no warning and changes 33 of 60 first-alarm times (`serving/reliability.txt:129`). A sign test on the front hips would also warn on correct data: their mean drops below 0 in 11 of 30 correct runs (`serving/reliability.txt:144-149`) | Not detectable while walking. The advice to check the joint order once at start-up, with the robot standing, is in `README.md:276-280` and `serving/README.md:508-510`. Record: `fd3bda3`, `79213eb` | documented limit |
| 30 Nov | Reliability record, R11: one missing sample, with the last value held | Expected a chance change under 0.01; the largest change was 0.16142 (`serving/reliability.txt:180-182`). Step by step, the CAUTION state differed at 1 to 8 steps in 3 of 20 placements. First-alarm times changed: 0. Warnings before the fall changed: 0 of 40 (`serving/reliability.txt:183-187`) | Recorded as DIFFERS (`serving/reliability.txt:191`; `fd3bda3`, `79213eb`). Holding the last value is advised only for gaps up to 0.1 s (`README.md:282-283`) | documented limit |
| 30 Nov | README, "Which model is which", the lstm21 row | The row said "21 signals a real Go2 provides: no joint velocities", but the Go2's low-level state also reports joint velocities | `20ecc3d`: `README.md:99` now gives the reason from the sensor ablation | fixed |
| 30 Nov | README, baselines table, the tilt rule's MuJoCo healthy-alarmed cell | The cell showed "—", while the result file has 12.5 % (`paper/numbers/mujoco/mujoco_zero_shot.txt:94`) | `20ecc3d`: `README.md:141` | fixed |
| 30 Nov | README, Highlights, Speed row | The row cited only `serving/latency.txt` for a p99 of 9 – 12 ms; the shorter probes are in `serving/README.md#latency` | `20ecc3d`: `README.md:119` cites both | fixed |
| 30 Nov | README, Model selection, window length | A TODO stood where the reason for choosing 2 s should be | `20ecc3d`: `README.md:184` | fixed |
| 30 Nov | README, Repository layout, test count | The layout said 85 tests; after PR #2 there were 89 | `20ecc3d`: `README.md:353` | fixed |
| 30 Nov | `paper/figures/` | The folder held both the current figure set (v2) and the first one (v1) | `d2ba0ff` moved v1 to `archive/paper_figures_v1/`; `README.md:347` | fixed |
| 30 Nov | Baselines at the same false-alarm rate | Each model used its own threshold, so the share of healthy runs alarmed ranged from about 4 % (TCN, MLP) to 17 % (logistic regression) (`docs/MATCHED_ALARM_RESULT.md:7-9`), and the README listed this comparison as not run | Plan `58919e0` (`prereg/PREREG_matched_alarm.md`), results `f02870b` (`docs/MATCHED_ALARM_RESULT.md`), README `794ca97` (`README.md:131-133`) | fixed |
| 30 Nov | The survival head against a plain yes/no classifier | No run compared the two | Plan `47cb0b5` (`prereg/PREREG_plain_classifier.md`), result `dfaf1fc` (`docs/PLAIN_CLASSIFIER_RESULT.md`), README `29d9fd6` (`README.md:191-196`) | fixed |
| 30 Nov | Whether a fresh MuJoCo episode can be recorded from the repository | The numpy walking policy that `mujoco/go2_mj.py` loads was not committed | `209fedb` adds `mujoco/policy_15998.npz`, loaded at `mujoco/go2_mj.py:21`; the scene file comes from Unitree's `unitree_mujoco` (`docs/policy_switch/README.md:38`) | fixed |
| 30 Nov | A record of the effort | No record of machine or human hours | `c231f2f`: `docs/EFFORT.md` | fixed |
| 1 Dec | README, Repository layout | The tree does not list `docs/` or `prereg/` | Not changed: `README.md:336-358` | open |
| 1 Dec | The test command of the policy-switch study | It leaves out `tests/test_design_video.py` (7 tests) | Not changed: `docs/policy_switch/README.md:43` | open |
| 1 Dec | The README's "planned before it was run" for the policy-switch main test (`README.md:56`) | The plan says it was written on 29 Nov, before the run (`prereg/PREREG_final_9303.md:3`), but it was committed on 1 Dec (`5148f59`) in the same pull request as the results (`209fedb`, PR #4), so git cannot show the order | `e38d0d0`: `README.md:80-82` says so | fixed |
| 1 Dec | The test count in `serving/README.md` after the plain-classifier study was added | It said 162 in total; pytest collects 163 (89 serving, 73 policy-switch, 1 plain-classifier) | `bce2d46`: `serving/README.md:420-422` | fixed |
| 1 Dec | README, "Locked test set": "No further scoring on the locked set is planned" | Two later runs scored the locked set again, both reported as post hoc: the matched false-alarm comparison (`f02870b`) and the plain classifier (`dfaf1fc`) | `b74a15b`: `README.md:212-213` names both runs | fixed |
