# Go2 Fall Countdown

**A continuous fall countdown for the Unitree Go2 quadruped: every 20 ms, the chance of a fall within the next 0.1 … 3.0 s, from the robot's own body sensors.**

<p align="center">
  <img src="paper/figures/v2/fig15_method_overview.png" width="900" alt="Method overview">
</p>

Instead of a single "about to fall: yes / no" classifier with one fixed warning window, the model predicts a
**discrete-time survival curve**: one hazard per 0.1 s box over the next 3 s. From that curve we build a
**two-level alarm** (CAUTION: fall within 3 s likely; IMMINENT: fall within 1 s likely) and test whether an
**alarm-triggered reflex** can actually prevent falls.

## Highlights

| | Result |
|---|---|
| Ranking quality (locked Isaac test, 2,816 episodes, 5 seeds) | AUROC **0.955** (fall within 1 s), **0.861** (within 3 s), C-index **0.791** |
| Alarm | CAUTION warns **99.9 %** of falls (median ≈ 1.5 s ahead); IMMINENT warns **93.2 %** (median ≈ 0.4 s ahead) |
| Calibration | ECE at 3 s = **0.014** (predicted probabilities are honest) |
| Baselines | LSTM = TCN = robot-only LSTM; all three beat MLP, logistic regression and a tilt rule (p < 0.01) |
| Sim-to-sim, zero-shot (MuJoCo, 2,879 episodes, nothing retrained or re-tuned) | AUROC 0.955 → **0.940** (1 s); the MLP drops 0.936 → 0.873 |
| Sensors | 21 signals any Go2 has (IMU + joint angles) are enough; 64 signals add nothing |
| Speed | **≈ 3 ms** per prediction on a laptop CPU (1 thread), 20 ms budget |
| Closed loop | stop-at-CAUTION + brace-at-IMMINENT reflex prevents **19 %** of falls and delays another 36 % (≈ 60 % of a perfect-warning oracle; McNemar p = 0.011 vs stop only) |
| Known limit | "sinking" falls (legs give way, trunk drops) are hard: IMMINENT catches ≈ 38 % in MuJoCo (49 % after training on both simulators) vs ≈ 96 % of tipping falls |

<p align="center">
  <img src="paper/figures/v2/fig18_sim2sim_summary.png" width="900" alt="Isaac vs MuJoCo">
</p>

## How it works

1. **Data (Isaac Lab).** A frozen RL walking policy (checkpoint 15998) walks on 6 terrains (flat, rough, slopes ±14°,
   stairs up/down 8 cm). In fault episodes, one or more of 5 causes start after 4–6 s: a hand-like push (30–140 N),
   slip (friction → 0.08…0.01), one weak or dead knee/thigh motor, a 40–120 ms control delay, or an 8–14 kg payload,
   alone or in mixes of 2, 3 or all 5; 80 % gradual, 20 % sudden. 40 % of episodes are healthy. A healthy robot
   never falls. Fall = roll or pitch > 46°, or trunk on the ground. 16,128 training/validation episodes
   (seed 2001) and a **locked test set** of 2,816 episodes (seed 3001, opened once).
2. **Labels.** For every 20-ms step: 30 boxes of 0.1 s, `1` = falls in this box, `0` = watched, no fall,
   `skip` = unknown (after the fall or after the recording ends: censoring).
3. **Model.** 2-layer LSTM (64 units, ≈ 60 k weights) reads the last 2 s (100 steps × 33 signals) and outputs
   30 hazards; trained with masked binary cross-entropy (= the survival log-likelihood), dropout 0.3,
   weight decay 1e-3 and sensor-noise augmentation. `P(fall within k boxes) = 1 − ∏(1 − h_j)`.
4. **Alarm.** CAUTION threshold = max-F1 on validation; IMMINENT threshold = most falls caught with ≤ 2 % healthy
   and ≤ 20 % faulty-survivor alarms on validation; on after 0.1 s, off below 0.7 × threshold.
5. **Evaluation.** Locked test, 5 seeds, episode-level bootstrap 95 % CIs, paired significance tests; then the
   same frozen models in a **second physics engine (MuJoCo)**; then a closed-loop reflex test.

## Repository layout

```
go2-fall-countdown/
├── README.md
├── requirements.txt
├── isaac/                  1. record the data in Isaac Lab
├── tools/                  2. survival labels, data checks, collect_paper.py
├── train/                  3. data cache, models, training, scoring, statistics, tables, figures
│   └── experiments/           experiment scripts (tuning, baselines, ablation, leave-one-out, locked test, ...)
├── mujoco/                 4. second simulator: zero-shot test, demos, warning time, speed, reflex, figures 15-18
│   └── dev/                   diagnostics used while porting to MuJoCo
├── paper/                  everything the paper uses
│   ├── figures/
│   │   ├── v2/                current figures and LaTeX table
│   │   └── v1/                first figure set (kept for reference)
│   └── numbers/               result summaries
│       ├── isaac/
│       ├── mujoco/
│       ├── studies/
│       └── reflex/
└── archive/
    └── old_project/           reference copies from the earlier fall-prediction project
```

Every folder has its own README listing its files. **Looking for a number from the paper?** It is in
`paper/numbers/` (see `paper/README.md` for which file holds what).

Data, model checkpoints, caches, per-run outputs (`results/`) and videos stay local and are not in this repository.

## Reproducing

Requirements: Ubuntu, an NVIDIA GPU, [Isaac Lab](https://github.com/isaac-sim/IsaacLab) with
[unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (recording and training), and a separate
Python with the packages in `requirements.txt` (MuJoCo part; tested with MuJoCo 3.9.0, NumPy 1.26). Paths assume
the project lives in `~/go2_fall_countdown`; `PY=~/isaaclab/IsaacLab/isaaclab.sh`; the walking-policy checkpoint
is found through `GO2_POLICY_CKPT` / `GO2_POLICY_PT` (defaults under `~/unitree_rl_lab/logs/`).

```bash
# 1. record (Isaac Lab): training set and locked test set
bash isaac/run_batches.sh data/full   2001 63
bash isaac/run_batches.sh data/locked 3001 11

# 2. labels and cache
$PY -p tools/build_labels.py data/full
$PY -p tools/build_labels.py data/full --horizon 5
$PY -p train/prepare.py --data data/full --labels full_labels,full_labels_5s --out data/full_cache

# 3. train and compare (each script trains, then scores on validation; locked set untouched)
bash train/experiments/sweep.sh             # LSTM tuning (validation only)
bash train/experiments/stage2.sh            # window length, seeds 1-4, sensor-noise robustness
bash train/experiments/baselines.sh         # TCN, MLP, tilt rule
bash train/experiments/fair.sh              # equal-footing comparison, robot-only 21-signal model
bash train/experiments/overnight.sh         # sensor ablation, leave-one-out, realistic sensor corruption

# 4. the one-time locked test, statistics and figures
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
- [ ] Real-robot test (shadow mode first, then safe pushes, slips and falls)
- [ ] Final locked-test run of the newest models, paper

## Authors

- **Muche Abere Workie**, American University of Beirut
- **Rakan Bou Hatoum Hamadeh**, American University of Beirut

Parts of the code and analysis were developed with the help of Claude (Anthropic); this is disclosed in the paper.
