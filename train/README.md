# train/ — data cache, models, training and evaluation

**Core code**

| File | What it does |
|---|---|
| `prepare.py` | packs all episodes into one fast cache and makes the train / validation split (by episode, stratified by cause group and terrain) |
| `data.py` | loads the cache, picks sensor groups, standardises, adds training noise and realistic corruption |
| `models.py` | LSTM (main), TCN, MLP, logistic regression, tilt rule |
| `loss.py` | masked binary cross-entropy = discrete-time survival likelihood |
| `train.py` | trains one model and scores it on validation; chooses the alarm thresholds |
| `evaluate.py` | scoring: AUROC, AP, C-index, calibration, two-level alarm, lead times, by cause / terrain |
| `stats.py` | bootstrap confidence intervals and paired significance tests over seeds and models |
| `interpret.py`, `mismatch.py` | sensor-group importance; train/test noise mismatch |
| `summarize.py`, `final_table.py`, `extras_table.py`, `deploy_table.py` | result tables |
| `make_figures.py`, `make_figures_v2.py` | paper figures (v1, v2) |
| `prepare_wide.py`, `train_wide.py`, `check_wide.py`, `summarize_wide.py` | 33 vs 64 sensor-signal study |
| `build_both.py`, `train_both.py`, `summarize_both.py` | training on Isaac + MuJoCo |

**experiments/** (run from the project folder; each one is safe to restart)

| Script | What it runs |
|---|---|
| `sweep.sh` | LSTM tuning on validation (selection rule fixed in advance: lowest validation log-loss) |
| `stage2.sh` | rest of the tuning grid, window length (0.5–4 s), seeds 1–4, sensor-noise robustness, 5-s labels |
| `baselines.sh`, `fair.sh` | TCN, MLP, tilt rule; equal-footing comparison; the robot-only 21-signal model |
| `overnight.sh` | sensor ablation, leave-one-out, realistic sensor corruption |
| `rescore.sh` | re-scores the final runs on validation with the two-level alarm scoring (no retraining) |
| `locked_test.sh` | the one-time locked-test run (tags the code `final-val` first) |
| `overnight_wide.sh` | 33 vs 45 / 49 / 64 / 68 signals |
| `run_both.sh` | training on both simulators, held-out MuJoCo half |
