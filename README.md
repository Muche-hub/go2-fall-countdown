# go2-fall-countdown

Predicting how long until a Unitree Go2 falls (3.0 s -> 0.1 s countdown)
from onboard sensors, using discrete-time survival labels
(30 boxes x 0.1 s, a danger rate per box).

Models: LSTM (main) and logistic regression on window summaries (baseline).

## Folders
- `isaac/`  data recording in Isaac Lab (walking policy checkpoint 15998)
  - `record_countdown.py` recorder (v3), `run_batches.sh` runs each batch as a fresh start
- `tools/`  labels (`labels.py`, `build_labels.py`) and data checks
- `from_old/`  reference copies of configs from the earlier fall-prediction project

## Data (not in this repo)
- training set: seed 2001, 63 batches x 256 = 16,128 episodes
- locked test set: seed 3001, 11 batches x 256 = 2,816 episodes (used once, at the end)

Causes: hand-like push (0.3-3.0 s), slip, one weak motor, control delay, payload;
alone and in mixes of 2, 3 and all 5. Terrains: flat, rough, slopes up/down, stairs up/down (8 cm).
Fall = roll or pitch > 46 deg, or trunk touching the ground.
