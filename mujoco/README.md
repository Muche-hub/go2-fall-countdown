# mujoco/ — second simulator, demos and extra studies

All of this uses **frozen** models and thresholds (trained and chosen on Isaac only), except `train/*_both.*`.

**Simulator and data**

| File | What it does |
|---|---|
| `go2_mj.py` | the Go2 in MuJoCo: the same walking policy, actuator model, sensors, terrains and fault causes as in Isaac |
| `export_policy.py` | walking policy (TorchScript) → NumPy weights, checked against the original |
| `check_terrain.py` | healthy robots must not fall on any terrain |
| `record_mujoco.py` | the Isaac recording recipe, copied exactly |

**Zero-shot evaluation and analysis**

| File | What it does |
|---|---|
| `score_mujoco.py` | scores every frozen model on the MuJoCo episodes |
| `analyze_mujoco.py` | breakdowns by cause, terrain and onset; bootstrap statistics |
| `check_fall_types.py`, `split_fall_type.py` | tipping vs sinking falls |
| `export_predictor.py`, `np_predictor.py` | the predictor in plain NumPy (CPU, no PyTorch), checked against PyTorch |
| `common_eval.py` | shared helpers |

**Extra studies and figures**

| File | What it does |
|---|---|
| `importance_time.py` | which sensors the model uses, and when (fig 13) |
| `warning_time.py` | how early the alarms come (fig 14) |
| `speed_test.py` | milliseconds per prediction on a CPU |
| `retune_thresholds.py` | alarm thresholds re-tuned on a little healthy MuJoCo data (extra experiment) |
| `reflex_test.py` | alarm-triggered protective reflex, paired episodes, oracle limits |
| `reflex_mcnemar.py` | paired McNemar tests on the saved reflex episodes (COMBO vs STOP-only; COMBO vs no reflex) |
| `paper_figs.py` | figures 15–18 |

**Demos**

| File | What it does |
|---|---|
| `demo_video.py` | narrated video: 7 scenarios with the live countdown and alarms |
| `live_demo.py` | interactive: P push, W weight, S slip, M weak motor, D delay, R reset |

`dev/` holds the diagnostics used while porting to MuJoCo (gyro check, physics settings, gait comparison, and the
search that found hidden obstacles in front of the start point in Unitree's scene file).
