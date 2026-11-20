# isaac/ — recording the data (Isaac Lab)

| File | What it does |
|---|---|
| `record_countdown.py` | runs 256 Go2 robots at once with the frozen walking policy (checkpoint 15998) on 6 terrains, switches on the fault causes (push, slip, weak motor, delay, payload; alone or mixed; gradual or sudden) and saves 50 Hz body sensors, the fall time and the fall type for every 20-s episode |
| `run_batches.sh` | records N batches, each in a fresh Isaac Lab start (some simulator state can stick after a hard batch) |

```bash
export GO2_POLICY_CKPT=/path/to/model_15998.pt      # optional; default: ~/unitree_rl_lab/logs/...
bash isaac/run_batches.sh data/full   2001 63         # 16,128 training/validation episodes
bash isaac/run_batches.sh data/locked 3001 11         #  2,816 locked test episodes
```

Run from an Isaac Lab installation with [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab).
A healthy robot must never fall; the batch report prints healthy falls per terrain.
