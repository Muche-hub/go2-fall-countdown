# Where each real-robot number in the paper comes from

Paper: "Predictive Policy Switching for Fall Prevention in Quadrupedal Robots under Persistent and
Temporary Faults" (IC2AI 2027 submission, draft of 11 Dec 2026). Real-robot test of 9 Dec 2026,
policy 15998, frozen monitor lstm21 (seed 0), CAUTION 0.208 on F(3 s), IMMINENT 0.50 on F(1 s).

All files are in `real_robot/results_20261209/` unless a path says otherwise.
Recompute everything with the two commands at the end.

## Abstract and Section IV-G

| Number in the paper | Value | File | Row / column |
|---|---|---|---|
| Recording length | 297.0 s | `per_pass_r1_vs_stick.csv` | sum of `duration_s`, day 20261209 |
| Steady walking | 83.9 s | `per_pass_r1_vs_stick.csv` | sum of `steady_s`, day 20261209 |
| False alarms | 21 CAUTION, 0 IMMINENT | `table_alarm_causes.csv` | `alarms` |
| At starts / stops / sways | 9 / 9 / 3 | `table_alarm_causes.csv` | `cause` |
| Steady walking under the cruise command | 50.5 s, 0 alarms | `table_r1_vs_stick.csv` | row "R1 cruise, 9 Dec" |
| 95% upper bound on that rate | 214 per hour | `table_r1_vs_stick.csv` | `caution_per_h_upper95` |
| F(3 s) median, 90th percentile (cruise) | 0.025, 0.042 | `table_risk_levels.csv` | row "R1 cruise, 9 Dec" |
| Same in MuJoCo at 0.6 m/s | 0.02, 0.04 (0.023, 0.037) | `results/steady_speed_test.csv` (repo root) | `F3_median_steady`, `F3_p90_steady`, speed 0.6 |
| Steady walking with the sticks | 33.4 s, 3 alarms | `table_r1_vs_stick.csv` | row "sticks, 9 Dec" |
| F(3 s) above CAUTION (sticks) | 3.4% | `table_r1_vs_stick.csv` | `share_F3_above_caution_pct` |
| Sideways acceleration spread | 2.3 times (0.592 vs 0.254) | `table_r1_vs_stick.csv` | `side_acc_sd` |
| Yaw-rate SD | 0.043 vs 0.015 rad/s | `table_r1_vs_stick.csv` | `yaw_rate_sd` |
| Median speed (leg estimate) | 0.77 vs 0.42 m/s | `table_r1_vs_stick.csv` | `speed_median_mps` |
| Swap: oldest 1.5 s removes start alarms | 9 of 9 | `table_swap_summary.csv` | row "start", `swap older 1.5 s` |
| Swap: newest 0.5 s removes stop alarms | 9 of 9 | `table_swap_summary.csv` | row "stop", `swap newest 0.5 s` |
| Swap: sideways acceleration removes sway alarms | 3 of 3 | `table_swap_summary.csv` | row "sideways sway", `swap side acc` |
| ... and of the other alarms | 6 of 18 | `table_swap_summary.csv` | row "all but sideways sway", `swap side acc` |
| MuJoCo: no alarm in steady walking (0.4 and 0.6 m/s) or turning on the spot; alarms in every pattern with a stop | 0 alarms vs 32 and 36 | `real_robot/results/stopstart_mujoco.txt` (from `mujoco/stopstart_test.py`); `results/steady_speed_test.csv` | `CAUTION alarms` per pattern; `caution_steady` |

## Earlier sessions (one sentence in IV-G, and Limitations)

| Number | Value | Source |
|---|---|---|
| 7 Dec stick-driven session | 137.8 s, 13 CAUTION + 1 IMMINENT | `real_robot/results_20261207/RESULTS.md`; `table_r1_vs_stick.csv` row "sticks, 7 Dec" (`caution_all`, `imminent_all`) |
| Earlier mixed session (2 Dec, walking, stopping, turning) | 18.2 min | `real_robot/results/shadow_report.txt`, line "total scored time" |

## Figure 4

- Paper figure: `fig4_paper_real_go2.png` (in Overleaf as `figures/fig5_real_go2_r1_vs_stick.png`).
  Panel a: `real_robot/figures/robot_photo_go2_tethered.png`. Panel b: Pass 4 (cruise) and Pass 6 (sticks).
- Repository version without the photo: `fig_real_r1_vs_stick.png`.

## Commands (repository root)

    python3 real_robot/alarm_causes.py real_robot/data/20261209/*.csv --out real_robot/results_20261209
    python3 real_robot/r1_vs_stick.py --log real_robot/data/20261209/ctrl_20261209_155933.log \
        --day7 "real_robot/data/20261207/*p15998_steady_v06*.csv" \
        --day9 "real_robot/data/20261209/*.csv" --out real_robot/results_20261209 \
        --photo real_robot/figures/robot_photo_go2_tethered.png

The R1 hold times are aligned to the recordings by the start time in each file name, read as the
computer's local time (Beirut, UTC+2). On another computer add `--tz-offset-h 2`.
