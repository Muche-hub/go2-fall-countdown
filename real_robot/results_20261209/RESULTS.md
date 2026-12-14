# Real Go2 shadow test, 9 Dec 2026: R1 cruise vs stick driving

Healthy robot, policy 15998, tethered, flat corridor. The frozen monitor (lstm21, seed 0,
CAUTION 0.208 on F(3 s), IMMINENT 0.50 on F(1 s), 5-step hold) scored the 50 Hz logs afterwards.
Nothing acted on the alarms, so every alarm is false.

New in this session: an R1 "cruise" button in go2_ctrl (`observations.h`). While R1 is held the
velocity command is exactly (0.6, 0, 0) m/s, the top of the training commands; letting go returns
to the sticks. go2_ctrl's output was logged with a unix time on every line, so the R1 hold times
are known (`data/20261209/ctrl_20261209_155933.log`). They are aligned to each recording by the
start time in its file name (about 1 s uncertainty). Stick commands were not logged.

## Data

9 passes, 297.0 s recorded, 121.3 s legs walking, 83.9 s steady walking
(steady = thigh swing >= 0.12 rad, |yaw rate| <= 0.2 rad/s, from 2 s after a start to 0.5 s before a stop).
Passes 1-5 and 9 were driven with R1, passes 6-8 with the sticks.

## Alarms (alarm_causes.py)

21 CAUTION, 0 IMMINENT: 9 at starts, 9 at stops, 3 sideways sways. Only the 3 sways were in
steady walking, all in stick passes (6 and 8). The R1 passes still had 12 alarms at starts and
stops: R1 steps the command from 0 to 0.6 m/s, and training had no starts or stops.

## R1 cruise vs sticks, steady walking only (r1_vs_stick.py, table_r1_vs_stick.csv)

| group | passes | steady (s) | CAUTION | rate (/h) | 95% upper (/h) | F(3 s) above CAUTION | speed median (m/s) | side acc. SD (m/s²) | yaw rate SD (rad/s) |
|---|---|---|---|---|---|---|---|---|---|
| R1 cruise, 9 Dec | 6 | 50.5 | 0 | 0 | 214 | 0.0% | 0.42 | 0.254 | 0.015 |
| sticks, 9 Dec | 3 | 33.4 | 3 | 323 | 835 | 3.4% | 0.77 | 0.592 | 0.043 |
| sticks, 7 Dec | 4 | 78.7 | 6 (+1 IMMINENT) | 274 | 541 | 2.9% | 0.59 | 0.435 | 0.051 |

Speed is the stance-leg estimate (0.5 s mean); side acceleration = accelerometer + gravity in the
body frame (0.5 s mean). Upper bound: exact one-sided Poisson.

## Reading

- Steady-walking false alarms appeared only in stick passes, on both days. At the top training
  command, driven straight, there were none in 50.5 s, and F(3 s) never reached the CAUTION line.
- The stick passes differ in two ways at once: they had steering corrections (yaw-rate SD about 3x)
  and they were faster. On the same leg estimate, R1 at a 0.6 m/s command walked at about 0.42 m/s,
  while the stick passes walked at 0.54-0.66 m/s (7 Dec) and 0.74-0.81 m/s (9 Dec). So the stick
  passes were probably commanded above the training range. These data cannot tell steering from speed.
- 50.5 s with zero alarms still allows up to about 214 alarms per hour (95% upper bound).
- The stick passes came after the R1 passes in this session.

## Files

- `alarm_causes.csv`, `alarm_swaps.csv`, `table_alarm_causes.csv`, `steady_sideways_dose.csv`,
  `alarm_causes.png`, `fig_real_false_alarms.png`, `fig_real_pass1_causes.png`: from alarm_causes.py
- `per_pass_r1_vs_stick.csv`, `table_r1_vs_stick.csv`, `fig_real_r1_vs_stick.png`: from r1_vs_stick.py

Commands (repo root):

    python3 real_robot/alarm_causes.py real_robot/data/20261209/*.csv --out real_robot/results_20261209
    python3 real_robot/r1_vs_stick.py --log real_robot/data/20261209/ctrl_20261209_155933.log \
        --day7 "real_robot/data/20261207/*p15998_steady_v06*.csv" \
        --day9 "real_robot/data/20261209/*.csv" --out real_robot/results_20261209 \
        --photo real_robot/figures/robot_photo_go2_tethered.png

## Added 14 Dec: numbers used in the paper

- `table_risk_levels.csv`: F(3 s) median, 90th percentile and maximum in steady walking per group
  (R1 cruise 0.025 / 0.042; sticks 9 Dec 0.064 / 0.140; sticks 7 Dec 0.041 / 0.108; CAUTION line 0.208).
- `table_swap_summary.csv`: how many alarms each swap removes (oldest 1.5 s: 9 of 9 start alarms;
  newest 0.5 s: 9 of 9 stop alarms; sideways acceleration: 3 of 3 sway alarms and 6 of the 18 others).
- `fig4_paper_real_go2.png`: the paper's Fig. 4 (photo as panel a), made with `--photo`.
- `PAPER_NUMBERS.md`: every real-robot number in the paper, with the file and column it comes from.
