# Real-Go2 false-alarm test, 7 December 2026

**Setup.** Real Unitree Go2, policy 15998 run by `go2_ctrl` (Unitree sport mode off). Four straight passes in a
corridor, driven with the remote at about 0.6 m/s; the recorder was stopped before each turn-around.
Recorded at 50 Hz with `go2_rec` (`data/20261207/`). The fall monitor (lstm21, seed 0) was **not** running on the
robot: it was scored offline, frozen, with the paper's thresholds (CAUTION 0.208 on F(3 s), IMMINENT 0.50 on F(1 s),
on after 5 steps in a row, off below 0.7 x the line). All walks were healthy, so **every alarm is a false alarm**.

Reproduce everything here:

    cd ~/go2_fall_countdown
    python3 real_robot/alarm_causes.py real_robot/data/20261207/*.csv --out real_robot/results_20261207

## Amount of data

| | seconds |
|---|---|
| recorded (4 passes) | 137.8 |
| legs walking | 96.4 |
| steady walking (analyze_shadow.py rule: thigh swing >= 0.12 rad, \|yaw rate\| <= 0.2 rad/s, without the first 2 s and last 0.5 s of each walk) | 78.7 |

## Alarms and their causes (`alarm_causes.csv`, `table_alarm_causes.csv`)

13 CAUTION alarms and 1 IMMINENT alarm. Every one met the 5-step rule (`steps_above_line` >= 5).

| cause | CAUTION | IMMINENT | of these in steady walking |
|---|---|---|---|
| start (speeding up) | 6 | 0 | 1 |
| stop (braking) | 2 | 0 | 0 |
| steering correction | 1 | 0 | 1 |
| sideways sway (to the right, at steady speed) | 4 | 1 | 5 |
| unexplained | 0 | 0 | 0 |

In steady walking: 6 CAUTION alarms in 78.7 s (about 4.6 per minute) and 1 IMMINENT alarm (simulation: 0 %).

## How the causes were decided

Fixed rules in `alarm_causes.py`, using timing, speed estimated from the legs, yaw rate, and **swap tests**: in the
2 s the monitor saw, one part is replaced by the same part of the calmest 2 s of the same pass (`alarm_swaps.csv`).

- Start: swapping the older 1.5 s removes 6 of 6.
- Stop: swapping the newest 0.5 s removes 2 of 2.
- Steering: swapping the gyro removes it.
- Sideways sway: swapping only the sideways acceleration (newest 0.5 s) removes 5 of 5, including the IMMINENT one.
- Across all steady walking (`steady_sideways_dose.csv`): F(3 s) was above the CAUTION line 22.9 % of the time when the
  body accelerated to the right faster than 0.6 m/s² (5.1 s), 1.3 % at -0.3 to 0.3 m/s² (37.9 s), 0 % to the left (8.3 s).

## Figures

- `fig_real_pass1_causes.png`: one column; pass 1 has every cause: F(3 s), speed, yaw rate, sideways acceleration.
- `fig_real_false_alarms.png`: full width; (a) pass 4 timeline with the IMMINENT alarm, (b) swap grid for all alarms,
  (c) steady walking vs sideways acceleration.
- `alarm_causes.png`: all four passes, fall chance and speed.

## Limits

- 137.8 s and 14 alarms: preliminary.
- Speed is estimated from leg kinematics; the remote's commands were not recorded.
- The swap uses the calmest 2 s of the same pass, which does not match the step timing exactly (rough, joints most).
- What caused the sideways sway (stick, floor or cable) cannot be told from these data.
- The causes and rules were decided after seeing these alarms.

## Other scripts

- `steady_alarms.py`: lists alarms that start in steady walking.
- `trace_alarms.py`: one report and one picture per alarm (`~/go2_shadow/alarm_traces/`).
