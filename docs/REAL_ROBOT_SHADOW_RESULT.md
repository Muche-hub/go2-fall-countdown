# Real Go2 shadow-mode false-alarm check (2 Dec 2026, preliminary)

Exploratory, post hoc, one session. Not part of the plans written before the runs.

## What was done
- Walking policy 15998 ran on a real Unitree Go2 through unitree_rl_lab's `go2_ctrl` (setup in
  `real_robot/README.md`). The fall monitor `lstm21` (the served model, md5 42624dbb076dc2318a160e8432cd000d,
  frozen Isaac thresholds: CAUTION F(3 s) >= 0.208, IMMINENT F(1 s) >= 0.5) only predicted; nothing acted on it.
- Body sensors were recorded at 50 Hz with `real_robot/go2_rec` (listens only). Healthy walking only, so every
  alarm is a false alarm. The robot was driven by remote: short walks of about 2-3 s, a stop, a turn on the spot.
- Scored files: `p15998_stand01`, `flat01`, `flat02`, `turn01` (18.2 min). `check_stand` (sensor check) and
  `p15998_air01` (earlier attempt, robot lifted, Unitree's own walking program still on) are not scored.

## Results (`real_robot/results/`)
| | Real Go2 | MuJoCo, same policy (`mujoco/stopstart_test.py`) |
| --- | --- | --- |
| Steady walking | 0 alarms in 20 steady stretches, 30 s in total; F(3 s) median 0.04, 90th pct 0.08 | 0 alarms in 2.9 min; median 0.03, 90th 0.04 |
| Walk-stop-turn driving | 669 CAUTION alarms per hour; 87 % of 20 s pieces | 662 per hour; 6/6 pieces |
| Walk-stop, no turn | (not recorded separately) | 745 per hour |
| Turn on the spot only | (not recorded separately) | 0 |
| IMMINENT | 20 per hour; 11 % of pieces | 0 |

- Alarms are short (median 0.3-0.7 s) and come when the legs start or stop moving (`analyze_shadow.txt`);
  `flat02_timeline.png` shows one minute.
- Checks that rule out a setup error: the joint map equals `go2_ctrl`'s `joint_ids_map` (the policy walks with
  it); the trot pattern (diagonal legs in phase), front/rear thigh and left/right hip means match MuJoCo; the
  quaternion-derived gravity direction agrees with the gyro in sign and size; step rhythm 1.5-1.8 Hz vs
  1.4-1.7 Hz in MuJoCo. The input check in `shadow_report.txt` finds no signal more than 2 training SDs off.

## Interpretation
The training and test episodes use one constant forward command per episode (`isaac/record_countdown.py`:
vx 0.25-0.6 m/s, `rel_standing_envs = 0`). Starts and stops are outside the training data, so the monitor reads
them as risk. MuJoCo reproduces the real-robot rate with the same driving pattern, so the cause is the command
pattern, not the real hardware. The real robot is somewhat harsher (CAUTION on 3.7-21.2 % of the time in the four
scored files vs 6-9 %, and IMMINENT alarms that MuJoCo does not show); the remote changes speed less cleanly than the
scripted schedule. The range is from `shadow_report.txt`: stand01 3.7 %, flat01 14.1 %, flat02 21.2 %, turn01 11.6 %.
An earlier version of this note gave 12-21 %, which left out stand01.

## Limits
- One session, 18 min; only 30 s of truly steady walking, in short stretches (about 1.5 s each).
- False alarms only: nothing here tests whether real falls are warned.
- The robot was driven by hand; speeds were not logged (Unitree's own state topic was off).

## Next
Record healthy episodes with several commands per episode, including standing, starts, stops and speed
changes; retrain; rerun `mujoco/stopstart_test.py` (walk-stop should drop to near 0) and a real-robot session
with steady 30 s walks and with starts and stops.
