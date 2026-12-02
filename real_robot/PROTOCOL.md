# Real Go2: false-alarm test in shadow mode

**Goal.** Measure how often the fall monitor raises an alarm while the real Go2 walks normally.
Nothing acts on the alarms ("shadow mode"). Every alarm in a healthy walk is a false alarm.

**What this test is and is not.**
- The robot walks with **Unitree's own walking controller** (normal remote control), not our policy 15998.
  So this measures false alarms under a different gait than in training. Report it that way.
- Only healthy walking. No pushes, no faults, no falls. Those come later, with approval.
- The model and thresholds stay frozen. We only record and score afterwards.

## Before you go (at home, 10 min)

1. Copy `record_lowstate.py`, `score_shadow.py` and this file to `~/go2_fall_countdown/real_robot/`.
2. Check the scorer runs: `python3 ~/go2_fall_countdown/real_robot/score_shadow.py --help`
3. Charge the robot battery and the remote. Bring the laptop charger and a phone for video.

## Safety (every time)

- Ask the lab supervisor first and follow the lab rules.
- Clear area of at least 3 m x 6 m. One person drives, one person watches (spotter).
- Know the emergency stop on the remote (damping mode) before the first walk.
- Slow speed only. Stop if the robot stumbles, overheats or the battery is below 30 %.

## In the lab

### 1. Connect and check (10 min)
```bash
source /opt/ros/humble/setup.bash
source ~/unitree_ros2/setup.sh        # the same setup you used in the robotics lab
ros2 topic list | grep -E "lowstate|sportmodestate"
ros2 topic hz /lowstate               # expect hundreds of messages per second
```
Backup recording of the whole session (start once, in a second terminal, leave it running):
```bash
ros2 bag record /lowstate /sportmodestate -o ~/go2_shadow/bag_session1
```

### 2. Sensor check (2 min)
Robot standing still on flat floor:
```bash
python3 ~/go2_fall_countdown/real_robot/record_lowstate.py --label check_stand
```
Wait 15 s, press Ctrl+C. Then:
```bash
python3 ~/go2_fall_countdown/real_robot/score_shadow.py ~/go2_shadow/*check_stand.csv
```
Check in the report: `acc_z mean` is about **+9.8**, and `proj_grav_z` in the input check is near 0
(the robot is level). If acc_z is about -9.8, tell me before walking: the sign convention differs.

### 3. The walks (about 40 min of walking)
One recording per walk, **60 s each**. Start the recorder, drive, press Ctrl+C at the end.

| Runs | What to do | Label example |
|---|---|---|
| 2 | Stand still | `stand01` |
| 12 | Flat floor, walk forward slowly (about walking pace of a slow person) | `flat_fwd01` |
| 6 | Flat floor, walk with turns, stops and starts | `flat_turn01` |
| 4 | Flat floor, walk sideways and backwards slowly | `flat_side01` |
| 4 | Only if safe and available: low ramp or rough mat | `ramp01` |

That gives about 28 min of walking = about 85-100 pieces of 20 s. More is better: about 100 pieces are needed
to re-tune the thresholds.

### 4. Log sheet (write during the session)
For each run: label, surface, speed, and anything unusual (stumble, bump, someone touched the robot,
remote lost). Runs with something unusual are excluded later with `--exclude`. Film each run with the phone.

### 5. Score (5 min, can be done at home)
```bash
python3 ~/go2_fall_countdown/real_robot/score_shadow.py ~/go2_shadow/*.csv --exclude check_stand
```
Send me `~/go2_shadow/shadow_report.txt` and `shadow_pieces.csv`.

## What the report tells us

- **Share of 20 s pieces with a CAUTION or IMMINENT alarm**, and **alarm onsets per hour**: the false-alarm cost
  on the real robot. Compare with simulation (served model lstm21 seed 0: CAUTION 12.0 % of healthy Isaac runs, 26.4 % in MuJoCo).
- **Input check**: if joint positions are more than 2 training SDs away, the robot simply stands and walks
  differently from the training data (expected with Unitree's controller), so alarms are not trustworthy there.
- **Thresholds for 2-12 % alarmed pieces**: a first, preliminary shadow-mode re-tuning. It needs about 100 pieces.

The test does not tell us whether the monitor catches real falls. That needs a separate, supervised test.
