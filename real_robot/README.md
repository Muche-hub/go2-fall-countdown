# Real Go2: running policy 15998 and recording for the shadow-mode test

Result: `docs/REAL_ROBOT_SHADOW_RESULT.md`. Safety: lab supervisor present, clear area of at least 3 x 6 m,
supervisor on the remote's soft stop (L2 + B). Requires a Go2 that allows low-level control.

## One-time setup (laptop)
1. unitree_sdk2 installed in /usr/local; build `~/unitree_rl_lab/deploy/robots/go2` (`go2_ctrl`).
2. `deploy/robots/go2/config/config.yaml`: `policy_dir` -> the 15998 run
   (`logs/rsl_rl/unitree_go2_final/2026-10-25_10-00-28`).
3. That run's `params/deploy.yaml` exported `stiffness`/`damping` as 0, because training computes the motor torque
   in `UnitreeActuator` (kp 25, kd 0.5; see `params/env.yaml`), not in the simulated joints. `go2_ctrl` sends these
   values as motor kp/kd, so they must be set to 25.0 / 0.5. With 0 the motors go limp when the policy starts.
4. ROS 2 Humble's CycloneDDS clashes with the SDK's copy (crash in `dds_write.c`): start SDK programs with
   `LD_LIBRARY_PATH=/usr/local/lib`, in a terminal without ROS.
5. Build `go2_rec/` and `go2_release/` here: `mkdir build && cd build && cmake .. && make`.

## Each session
1. Cable in; `ip a show eno1` shows 192.168.123.99; `ping 192.168.123.161` answers.
2. Robot lying down: `./go2_release eno1` must print `reply code 0, mode now: ''`. `go2_ctrl` does NOT switch
   off Unitree's own walking program, and with both running the legs shake (that was the first attempt).
3. `LD_LIBRARY_PATH=/usr/local/lib ./go2_ctrl --network eno1`; remote: L2 + A stand, Start policy, L2 + B soft stop.
   (In unitree_mujoco: `--network lo`, keys 1 / 2 / 0.)
4. Second terminal: `LD_LIBRARY_PATH=/usr/local/lib ./go2_rec eno1 p15998_flat01`, Ctrl+C at the end. Healthy
   walking only. Next time also record steady walks: hold the stick still for 30 s, no turns or stops.
5. Restart the robot afterwards to bring Unitree's walking program back.

## Scoring
    python3 real_robot/score_shadow.py ~/go2_shadow/*p15998*.csv      # false alarms, input check
    python3 real_robot/analyze_shadow.py ~/go2_shadow/*p15998*.csv    # where the alarms happen, steady walking only
    python3 mujoco/stopstart_test.py                                  # the same driving patterns in MuJoCo

The raw CSVs (about 50 MB) are not in git: keep them in the shared drive.

`PROTOCOL.md` and `record_lowstate.py` (ROS 2 version) are the earlier plan; the session used `go2_rec`.
