"""prepare_wide.py - the same cache as prepare.py, but with 68 signals instead of 33 (for the "more sensors" study).

    ~/isaaclab/IsaacLab/isaaclab.sh -p train/prepare_wide.py --data data/full --out data/full_cache68
    ~/isaaclab/IsaacLab/isaaclab.sh -p train/prepare_wide.py --data data/mujoco --labels mujoco_labels \
        --out data/mujoco_cache68 --all_split test

It runs prepare.py's own code unchanged; only the list of signals is longer. Same files, same episode order,
same split seed -> exactly the same train / validation split as data/full_cache (checked by check_wide.py).

Signal order (the first 33 are identical to the normal cache):
   33  gyro 3, acc 3, tilt 3, joint angles 12, joint speeds 12        (the main model)
 + 12  joint torque                                                   -> 45
 +  4  foot contact (0/1)                                             -> 49
 + 12  previous policy action                                         -> 61
 +  3  walking command (vx, vy, yaw rate)                             -> 64   ("all robot-side signals")
 +  3  body linear velocity      (NOT measured directly on a robot)   -> 67   oracle only
 +  1  body height above ground  (NOT measured directly on a robot)   -> 68   oracle only
Never used: push_force (would reveal the cause), pos_xy (position in the world), t.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare  # noqa: E402

prepare.SIGNALS = list(prepare.SIGNALS) + [
    ("torque", [str(i) for i in range(12)]),
    ("foot_contact", [str(i) for i in range(4)]),
    ("action", [str(i) for i in range(12)]),
    ("cmd", ["x", "y", "yaw"]),
    ("base_lin_vel", ["x", "y", "z"]),
    ("base_height", ["0"]),
]

if __name__ == "__main__":
    print(f"signals: {sum(len(c) for _, c in prepare.SIGNALS)}")
    prepare.main()
