#!/usr/bin/env python3
"""record_lowstate.py - record the Go2's body sensors at 50 Hz for the false-alarm (shadow-mode) test.

Nothing is sent to the robot. This node only LISTENS to /lowstate (and /sportmodestate if it exists)
and writes one CSV row every 20 ms with the newest message. Stop with Ctrl+C; the file is closed cleanly.

    source /opt/ros/humble/setup.bash
    source ~/unitree_ros2/setup.sh            # or however you sourced unitree_go messages in the lab
    python3 record_lowstate.py --label walk01_flat_slow

Output: ~/go2_shadow/<date>_<label>.csv
Columns: t (s since start), gyro_x..z (rad/s), acc_x..z (m/s^2), quat_w..z, q_0..q_11 and dq_0..dq_11
(Unitree SDK order: FR hip/thigh/calf, FL, RR, RL), foot_0..3, vx, vy, wz, body_height, mode, gait
(the last six are empty if /sportmodestate is not published).
"""
import argparse
import csv
import os
import time
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from unitree_go.msg import LowState

try:
    from unitree_go.msg import SportModeState
except ImportError:                                 # older message packages
    SportModeState = None

HEADER = (["t"] + [f"gyro_{c}" for c in "xyz"] + [f"acc_{c}" for c in "xyz"] + [f"quat_{c}" for c in "wxyz"]
          + [f"q_{i}" for i in range(12)] + [f"dq_{i}" for i in range(12)] + [f"foot_{i}" for i in range(4)]
          + ["vx", "vy", "wz", "body_height", "mode", "gait"])


class Recorder(Node):
    def __init__(self, path):
        super().__init__("go2_shadow_recorder")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.low, self.sport, self.n_low = None, None, 0
        self.create_subscription(LowState, "/lowstate", self.on_low, qos)
        if SportModeState is not None:
            self.create_subscription(SportModeState, "/sportmodestate", self.on_sport, qos)
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(HEADER)
        self.t0, self.rows = None, 0
        self.create_timer(0.02, self.tick)                       # 50 Hz, the model's rate
        self.create_timer(5.0, self.report)
        self.get_logger().info(f"writing {path}  (Ctrl+C to stop)")

    def on_low(self, m):
        self.low = m
        self.n_low += 1

    def on_sport(self, m):
        self.sport = m

    def tick(self):
        m = self.low
        if m is None:
            return
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        im = m.imu_state
        row = [f"{now - self.t0:.4f}"]
        row += [f"{v:.6f}" for v in im.gyroscope] + [f"{v:.6f}" for v in im.accelerometer]
        row += [f"{v:.6f}" for v in im.quaternion]
        row += [f"{m.motor_state[i].q:.6f}" for i in range(12)] + [f"{m.motor_state[i].dq:.6f}" for i in range(12)]
        row += [f"{v}" for v in m.foot_force]
        s = self.sport
        if s is not None:
            row += [f"{s.velocity[0]:.4f}", f"{s.velocity[1]:.4f}", f"{s.yaw_speed:.4f}", f"{s.body_height:.4f}",
                    str(s.mode), str(s.gait_type)]
        else:
            row += [""] * 6
        self.w.writerow(row)
        self.rows += 1

    def report(self):
        if self.low is None:
            self.get_logger().warn("no /lowstate message yet - is the robot connected and the topic visible? (ros2 topic list)")
            return
        im = self.low.imu_state
        self.get_logger().info(f"{self.rows} rows ({self.rows / 50:.0f} s), /lowstate msgs {self.n_low}, "
                               f"acc_z {im.accelerometer[2]:+.2f} (should be about +9.8 when level)")

    def close(self):
        self.f.flush()
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="short name, e.g. walk01_flat_slow")
    ap.add_argument("--out", default="~/go2_shadow")
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{datetime.now():%Y%m%d_%H%M%S}_{a.label}.csv")
    rclpy.init()
    node = Recorder(path)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        print(f"saved {path}: {node.rows} rows = {node.rows / 50:.1f} s")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
