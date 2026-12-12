#!/usr/bin/env python3
"""Move the simulated robot.

  python3 drive.py turn <yaw_deg>             turn in place to an absolute heading (uses ground truth)
  python3 drive.py spin <seconds> [rad_per_s]  spin in place, then stop (default 0.3 rad/s)
"""
import math
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node


class Driver(Node):
    def __init__(self):
        super().__init__('start_pose_driver')
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.yaw = None
        self.create_subscription(PoseStamped, '/tb3/ground_truth/pose', self.on_gt, 10)

    def on_gt(self, msg):
        q = msg.pose.orientation
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def send(self, wz):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.angular.z = float(wz)
        self.pub.publish(msg)

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)


def turn(node, target_deg):
    target = math.radians(target_deg)
    end = time.monotonic() + 45.0
    ok_since = None
    while time.monotonic() < end:
        node.wait(0.05)
        if node.yaw is None:
            continue
        err = math.atan2(math.sin(target - node.yaw), math.cos(target - node.yaw))
        if abs(err) < 0.02:                       # ~1 deg
            node.send(0.0)
            ok_since = ok_since or time.monotonic()
            if time.monotonic() - ok_since > 1.0:
                break
        else:
            ok_since = None
            w = max(-0.6, min(0.6, 1.5 * err))
            if abs(w) < 0.08:
                w = math.copysign(0.08, err)
            node.send(w)
    if node.yaw is None:
        print('drive.py: no ground truth received')
    else:
        print(f'drive.py: heading {math.degrees(node.yaw):.1f} deg (target {target_deg:.1f})')


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ('turn', 'spin'):
        sys.exit(__doc__)
    rclpy.init()
    node = Driver()
    try:
        if sys.argv[1] == 'turn':
            turn(node, float(sys.argv[2]))
        else:
            rate = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
            end = time.monotonic() + float(sys.argv[2])
            while time.monotonic() < end:
                node.send(rate)
                node.wait(0.05)
    finally:
        for _ in range(10):
            node.send(0.0)
            node.wait(0.05)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
