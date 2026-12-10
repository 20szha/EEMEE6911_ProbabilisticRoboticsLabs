"""
Compare a pose estimate (PF or EKF) with Gazebo ground truth and log a CSV.
Ground truth is published in the Gazebo 'world' frame; the landmark map uses the
same coordinates, so 'world' and 'map' are treated as the same frame here.
"""
import bisect
import csv
import math
import os
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Float64

COLUMNS = ['t', 'x_est', 'y_est', 'yaw_est', 'x_true', 'y_true', 'yaw_true',
           'pos_err', 'yaw_err', 'update_ms', 'n_eff']


def yaw_from_quaternion(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class LocalizationEvaluator(Node):

    def __init__(self):
        super().__init__('localization_evaluator')
        self.declare_parameter('estimate_topic', '/particle_filter/pose')
        self.declare_parameter('ground_truth_topic', '/tb3/ground_truth/pose')
        self.declare_parameter('output_csv', 'localization_error.csv')
        self.declare_parameter('max_time_diff', 0.1)

        estimate_topic = self.get_parameter('estimate_topic').value
        ground_truth_topic = self.get_parameter('ground_truth_topic').value
        output_csv = os.path.expanduser(self.get_parameter('output_csv').value)
        self.max_time_diff = float(self.get_parameter('max_time_diff').value)

        # Recent ground-truth samples: sorted stamps and (x, y, yaw)
        self.gt_stamps = deque(maxlen=2000)
        self.gt_poses = deque(maxlen=2000)
        self.t0 = None
        self.update_ms = ''
        self.n_eff = ''
        self.rows = 0

        os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
        self.file = open(output_csv, 'w', newline='', buffering=1)
        self.writer = csv.writer(self.file)
        self.writer.writerow(COLUMNS)

        self.create_subscription(PoseStamped, ground_truth_topic, self.ground_truth_callback, 50)
        self.create_subscription(PoseWithCovarianceStamped, estimate_topic, self.estimate_callback, 50)
        self.create_subscription(Float64, '/particle_filter/update_ms', self.update_ms_callback, 50)
        self.create_subscription(Float64, '/particle_filter/n_eff', self.n_eff_callback, 50)

        self.position_pub = self.create_publisher(Float64, '/localization_error/position', 10)
        self.orientation_pub = self.create_publisher(Float64, '/localization_error/orientation', 10)

        self.get_logger().info(f'Evaluating {estimate_topic} against {ground_truth_topic}, writing {output_csv}')

    @staticmethod
    def stamp_seconds(header):
        return Time.from_msg(header.stamp).nanoseconds * 1e-9

    def ground_truth_callback(self, msg):
        t = self.stamp_seconds(msg.header)
        if self.t0 is None:
            self.t0 = t
        if self.gt_stamps and t < self.gt_stamps[-1]:
            # Clock jumped back (bag restarted): start over
            self.gt_stamps.clear()
            self.gt_poses.clear()
        p = msg.pose.position
        self.gt_stamps.append(t)
        self.gt_poses.append((p.x, p.y, yaw_from_quaternion(msg.pose.orientation)))

    def update_ms_callback(self, msg):
        self.update_ms = f'{msg.data:.3f}'

    def n_eff_callback(self, msg):
        self.n_eff = f'{msg.data:.1f}'

    def nearest_ground_truth(self, t):
        if not self.gt_stamps:
            return None
        stamps = list(self.gt_stamps)
        i = bisect.bisect_left(stamps, t)
        best = min((j for j in (i - 1, i) if 0 <= j < len(stamps)),
                   key=lambda j: abs(stamps[j] - t))
        if abs(stamps[best] - t) > self.max_time_diff:
            return None
        return self.gt_poses[best]

    def estimate_callback(self, msg):
        t = self.stamp_seconds(msg.header)
        truth = self.nearest_ground_truth(t)
        if truth is None:
            return
        x_true, y_true, yaw_true = truth
        pose = msg.pose.pose
        x_est, y_est = pose.position.x, pose.position.y
        yaw_est = yaw_from_quaternion(pose.orientation)

        pos_err = math.hypot(x_est - x_true, y_est - y_true)
        yaw_err = wrap(yaw_est - yaw_true)

        self.writer.writerow([
            f'{t - self.t0:.3f}',
            f'{x_est:.4f}', f'{y_est:.4f}', f'{yaw_est:.4f}',
            f'{x_true:.4f}', f'{y_true:.4f}', f'{yaw_true:.4f}',
            f'{pos_err:.4f}', f'{yaw_err:.4f}',
            self.update_ms, self.n_eff,
        ])
        self.rows += 1
        self.position_pub.publish(Float64(data=pos_err))
        self.orientation_pub.publish(Float64(data=abs(yaw_err)))
        if self.rows % 50 == 0:
            self.get_logger().info(
                f't={t - self.t0:6.1f} s  pos_err={pos_err:.3f} m  '
                f'yaw_err={math.degrees(yaw_err):6.1f} deg  rows={self.rows}')

    def close(self):
        self.file.close()


def main():
    rclpy.init()
    node = LocalizationEvaluator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f'Wrote {node.rows} rows')
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
