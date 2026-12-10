"""Collect timestamp-matched landmark residuals for PF calibration (Test 0)."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float64
from prob_rob_msgs.msg import Point2DArrayStamped
from message_filters import Subscriber, ApproximateTimeSynchronizer

from particle_filtering.measurement import (
    measure_landmark, predict_measurement, measurement_residual,
)

COLORS = 'red,green,yellow,magenta,cyan'
FIELDS = [
    'timestamp', 'timestamp_ns', 'ground_truth_timestamp_ns', 'color',
    'true_range', 'true_bearing', 'measured_range', 'measured_bearing',
    'range_error', 'bearing_error', 'sync_dt',
    'robot_x', 'robot_y', 'robot_yaw', 'pixel_height', 'num_corners',
]


def stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def pose_to_array(msg):
    p, q = msg.pose.position, msg.pose.orientation
    quat = np.array([q.x, q.y, q.z, q.w], dtype=float)
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm < 1e-12:
        return None
    x, y, z, w = quat / norm
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y*y + z*z))
    result = np.array([p.x, p.y, yaw], dtype=float)
    return result if np.all(np.isfinite(result)) else None


class LandmarkMeasurementError(Node):
    def __init__(self):
        super().__init__('landmark_measurement_error')
        default_map = str(Path(get_package_share_directory('prob_rob_labs'))
                          / 'config' / 'landmark_map.json')
        self.declare_parameter('map_file', default_map)
        self.declare_parameter('landmarks_used', COLORS)
        self.declare_parameter('reject_edge', True)
        self.declare_parameter('min_update_interval', 0.2)
        self.declare_parameter('sync_slop', 0.02)
        self.declare_parameter('csv_file', 'measurement_errors.csv')

        self.reject_edge = self.get_parameter('reject_edge').value
        self.interval = float(self.get_parameter('min_update_interval').value)
        self.slop = float(self.get_parameter('sync_slop').value)
        if not math.isfinite(self.interval) or self.interval < 0:
            raise ValueError('min_update_interval must be finite and >= 0')
        if not math.isfinite(self.slop) or not 0 < self.slop <= 0.02:
            raise ValueError('sync_slop must be in (0, 0.02] seconds')
        self.interval_ns = round(self.interval * 1e9)
        self.slop_ns = round(self.slop * 1e9)
        with open(self.get_parameter('map_file').value, encoding='utf-8') as f:
            map_data = json.load(f)
        self.landmarks = map_data['landmarks']
        self.colors = list(dict.fromkeys(c.strip() for c in
            self.get_parameter('landmarks_used').value.split(',') if c.strip()))
        if not self.colors or any(c not in self.landmarks for c in self.colors):
            raise ValueError('landmarks_used must contain valid map colors')
        self.camera_info = None
        self.last_stamp = {}
        self.counts = dict.fromkeys(self.colors, 0)
        self.rejected = dict.fromkeys(self.colors, 0)
        self.throttled = dict.fromkeys(self.colors, 0)

        self.camera_info_sub = self.create_subscription(
            CameraInfo, '/camera/camera_info', self.camera_info_callback,
            qos_profile_sensor_data)
        self.truth_sub = Subscriber(self, PoseStamped,
            '/tb3/ground_truth/pose', qos_profile=qos_profile_sensor_data)
        self.corner_subs = {}
        self.syncs = {}
        self.error_pubs = {}
        for color in self.colors:
            self.corner_subs[color] = Subscriber(self, Point2DArrayStamped,
                f'/vision_{color}/corners', qos_profile=qos_profile_sensor_data)
            sync = ApproximateTimeSynchronizer(
                [self.corner_subs[color], self.truth_sub],
                queue_size=100, slop=self.slop)
            sync.registerCallback(self.synced_callback, color)
            self.syncs[color] = sync
            self.error_pubs[color] = (
                self.create_publisher(Float64, f'/landmark/{color}/distance_error', 10),
                self.create_publisher(Float64, f'/landmark/{color}/bearing_error', 10),
            )

        self.csv_path = Path(self.get_parameter('csv_file').value).expanduser().resolve()
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents accidental loss of previous runs.
        self.csv_handle = self.csv_path.open('x', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.csv_handle, fieldnames=FIELDS)
        self.writer.writeheader()
        self.csv_handle.flush()
        self.get_logger().info(f'Logging {self.colors} to {self.csv_path}')
        self.get_logger().info(f'reject_edge={self.reject_edge}, '
                               f'slop={self.slop}, interval={self.interval}')

    def camera_info_callback(self, msg):
        self.camera_info = msg

    def synced_callback(self, corners, truth, color):
        t_camera, t_truth = stamp_ns(corners), stamp_ns(truth)
        dt_ns = abs(t_camera - t_truth)
        if dt_ns > self.slop_ns:
            self.rejected[color] += 1
            return
        prev = self.last_stamp.get(color)
        if prev is not None and (t_camera <= prev or t_camera - prev < self.interval_ns):
            self.throttled[color] += 1
            return

        landmark = self.landmarks[color]
        observed = measure_landmark(corners, self.camera_info, landmark,
                                    reject_edge=self.reject_edge)
        pose = pose_to_array(truth)
        if observed is None or pose is None:
            self.rejected[color] += 1
            return
        predicted = predict_measurement(pose, landmark)
        error = measurement_residual(observed, predicted)
        if not np.all(np.isfinite(error)):
            self.rejected[color] += 1
            return

        ys = [point.y for point in corners.points]
        self.writer.writerow({
            'timestamp': f'{t_camera // 10**9}.{t_camera % 10**9:09d}',
            'timestamp_ns': t_camera,
            'ground_truth_timestamp_ns': t_truth,
            'color': color,
            'true_range': float(predicted[0]),
            'true_bearing': float(predicted[1]),
            'measured_range': float(observed[0]),
            'measured_bearing': float(observed[1]),
            'range_error': float(error[0]),
            'bearing_error': float(error[1]),
            'sync_dt': dt_ns / 1e9,
            'robot_x': float(pose[0]),
            'robot_y': float(pose[1]),
            'robot_yaw': float(pose[2]),
            'pixel_height': max(ys) - min(ys),
            'num_corners': len(ys),
        })
        self.csv_handle.flush()
        self.last_stamp[color] = t_camera
        self.counts[color] += 1
        distance_pub, bearing_pub = self.error_pubs[color]
        distance_pub.publish(Float64(data=float(error[0])))
        bearing_pub.publish(Float64(data=float(error[1])))
        if self.counts[color] == 1 or self.counts[color] % 100 == 0:
            self.get_logger().info(
                f'{color}: n={self.counts[color]}, true={predicted[0]:.3f} m, '
                f'measured={observed[0]:.3f} m, '
                f'e_r={error[0]:+.3f} m, e_phi={error[1]:+.4f} rad, '
                f'dt={dt_ns / 1e6:.1f} ms')

    def close_csv(self):
        if not self.csv_handle.closed:
            self.csv_handle.close()
            print(f'Saved rows: {self.counts}; rejected matched pairs: {self.rejected}; '
                  f'throttled: {self.throttled}; file: {self.csv_path}')


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = LandmarkMeasurementError()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        pass
    finally:
        if node is not None:
            node.close_csv()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
