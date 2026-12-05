import json
import math
import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from prob_rob_msgs.msg import Point2DArrayStamped
from sensor_msgs.msg import CameraInfo
from nav_msgs.msg import Odometry

from rclpy.time import Time

from std_msgs.msg import Float64
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import PoseArray
import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped


class EKFLocalization(Node):
    def __init__(self):
        super().__init__('ekf_localization')

        default_map_file = os.path.join(get_package_share_directory('prob_rob_labs'), 'config', 'landmark_map.json')
        self.declare_parameter('map_file', default_map_file)
        map_file = self.get_parameter('map_file').get_parameter_value().string_value
        self.landmarks = self.load_map(map_file)

        self.get_logger().info(
            f'Loaded {len(self.landmarks)} landmarks from {map_file} '
        )

        self.camera_info = None
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera_info',
            self.camera_info_callback,
            10,
        )

        self.camera_x = 0.073
        self.camera_y = -0.011
        self.camera_yaw = 0.0

        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        self.vision_subscriptions = {}

        for color in self.landmarks:
            topic = f'/vision_{color}/corners'

            self.vision_subscriptions[color] = self.create_subscription(
                Point2DArrayStamped,
                topic,
                lambda msg, landmark_color=color:                                                       # effectively defining the callback as    ----      def callback(msg, landmark_color=color):
                    self.vision_corners_callback(msg, landmark_color),                                  #                                                       self.vision_corners_callback(msg, landmark_color)
                10,
            )

        self.measured_distance = {}
        self.measured_bearing = {}
        self.measurement_timestamps = {}

        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('margin', 10)

        self.image_width = self.get_parameter('image_width').value
        self.image_height = self.get_parameter('image_height').value
        self.margin = self.get_parameter('margin').value

        self.last_update_time_ns = None
        self.initialized = False

        self.q_pos = 0.01
        self.q_yaw = (5.0 * math.pi / 180.0) ** 2

        # topic = f'/vision_{self.landmark_color}/corners'                                                # topic of the corners of the landmark to listen to

        # self.red_vision_corners = self.create_subscription(
        #     Point2DArrayStamped,
        #     '/vision_red/corners',                                                                      # topic to listen to
        #     self.vision_corners_callback,
        #     10
        # )

        # self.cyan_vision_corners = self.create_subscription(
        #     Point2DArrayStamped,
        #     '/vision_cyan/corners',                                                                     # topic to listen to
        #     self.vision_corners_callback,
        #     10
        # )

        # self.magenta_vision_corners = self.create_subscription(
        #     Point2DArrayStamped,
        #     '/vision_magenta/corners',                                                                  # topic to listen to
        #     self.vision_corners_callback,
        #     10
        # )

        # self.green_vision_corners = self.create_subscription(
        #     Point2DArrayStamped,
        #     '/vision_green/corners',                                                                    # topic to listen to
        #     self.vision_corners_callback,
        #     10
        # )

        # self.yellow_vision_corners = self.create_subscription(
        #     Point2DArrayStamped,
        #     '/vision_yellow/corners',                                                                   # topic to listen to
        #     self.vision_corners_callback,
        #     10
        # )

        self.state = np.zeros(3)

        # self.state = np.array([-1.64, 0.0, 0.0])

        self.P = np.diag([
            1.0,                                                                                          # x variance (m^2)
            1.0,                                                                                          # y variance (m^2)
            0.1                                                                                           # theta variance (rad^2)
        ])

        self.linear_velocity = 0.0
        self.angular_velocity = 0.0

        self.odom_subscription = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        self.ekf_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/ekf_pose',
            10
        )

        self.ekf_corrected_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/ekf_corrected_pose',
            10
        )

        self.ekf_pose_timer = self.create_timer(
            0.1,  
            self.publish_ekf_pose
        )


    @staticmethod
    def load_map(map_file):
        if not map_file:
            raise ValueError('The map_file parameter must not be empty')

        try:
            with open(map_file, 'r', encoding='utf-8') as file:
                map_data = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f'Could not load landmark map "{map_file}": {error}') from error

        if not isinstance(map_data, dict):
            raise ValueError('The landmark map must contain a JSON object')

        landmarks = map_data.get('landmarks')
        if not isinstance(landmarks, dict) or not landmarks:
            raise ValueError('The landmark map must define a non-empty landmarks object')

        for color, landmark in landmarks.items():
            if not isinstance(color, str) or not isinstance(landmark, dict):
                raise ValueError('Each landmark must map a color string to an object')

            position = landmark.get('position')
            dimensions = landmark.get('dimensions')
            if not isinstance(position, dict) or not isinstance(dimensions, dict):
                raise ValueError(
                    f'Landmark "{color}" must define position and dimensions objects'
                )

            for axis in ('x', 'y', 'z'):
                value = position.get(axis)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(
                        f'Landmark "{color}" has invalid position.{axis}'
                    )

            for dimension in ('radius', 'height'):
                value = dimensions.get(dimension)
                if (
                    not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(
                        f'Landmark "{color}" has invalid dimensions.{dimension}'
                    )

        return landmarks

    def get_landmark(self, color):
        try:
            return self.landmarks[color]
        except KeyError as error:
            raise KeyError(f'No landmark of color "{color}" is in the map') from error

    def vision_corners_callback(self, msg, landmark_color):
        num_points = len(msg.points)

        self.get_logger().info(
            f'Received cornerpoints for {landmark_color}: {num_points} points'
        )

        if num_points == 0:
            self.get_logger().debug(
                f'No cornerpoints detected for {landmark_color}'
            )
            return

        if self.fx is None or self.fy is None:
            self.get_logger().error('Camera intrinsic parameters not received')
            return

        min_x = min(point.x for point in msg.points)
        max_x = max(point.x for point in msg.points)
        min_y = min(point.y for point in msg.points)
        max_y = max(point.y for point in msg.points)

        height_pixels = max_y - min_y

        if height_pixels <= 0:
            self.get_logger().warning(
                f'Invalid bounding box for {landmark_color}'
            )
            return

        # if (min_x <= self.margin or max_x >= self.image_width - self.margin or min_y <= self.margin or max_y >= self.image_height - self.margin):
        #     self.get_logger().warning(f'{landmark_color} landmark too close to image boundary')
        #     return

        center_x = (min_x + max_x) / 2.0

        landmark = self.get_landmark(landmark_color)

        landmark_x = landmark['position']['x']
        landmark_y = landmark['position']['y']
        landmark_height = landmark['dimensions']['height']

        if self.fx <= 0 or self.fy <= 0:
            self.get_logger().warning('Invalid camera calibration')
            return

        measurement = self.estimate_distance_bearing(height_pixels, center_x, self.fx, self.fy, self.cx, landmark_height)

        if measurement is None:
            return

        distance, bearing = measurement

        timestamp_ns = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )

        self.get_logger().info(
            f'VISION TIMESTAMP [{landmark_color}]: {timestamp_ns}'
        )

        self.measured_distance[landmark_color] = distance
        self.measured_bearing[landmark_color] = bearing
        self.measurement_timestamps[landmark_color] = timestamp_ns

        if not self.initialized:
            self.last_update_time_ns = timestamp_ns
            self.initialized = True

            self.get_logger().info(
                'Initialized EKF timestamp using first landmark measurement'
            )
            return

        elapsed_ns = timestamp_ns - self.last_update_time_ns

        # if elapsed_ns < 0:
        #     self.get_logger().warning(
        #         f'Late landmark measurement: '
        #         f'measurement={timestamp_ns}, '
        #         f'last_state_update={self.last_update_time_ns}, '
        #         f'difference={elapsed_ns * 1e-9:.6f} seconds'
        #     )
        #     return

        dt = elapsed_ns * 1e-9

        # if dt > 0:
        #     self.predict(dt)

        # self.get_logger().info(
        #     f'Time since last EKF update: {dt:.6f} seconds'
        # )

        if dt > 0.0:
            self.predict(dt)
            self.last_update_time_ns = timestamp_ns

        elif dt < 0.0:
            if dt > -0.05:
                self.get_logger().warning(
                    f'Accepting slightly late camera measurement: dt={dt:.6f} s'
                )
            else:
                self.get_logger().warning(
                    f'Discarding camera measurement: dt={dt:.6f} s'
                )
                return

        self.correct(
            landmark_x,
            landmark_y,
            distance,
            bearing,
            landmark_color,
        )

        self.get_logger().info(
            f'Observed {landmark_color} landmark: '
            f'distance={distance:.2f} m, '
            f'bearing={bearing:.3f} rad, '
            f'timestamp={timestamp_ns} ns'
        )

    def odom_callback(self, msg):
        self.linear_velocity = msg.twist.twist.linear.x
        self.angular_velocity = msg.twist.twist.angular.z

        timestamp_ns = (msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec)

        if not self.initialized:
            return

        previous_timestamp_ns = self.last_update_time_ns

        # Calculate elapsed time
        elapsed_ns = timestamp_ns - self.last_update_time_ns

        # Ignore out-of-order messages
        if elapsed_ns < 0:
            self.get_logger().warning(
                'Received an out-of-order odometry message'
            )
            return

        # No time has passed
        if elapsed_ns == 0:
            return

        dt = elapsed_ns * 1e-9

        self.predict(dt)

        self.last_update_time_ns = timestamp_ns

        self.get_logger().info(
            f'Odom: v={self.linear_velocity:.3f} m/s, '
            f'omega={self.angular_velocity:.3f} rad/s, '
            f'dt={dt:.6f} s, '
            f'Odom timestamp={timestamp_ns}, '
            f'previous state timestamp={previous_timestamp_ns}, '
        )

    def get_measurement_covariance(self, distance):

        if 1.0 <= distance < 4.0:
            var_r = 0.045547
            var_bearing = 0.00001468

        elif 4.0 <= distance < 6.5:
            var_r = 0.197681
            var_bearing = 0.00003505

        elif 6.5 <= distance <= 15.0:
            var_r = 0.693061
            var_bearing = 0.00002313

        else:
            self.get_logger().warning(
                f'Distance {distance:.2f} m outside calibrated range'
            )
            return None

        return np.diag([var_r, var_bearing])

    @staticmethod
    def estimate_distance_bearing(height_pixels, center_x, fx, fy, cx, landmark_height):
        if height_pixels <= 0:
            return None

        theta = math.atan((cx - center_x) / fx)

        distance = ((fy * landmark_height) / (height_pixels * math.cos(theta)))

        return distance, theta

    def camera_info_callback(self, msg):
        self.fx = msg.p[0]
        self.cx = msg.p[2]
        self.fy = msg.p[5]
        self.cy = msg.p[6]

        if self.fx <= 0 or self.fy <= 0:
            self.get_logger().warning('Invalid camera intrinsic parameters')
            self.fx = None
            self.fy = None
            return

        self.get_logger().info(
            f'Camera calibration received: '
            f'fx={self.fx:.2f}, fy={self.fy:.2f}, '
            f'cx={self.cx:.2f}, cy={self.cy:.2f}'
        )

    def predict(self, dt):
        """Predict robot pose using the latest odometry velocities."""

        if dt <= 0.0:                                                                                     # No prediction needed if no time has elapsed
            return

        x, y, theta = self.state

        v = self.linear_velocity
        omega = self.angular_velocity

        # Avoid division by zero when angular velocity is very small
        if abs(omega) < 1e-6:

            # Straight-line motion
            self.state[0] = x + v * dt * math.cos(theta)
            self.state[1] = y + v * dt * math.sin(theta)
            self.state[2] = theta

            # Jacobian of the motion model
            F = np.array([
                [1.0, 0.0, -v * dt * math.sin(theta)],
                [0.0, 1.0,  v * dt * math.cos(theta)],
                [0.0, 0.0,  1.0]
            ])

        else:

            # Circular-arc motion
            new_theta = theta + omega * dt

            self.state[0] = (x + (v / omega) * (math.sin(new_theta) - math.sin(theta)))

            self.state[1] = (y + (v / omega) * (math.cos(theta) - math.cos(new_theta)))

            self.state[2] = new_theta

            # Jacobian of the motion model
            F = np.array([
                [
                    1.0, 0.0,
                    (v / omega) *
                    (math.cos(new_theta) - math.cos(theta))
                ],
                [
                    0.0, 1.0,
                    (v / omega) *
                    (math.sin(new_theta) - math.sin(theta))
                ],
                [0.0, 0.0, 1.0]
            ])


        Q = np.diag([
            self.q_pos * dt,
            self.q_pos * dt,
            self.q_yaw * dt
        ])

        self.P = F @ self.P @ F.T + Q

        # Normalize heading to [-pi, pi]
        self.state[2] = math.atan2(
            math.sin(self.state[2]),
            math.cos(self.state[2])
        )

        self.get_logger().info(
            f'PREDICTION: '
            f'x={self.state[0]:.4f}, '
            f'y={self.state[1]:.4f}, '
            f'theta={self.state[2]:.4f}, '
            f'P_diag={np.diag(self.P)}'
        )

        return F


    def measurement_model(self, landmark_x, landmark_y):
        """Predict landmark distance and bearing from the camera pose."""

        camera_x, camera_y, camera_theta = self.state

        dx = landmark_x - camera_x
        dy = landmark_y - camera_y

        q = dx**2 + dy**2

        if q < 1e-4:
            self.get_logger().warning(
                'Landmark too close to robot; skipping measurement'
            )
            return None

        predicted_distance = math.sqrt(dx**2 + dy**2)

        predicted_bearing = math.atan2(dy, dx) - camera_theta

        predicted_bearing = math.atan2(math.sin(predicted_bearing), math.cos(predicted_bearing))

        return np.array([
            predicted_distance,
            predicted_bearing
        ])

    def measurement_jacobian(self, landmark_x, landmark_y):
        camera_x, camera_y, camera_theta = self.state

        dx = landmark_x - camera_x
        dy = landmark_y - camera_y

        q = dx**2 + dy**2

        if q < 1e-4:
            self.get_logger().warning(
                'Landmark too close to robot; skipping measurement'
            )
            return None

        d_hat = math.sqrt(q)

        return np.array([
            [-dx / d_hat, -dy / d_hat, 0.0],
            [dy / q, -dx / q, -1.0]
        ])

    def body_to_camera(self, body_pose):
        x, y, theta = body_pose
        tx, ty = self.camera_x, self.camera_y

        return np.array([
            x + math.cos(theta) * tx - math.sin(theta) * ty,
            y + math.sin(theta) * tx + math.cos(theta) * ty,
            theta + self.camera_yaw,
        ])

    def body_to_camera_jacobian(self, body_pose):
        _, _, theta = body_pose
        tx, ty = self.camera_x, self.camera_y

        return np.array([
            [1.0, 0.0, -tx * math.sin(theta) - ty * math.cos(theta)],
            [0.0, 1.0,  tx * math.cos(theta) - ty * math.sin(theta)],
            [0.0, 0.0, 1.0],
        ])

    def camera_to_body(self, camera_pose):
        x, y, camera_theta = camera_pose
        theta = camera_theta - self.camera_yaw
        tx, ty = self.camera_x, self.camera_y

        return np.array([
            x - math.cos(theta) * tx + math.sin(theta) * ty,
            y - math.sin(theta) * tx - math.cos(theta) * ty,
            math.atan2(math.sin(theta), math.cos(theta)),
        ])

    def camera_to_body_jacobian(self, camera_pose):
        _, _, camera_theta = camera_pose
        theta = camera_theta - self.camera_yaw
        tx, ty = self.camera_x, self.camera_y

        return np.array([
            [1.0, 0.0, tx * math.sin(theta) + ty * math.cos(theta)],
            [0.0, 1.0, -tx * math.cos(theta) + ty * math.sin(theta)],
            [0.0, 0.0, 1.0],
        ])

    def correct(
        self,
        landmark_x,
        landmark_y,
        measured_distance,
        measured_bearing,
        landmark_color,
    ):
        """Correct in the camera frame, then restore the base_link estimate."""
        body_pose = self.state.copy()
        body_covariance = self.P.copy()

        J_body_to_camera = self.body_to_camera_jacobian(body_pose)
        self.state = self.body_to_camera(body_pose)
        self.P = J_body_to_camera @ body_covariance @ J_body_to_camera.T

        updated = False
        try:
            updated = self.correct_camera_frame(
                landmark_x,
                landmark_y,
                measured_distance,
                measured_bearing,
                landmark_color,
            )
        finally:
            camera_pose = self.state.copy()
            camera_covariance = self.P.copy()
            self.state = self.camera_to_body(camera_pose)
            J_camera_to_body = self.camera_to_body_jacobian(camera_pose)
            self.P = J_camera_to_body @ camera_covariance @ J_camera_to_body.T
            self.P = (self.P + self.P.T) / 2.0

        if updated:
            self.get_logger().info(
                f'Corrected base_link state [{landmark_color}]: '
                f'x={self.state[0]:.3f} m, '
                f'y={self.state[1]:.3f} m, '
                f'theta={self.state[2]:.4f} rad'
            )

            self.publish_ekf_pose(corrected=True)

    def correct_camera_frame(
        self,
        landmark_x,
        landmark_y,
        measured_distance,
        measured_bearing,
        landmark_color,
    ):
        """Apply the EKF innovation update while state and covariance are camera-frame."""
        z_hat = self.measurement_model(landmark_x, landmark_y)
        if z_hat is None:
            return False

        self.get_logger().info(
            f'Predicted measurement [{landmark_color}]: distance={z_hat[0]:.3f} m, '
            f'bearing={z_hat[1]:.4f} rad'
        )

        H = self.measurement_jacobian(landmark_x, landmark_y)
        if H is None:
            return False

        z = np.array([
            measured_distance,
            measured_bearing
        ])

        innovation = z - z_hat
        innovation[1] = math.atan2(
            math.sin(innovation[1]),
            math.cos(innovation[1])
        )

        self.get_logger().info(
            f'Measured [{landmark_color}]: distance={z[0]:.3f} m, '
            f'bearing={z[1]:.4f} rad | '
            f'Innovation: distance={innovation[0]:.3f} m, '
            f'bearing={innovation[1]:.4f} rad'
        )

        # Get measurement covariance based on measured distance
        R = self.get_measurement_covariance(measured_distance)
        if R is None:
            return False

        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.state = self.state + K @ innovation
        self.state[2] = math.atan2(
            math.sin(self.state[2]),
            math.cos(self.state[2])
        )

        I = np.eye(3)
        A = I - K @ H

        self.P = A @ self.P @ A.T + K @ R @ K.T

        # Maintain covariance symmetry
        self.P = (self.P + self.P.T) / 2.0

        self.get_logger().info(
            f'Corrected camera_rgb_frame state [{landmark_color}]: '
            f'x={self.state[0]:.3f} m, '
            f'y={self.state[1]:.3f} m, '
            f'theta={self.state[2]:.4f} rad'
        )

        self.get_logger().info(
            f'Updated camera-frame covariance P:\n{self.P}'
        )

        return True

    def publish_ekf_pose(self, corrected=False):
        """Publish the estimated robot pose and covariance."""

        if self.last_update_time_ns is None:
            return

        x, y, theta = self.state

        msg = PoseWithCovarianceStamped()

        msg.header.stamp = Time(
            nanoseconds=int(self.last_update_time_ns)
        ).to_msg()
        msg.header.frame_id = 'map'

        # Position
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = 0.0

        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = math.sin(theta / 2.0)
        msg.pose.pose.orientation.w = math.cos(theta / 2.0)

        covariance = np.zeros((6, 6))

        covariance[2, 2] = 1e6
        covariance[3, 3] = 1e6
        covariance[4, 4] = 1e6

        indices = [0, 1, 5]

        for i in range(3):
            for j in range(3):
                covariance[indices[i], indices[j]] = self.P[i, j]

        msg.pose.covariance = covariance.flatten().tolist()

        if corrected:
            self.ekf_corrected_pose_pub.publish(msg)
            self.get_logger().info('Published corrected EKF pose')
        else:
            self.ekf_pose_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = EKFLocalization()
        rclpy.spin(node)
    except (ValueError, KeyError) as error:
        if node is not None:
            node.get_logger().fatal(str(error))
        else:
            print(f'Failed to initialize EKF localization: {error}')
        raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
