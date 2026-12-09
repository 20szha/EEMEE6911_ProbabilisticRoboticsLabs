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
from geometry_msgs.msg import Pose
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import PoseArray
import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped
from visualization_msgs.msg import Marker, MarkerArray

heartbeat_period = 0.1

class ParticleFiltering(Node):

    def __init__(self):
        super().__init__('particle_filtering')

        default_map_file = os.path.join(get_package_share_directory('prob_rob_labs'), 'config', 'landmark_map.json')
        self.declare_parameter('map_file', default_map_file)
        map_file = self.get_parameter('map_file').get_parameter_value().string_value
        self.landmarks = self.load_map(map_file)

        self.get_logger().info(
            f'Loaded {len(self.landmarks)} landmarks from {map_file} '
        )

        self.declare_parameter('particle_count', 5000)
        self.declare_parameter('x_min', -13.0)
        self.declare_parameter('x_max', 10.0)
        self.declare_parameter('y_min', -6.5)
        self.declare_parameter('y_max', 6.5)
        self.declare_parameter('robot_radius', 0.25)
        self.declare_parameter('safety_margin', 0.05)
        self.declare_parameter('random_seed', 2026)

        self.particle_count = int(self.get_parameter('particle_count').value)
        self.x_min = float(self.get_parameter('x_min').value)
        self.x_max = float(self.get_parameter('x_max').value)
        self.y_min = float(self.get_parameter('y_min').value)
        self.y_max = float(self.get_parameter('y_max').value)
        self.robot_radius = float(self.get_parameter('robot_radius').value)
        self.safety_margin = float(self.get_parameter('safety_margin').value)
        random_seed = int(self.get_parameter('random_seed').value)

        if self.particle_count <= 0:
            raise ValueError('particle_count must be positive')
        if not all(math.isfinite(value) for value in (
            self.x_min, self.x_max, self.y_min, self.y_max
        )):
            raise ValueError('Particle bounds must be finite')
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError('Particle bounds must have min < max')
        if (
            not math.isfinite(self.robot_radius)
            or self.robot_radius < 0.0
            or not math.isfinite(self.safety_margin)
            or self.safety_margin < 0.0
        ):
            raise ValueError('Robot radius and safety margin must be non-negative')

        self.rng = np.random.default_rng(
            None if random_seed < 0 else random_seed
        )
        self.initialize_particles()
        self.get_logger().info(
            f'Initialized {self.particle_count} particles in '
            f'x=[{self.x_min}, {self.x_max}], y=[{self.y_min}, {self.y_max}]'
        )

        # Visualization parameters
        self.declare_parameter('initialization_only', False)
        self.declare_parameter('publish_rate', 2.0)

        self.initialization_only = self.get_parameter('initialization_only').value

        publish_rate = float(self.get_parameter('publish_rate').value)

        if publish_rate <= 0:
            raise ValueError('publish_rate must be positive')
        
        # Landmark visualization publisher
        self.landmarks_pub = self.create_publisher(
            MarkerArray,
            '/particle_filter/landmarks',
            10
        )

        self.landmarks_timer = self.create_timer(
            1.0,
            self.publish_landmarks
        )

        # Particle cloud publisher
        self.particles_pub = self.create_publisher(
            PoseArray,
            '/particle_filter/particles',
            10
        )

        # Periodically publish the particle cloud
        self.particles_timer = self.create_timer(
            1.0 / publish_rate,
            self.publish_particles
        )

        # Allow visualization before the PF is complete
        if self.initialization_only:
            self.get_logger().info(
                'Initialization-only mode: '
                'publishing particles without filter updates.'
            )
            return

        self.camera_info = None
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera_info',
            self.camera_info_callback,
            10,
        )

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
        
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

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

        return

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

    def initialize_particles(self):
        accepted_positions = []
        accepted_count = 0

        for _ in range(100):
            batch_size = max(1000, 2 * (self.particle_count - accepted_count))
            candidates = np.column_stack((
                self.rng.uniform(self.x_min, self.x_max, batch_size),
                self.rng.uniform(self.y_min, self.y_max, batch_size),
            ))
            valid = np.ones(batch_size, dtype=bool)

            for landmark in self.landmarks.values():
                position = landmark['position']
                clearance = (
                    landmark['dimensions']['radius']
                    + self.robot_radius
                    + self.safety_margin
                )
                dx = candidates[:, 0] - position['x']
                dy = candidates[:, 1] - position['y']
                valid &= dx * dx + dy * dy >= clearance * clearance

            valid_positions = candidates[valid]
            remaining = self.particle_count - accepted_count
            selected = valid_positions[:remaining]
            if len(selected):
                accepted_positions.append(selected)
                accepted_count += len(selected)

            if accepted_count == self.particle_count:
                break

        if accepted_count != self.particle_count:
            raise RuntimeError(
                'Could not initialize all particles in the configured bounds; '
                'check the bounds and obstacle clearances'
            )

        positions = np.concatenate(accepted_positions, axis=0)
        yaws = self.rng.uniform(-math.pi, math.pi, self.particle_count)
        self.particles = np.column_stack((positions, yaws))
        self.weights = np.full(
            self.particle_count,
            1.0 / self.particle_count,
        )

    def publish_particles(self):
        """Publish the current particle cloud for RViz."""

        msg = PoseArray()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'

        for x, y, yaw in self.particles:

            pose = Pose()

            # Particle position
            pose.position.x = float(x)
            pose.position.y = float(y)
            pose.position.z = 0.0

            # Convert yaw to quaternion
            pose.orientation.x = 0.0
            pose.orientation.y = 0.0
            pose.orientation.z = math.sin(yaw / 2.0)
            pose.orientation.w = math.cos(yaw / 2.0)

            msg.poses.append(pose)

        self.particles_pub.publish(msg)

    def spin(self):
        rclpy.spin(self)

    def publish_landmarks(self):

        msg = MarkerArray()

        colors = {
            'red':     (1.0, 0.0, 0.0),
            'green':   (0.0, 1.0, 0.0),
            'yellow':  (1.0, 1.0, 0.0),
            'magenta': (1.0, 0.0, 1.0),
            'cyan':    (0.0, 1.0, 1.0),
        }

        stamp = self.get_clock().now().to_msg()

        for i, (color, landmark) in enumerate(
            self.landmarks.items()
        ):

            position = landmark['position']
            dimensions = landmark['dimensions']

            marker = Marker()

            marker.header.frame_id = 'map'
            marker.header.stamp = stamp

            marker.ns = 'landmarks'
            marker.id = i

            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD

            # Landmark position
            marker.pose.position.x = float(position['x'])
            marker.pose.position.y = float(position['y'])
            marker.pose.position.z = float(position['z'])

            marker.pose.orientation.w = 1.0

            # Landmark dimensions
            marker.scale.x = 2.0 * dimensions['radius']
            marker.scale.y = 2.0 * dimensions['radius']
            marker.scale.z = dimensions['height']

            # Landmark color
            r, g, b = colors.get(color, (1.0, 1.0, 1.0))

            marker.color.r = r
            marker.color.g = g
            marker.color.b = b
            marker.color.a = 1.0

            msg.markers.append(marker)

            # Landmark text label
            label = Marker()

            label.header.frame_id = 'map'
            label.header.stamp = stamp

            label.ns = 'landmark_labels'
            label.id = i

            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD

            label.pose.position.x = float(position['x'])
            label.pose.position.y = float(position['y'])
            label.pose.position.z = (
                position['z'] + dimensions['height'] / 2.0 + 0.3
            )

            label.pose.orientation.w = 1.0

            label.scale.z = 0.3
        self.landmarks_pub.publish(msg)

def main():
    rclpy.init()
    particle_filtering = ParticleFiltering()
    particle_filtering.spin()
    particle_filtering.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
