import json
import math
import os
import time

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
from .measurement import measure_landmark, predict_measurement, measurement_residual

from particle_filtering.likelihood import MeasurementLikelihood,update_weights
from ament_index_python.packages import get_package_share_directory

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
        self.declare_parameter('x_min', -15.0)
        self.declare_parameter('x_max', 15.0)
        self.declare_parameter('y_min', -15.0)
        self.declare_parameter('y_max', 15.0)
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
        self.start_time = time.monotonic()

        self.get_logger().info(
            f'Initialized {self.particle_count} particles in '
            f'x=[{self.x_min}, {self.x_max}], y=[{self.y_min}, {self.y_max}]'
        )
        self.get_logger().info(
            f'Particle distribution: '
            f'x=[{self.particles[:, 0].min():.2f}, '
            f'{self.particles[:, 0].max():.2f}], '
            f'y=[{self.particles[:, 1].min():.2f}, '
            f'{self.particles[:, 1].max():.2f}]'
        )
        self.get_logger().info(
            f'Particle standard deviation: '
            f'x={np.std(self.particles[:, 0]):.2f}, '
            f'y={np.std(self.particles[:, 1]):.2f}'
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

        self.particles_pub = self.create_publisher(
            PoseArray,
            '/particle_filter/particles',
            10
        )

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

        self.declare_parameter('initialization_delay', 3.0)                                             # this delay gives some time for RVIZ2 to show the initialization of particles before it they start updating
        
        self.initialization_delay = float(
            self.get_parameter('initialization_delay').value
        )

        # Filter tuning parameters
        self.declare_parameter('landmarks_used', 'all')                                                 # all, or e.g. 'cyan,red'
        self.declare_parameter('min_update_interval', 0.2)                                              # s, per landmark
        self.declare_parameter('sigma_range_floor', 0.2)                                                # m -- need to add a floor to set a minimum assumed measurement uncertainty, which makes the likelihood less sharp and reduces weight collapse when measurements are noisy or imperfect and prevents overconfident updates
        self.declare_parameter('sigma_bearing_floor', 0.05)                                             # rad -- need to add a floor to set a minimum assumed measurement uncertainty, which makes the likelihood less sharp and reduces weight collapse when measurements are noisy or imperfect and prevents overconfident updates
        self.declare_parameter('jitter_xy', 0.03)                                                       # m -- adds a small random perturbation after resampling so duplicated particles don’t remain exactly on top of one another
        self.declare_parameter('jitter_yaw', 0.01)                                                      # rad -- adds a small random perturbation after resampling so duplicated particles don’t remain exactly on top of one another

        self.min_update_interval = float(self.get_parameter('min_update_interval').value)
        self.sigma_range_floor = float(self.get_parameter('sigma_range_floor').value)
        self.sigma_bearing_floor = float(self.get_parameter('sigma_bearing_floor').value)
        self.jitter_xy = float(self.get_parameter('jitter_xy').value)
        self.jitter_yaw = float(self.get_parameter('jitter_yaw').value)

        landmarks_used = str(self.get_parameter('landmarks_used').value).strip()
        if landmarks_used.lower() in ('', 'all'):
            self.used_colors = list(self.landmarks)
        else:
            self.used_colors = [c.strip() for c in landmarks_used.split(',') if c.strip()]

        self.last_update_time = {}
        self.last_stamp = None
        self.last_pose_time = None

        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/particle_filter/pose', 10)
        self.update_ms_pub = self.create_publisher(Float64, '/particle_filter/update_ms', 10)
        self.n_eff_pub = self.create_publisher(Float64, '/particle_filter/n_eff', 10)

        self.camera_info = None
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera_info',
            self.camera_info_callback,
            10,
        )

        self.vision_subscriptions = {}

        for color in self.used_colors:
            topic = f'/vision_{color}/corners'

            self.vision_subscriptions[color] = self.create_subscription(
                Point2DArrayStamped,
                topic,
                lambda msg, landmark_color=color:                                                       # effectively defining the callback as    ----      def callback(msg, landmark_color=color):
                    self.vision_corners_callback(msg, landmark_color),                                  #                                                       self.vision_corners_callback(msg, landmark_color)
                10,
            )
        
        self.camera_x = 0.073
        self.camera_y = -0.011
        self.camera_yaw = 0.0
        
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        self.previous_odom_pose = None
        self.declare_parameter('alpha1', 0.05)
        self.declare_parameter('alpha2', 0.05)
        self.declare_parameter('alpha3', 0.05)
        self.declare_parameter('alpha4', 0.05)

        self.alpha1 = float(self.get_parameter('alpha1').value)
        self.alpha2 = float(self.get_parameter('alpha2').value)
        self.alpha3 = float(self.get_parameter('alpha3').value)
        self.alpha4 = float(self.get_parameter('alpha4').value)

        self.declare_parameter('min_motion_translation', 0.01)                                          # m -- ignore translations smaller than 1 cm since the robot wiggles in place and can cause measurements updates from insignificant movements
        self.declare_parameter('min_motion_rotation', 0.01)                                             # rad -- ignore rotations smaller than 0.01 rad since the robot wiggles in place and can cause measurements updates from insignificant movements
        self.min_motion_translation = float(self.get_parameter('min_motion_translation').value)
        self.min_motion_rotation = float(self.get_parameter('min_motion_rotation').value)

        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        self.declare_parameter('likelihood_model', 'gaussian')
        self.declare_parameter('lut_file', 'config/empirical_lut.npz')

        # Read likelihood parameters.
        self.likelihood_model = self.get_parameter('likelihood_model').value

        lut_path = self.get_parameter('lut_file').value

        # Resolve relative LUT path.
        if not os.path.isabs(lut_path):
            lut_path = os.path.join(
                get_package_share_directory('prob_rob_labs'),
                lut_path
            )

        # Initialize measurement likelihood.
        self.likelihood = MeasurementLikelihood(
            model=self.likelihood_model,
            lut_path=(
                lut_path
                if self.likelihood_model == 'empirical'
                else None
            )
        )

        self.get_logger().info(f'Likelihood model: {self.likelihood_model}')

        if not all(math.isfinite(value) and value >= 0.0 for value in (
            self.alpha1,
            self.alpha2,
            self.alpha3,
            self.alpha4
        )):
            raise ValueError('Motion model alpha parameters must be finite and non-negative')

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

        if time.monotonic() - self.start_time < self.initialization_delay:
            return

        num_points = len(msg.points)

        if num_points == 0:
            self.get_logger().debug(
                f'No cornerpoints detected for {landmark_color}'
            )
            return

        if any(value is None for value in (self.fx, self.fy, self.cx, self.cy)):
            self.get_logger().warning(
                'Waiting for complete camera calibration'
            )
            return

        # At most one update per landmark every min_update_interval seconds
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        last = self.last_update_time.get(landmark_color)
        if last is not None and 0.0 <= stamp - last < self.min_update_interval:
            return

        landmark = self.get_landmark(landmark_color)

        observation = measure_landmark(
            msg,
            self.camera_info,
            landmark
            reject_edge=self.reject_edge
        )

        if observation is None:
            return

        self.last_update_time[landmark_color] = stamp
        self.last_stamp = msg.header.stamp
        self.measurement_update(observation=observation, landmark=landmark)
    
    def calculate_effective_sample_size(self):
        """Calculate the effective number of particles."""
        return 1.0 / np.sum(self.weights ** 2)

    def camera_info_callback(self, msg):
        self.fx = msg.p[0]
        self.cx = msg.p[2]
        self.fy = msg.p[5]
        self.cy = msg.p[6]

        self.camera_info = msg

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

    def valid_positions_mask(self, positions):
        """Return a boolean mask identifying positions outside all landmarks."""

        valid = np.ones(len(positions), dtype=bool)

        for landmark in self.landmarks.values():

            position = landmark['position']

            clearance = (
                landmark['dimensions']['radius']
                + self.robot_radius
                + self.safety_margin
            )

            dx = positions[:, 0] - position['x']
            dy = positions[:, 1] - position['y']

            valid &= dx * dx + dy * dy >= clearance * clearance

        return valid

    def calculate_collision_fraction(self, start, end):
        """
        Calculate the earliest fraction of the motion at which
        a particle intersects a landmark's clearance region.

        Returns:
            Array of collision fractions.
            1.0 means no collision.
            0.0 means collision at the starting position.
        """

        count = len(start)

        displacement = end - start

        a = np.sum(displacement ** 2, axis=1)

        earliest_collision = np.ones(count)

        for landmark in self.landmarks.values():

            position = landmark['position']

            clearance = (landmark['dimensions']['radius'] + self.robot_radius + self.safety_margin)

            center = np.array([position['x'], position['y']])

            relative = start - center

            b = 2.0 * np.sum(relative * displacement, axis=1)

            c = (np.sum(relative ** 2, axis=1) - clearance ** 2)

            discriminant = b ** 2 - 4.0 * a * c

            intersects = ((a > 1e-12) & (discriminant >= 0.0))

            sqrt_discriminant = np.sqrt(np.maximum(discriminant, 0.0))

            t_entry = (-b - sqrt_discriminant) / (2.0 * np.maximum(a, 1e-12))

            collision = (
                intersects
                & (c >= 0.0)
                & (t_entry >= 0.0)
                & (t_entry <= 1.0)
            )

            # Handle particles that already start inside a clearance region.
            already_inside = c < 0.0

            t_collision = np.where(
                already_inside,
                0.0,
                np.where(collision, t_entry, 1.0)
            )

            earliest_collision = np.minimum(
                earliest_collision,
                t_collision
            )

        return earliest_collision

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

    @staticmethod
    def normalize_angle(angle):
        """Normalize an angle to [-pi, pi]."""
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def odom_callback(self, msg):
        """Calculate relative robot motion from consecutive odometry messages."""

        # Extract the robot's current position in the odom frame.
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation

        current_x = position.x
        current_y = position.y

        # Convert quaternion orientation to yaw.
        qx = orientation.x
        qy = orientation.y
        qz = orientation.z
        qw = orientation.w

        current_yaw = math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz)
        )

        current_pose = (current_x, current_y, current_yaw)

        # The first message establishes our odometry reference.
        if self.previous_odom_pose is None:
            self.previous_odom_pose = current_pose
            self.get_logger().info('Received initial odometry pose')
            return

        # Retrieve previous odometry pose.
        previous_x, previous_y, previous_yaw = self.previous_odom_pose

        # Calculate displacement in the odom frame.
        dx_odom = current_x - previous_x
        dy_odom = current_y - previous_y

        # Calculate change in orientation.
        delta_yaw = self.normalize_angle(
            current_yaw - previous_yaw
        )

        # Express translation in the robot's previous local frame.
        cos_yaw = math.cos(previous_yaw)
        sin_yaw = math.sin(previous_yaw)

        dx_body = cos_yaw * dx_odom + sin_yaw * dy_odom
        dy_body = -sin_yaw * dx_odom + cos_yaw * dy_odom

        # Decompose motion into rotation, translation, rotation.
        translation = math.hypot(dx_body, dy_body)

        # Wait until the robot has moved enough (motion accumulates meanwhile)
        if (translation < self.min_motion_translation and abs(delta_yaw) < self.min_motion_rotation):
            self.last_stamp = msg.header.stamp
            self.publish_pose()
            return

        if translation < self.min_motion_translation:
            rot1 = 0.0                                                                                  # turning in place
        else:
            rot1 = math.atan2(dy_body, dx_body)
            if abs(rot1) > math.pi / 2.0:                                                               # driving backwards
                rot1 = self.normalize_angle(rot1 - math.pi)
                translation = -translation

        rot2 = self.normalize_angle(delta_yaw - rot1)

        # Apply the measured motion to every particle.
        self.motion_update(rot1, translation, rot2)

        # Save the current pose for the next odometry message.
        self.previous_odom_pose = current_pose

        self.last_stamp = msg.header.stamp
        self.publish_pose()

    def motion_update(self, rot1, translation, rot2):
        """Apply noisy odometry motion while enforcing landmark clearance."""

        # Calculate motion uncertainty.
        rot1_variance = (self.alpha1 * rot1**2 + self.alpha2 * translation**2)

        translation_variance = (self.alpha3 * translation**2 + self.alpha4 * (rot1**2 + rot2**2))

        rot2_variance = (self.alpha1 * rot2**2+ self.alpha2 * translation**2)

        count = len(self.particles)

        # Sample independent motion noise.
        rot1_hat = rot1 + self.rng.normal(0.0, math.sqrt(rot1_variance), count)

        translation_hat = translation + self.rng.normal(0.0, math.sqrt(translation_variance), count)

        rot2_hat = rot2 + self.rng.normal(0.0, math.sqrt(rot2_variance), count)

        # Save previous particle positions
        previous_positions = self.particles[:, 0:2].copy()

        particle_yaw = self.particles[:, 2]

        # Calculate proposed positions
        proposed_positions = previous_positions.copy()

        proposed_positions[:, 0] += (translation_hat * np.cos(particle_yaw + rot1_hat))

        proposed_positions[:, 1] += (translation_hat * np.sin(particle_yaw + rot1_hat))

        # Check for collisions along the entire movement path
        collision_fraction = self.calculate_collision_fraction(previous_positions, proposed_positions)

        # Stop particles just before their first collision
        displacement = proposed_positions - previous_positions

        travel_distance = np.linalg.norm(displacement, axis=1)

        epsilon = 0.001                                                                                 # 1 mm clearance from collision boundary

        safe_fraction = np.where(
            collision_fraction < 1.0,
            np.maximum(
                0.0,
                collision_fraction - epsilon / np.maximum(travel_distance, 1e-12)
            ),
            1.0
        )

        self.particles[:, 0:2] = (previous_positions + displacement * safe_fraction[:, np.newaxis])

        # Update particle orientations.
        self.particles[:, 2] = (particle_yaw + rot1_hat + rot2_hat)

        self.particles[:, 2] = ((self.particles[:, 2] + math.pi) % (2.0 * math.pi) - math.pi)

    def get_observed_bearing(self, msg):
        """Calculate landmark bearing from the bounding rectangle of image points."""

        if len(msg.points) == 0:
            return None

        u_values = [point.x for point in msg.points]

        u_min = min(u_values)
        u_max = max(u_values)

        u_center = (u_min + u_max) / 2.0

        bearing = -math.atan2(
            u_center - self.cx,
            self.fx
        )

        return self.normalize_angle(bearing)

    def measurement_update(self, observation, landmark):
        start = time.perf_counter()

        # Predict range and bearing for every particle.
        prediction = predict_measurement(
            self.particles,
            landmark,
            camera_x=self.camera_x,
            camera_y=self.camera_y,
            camera_yaw=self.camera_yaw
        )

        # Calculate range and bearing residuals.
        residual = measurement_residual(observation, prediction)

        # Select measurement covariance using observed distance.
        covariance = self.get_measurement_covariance(observation[0])

        if covariance is None:
            return

        variances = np.diag(covariance) + np.array([                                                    # covariance contains the measurement model’s baseline variances: range variance in m² and bearing variance in rad^2 and np.diag(covariance) extracts those two values
            self.sigma_range_floor ** 2,                                                                
            self.sigma_bearing_floor ** 2
        ])

        # Calculate log likelihood for each particle.
        log_likelihood = self.likelihood.score(
            observation,
            prediction
        )

        # Update and normalize particle weights.
        weights, accepted = update_weights(
            self.weights,
            log_likelihood
        )

        if not accepted:
            self.get_logger().warning(
                'Measurement update skipped'
            )
            return

        self.weights = weights

        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            self.get_logger().warning(
                'Invalid weights; resetting to uniform weights.'
            )
            self.weights.fill(1.0 / len(self.weights))
            return

        self.weights = weights / weight_sum

        # Calculate effective sample size.
        ess = self.calculate_effective_sample_size()
        self.n_eff_pub.publish(Float64(data=float(ess)))

        if ess < self.particle_count / 2.0:
            self.systematic_resample()

        self.publish_pose(force=True)
        self.update_ms_pub.publish(Float64(data=1000.0 * (time.perf_counter() - start)))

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
            return None

        return np.diag([var_r, var_bearing])

    def systematic_resample(self):
        """Resample particles proportionally to their weights."""
        count = len(self.particles)
        positions = (
            self.rng.random() + np.arange(count)
        ) / count
        cumulative_weights = np.cumsum(self.weights)
        cumulative_weights[-1] = 1.0
        indices = np.searchsorted(
            cumulative_weights,
            positions,
            side='right',
        )

        self.particles = self.particles[indices].copy()
        self.weights.fill(1.0 / count)

        # Save valid positions before jitter
        previous_positions = self.particles[:, 0:2].copy()

        # Apply position jitter
        self.particles[:, 0:2] += self.rng.normal(
            0.0,
            self.jitter_xy,
            (count, 2)
        )

        # Reject jittered positions that violate landmark clearance
        valid = self.valid_positions_mask(
            self.particles[:, 0:2]
        )

        self.particles[~valid, 0:2] = previous_positions[~valid]

        # Apply orientation jitter.
        self.particles[:, 2] = self.normalize_angle(
            self.particles[:, 2]
            + self.rng.normal(0.0, self.jitter_yaw, count)
        )

    def publish_pose(self, force=False):
        """Publish the weighted mean pose, at most 10 times per second."""
        if self.last_stamp is None:
            return

        now = Time.from_msg(self.last_stamp).nanoseconds * 1e-9
        if (not force and self.last_pose_time is not None
                and 0.0 <= now - self.last_pose_time < 0.1):
            return
        self.last_pose_time = now

        w = self.weights
        x = float(np.dot(w, self.particles[:, 0]))
        y = float(np.dot(w, self.particles[:, 1]))
        yaw = math.atan2(
            float(np.dot(w, np.sin(self.particles[:, 2]))),
            float(np.dot(w, np.cos(self.particles[:, 2])))
        )
        dx = self.particles[:, 0] - x
        dy = self.particles[:, 1] - y
        dyaw = self.normalize_angle(self.particles[:, 2] - yaw)

        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.last_stamp
        msg.header.frame_id = 'map'
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
        covariance = [0.0] * 36                                                                         # 6 degrees of freedom so 6x6 matrix
        covariance[0] = float(np.dot(w, dx * dx))
        covariance[1] = covariance[6] = float(np.dot(w, dx * dy))
        covariance[7] = float(np.dot(w, dy * dy))
        covariance[35] = float(np.dot(w, dyaw * dyaw))
        msg.pose.covariance = covariance
        self.pose_pub.publish(msg)
        
def main():
    rclpy.init()
    particle_filtering = ParticleFiltering()
    particle_filtering.spin()
    particle_filtering.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
