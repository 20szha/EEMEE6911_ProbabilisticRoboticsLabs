import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Vector3

import math
import numpy as np
from collections import deque


from nav_msgs.msg import Odometry


from geometry_msgs.msg import (
    PoseWithCovarianceStamped,
    TransformStamped,
)


from tf2_msgs.msg import TFMessage




broadcast_period = 1.0 / 30.0




class MapOdomBroadcaster(Node):


    def __init__(self):
        super().__init__('map_odom_broadcaster')


        self.log = self.get_logger()


        # Store recent odometry measurements
        self.odom_buffer = deque(maxlen=500)


        # Store the latest map -> odom transformation
        self.T_map_odom = None


        # Store corrected EKF pose until odometry is available
        self.pending_pose = None


        # Expected odometry child frame
        self.declare_parameter('odom_child_frame', 'base_footprint')
        self.odom_child_frame = self.get_parameter(
            'odom_child_frame'
        ).value


        # Subscribe to odometry
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            qos_profile_sensor_data
        )


        # Subscribe to corrected EKF pose
        self.ekf_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/ekf_corrected_pose',
            self.ekf_pose_callback,
            10
        )


        # Publish transformation directly to /tf
        self.tf_pub = self.create_publisher(
            TFMessage,
            '/tf',
            100
        )


        # Publish at 30 Hz
        self.timer = self.create_timer(
            broadcast_period,
            self.broadcast_transform
        )

        self.transform_debug_pub = self.create_publisher(
            Vector3,
            '/map_odom_transform',
            10
        )

        self.log.info('Map odom broadcaster initialized')




    def spin(self):
        rclpy.spin(self)




    @staticmethod
    def quaternion_to_yaw(orientation):


        x = orientation.x
        y = orientation.y
        z = orientation.z
        w = orientation.w


        sin_yaw = 2.0 * (w * z + x * y)
        cos_yaw = 1.0 - 2.0 * (y**2 + z**2)


        return math.atan2(sin_yaw, cos_yaw)




    @staticmethod
    def normalize_angle(theta):


        return math.atan2(
            math.sin(theta),
            math.cos(theta)
        )




    @staticmethod
    def get_timestamp_ns(msg):


        return (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )




    @staticmethod
    def pose_to_matrix(x, y, theta):


        return np.array([
            [math.cos(theta), -math.sin(theta), x],
            [math.sin(theta),  math.cos(theta), y],
            [0.0,              0.0,             1.0]
        ])




    def odom_callback(self, msg):
        """Store odometry pose and timestamp."""


        if msg.header.frame_id != 'odom':
            self.log.warning('Unexpected odometry parent frame')
            return


        if msg.child_frame_id != self.odom_child_frame:
            self.log.warning(
                f'Unexpected odometry child frame: '
                f'{msg.child_frame_id}'
            )
            return


        timestamp_ns = self.get_timestamp_ns(msg)


        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y


        theta = self.quaternion_to_yaw(
            msg.pose.pose.orientation
        )


        # Ignore out-of-order odometry messages
        if self.odom_buffer:
            if timestamp_ns <= self.odom_buffer[-1][0]:
                return


        self.odom_buffer.append(
            (timestamp_ns, x, y, theta)
        )


        # Retry pending EKF correction
        if self.pending_pose is not None:
            self.calculate_transform()




    def get_odom_pose(self, timestamp_ns):
        """Retrieve interpolated odometry pose at a given time."""


        if not self.odom_buffer:
            return None


        # Odometry at the requested time is not available yet
        if timestamp_ns > self.odom_buffer[-1][0]:
            return None


        if timestamp_ns < self.odom_buffer[0][0]:
            return None


        # Search for corresponding odometry measurements
        for i, sample in enumerate(self.odom_buffer):


            t1, x1, y1, theta1 = sample


            # Exact timestamp match
            if timestamp_ns == t1:
                return x1, y1, theta1


            # Interpolate between two odometry measurements
            if t1 > timestamp_ns and i > 0:


                t0, x0, y0, theta0 = (
                    self.odom_buffer[i - 1]
                )


                alpha = (
                    (timestamp_ns - t0) / (t1 - t0)
                )


                x = x0 + alpha * (x1 - x0)
                y = y0 + alpha * (y1 - y0)


                delta_theta = self.normalize_angle(
                    theta1 - theta0
                )


                theta = self.normalize_angle(
                    theta0 + alpha * delta_theta
                )


                return x, y, theta


        return None




    def ekf_pose_callback(self, msg):
        """Receive corrected EKF pose."""


        if msg.header.frame_id != 'map':
            self.log.warning('EKF pose must be in map frame')
            return


        self.pending_pose = msg


        self.calculate_transform()




    def calculate_transform(self):
        """Calculate map -> odom using NumPy."""


        if self.pending_pose is None:
            return


        ekf_msg = self.pending_pose


        timestamp_ns = self.get_timestamp_ns(ekf_msg)


        # Step 1: Retrieve corresponding odometry pose
        odom_pose = self.get_odom_pose(timestamp_ns)


        if odom_pose is None:


            # Discard correction if it is older than the buffer
            if self.odom_buffer:
                if timestamp_ns < self.odom_buffer[0][0]:
                    self.log.warning(
                        'EKF correction older than odometry buffer'
                    )
                    self.pending_pose = None


            return


        odom_x, odom_y, odom_theta = odom_pose


        # Step 2: Retrieve corrected EKF pose
        ekf_x = ekf_msg.pose.pose.position.x
        ekf_y = ekf_msg.pose.pose.position.y


        ekf_theta = self.quaternion_to_yaw(
            ekf_msg.pose.pose.orientation
        )


        # Step 3: Construct transformation matrices
        T_map_base = self.pose_to_matrix(
            ekf_x,
            ekf_y,
            ekf_theta
        )


        T_odom_base = self.pose_to_matrix(
            odom_x,
            odom_y,
            odom_theta
        )


        # Step 4: Calculate map -> odom
        self.T_map_odom = (
            T_map_base @ np.linalg.inv(T_odom_base)
        )


        self.pending_pose = None


        # Extract transformation for logging
        x = self.T_map_odom[0, 2]
        y = self.T_map_odom[1, 2]


        theta = math.atan2(
            self.T_map_odom[1, 0],
            self.T_map_odom[0, 0]
        )


        self.log.info(
            f'Updated map -> odom: '
            f'x={x:.3f} m, '
            f'y={y:.3f} m, '
            f'yaw={math.degrees(theta):.2f} deg'
        )




    def broadcast_transform(self):
        """Publish the stored transformation at 30 Hz."""


        if self.T_map_odom is None:
            return


        # Extract translation
        x = self.T_map_odom[0, 2]
        y = self.T_map_odom[1, 2]


        # Extract rotation
        theta = math.atan2(
            self.T_map_odom[1, 0],
            self.T_map_odom[0, 0]
        )


        # Construct transformation message
        transform = TransformStamped()


        transform.header.stamp = (
            self.get_clock().now().to_msg()
        )


        transform.header.frame_id = 'map'
        transform.child_frame_id = 'odom'


        # Translation
        transform.transform.translation.x = float(x)
        transform.transform.translation.y = float(y)
        transform.transform.translation.z = 0.0


        # Rotation: yaw -> quaternion
        transform.transform.rotation.x = 0.0
        transform.transform.rotation.y = 0.0
        transform.transform.rotation.z = math.sin(theta / 2.0)
        transform.transform.rotation.w = math.cos(theta / 2.0)


        # Package transformation into TFMessage
        tf_msg = TFMessage()
        tf_msg.transforms = [transform]


        # Publish directly to /tf
        self.tf_pub.publish(tf_msg)

        # Publish transformation data for rqt_plot
        debug_msg = Vector3()

        debug_msg.x = float(x)
        debug_msg.y = float(y)
        debug_msg.z = float(theta)

        self.transform_debug_pub.publish(debug_msg)





def main():


    rclpy.init()


    node = MapOdomBroadcaster()


    try:
        node.spin()


    except KeyboardInterrupt:
        pass


    finally:
        node.destroy_node()


        if rclpy.ok():
            rclpy.shutdown()




if __name__ == '__main__':
    main()
