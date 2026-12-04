import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
import math

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Float64

from message_filters import ApproximateTimeSynchronizer, Subscriber
from tf2_ros import (
    Buffer,
    ConnectivityException,
    ExtrapolationException,
    LookupException,
    TransformListener,
)
from tf2_geometry_msgs import do_transform_pose

heartbeat_period = 0.1

class EkfLocalizationError(Node):

    def __init__(self):
        super().__init__('ekf_localization_error')
        self.log = self.get_logger()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        ground_truth_sub = Subscriber(
            self, PoseStamped, '/tb3/ground_truth/pose'
        )
        ekf_sub = Subscriber(
            self, PoseWithCovarianceStamped, '/ekf_pose'
        )

        self.pose_sync = ApproximateTimeSynchronizer(
            [ground_truth_sub, ekf_sub],
            queue_size=20,
            slop=0.05,
        )

        self.pose_sync.registerCallback(self.synchronized_pose_callback)

        self.position_error_pub = self.create_publisher(
            Float64,
            '/ekf_error/position',
            10
        )

        self.orientation_error_pub = self.create_publisher(
            Float64,
            '/ekf_error/orientation',
            10
        )

        # self.timer = self.create_timer(heartbeat_period, self.heartbeat)

    # def heartbeat(self):
    #     self.log.info('heartbeat')

    def spin(self):
        rclpy.spin(self)

    @staticmethod
    def quaternion_to_yaw(orientation):
        """Convert a quaternion into a yaw angle."""

        x = orientation.x
        y = orientation.y
        z = orientation.z
        w = orientation.w

        sin_yaw = 2.0 * (w * z + x * y)
        cos_yaw = 1.0 - 2.0 * (y**2 + z**2)

        return math.atan2(sin_yaw, cos_yaw)

    def synchronized_pose_callback(self, ground_truth_msg, ekf_msg):
        try:
            transform = self.tf_buffer.lookup_transform(
                ekf_msg.header.frame_id,
                ground_truth_msg.header.frame_id,
                Time.from_msg(ground_truth_msg.header.stamp),
                timeout=Duration(seconds=0.1),
            )
            ground_truth_in_ekf_frame = do_transform_pose(
                ground_truth_msg.pose,
                transform,
            )
        except (
            LookupException,
            ConnectivityException,
            ExtrapolationException,
        ) as error:
            self.log.warning(
                f'Could not transform ground truth from '
                f'{ground_truth_msg.header.frame_id} to '
                f'{ekf_msg.header.frame_id}: {error}'
            )
            return

        self.calculate_error(
            ground_truth_in_ekf_frame,
            ekf_msg.pose.pose,
        )

    def calculate_error(self, ground_truth_pose, ekf_pose):
        gt_position = ground_truth_pose.position
        ekf_position = ekf_pose.position

        dx = ekf_position.x - gt_position.x
        dy = ekf_position.y - gt_position.y

        position_error = math.sqrt(dx**2 + dy**2)

        gt_yaw = self.quaternion_to_yaw(
            ground_truth_pose.orientation
        )

        ekf_yaw = self.quaternion_to_yaw(
            ekf_pose.orientation
        )

        orientation_error = math.atan2(
            math.sin(ekf_yaw - gt_yaw),
            math.cos(ekf_yaw - gt_yaw)
        )

        orientation_error = abs(orientation_error)

        position_msg = Float64()
        position_msg.data = position_error
        self.position_error_pub.publish(position_msg)

        orientation_msg = Float64()
        orientation_msg.data = orientation_error
        self.orientation_error_pub.publish(orientation_msg)

        self.log.info(
            f'Position error: {position_error:.3f} m | '
            f'Orientation error: {math.degrees(orientation_error):.2f} deg'
        )


def main():
    rclpy.init()
    ekf_localization_error = EkfLocalizationError()
    ekf_localization_error.spin()
    ekf_localization_error.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
