"""Launch the map-driven EKF localization node."""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node


def generate_launch_description():
    """Build the launch description for EKF localization."""
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    default_map_file = os.path.join(
        get_package_share_directory('prob_rob_labs'),
        'config',
        'landmark_map.json',
    )
    map_file = LaunchConfiguration('map_file', default=default_map_file)

    declare_use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Set to true for simulation',
    )

    declare_map_file = DeclareLaunchArgument(
        'map_file',
        default_value=default_map_file,
        description='Path to the JSON landmark map',
    )
    declare_margin = DeclareLaunchArgument(
        'margin',
        default_value='10',
        description='Ignored image boundary margin in pixels',
    )
    declare_pixel_stddev = DeclareLaunchArgument(
        'pixel_stddev',
        default_value='1.0',
        description=(
            'Assumed standard deviation of each detected box edge in pixels'
        ),
    )
    declare_odometry_topic = DeclareLaunchArgument(
        'odometry_topic',
        default_value='/odom',
        description='Odometry topic used for EKF prediction',
    )
    declare_output_topic = DeclareLaunchArgument(
        'output_topic',
        default_value='/ekf_localization/pose',
        description='Topic for the fused pose estimate',
    )
    declare_camera_offset_x = DeclareLaunchArgument(
        'camera_offset_x',
        default_value='0.0',
        description='Camera mounting x offset from base_link in meters',
    )
    declare_camera_offset_y = DeclareLaunchArgument(
        'camera_offset_y',
        default_value='0.0',
        description='Camera mounting y offset from base_link in meters',
    )
    declare_camera_offset_yaw = DeclareLaunchArgument(
        'camera_offset_yaw',
        default_value='0.0',
        description='Camera mounting yaw offset from base_link in radians',
    )

    ekf_localization_cmd = Node(
        package='prob_rob_labs',
        executable='ekf_localization',
        name='ekf_localization',
        parameters=[{
            'map_file': map_file,
            'use_sim_time': use_sim_time,
            'margin': LaunchConfiguration('margin'),
            'pixel_stddev': LaunchConfiguration('pixel_stddev'),
            'odometry_topic': LaunchConfiguration('odometry_topic'),
            'output_topic': LaunchConfiguration('output_topic'),
            'camera_offset_x': LaunchConfiguration('camera_offset_x'),
            'camera_offset_y': LaunchConfiguration('camera_offset_y'),
            'camera_offset_yaw': LaunchConfiguration('camera_offset_yaw'),
        }]
    )

    ld = LaunchDescription()

    ld.add_action(declare_use_sim_time_arg)
    ld.add_action(declare_map_file)
    ld.add_action(declare_margin)
    ld.add_action(declare_pixel_stddev)
    ld.add_action(declare_odometry_topic)
    ld.add_action(declare_output_topic)
    ld.add_action(declare_camera_offset_x)
    ld.add_action(declare_camera_offset_y)
    ld.add_action(declare_camera_offset_yaw)
    ld.add_action(ekf_localization_cmd)

    return ld
