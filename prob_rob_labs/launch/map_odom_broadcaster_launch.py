import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description='set to true for simulation'),
        DeclareLaunchArgument('odom_child_frame', default_value='base_footprint',
                              description='child frame of odometry'),
        Node(
            package='prob_rob_labs',
            executable='map_odom_broadcaster',
            name='map_odom_broadcaster',
            parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}, {'odom_child_frame': LaunchConfiguration('odom_child_frame')}]
        )
    ])
