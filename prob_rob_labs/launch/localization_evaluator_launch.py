from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = {
        'use_sim_time': 'true',
        'estimate_topic': '/particle_filter/pose',
        'output_csv': 'localization_error.csv',
    }
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in args.items()] + [
            Node(
                package='prob_rob_labs',
                executable='localization_evaluator',
                name='localization_evaluator',
                output='screen',
                parameters=[{name: LaunchConfiguration(name) for name in args}],
            )
        ]
    )
