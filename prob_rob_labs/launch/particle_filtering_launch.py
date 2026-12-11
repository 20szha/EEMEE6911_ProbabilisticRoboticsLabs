from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    defaults = {
        'use_sim_time': 'true',
        'initialization_only': 'false',
        'particle_count': '5000',
        'publish_rate': '2.0',
        'random_seed': '2026',
        # add parameters that can be changed from the command line
        'likelihood_model': 'gaussian',
        'lut_file': 'config/empirical_lut.npz',
        'landmarks_used': 'all',
        'reject_edge': 'true',
        'min_update_interval': '0.2',
        'sigma_range_floor': '0.2',
        'sigma_bearing_floor': '0.05',
        'jitter_xy': '0.03',
        'jitter_yaw': '0.01',
        'initialization_delay': '3.0',
    }

    arguments = [
        DeclareLaunchArgument(name, default_value=value)
        for name, value in defaults.items()
    ]

    parameter_types = {
        'use_sim_time': bool,
        'initialization_only': bool,
        'particle_count': int,
        'publish_rate': float,
        'random_seed': int,
        'likelihood_model': str,
        'lut_file': str,
        'landmarks_used': str,
        'reject_edge': bool,
        'min_update_interval': float,
        'sigma_range_floor': float,
        'sigma_bearing_floor': float,
        'jitter_xy': float,
        'jitter_yaw': float,
        'initialization_delay': float,
    }

    parameters = {
        name: ParameterValue(
            LaunchConfiguration(name),
            value_type=value_type
        )
        for name, value_type in parameter_types.items()
    }

    particle_filter_node = Node(
        package='prob_rob_labs',
        executable='particle_filtering',
        name='particle_filtering',
        output='screen',
        parameters=[parameters]
    )

    return LaunchDescription(
        arguments + [particle_filter_node]
    )