from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'prob_rob_labs'

launch_files = glob('launch/*_launch.py') + \
    glob('launch/*_launch.xml') + \
    glob('launch/*.yaml') + \
    glob('launch/*.yml')

data_files=[
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    (os.path.join('share', package_name, 'worlds'), glob('worlds/*.world')),
    (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    (os.path.join('share', package_name, 'config'), glob('config/*.json')),
    (os.path.join('share', package_name, 'config'), glob('config/*.npz')),
    (os.path.join('share', package_name, 'launch'), launch_files),
]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(where='src', exclude=['test']),
    package_dir={'': 'src'},
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Ilija Hadzic',
    maintainer_email='ih2435@columbia.edu',
    description='Prob Rob Labs',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'particle_filtering = particle_filtering.particle_filtering:main',
            'map_odom_broadcaster = map_odom_broadcaster.map_odom_broadcaster:main',
            'ekf_localization_error = ekf_localization_error.ekf_localization_error:main',
            'landmark_measurement_error = landmark_measurement_error.landmark_measurement_error:main',
            'landmark_estimation = landmark_estimation.landmark_estimation:main',
            'ekf_localization = ekf_localization.ekf_localization:main',
            'localization_evaluator = localization_evaluator.localization_evaluator:main',
            'EKFOdometry = EKFOdometry.EKFOdometry:main',
            'collect_data_a3 = collect_data_a3.collect_data_a3:main',
            'collect_data = collect_data.collect_data:main',
            'noisy_feature_recorder = noisy_feature_recorder.noisy_feature_recorder:main',
            'belief_door_detector = belief_door_detector.belief_door_detector:main',
            'full_bayes_filter = full_bayes_filter.full_bayes_filter:main',
            'bayes_door_controller = bayes_door_controller.bayes_door_controller:main',
            'robot_open_door = robot_open_door.robot_open_door:main',
            'gz_twist_publisher = gz_twist_publisher.gz_twist_publisher:main',
            'image_mean_feature_x = image_mean_feature_x.image_mean_feature_x:main',
            'flaky_door_opener = flaky_door_opener.flaky_door_opener:main',
            'gz_pose_publisher = gz_pose_publisher.gz_pose_publisher:main',
            'cmd_vel_noise_injector = cmd_vel_noise_injector.cmd_vel_noise_injector:main',
            'L3a5_noisy_feature_recorder = L3a5_noisy_feature_recorder.L3a5_noisy_feature_recorder:main',
        ],
    }
)
