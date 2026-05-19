"""VLM client only — for ground-testing the dev-machine connection.

Run this to verify the Jetson can reach the SpaceOm/Qwen HTTP server before
bringing up the rest of the robot stack:

    ros2 launch hetspace_nav vlm_only.launch.py vlm_url:=http://192.168.50.185:8008

Then from another terminal:
    ros2 service list | grep vlm
    # Hand-craft a request once the service shows up.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('hetspace_nav')
    params_file = os.path.join(pkg, 'config', 'nav_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('vlm_url',
                              default_value='http://192.168.50.185:8008'),
        Node(
            package='hetspace_nav',
            executable='vlm_client_node.py',
            name='vlm_client_node',
            output='screen',
            emulate_tty=True,
            parameters=[
                params_file,
                {'base_url': LaunchConfiguration('vlm_url')},
            ],
        ),
    ])
