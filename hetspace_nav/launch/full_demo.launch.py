"""Full HetSpace demo: real-robot stack + VLM-driven object-goal orchestrator.

Brings up the existing real-robot bringup (RealSense + Vicon + semantic
mapper + Unitree driver + discrete-action controller) and adds:
  - vlm_client_node:        ROS service wrapping the remote SpaceOm/Qwen
                            HTTP server on the dev machine.
  - nav_orchestrator_node:  state-machine that calls the VLM at decision
                            points and drives the discrete action layer.

Usage:
    xvfb-run -a ros2 launch hetspace_nav full_demo.launch.py goal_class:=chair
    xvfb-run -a ros2 launch hetspace_nav full_demo.launch.py \
        goal_class:=couch vlm_url:=http://192.168.50.185:8008
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg = get_package_share_directory('hetspace_nav')
    params_file = os.path.join(pkg, 'config', 'nav_params.yaml')

    args = [
        DeclareLaunchArgument('goal_class',     default_value='chair'),
        DeclareLaunchArgument('stop_distance_m', default_value='1.0'),
        DeclareLaunchArgument('vicon_subject',  default_value='vicon/unitree'),
        DeclareLaunchArgument('vlm_url',
                              default_value='http://localhost:8008'),
        DeclareLaunchArgument('vlm_enabled',    default_value='true'),
        DeclareLaunchArgument('params_file',    default_value=params_file),
    ]

    real_robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('hetspace_mapping'),
            'launch', 'real_robot.launch.py',
        )),
        launch_arguments={
            'vicon_subject': LaunchConfiguration('vicon_subject'),
        }.items(),
    )

    vlm_client = Node(
        package='hetspace_nav',
        executable='vlm_client_node.py',
        name='vlm_client_node',
        output='screen',
        emulate_tty=True,
        parameters=[
            LaunchConfiguration('params_file'),
            {'base_url': LaunchConfiguration('vlm_url')},
        ],
    )

    orchestrator = Node(
        package='hetspace_nav',
        executable='nav_orchestrator_node.py',
        name='nav_orchestrator_node',
        output='screen',
        emulate_tty=True,
        parameters=[
            LaunchConfiguration('params_file'),
            {
                'goal_class':      LaunchConfiguration('goal_class'),
                'stop_distance_m': ParameterValue(
                    LaunchConfiguration('stop_distance_m'), value_type=float),
                'robot_frame':     LaunchConfiguration('vicon_subject'),
                'vlm_enabled':     ParameterValue(
                    LaunchConfiguration('vlm_enabled'), value_type=bool),
            },
        ],
    )

    return LaunchDescription([*args, real_robot, vlm_client, orchestrator])
