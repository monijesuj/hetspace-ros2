"""Single-shot demo: full real-robot stack + naive goto-object navigator.

Brings up RealSense + Vicon + semantic_mapper + unitree_driver + discrete
action controller, then starts goto_object_node which:
  1. Issues STAND_UP.
  2. Drives toward the closest detected `goal_class` instance.
  3. Stops when within `stop_distance_m` of it AND facing it.

Usage:
    xvfb-run -a ros2 launch hetspace_discrete_ctrl goto_object.launch.py goal_class:=chair
    xvfb-run -a ros2 launch hetspace_discrete_ctrl goto_object.launch.py goal_class:=couch stop_distance_m:=1.5
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os


def generate_launch_description():
    args = [
        DeclareLaunchArgument('goal_class',      default_value='chair'),
        DeclareLaunchArgument('stop_distance_m', default_value='1.0'),
        DeclareLaunchArgument('vicon_subject',   default_value='vicon/unitree'),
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

    goto = Node(
        package='hetspace_discrete_ctrl',
        executable='goto_object.py',
        name='goto_object_node',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'goal_class':      LaunchConfiguration('goal_class'),
            'stop_distance_m': LaunchConfiguration('stop_distance_m'),
            'robot_frame':     LaunchConfiguration('vicon_subject'),
        }],
    )

    return LaunchDescription([*args, real_robot, goto])
