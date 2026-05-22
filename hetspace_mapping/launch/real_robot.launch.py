"""HetSpace single-agent real-robot bringup — wheeled robot (Jetson Orin Nano).

Composes:
  - mapping_vicon.launch.py     (RealSense D435i + Vicon + static TFs + semantic_mapper)
  - discrete_ctrl_launch.py     (discrete_action_node; no robot-specific driver)

The robot's base driver (diff-drive controller publishing /cmd_vel) is
expected to be running independently before this launch file is invoked.

After this launch, a planner on the same ROS_DOMAIN_ID can:
  - read   /camera/color/image_raw, /camera/aligned_depth_to_color/image_raw,
           /map/occupancy, /map/semantic_id, /map/target_poses,
           TF (map -> vicon/wheeled_robot)
  - write  /cmd/discrete_action  (DiscreteCmd)
  - listen /ctrl/status          (ActionStatus)
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
import os


def generate_launch_description():
    vicon_subject = DeclareLaunchArgument(
        'vicon_subject', default_value='vicon/wheeled_robot',
        description='TF frame published by vicon_bridge2 for the robot rigid body.',
    )
    cam_x     = DeclareLaunchArgument('cam_x',     default_value='0.15')
    cam_y     = DeclareLaunchArgument('cam_y',     default_value='0.0')
    cam_z     = DeclareLaunchArgument('cam_z',     default_value='0.15')
    cam_roll  = DeclareLaunchArgument('cam_roll',  default_value='0.0')
    cam_pitch = DeclareLaunchArgument('cam_pitch', default_value='0.0')
    cam_yaw   = DeclareLaunchArgument('cam_yaw',   default_value='0.0')

    mapping = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('hetspace_mapping'),
            'launch', 'mapping_vicon.launch.py',
        )),
        launch_arguments={
            'vicon_subject': LaunchConfiguration('vicon_subject'),
            'cam_x':         LaunchConfiguration('cam_x'),
            'cam_y':         LaunchConfiguration('cam_y'),
            'cam_z':         LaunchConfiguration('cam_z'),
            'cam_roll':      LaunchConfiguration('cam_roll'),
            'cam_pitch':     LaunchConfiguration('cam_pitch'),
            'cam_yaw':       LaunchConfiguration('cam_yaw'),
        }.items(),
    )

    control = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('hetspace_discrete_ctrl'),
            'launch', 'discrete_ctrl_launch.py',
        )),
    )

    return LaunchDescription([
        vicon_subject,
        cam_x, cam_y, cam_z, cam_roll, cam_pitch, cam_yaw,
        mapping,
        control,
    ])
