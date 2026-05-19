"""HetSpace single-agent real-robot bringup (Jetson side).

Composes:
  - mapping_vicon.launch.py     (RealSense + Vicon + static TFs + semantic_mapper)
  - discrete_ctrl_launch.py     (unitree_driver + discrete_action_node)

After this launch, a dev-machine planner on the same ROS_DOMAIN_ID can:
  - read   /camera/color/image_raw, /camera/aligned_depth_to_color/image_raw,
           /map/occupancy, /map/semantic_id, /map/target_poses, TF (map -> vicon/unitree)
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
        'vicon_subject', default_value='vicon/unitree',
        description='TF frame published by vicon_bridge2 for the robot rigid body.',
    )

    mapping = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('hetspace_mapping'),
            'launch', 'mapping_vicon.launch.py',
        )),
        launch_arguments={'vicon_subject': LaunchConfiguration('vicon_subject')}.items(),
    )

    control = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('hetspace_discrete_ctrl'),
            'launch', 'discrete_ctrl_launch.py',
        )),
    )

    return LaunchDescription([vicon_subject, mapping, control])
