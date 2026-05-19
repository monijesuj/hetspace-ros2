"""Launch: D455 + Vicon pose + TrustNav semantic mapper.

Vicon publishes vicon/World->vicon_subject TF via vicon_bridge2; we add a static TF from
vicon_subject -> camera_link so the mapper's lookup chain resolves, and bridge
map -> vicon/World for RViz compatibility.
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import os


def generate_launch_description():
    pkg = get_package_share_directory('hetspace_mapping')
    params = os.path.join(pkg, 'config', 'mapper_params.yaml')
    cats = os.path.join(pkg, 'config', 'categories.yaml')

    # Must match the frame_id published by vicon_bridge2 (see vicon_bridge2/launch/vicon.launch.py).
    vicon_subject = DeclareLaunchArgument('vicon_subject', default_value='vicon/unitree')

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py',
        ])),
        launch_arguments={
            'align_depth.enable': 'true',
            'enable_color': 'true',
            'enable_depth': 'true',
            'enable_infra1': 'false',
            'enable_infra2': 'false',
            'rgb_camera.color_profile': '640x480x30',
            'depth_module.depth_profile': '640x480x30',
            'rgb_camera.auto_exposure_priority': 'false', # Forces true 30 FPS
        }.items(),
    )

    # vicon = Node(
    #     package='vicon_bridge2',
    #     executable='vicon_bridge',
    #     name='vicon_bridge',
    #     output='screen',
    # )
    vicon = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('vicon_bridge2'), 'launch', 'vicon.launch.py',
        ]))
    )

    # Bridges the standard ROS 'map' frame to the Vicon origin for RViz
    static_map_to_vicon = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_map_to_vicon',
        arguments=[
            '--x', '0', '--y', '0', '--z', '0',
            '--roll', '0', '--pitch', '0', '--yaw', '0',
            '--frame-id', 'map', '--child-frame-id', 'vicon/World',
        ],
    )

    # Connects the dynamic Vicon subject to the RealSense camera mount
    static_body_to_cam = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_body_to_camera',
        arguments=[
            '--x', '0.15', '--y', '0.0', '--z', '0.15',
            '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
            '--frame-id', LaunchConfiguration('vicon_subject'), 
            '--child-frame-id', 'camera_link',
        ],
    )

    mapper = Node(
        package='hetspace_mapping',
        executable='semantic_mapper_node',
        name='semantic_mapper',
        output='screen',
        parameters=[params, {'categories_yaml': cats, 'world_frame': 'vicon/World'}],
    )

    return LaunchDescription([
        vicon_subject,
        realsense,
        vicon,
        static_map_to_vicon,
        static_body_to_cam,
        mapper,
    ])