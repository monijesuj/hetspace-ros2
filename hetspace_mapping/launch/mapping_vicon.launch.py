"""Launch: D435i + Vicon pose + HetSpace semantic mapper (wheeled robot).

Vicon publishes vicon/World->vicon_subject TF via vicon_bridge2; we add a
static TF from vicon_subject -> camera_link so the mapper's lookup chain
resolves, and bridge map -> vicon/World for RViz compatibility.

Camera TF offset (vicon_subject -> camera_link) is fully parameterized so
the mount position can be set at launch time without editing this file.
Measure the offset on the physical robot and pass it as launch arguments.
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

    # Must match the frame_id published by vicon_bridge2.
    vicon_subject = DeclareLaunchArgument(
        'vicon_subject', default_value='vicon/wheeled_robot',
        description='Vicon rigid-body frame published by vicon_bridge2.',
    )

    # Camera mount offset: vicon_subject -> camera_link.
    # Measure these on the physical robot and pass them as arguments.
    cam_x     = DeclareLaunchArgument('cam_x',     default_value='0.15')
    cam_y     = DeclareLaunchArgument('cam_y',     default_value='0.0')
    cam_z     = DeclareLaunchArgument('cam_z',     default_value='0.15')
    cam_roll  = DeclareLaunchArgument('cam_roll',  default_value='0.0')
    cam_pitch = DeclareLaunchArgument('cam_pitch', default_value='0.0')
    cam_yaw   = DeclareLaunchArgument('cam_yaw',   default_value='0.0')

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
            # D435i: 640x480 is the native RGB resolution; 30 fps is safe on USB3.
            'rgb_camera.color_profile': '640x480x30',
            'depth_module.depth_profile': '640x480x30',
            'rgb_camera.auto_exposure_priority': 'false',
        }.items(),
    )

    vicon = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('vicon_bridge2'), 'launch', 'vicon.launch.py',
        ]))
    )

    # Bridge the standard ROS 'map' frame to the Vicon origin for RViz.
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

    # Connect the Vicon rigid-body to the camera mount.
    static_body_to_cam = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_body_to_camera',
        arguments=[
            '--x',     LaunchConfiguration('cam_x'),
            '--y',     LaunchConfiguration('cam_y'),
            '--z',     LaunchConfiguration('cam_z'),
            '--roll',  LaunchConfiguration('cam_roll'),
            '--pitch', LaunchConfiguration('cam_pitch'),
            '--yaw',   LaunchConfiguration('cam_yaw'),
            '--frame-id',       LaunchConfiguration('vicon_subject'),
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
        cam_x, cam_y, cam_z, cam_roll, cam_pitch, cam_yaw,
        realsense,
        vicon,
        static_map_to_vicon,
        static_body_to_cam,
        mapper,
    ])
