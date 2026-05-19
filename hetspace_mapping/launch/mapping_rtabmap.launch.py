# """Launch: D455 + RTAB-Map RGBD SLAM + HetSpace semantic mapper.

# RTAB-Map runs rgbd_odometry (visual VO from D455) + the SLAM node. It
# publishes the map->odom->base_link->camera_color_optical_frame TF chain,
# which the semantic mapper then consumes.

# Optional: set use_imu:=true to fuse D455 IMU (BMI085) for robustness.
# """
# from ament_index_python.packages import get_package_share_directory
# from launch import LaunchDescription
# from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
# from launch.conditions import IfCondition
# from launch.launch_description_sources import PythonLaunchDescriptionSource
# from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
# from launch_ros.actions import Node
# from launch_ros.substitutions import FindPackageShare
# import os


# def generate_launch_description():
#     pkg = get_package_share_directory('hetspace_mapping')
#     params = os.path.join(pkg, 'config', 'mapper_params.yaml')
#     cats = os.path.join(pkg, 'config', 'categories.yaml')

#     use_imu = DeclareLaunchArgument('use_imu', default_value='true')

#     realsense = IncludeLaunchDescription(
#         PythonLaunchDescriptionSource(PathJoinSubstitution([
#             FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py',
#         ])),
#         launch_arguments={
#             'align_depth.enable': 'true',
#             'enable_color': 'true',
#             'enable_depth': 'true',
#             'enable_gyro': 'true',
#             'enable_accel': 'true',
#             'unite_imu_method': '2',          # linear_interpolation
#             'rgb_camera.color_profile': '640x480x30',
#             'depth_module.depth_profile': '640x480x30',
#         }.items(),
#     )

#     # RTAB-Map rgbd_odometry: visual odometry from aligned RGB-D
#     rgbd_odom = Node(
#         package='rtabmap_odom',
#         executable='rgbd_odometry',
#         name='rgbd_odometry',
#         output='screen',
#         parameters=[{
#             'frame_id': 'base_link',
#             'odom_frame_id': 'odom',
#             'publish_tf': True,
#             'approx_sync': True,
#             'wait_imu_to_init': True,
#             'Odom/Strategy': '0',   # 0=Frame-to-Map, 1=Frame-to-Frame
#             'Odom/ResetCountdown': '1',
#             'Vis/MinInliers': '15',
#         }],
#         remappings=[
#             ('rgb/image', '/camera/camera/color/image_raw'),
#             ('depth/image', '/camera/camera/aligned_depth_to_color/image_raw'),
#             ('rgb/camera_info', '/camera/camera/color/camera_info'),
#             ('imu', '/camera/camera/imu'),
#         ],
#     )

#     rtabmap = Node(
#         package='rtabmap_slam',
#         executable='rtabmap',
#         name='rtabmap',
#         output='screen',
#         parameters=[{
#             'frame_id': 'base_link',
#             'map_frame_id': 'map',
#             'odom_frame_id': 'odom',
#             'subscribe_depth': True,
#             'subscribe_rgbd': False,
#             'approx_sync': True,
#             'Mem/IncrementalMemory': 'true',
#             'Rtabmap/DetectionRate': '2',    # Hz
#         }],
#         remappings=[
#             ('rgb/image', '/camera/camera/color/image_raw'),
#             ('depth/image', '/camera/camera/aligned_depth_to_color/image_raw'),
#             ('rgb/camera_info', '/camera/camera/color/camera_info'),
#         ],
#         arguments=['--delete_db_on_start'],
#     )

#     # Static mount TF: base_link -> camera_color_optical_frame (TUNE on rig)
#     static_base_to_cam = Node(
#         package='tf2_ros',
#         executable='static_transform_publisher',
#         name='static_base_to_camera',
#         arguments=[
#             '--x', '0.20', '--y', '0.0', '--z', '0.15',
#             '--roll', '-1.5708', '--pitch', '0.0', '--yaw', '-1.5708',
#             '--frame-id', 'base_link', '--child-frame-id', 'camera_color_optical_frame',
#         ],
#     )

#     mapper = Node(
#         package='hetspace_mapping',
#         executable='semantic_mapper_node',
#         name='semantic_mapper',
#         output='screen',
#         parameters=[params, {'categories_yaml': cats, 'world_frame': 'map'}],
#     )

#     return LaunchDescription([
#         use_imu,
#         realsense,
#         rgbd_odom,
#         rtabmap,
#         static_base_to_cam,
#         mapper,
#     ])
"""Launch: Unitree Dog + D455 + RTAB-Map RGBD SLAM + TrustNav semantic mapper.

Boots the quadruped hardware, RealSense camera, and semantic mapping pipeline.
RTAB-Map fuses visual odometry from the D455 with the Unitree's internal IMU.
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

    use_imu = DeclareLaunchArgument('use_imu', default_value='true')

    # NEW: Launch the Unitree hardware driver
    unitree_driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('unitree_ros'), 'launch', 'unitree_driver_launch.py',
        ]))
    )

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py',
        ])),
        launch_arguments={
            'align_depth.enable': 'true',
            'enable_color': 'true',
            'enable_depth': 'true',
            'enable_gyro': 'false', # Disabled: Using Unitree IMU instead
            'enable_accel': 'false', # Disabled: Using Unitree IMU instead
            'rgb_camera.color_profile': '640x480x30',
            'depth_module.depth_profile': '640x480x30',
            'rgb_camera.auto_exposure_priority': 'false', # Forces true 30 FPS
        }.items(),
    )

    # Rotate raw Unitree IMU (FRD body) into ROS FLU body convention. This
    # re-writes the float fields inside sensor_msgs/Imu — a static_transform
    # CANNOT do this because TF rotates frames, not message payloads.
    imu_corrector = Node(
        package='hetspace_mapping',
        executable='imu_corrector_node',
        name='imu_corrector',
        output='screen',
        parameters=[{
            'input_topic':     '/imu',
            'output_topic':    '/imu/corrected',
            'output_frame_id': 'imu_link',
            'rotation_mode':   'identity',  # driver already outputs FLU
            # Unitree's on-board attitude estimator drifts during gait cycles;
            # flag orientation as unknown so RTAB-Map uses accel/gyro only for
            # gravity alignment. Flip to False if you validate the quaternion.
            'ignore_orientation': True,
        }],
    )

    # RTAB-Map rgbd_odometry: visual-inertial odometry from aligned RGB-D + IMU.
    rgbd_odom = Node(
        package='rtabmap_odom',
        executable='rgbd_odometry',
        name='rgbd_odometry',
        output='screen',
        parameters=[{
            'frame_id': 'base_link',
            'odom_frame_id': 'odom',
            'publish_tf': True,
            'approx_sync': True,
            # wait_imu_to_init uses the IMU's orientation quaternion to
            # anchor odom. Unitree publishes accel/gyro in FLU body but the
            # orientation quaternion is in a different convention (NED world
            # -> body FRD, producing rpy=-103° at rest). Trusting it rotates
            # the SLAM frame into nonsense and creates ghost duplicates of
            # the map. Visual-only init; IMU still aids motion prediction.
            'wait_imu_to_init': False,
            'Odom/Strategy': '0',           # F2M
            'Odom/GuessMotion': 'true',     # gyro/accel still help prediction
            'Odom/ResetCountdown': '5',     # legged gait survives a few misses
            'Vis/MinInliers': '20',
            'Vis/EstimationType': '1',      # PnP
        }],
        remappings=[
            ('rgb/image', '/camera/camera/color/image_raw'),
            ('depth/image', '/camera/camera/aligned_depth_to_color/image_raw'),
            ('rgb/camera_info', '/camera/camera/color/camera_info'),
            ('imu', '/imu/corrected'),      # <-- rotated, FLU-framed IMU
        ],
    )

    rtabmap = Node(
        package='rtabmap_slam',
        executable='rtabmap',
        name='rtabmap',
        output='screen',
        parameters=[{
            'frame_id': 'base_link',
            'map_frame_id': 'map',
            'odom_frame_id': 'odom',
            'subscribe_depth': True,
            'subscribe_rgbd': False,
            'approx_sync': True,
            'Mem/IncrementalMemory': 'true',
            'Rtabmap/DetectionRate': '2',    # Hz
        }],
        remappings=[
            ('rgb/image', '/camera/camera/color/image_raw'),
            ('depth/image', '/camera/camera/aligned_depth_to_color/image_raw'),
            ('rgb/camera_info', '/camera/camera/color/camera_info'),
            ('imu', '/imu/corrected'),  # consistent with rgbd_odometry
        ],
        arguments=['--delete_db_on_start'],
    )

    # Static mount TF: base_link -> camera_link
    static_base_to_cam = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_base_to_camera',
        arguments=[
            '--x', '0.15', '--y', '0.0', '--z', '0.15',
            '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
            '--frame-id', 'base_link', '--child-frame-id', 'camera_link',
        ],
    )

    # base_link -> imu_link: corrected IMU data is stamped with this frame_id.
    static_base_to_imu = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_base_to_imu',
        arguments=[
            '--x', '0.0', '--y', '0.0', '--z', '0.0',
            '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
            '--frame-id', 'base_link', '--child-frame-id', 'imu_link',
        ],
    )

    # base_link -> imu: alias for the raw driver frame name. RTAB-Map looks up
    # this frame even when remapped to /imu/corrected, because the odometry
    # metadata from rgbd_odometry still carries the original frame_id string.
    static_base_to_imu_raw = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_base_to_imu_raw',
        arguments=[
            '--x', '0.0', '--y', '0.0', '--z', '0.0',
            '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
            '--frame-id', 'base_link', '--child-frame-id', 'imu',
        ],
    )

    mapper = Node(
        package='hetspace_mapping',
        executable='semantic_mapper_node',
        name='semantic_mapper',
        output='screen',
        parameters=[params, {'categories_yaml': cats, 'world_frame': 'map'}],
    )

    return LaunchDescription([
        use_imu,
        unitree_driver,
        realsense,
        imu_corrector,       # rotate IMU data BEFORE rgbd_odom subscribes
        rgbd_odom,
        rtabmap,
        static_base_to_cam,
        static_base_to_imu,      # for /imu/corrected (frame_id: imu_link)
        static_base_to_imu_raw,  # alias for raw driver frame (frame_id: imu)
        mapper,
    ])