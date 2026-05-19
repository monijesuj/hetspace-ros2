"""Launch the Unitree driver + HetSpace discrete-action controller."""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import os


def generate_launch_description():
    pkg = get_package_share_directory('hetspace_discrete_ctrl')
    params = os.path.join(pkg, 'config', 'action_params.yaml')

    unitree_driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('unitree_ros'),
                'launch', 'unitree_driver_launch.py',
            )
        ),
    )

    discrete_ctrl = Node(
        package='hetspace_discrete_ctrl',
        executable='discrete_action_node.py',
        name='discrete_action_node',
        output='screen',
        parameters=[params],
        emulate_tty=True,
    )

    return LaunchDescription([unitree_driver, discrete_ctrl])