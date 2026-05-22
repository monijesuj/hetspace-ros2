"""Launch the HetSpace discrete-action controller for the wheeled robot.

The robot's base driver (diff-drive controller, odometry publisher) is
expected to be running before this launch file is invoked.
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import os


def generate_launch_description():
    pkg = get_package_share_directory('hetspace_discrete_ctrl')
    params = os.path.join(pkg, 'config', 'action_params.yaml')

    discrete_ctrl = Node(
        package='hetspace_discrete_ctrl',
        executable='discrete_action_node.py',
        name='discrete_action_node',
        output='screen',
        parameters=[params],
        emulate_tty=True,
    )

    return LaunchDescription([discrete_ctrl])
