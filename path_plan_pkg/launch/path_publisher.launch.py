from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='path_plan_pkg',
            executable='path_publisher',
            name='path_publisher',
            output='screen',
            parameters=[{
                'path_pattern': 0,
                'path_length': 1.0,
                'path_width': 1.0,
                'circle_radius': 0.3,
                'waypoint_spacing': 0.1,
                'num_circle_points': 36,
            }]
        )
    ])