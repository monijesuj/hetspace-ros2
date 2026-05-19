from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([

        Node(
            package='path_plan_pkg',
            executable='odom_transformer',
            name='odom_transformer',
            output='screen',
        ),

        Node(
            package='path_plan_pkg',
            executable='path_follower',
            name='path_follower',
            parameters=[{
                'max_linear_vel': 0.7,
                'max_angular_vel': 1.2,
                'max_linear_acc': 0.4,
                'control_frequency': 100,
                'use_feedback': False,
            }],
            remappings=[
                ('/odom', '/odom_corrected'),
            ],
            output='screen'
        )
    ])