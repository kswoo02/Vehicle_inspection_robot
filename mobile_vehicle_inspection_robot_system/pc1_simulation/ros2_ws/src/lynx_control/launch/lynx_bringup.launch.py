
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    return LaunchDescription([

        # LiDAR 자체 구조물 필터링
        Node(
            package='lynx_control',
            executable='lidar_self_filter',
            name='lidar_self_filter',
            output='screen'
        ),

        # 로봇 및 센서 좌표계
        Node(
            package='lynx_control',
            executable='static_tf_publisher',
            name='lynx_static_tf_publisher',
            output='screen'
        ),

        # ROS2 주행 제어
        Node(
            package='lynx_control',
            executable='lynx_drive_controller',
            name='lynx_drive_controller',
            output='screen'
        ),

    ])
