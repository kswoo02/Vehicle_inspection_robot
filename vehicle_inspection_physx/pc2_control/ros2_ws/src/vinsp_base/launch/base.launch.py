"""로봇 모델 TF + 바퀴 오도메트리. 시뮬레이션: use_sim_time:=true (Isaac /clock)."""
import os

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    cfg = yaml.safe_load(open(os.path.join(get_package_share_directory("vinsp_base"), "config", "robot.yaml")))
    urdf = cfg["urdf_path"]
    sim = LaunchConfiguration("use_sim_time")
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": open(urdf).read(), "use_sim_time": sim}]),
        Node(package="vinsp_base", executable="wheel_odometry",
             parameters=[{"urdf_path": urdf, "use_sim_time": sim}]),
    ])
