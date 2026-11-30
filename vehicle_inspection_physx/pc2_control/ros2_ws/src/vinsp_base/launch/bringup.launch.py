"""PC2 전체: 로봇 모델 TF + 바퀴 오도메트리 + 위치 추정 (JT128 -> 스캔 -> slam_toolbox)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    d = os.path.join(get_package_share_directory("vinsp_base"), "launch")
    args = {"use_sim_time": LaunchConfiguration("use_sim_time")}.items()
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(d, "base.launch.py")), launch_arguments=args),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(d, "localization.launch.py")), launch_arguments=args),
    ])
