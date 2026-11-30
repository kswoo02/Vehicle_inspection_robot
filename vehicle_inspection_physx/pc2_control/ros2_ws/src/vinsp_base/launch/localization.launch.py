"""위치 추정: JT128 2개 합치기 -> 2D 스캔 -> slam_toolbox (map -> odom 보정). base.launch.py 와 같이 띄운다.
slam_toolbox (Jazzy) 는 lifecycle 노드: 공식 online_async_launch.py 와 같이 configure -> activate 를 보낸다."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, RegisterEventHandler
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition


def generate_launch_description():
    share = get_package_share_directory("vinsp_base")
    sim = LaunchConfiguration("use_sim_time")
    slam = LifecycleNode(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox", namespace="",
                         output="screen",
                         parameters=[os.path.join(share, "config", "slam_toolbox.yaml"),
                                     {"use_sim_time": sim, "use_lifecycle_manager": False}])
    configure = EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam),
                                            transition_id=Transition.TRANSITION_CONFIGURE))
    activate = RegisterEventHandler(OnStateTransition(
        target_lifecycle_node=slam, start_state="configuring", goal_state="inactive",
        entities=[LogInfo(msg="slam_toolbox 활성화"),
                  EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam),
                                              transition_id=Transition.TRANSITION_ACTIVATE))]))
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        Node(package="vinsp_base", executable="cloud_merge", parameters=[{"use_sim_time": sim}]),
        Node(package="pointcloud_to_laserscan", executable="pointcloud_to_laserscan_node", name="jt128_to_scan",
             remappings=[("cloud_in", "/jt128/points"), ("scan", "/scan")],
             parameters=[{"use_sim_time": sim, "target_frame": "base_footprint", "transform_tolerance": 0.05,
                          "min_height": 0.20, "max_height": 1.30,          # 지면·연석 제외, 차체·벽 높이
                          "angle_min": -3.14159, "angle_max": 3.14159, "angle_increment": 0.00698,   # 0.4° (JT128 수평 분해능)
                          "scan_time": 0.1, "range_min": 0.30, "range_max": 25.0, "use_inf": True}]),
        slam, configure, activate,
    ])
