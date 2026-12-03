"""Isaac 안에서 실행: UI 브리지를 ROS 2 로 연결 (다른 PC 의 UI 서버 + inspection_ui/ros2/ros_bridge.py 와 통신).
호스트:  python3 -I /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/kit_inject.py /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/kit_ui_ros2.py
UI 쪽 PC:  cd inspection_ui && source /opt/ros/jazzy/setup.bash && source config/ros_env.sh && SERVER_URL=http://127.0.0.1:8000 .venv/bin/python ros2/ros_bridge.py
"""
import os

os.environ["UI_TRANSPORT"] = "ros2"
os.environ.setdefault("ROS_DOMAIN_ID", "115")
os.environ.setdefault("VINSP_LYNX_RGBD", "1")
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
exec(open(os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/ros2_bridge/isaac_ui_bridge.py")).read())
# [원본] exec(open(os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/ros2_bridge/isaac_ui_bridge.py")).read())
