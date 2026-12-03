"""Start the ROS 2 inspection scene with the RGB-D Lynx asset."""

import os

os.environ["VINSP_LYNX_RGBD"] = "1"
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
exec(open(os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/kit_ui_ros2.py")).read())
# [원본] exec(open(os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/kit_ui_ros2.py")).read())
