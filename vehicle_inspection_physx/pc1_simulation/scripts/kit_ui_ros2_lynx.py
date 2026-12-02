"""Start the ROS 2 inspection scene with the RGB-D Lynx asset."""

import os

os.environ["VINSP_LYNX_RGBD"] = "1"
exec(open(os.path.expanduser("~/vehicle_inspection_physx/pc1_simulation/scripts/kit_ui_ros2.py")).read())
