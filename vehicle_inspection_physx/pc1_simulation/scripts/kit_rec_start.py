"""Isaac 안에서 실행: 녹화용 ROS 2 토픽 발행 시작 (kit_setup_scene.py 다음, 시나리오 시작 전에).
호스트에서 bag 은 따로:  /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/record_bag.sh <이름>
"""
import builtins
import os

# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
_ROOT = os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation")
# [원본] _ROOT = os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation")
exec(open(_ROOT + "/ros2_bridge/ros2_record.py").read(), builtins.AUTO_NS)
exec("rec_start()", builtins.AUTO_NS)
