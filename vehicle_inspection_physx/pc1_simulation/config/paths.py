"""에셋 경로 (한 곳에서만 관리). 실제 PC 가 다르면 HOME 기준으로만 바뀐다."""
import os

HOME = os.path.expanduser("~")
DL = HOME + "/Downloads/"
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
ROOT_PKG = "/home/rokey/Downloads/chan_isolated/merged/vehicle_inspection_physx/"
# [원본] ROOT_PKG = "/home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/"
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
ROOT = "/home/rokey/Downloads/chan_isolated/merged/vehicle_inspection_physx/"
# [원본] ROOT = "/home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/"

MAP_USD = ROOT_PKG + "pc1_simulation/assets/maps/korean_checkpoint_short.usda"   # 서브레이어로만 사용, 저장 금지 (짧은 판)
CAR_USD = DL + "sonata_isaac_clean.usd"
ROBOT_USD = DL + "stretch4_urdf_v6/usd/stretch4_sg4_omni.usd"   # v6 본체 (질량·롤러·게인 확정본, 수정 금지)
ROBOT_GAINS = DL + "stretch4_urdf_v6/scripts/omni_gains.py"
LYNX_SCENE = DL + "test_picup_truck_package/cobot3_ws/isaacpjt/M0609/scenes/test_picup_truck.usd"
ITEMS_DIR = DL + "water_tissue_drone/"
OUTPUT = ROOT + "output/"

# 장면 프림 경로
ROBOT_PRIM = "/World/stretch"
CAR_PRIM = "/World/Vehicles/Sonata"
LYNX_PRIM = "/Pkg"
# v6 USD 안의 라이다 장착 프레임 (공식 Stretch 4 URDF 의 lidar_left_link / lidar_right_link)
LIDAR_MOUNTS = {"left": ROBOT_PRIM + "/lidar_left_link", "right": ROBOT_PRIM + "/lidar_right_link"}
