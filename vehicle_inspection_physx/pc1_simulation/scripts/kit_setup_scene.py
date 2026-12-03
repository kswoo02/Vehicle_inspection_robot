"""Isaac 안에서 실행: 장면 만들기 (맵 + 차 + Stretch + Lynx + 물품 + PhysX 라이다).
호스트:  python3 ~/Vehicle_inspection_robot/inspection_ui/tools/isaac_inject.py ~/vehicle_inspection_physx/pc1_simulation/scripts/kit_setup_scene.py
"""
import builtins
import os

# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
_ROOT = os.path.expanduser("/home/rokey/Downloads/chan_isolated/merged/vehicle_inspection_physx/pc1_simulation")
# [원본] _ROOT = os.path.expanduser("~/vehicle_inspection_physx/pc1_simulation")
builtins.AUTO_NS = {"__name__": "auto_ns"}
exec(open(_ROOT + "/world/setup_auto.py").read(), builtins.AUTO_NS)
print("[kit] 장면 준비 끝")
