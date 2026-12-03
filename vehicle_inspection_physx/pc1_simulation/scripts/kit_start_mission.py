"""Isaac 안에서 실행: 시나리오 1 시작 (멀리서 YOLO 접근 -> 민코프스키 -> 위험물만 회수 -> A·B 양쪽 -> 복귀).
먼저 kit_setup_scene.py 를 넣은 뒤에.
호스트:  python3 /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui/tools/isaac_inject.py /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/kit_start_mission.py
상태:    python3 -I /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/mcp_status.py
"""
import builtins

exec("import asyncio\nAUTO_TASK = asyncio.ensure_future(mission(wait_car=False, both_sides=True))", builtins.AUTO_NS)
print("[kit] 시나리오 시작")
