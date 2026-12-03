# vehicle_inspection_physx — 차량 검문 로봇 (메인, PhysX)

**메인 패키지.** 기능 구현 우선. 머리 라이다 = Isaac PhysX 회전 라이다 2개 (JT128 장착 위치, `pc1_simulation/sensors/physx_lidar.py`),
로봇·Lynx 위치는 시뮬레이터 값 허용. 맵 연석(`/World/Shoulder/*Curb*`)에는 메모리에서만 충돌체를 붙인다 (PhysX 라이다·로봇 물리 일치).
sim-to-real 버전(JT128 RTX + ROS 2 + 위치 추정)은 별도 패키지 `~/vehicle_inspection_sim2real`.
구현 목표: 라이다 회피 + 차량 YOLO·깊이 최초 접근 + 민코프스키 합 경로 + 물체 YOLO·깊이 집기(위험물만) + Lynx YOLO 추종 + 복귀.
motion BVH 인자는 필요 없다 (일반 run_isaac_sim.sh 로 실행 가능).


폴더 구조는 팀 패키지 `Vehicle_inspection_robot-ltj.zip` 의 `mobile_vehicle_inspection_robot_system/` 구조를 따른다 (구조만 참조, 내용은 v7).
v6(`~/door_opening`)의 동작을 가져오고 가상 라이다를 **Isaac PhysX 회전 라이다 ×2** 로 바꿨다. UI(`/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui`)는 고치지 않고 그대로 붙는다.

```
vehicle_inspection_physx/
├─ docs/                         변경 기록 (v6 → v7)
├─ shared/models/                YOLO 가중치 (bottle_seg, door_seg, team_v1/{grasp_seg_960, grasp_seg_640, vehicle_det, robot_det})
├─ pc1_simulation/               Isaac Sim 5.1 쪽 (PC1)
│   ├─ assets/                   에셋 목록 (파일은 /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads, 복사 안 함)
│   ├─ config/paths.py           에셋·프림 경로
│   ├─ world/                    장면: setup_auto.py (진입점), setup_stretch.py, scene.py (헤드리스 시험용)
│   ├─ robots/robot1/            Stretch 4: stretch.py (관절·그리퍼), stretch_task.py, robot_jt128.py (JT128 부착)
│   ├─ robots/robot2/            Lynx + 바구니: robot2.py
│   ├─ sensors/                  jt128_config.py (사양→OmniLidar), jt128_lidar.py (점 구름), perception.py (카메라·YOLO), yolo_infer.py
│   ├─ control/auto_sim.py       센서 읽기(라이다·카메라), 바퀴 구동, 정지 유지, 빠져나오기, Lynx 구동
│   ├─ navigation/               auto_core.py (격자·경로·차/문 맞추기·집기 자세, omni 없음), auto_mission.py (미션 상태 머신)
│   ├─ ros2_bridge/              외부 연동: isaac_ui_bridge.py (UI HTTP), inspection_bridge.py / inspection_pose.py (Roboflow)
│   │                            -> 다음 단계: ROS 2 토픽 (JT128 점 구름, 오도메트리, TF, cmd_vel)
│   ├─ maps/  docs/
│   ├─ scripts/                  start_isaac_jt128.sh, mcp_status.py
│   └─ tests/{standalone, lidar, ros2, motion_logs}
├─ pc2_control/                  제어 PC (PC2)
│   ├─ config/  ros2_ws/src/     다음 단계: 차량 YOLO+라이다, 민코프스키 경로, Nav2
│   └─ web/backend/inspection_rf Roboflow 위험/안전 판정 서비스 / web/frontend -> inspection_ui 사용
└─ output/                       실행 결과 (디버그, 그림)
```

## 실행
```bash
# 1) Isaac (GUI + MCP) — RTX 라이다용 motion BVH 인자 포함
/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/start_isaac_jt128.sh
# 2) UI + 브리지 (UI 에서 [검사 시작] -> Isaac 에서 미션)
cd /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui && python3 tools/isaac_inject.py /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/ros2_bridge/isaac_ui_bridge.py
# UI 없이 미션만 (MCP execute_script):
#   import builtins; builtins.AUTO_NS={"__name__":"auto_ns"}
#   exec(open('/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/world/setup_auto.py').read(), builtins.AUTO_NS)
#   exec("import asyncio\nAUTO_TASK=asyncio.ensure_future(mission(wait_car=False))", builtins.AUTO_NS)
# 상태
python3 -I /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/mcp_status.py
```

## 시험
```bash
for t in pc1_simulation/tests/standalone/test_*.py pc2_control/web/backend/inspection_rf/test_inspection_rf.py; do python3 -I $t; done
cd ~ && ~/isaacsim/python.sh /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/tests/lidar/check_jt128_scene.py    # 헤드리스 JT128
```

공유: venv 2개 (`/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/.venv_yolo`, `.venv_inspection`), Roboflow 키 `~/door_opening/inspection_rf/roboflow.env` (zip 에 넣지 않음).
변경 내용과 실행 기록: `docs/CHANGES_v6_to_v7.md`.

## 접근·집기 모듈 (메인, 2026-11-30)
| 모듈 | 역할 |
|---|---|
| `pc1_simulation/sensors/yolo_server.py` / `yolo_client.py` | 팀 YOLO 3종(items=grasp_seg_960, vehicle=vehicle_det, robot=robot_det) 추론 서버 (.venv_yolo, 모델 1회 로드, 0.03~0.2 s) |
| `pc1_simulation/navigation/item_policy.py` | 위험/안전 판정 (썬연료·도검류 = 위험, 생수·휴지 = 안전), 회수 정책 `PRM["pick_policy"]="danger_only"` |
| `pc1_simulation/navigation/vehicle_perception.py` | 차량 YOLO 박스 안 깊이 점(씨앗) + 라이다 영역 성장 -> 차 좌표계·길이·폭(옆면 밀도 봉우리)·열린 문 판(경첩=문 판 직선과 옆면 교점) |
| `pc1_simulation/navigation/minkowski_path.py` | 장애물(차 몸체·문 판) ⊕ 로봇 원 = 정확한 민코프스키 합 -> 가시성 그래프 최단 경로 (차 기준 좌표) |
| `pc1_simulation/navigation/vehicle_approach.py` | 런타임: 차 쪽으로 몸 돌림 -> 머리 카메라 YOLO -> 차 모델 -> 민코프스키 경로 구간 주행 -> 구간마다 차 다시 인식(상대 좌표 갱신) |
| `pc1_simulation/sensors/physx_lidar.py` | PhysX 회전 라이다 2개, 물리 스텝마다 열 모아 한 바퀴 |
설정 (`control/auto_sim.py` PRM): `approach="minkowski"|"grid"`, `pick_policy`, `use_roboflow=False`.
흐름: 라이다로 차 후보 -> 차량 YOLO 확인·차 모델 -> 문마다 민코프스키 접근 -> 손목 YOLO(4종)+깊이 -> 위험물만 집기 -> Lynx 바구니 -> 복귀 (차 기준 출발 위치).
Lynx(바구니 로봇) 추종은 팀원 담당 - 지금은 기존 동작(시뮬레이터 위치) 임시 유지.
시험: `python3 -I pc1_simulation/tests/standalone/test_minkowski_path.py`, `test_vehicle_perception.py`
