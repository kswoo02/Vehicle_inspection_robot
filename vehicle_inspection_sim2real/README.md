# vehicle_inspection_sim2real — 차량 검문 로봇 (서브, sim-to-real)

**서브 패키지.** 실물과 같은 경계: 머리 라이다 = Hesai JT128 x2 (Isaac RTX, motion BVH 필요),
Isaac 은 ROS 2 로 `/clock /joint_states /jt128/{left,right}/points` 를 내고 `/cmd_vel` 만 받는다 (`pc1_simulation/ros2_bridge/ros2_io.py`).
PC2 `pc2_control/ros2_ws/src/vinsp_base`: URDF 기반 바퀴 오도메트리, 두 라이다 합치기, pointcloud_to_laserscan, slam_toolbox.
검증 (2026-11-30): 25 s 주행에서 오도메트리 최대 1.0 cm / 0.6°, slam 1.7 cm / 1.1°. 취약 지점 목록: docs/SIM2REAL_RISKS.md
메인(기능 구현) 패키지는 `/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx`.
```bash
# PC2 (ROS 2 Jazzy)
cd pc2_control/ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch vinsp_base bringup.launch.py use_sim_time:=true
# Isaac (setup_auto 다음): exec(open('.../pc1_simulation/ros2_bridge/ros2_io.py').read(), AUTO_NS); ros2_start()
```


폴더 구조는 팀 패키지 `Vehicle_inspection_robot-ltj.zip` 의 `mobile_vehicle_inspection_robot_system/` 구조를 따른다 (구조만 참조, 내용은 v7).
v6(`~/door_opening`)의 동작을 가져오고 가상 라이다를 **Hesai JT128 ×2 (Isaac RTX)** 로 바꿨다. UI(`/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui`)는 고치지 않고 그대로 붙는다.

```
vehicle_inspection_sim2real/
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
~/vehicle_inspection_sim2real/pc1_simulation/scripts/start_isaac_jt128.sh
# 2) UI + 브리지 (UI 에서 [검사 시작] -> Isaac 에서 미션)
cd /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui && python3 tools/isaac_inject.py ~/vehicle_inspection_sim2real/pc1_simulation/ros2_bridge/isaac_ui_bridge.py
# UI 없이 미션만 (MCP execute_script):
#   import builtins; builtins.AUTO_NS={"__name__":"auto_ns"}
#   exec(open('/home/rokey/vehicle_inspection_sim2real/pc1_simulation/world/setup_auto.py').read(), builtins.AUTO_NS)
#   exec("import asyncio\nAUTO_TASK=asyncio.ensure_future(mission(wait_car=False))", builtins.AUTO_NS)
# 상태
python3 -I ~/vehicle_inspection_sim2real/pc1_simulation/scripts/mcp_status.py
```

## 시험
```bash
for t in pc1_simulation/tests/standalone/test_*.py pc2_control/web/backend/inspection_rf/test_inspection_rf.py; do python3 -I $t; done
cd ~ && ~/isaacsim/python.sh ~/vehicle_inspection_sim2real/pc1_simulation/tests/lidar/check_jt128_scene.py    # 헤드리스 JT128
```

공유: venv 2개 (`/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/.venv_yolo`, `.venv_inspection`), Roboflow 키 `~/door_opening/inspection_rf/roboflow.env` (zip 에 넣지 않음).
변경 내용과 실행 기록: `docs/CHANGES_v6_to_v7.md`.
