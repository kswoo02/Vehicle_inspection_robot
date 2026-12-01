# 트러블슈팅 기록 (차량 검문 로봇 메인 패키지, ~2026-12-01)

형식: **증상 → 원인 → 해결(무엇을 어떻게) → 위치 → 확인**. 경로는 `pc1_simulation/` 기준 (따로 적은 것 제외).

---

## 1. Isaac / 실행 환경

### 1-1. 코드를 고쳐도 Isaac 에 반영되지 않음
- 원인: Isaac(Kit) 프로세스가 이전에 import 한 모듈과 `__pycache__/*.cpython-311.pyc` 를 그대로 씀. 다른 폴더의 `pc1_simulation`(옛 패키지)이 `sys.path` 에 남아 있으면 그쪽 모듈이 먼저 잡힘.
- 해결: 장면 구성(`setup_auto.py`) 시작 부분에서
  1) `sys.path` 에서 이 패키지가 아닌 `pc1_simulation` 폴더를 모두 빼고 이 패키지 루트를 맨 앞에 넣음,
  2) `sys.modules` 에서 `pc1_simulation.*` 를 지워 다시 import 되게 함,
  3) 패키지 안의 `*.cpython-311.pyc` 를 지움.
  런타임에 `exec` 로 읽는 파일(vehicle_approach.py 등)은 `VEH_APPROACH._reloaded` 플래그를 장면 구성 때 초기화해 다시 읽게 함.
- 위치: `world/setup_auto.py` (sys.path 정리 ~110–120행)
- 확인: 수정 후 장면 재구성만으로 새 코드가 동작.

### 1-2. GPU 메모리 부족 (CUDA OOM)
- 원인: `yolo_client.py` 를 다시 import 할 때마다 새 `YoloClient` → `.venv_yolo` 의 YOLO 서버 프로세스가 새로 떠서 10개 넘게 쌓임 (각자 모델 3개를 GPU 에 올림).
- 해결: 클라이언트를 세션 전역 하나로. `get_client()` 가 `builtins.VINSP_YOLO_CLIENT` 에 저장된 것을 재사용하고 없을 때만 만든다. 이미 쌓인 서버 프로세스는 `pkill -f yolo_server.py` 로 정리.
- 위치: `sensors/yolo_client.py` `get_client()`
- 확인: 모듈을 여러 번 다시 불러도 YOLO 서버 1개, VRAM 일정.

### 1-3. `start_sim.sh` 로 띄운 Isaac 이 뜨자마자 꺼짐
- 원인: `nohup ... &` 로 띄운 Isaac 이 실행한 셸과 같은 프로세스 그룹이라, 셸(또는 호출한 도구)이 끝날 때 같이 종료됨.
- 해결: `setsid nohup "$ISAAC_RUN" ... < /dev/null &` 로 새 세션에서 띄움 (터미널을 닫아도 유지).
- 위치: `scripts/start_sim.sh`
- 확인: 스크립트 종료 후에도 MCP 8766 열림, 장면 로드 완료.

### 1-4. 장면 올리기가 "Isaac Sim is still starting up — no stage yet" 로 거부
- 원인: MCP 포트(8766)는 Isaac 창이 뜨기 전에 먼저 열림. 그때 보낸 스크립트는 스테이지가 없어 거부됨.
- 해결: `kit_inject.py` 가 응답에 `still starting up` 이 있으면 3 s 간격으로 다시 보냄 (최대 `--wait` 초, 최소 60 s). 연결이 끊겨도 같은 방식으로 재시도.
- 위치: `scripts/kit_inject.py`
- 확인: Isaac 을 켜자마자 `start_sim.sh` 를 실행해도 장면까지 자동으로 올라감.

### 1-5. 미션 중 시뮬레이션 시간이 멈춤 (15회차)
- 원인: 미션이 도는 중에 MCP 로 장면 전체를 훑는 무거운 조회를 보내 Kit 메인 루프가 오래 막힘 → 물리 스텝이 진행 안 됨.
- 해결: 미션 중에는 가벼운 상태 조회(`scripts/mcp_status.py`: AUTO 요약만)만 사용. 장면 조회는 미션 전/후에.
- 확인: 이후 회차에서 시간 정지 없음.

### 1-6. 영상이 안 열림 (VLC)
- 원인: VLC 가 NVIDIA VDPAU 하드웨어 디코딩을 쓰며 화면 합성 단계에서 `blending YUVA to VDV0 failed` 반복 (디코딩 자체는 정상, H.264 avc1).
- 해결: `vlc --avcodec-hw=none <파일>` 또는 VLC 도구 → 환경설정 → 입력/코덱 → 하드웨어 가속 디코딩 "사용 안 함".

### 1-7. Lynx 바퀴·생수가 도로에 파묻힘
- 원인: 맵의 도로 충돌체가 84 m 길이의 큰 상자(Cube)라, 원기둥 충돌체(Lynx 바퀴, 생수)와의 접촉 계산이 실패.
- 해결: 맵 파일은 그대로 두고 z=0 에 보이지 않는 충돌 평면 `/World/CollisionGround` (UsdGeom.Plane, 축 Z, 200×200 m, CollisionAPI, MakeInvisible) 추가. Lynx 장면에 딸려 온 `/Pkg/GroundPlane` 은 비활성(바닥 두 겹 방지).
- 위치: `world/setup_stretch.py` ~119–128행
- 참고: PhysX 라이다는 충돌체만 보므로 이 평면도 바닥 점으로 잡힘 → 지면 높이 추정에 쓰이고, 장애물에서는 지면+5 cm 이하로 빠짐 (3-1).

---

## 2. 인식 (YOLO·라이다·차 모델)

### 2-1. 멀리 있는 차를 YOLO 가 못 찾음
- 원인: 머리 카메라가 몸체에 90° 옆으로 누워 달려 있어, 원본 영상의 차가 옆으로 누워 보임 (학습 데이터는 바로 선 영상).
- 해결: 카메라 자세(T_wc)에서 위쪽 방향을 계산해 몇 번 돌려야 바로 서는지(`_upright_k`) 구하고 `np.rot90(rgb, k)` 로 세워서 YOLO 에 넣음. 나온 박스는 `_unrotate_box` 로 원본 좌표로 되돌려 라이다 투영과 맞춤.
- 위치: `navigation/vehicle_approach.py` `_upright_k`, `_unrotate_box`, `sense_vehicle`, `yolo_approach_car`
- 확인: 6 m 밖에서 sedan 0.91, 가까워지며 0.98.

### 2-2. 차 뒤에서 보면 차 방향이 90° 틀림
- 원인: 뒤에서는 뒷면(폭 1.8 m)이 옆면보다 넓게 보여, 점 분포만으로는 긴 축을 뒷면으로 오인.
- 해결: 첫 인식(이전 모델 없음)일 때 연석 점(높이 0.05–0.30 m)으로 도로 방향(`road_axis`)을 구해 차 방향의 사전값으로 사용. 옆면이 한쪽만 보이거나 로봇이 차 끝 너머에 있으면 `partial` 표시하고 길이는 보이는 만큼만.
- 위치: `navigation/vehicle_perception.py` `road_axis`, `build(..., axis_prior)`, `_side_yaw(prior, window)`

### 2-3. 차 방향(yaw) 추정이 흔들림
- 원인: PCA 는 점 밀도(가까운 쪽에 점이 몰림)와 열린 문 점에 끌려감.
- 해결: 후보 방향마다 점을 옆 방향으로 투영했을 때 옆면 직선이 얼마나 날카로운 봉우리로 모이는지(`_side_peaks`, 최대 봉우리의 40% 이상)를 점수로 써서 가장 선명한 방향 선택.
- 위치: `navigation/vehicle_perception.py` `_side_peaks`, `_side_yaw`

### 2-4. 다시 잴 때마다 차 좌표가 흔들림 (13회차 0.84 m, 이후 단계마다 0.25 m)
- 원인: 보이는 범위가 바뀌면 맞춘 사각형 중심이 같이 움직임 (부분 관측).
- 해결 (`anchor_to_prev`):
  1) 방향은 새 옆면 직선, 위치는 같은 문 경첩끼리 맞춘 이동량 (경첩은 차에 고정된 점). 경첩 쌍은 각도 차 < 15°, 길이 차 < 0.2 m, 거리 < 0.40 m 인 것만, **2쌍 이상**일 때만 이동.
  2) 맞는 경첩이 없으면 옆면 법선 방향으로만 최대 5 cm 맞추고 길이 방향은 이전 값 유지.
  3) 결과 이동이 10 cm 를 넘으면 잘못 잰 것으로 보고 버림.
  4) 길이·폭은 이전과 새것 중 큰 쪽 (부분 관측으로 줄지 않게).
  5) 문: 믿을 수 있을 때만 갱신/유지. 새 문은 열린 각 40–89°, 길이 0.7–1.3 m, YOLO car_door 확인, 로봇이 1 m 이상 떨어져 있을 때만 추가.
- 위치: `navigation/vehicle_perception.py:287` `anchor_to_prev`, `fit_door`
- 확인: 재인식 흔들림 10 cm 이내, 24회차 4문 접근 정상.

### 2-5. 복귀 시 차 방향이 175° 뒤집힘 (21회차)
- 원인: 직선의 방향은 ±180° 가 같아서, 사전값 없이 고르면 반대로 뒤집힐 수 있음.
- 해결: 이전 모델 방향 ± window 안에서만 방향을 찾고, 부호를 이전 방향과 같은 쪽으로 맞춤.
- 위치: `navigation/vehicle_perception.py` `_side_yaw(prior, window)`

### 2-6. 문을 놓침 ("차 모델에서 이 문을 찾지 못함")
- 원인: 처음엔 YOLO car_door 상자를 문 씨앗으로 썼는데, 문 신뢰도가 0.54–0.87 로 들쭉날쭉하고 상자가 문 전체를 덮지 못함.
- 해결: 문 위치·각도는 라이다로(옆면에서 튀어나온 판을 region growing → `fit_door`), YOLO 는 "문이 맞다" 확인용으로만. 문을 못 맞추면 기존 격자 경로(`look_pose`)로 대신 감.
- 위치: `navigation/vehicle_perception.py`, `navigation/auto_mission.py` `serve_door`

### 2-7. 캡처한 깊이 영상이 비어 있음 (23회차)
- 원인: 렌더 직후 annotator 가 아직 2차원 깊이 배열을 못 줄 때가 있음.
- 해결: `capture()` 가 깊이가 2-D 배열이 될 때까지 다시 시도, `depth_points()` 는 2-D 가 아니면 빈 점을 돌려줌 (뒤 단계가 터지지 않게).
- 위치: `control/auto_sim.py` `capture`, `depth_points`

### 2-8. (미해결) 도검류가 위험물로 보고되지 않음
- 원인: YOLO 는 dagger 를 0.74–0.80 으로 보지만, 위치 계산(`item_geometry`)이 세운 원통 맞추기라 눕힌 칼은 실패 → 목록에서 빠짐.
- 해결 방향: 마스크 안 깊이 점으로 평면 위 중심·긴 축·높이 계산(납작한 물체용), 위에서 잡기, 필요하면 YOLO-OBB.

---

## 3. 경로·주행 (민코프스키)

### 3-1. 출발점이 장애물 안으로 판정 ("출발점이 설정 공간 장애물 안")
- 원인: 바닥 점(지면 평면 포함)이 장애물 층에 들어가 로봇 발밑이 모두 막힘.
- 해결: 라이다/누적 점에서 `z > ground_z + 0.05` 만 장애물로 사용 (연석 14 cm 는 남음). 지면 높이는 로봇 주변 0.6–3 m 고리에서 가장 낮은 띠(최저 1% + 0.10 m 안) 점들의 중앙값.
- 위치: `navigation/raster_minkowski.py` `plan(ground=)`, `navigation/vehicle_approach.py` `_plan_rel`, `control/auto_sim.py` `lidar_scan`

### 3-2. 계획은 빈 길인데 주행 감시가 막혔다며 멈춤 (11회차)
- 원인: 계획은 "지금 한 바퀴" 라이다만, 주행 감시는 누적 격자(여러 바퀴 + 둘러볼 때 깊이 점)를 봐서 서로 다른 장애물을 봄 (계획 여유 5 cm vs 감시 1.1 cm).
- 해결: 계획도 누적 격자의 3D 점(`AUTO["grid"].pts3`)을 쓰고, 여유를 `mk_margin = 0.08` 로 주행기 최소 조건(정지선 0.02 + 0.05)보다 크게.
- 위치: `navigation/vehicle_approach.py` `_plan_rel`, `control/auto_sim.py` PRM `mk_margin`

### 3-3. 로봇을 원으로만 봐서 팔·그리퍼가 걸림
- 원인: 베이스 원판만으로 장애물을 키우면, 앞으로 튀어나온 팔·그리퍼(코)가 차체·문틀에 닿음.
- 해결: 높이 층별 로봇 모양. 몸체 띠(`grid.profile`: 베이스·캐리지·마스트·머리 원) + 코(`nose_now()`: 지금 리프트 높이의 팔·그리퍼 원들, 물품을 들고 있으면 늘어진 만큼 띠 확장). 층마다 그 높이의 점 ⊕ (−그 층 모양) 후 합집합, 마지막 ⊕ 여유 원.
- 위치: `navigation/vehicle_approach.py:214` `_robot_layers`, `navigation/raster_minkowski.py` `part_shape`, `add_layer`, `control/auto_sim.py:633` `nose_now`

### 3-4. 회전 중 손가락이 창틀을 58회 스침 (9회차)
- 원인: 경로 이동은 방향 고정(옴니휠 평행 이동)으로 검사하지만, 방향을 바꾸는 제자리 회전은 검사가 없었음.
- 해결: 회전 안전 규칙. 지금 방향 → 목표 방향을 5° 간격으로 나눠 각 각도에서 몸(베이스 + 코) 여유 ≥ 0.03 m 인지 `footprint_clear` 로 확인. 안 되면 차 중심에서 멀어지는 방향으로 0.05 m 씩(최대 0.8 m) 평행 이동하며 돌 수 있는 첫 자리에서 회전.
- 위치: `navigation/vehicle_approach.py:272` `_turn_free`, `:292` `_safe_turn`
- 확인: 이후 모든 회차 차 접촉 0.

### 3-5. "돌 자리 없음" 으로 못 움직임 (12회차)
- 원인: 처음 회전 규칙은 회전 반경 원 전체가 비어야 했음 (너무 보수적).
- 해결: 반경 원 대신 실제 몸 모양을 5° 마다 검사 (3-4 방식).

### 3-6. 시작 자리가 좁아 출발 못 함
- 원인: 시작부터 여유가 정지 기준(`stop_clear + 0.02`)보다 작아 주행기가 출발을 거부.
- 해결: 빠져나오기 단계(`escape_dir/escape_start/_escape_step`) — 가장 넓은 쪽으로 조금 평행 이동. 이때 제자리 유지 명령(`_hold`)이 빠져나오기를 덮어써서, 빠져나오는 동안엔 `_drive_step` 을 건너뜀.
- 위치: `control/auto_sim.py` `_auto_step`, `escape_*`

### 3-7. (미해결, 요청으로 보류) 정상 물품만 있는 문에서 2분씩 둘러봄
- 원인: `look_items` 가 "정상 물품만 보임" 을 "못 찾음" 과 같게 보고 옆으로 4번 옮겨 높이 3단씩 다시 봄 (최대 15번).
- 해결안(되돌림): 정상 물품이라도 차 안에서 하나 보이면 옆으로 옮겨 보기 생략.

---

## 4. 집기·바구니

### 4-1. 잡을 때 캔을 밀어 떨어뜨림 (18회차)
- 원인: 진입 직전 차를 다시 재고 집기 자세를 차 기준으로 다시 계산 → 차 인식 잡음(약 5 cm, 1.5°)이 그대로 팔 끝으로 감.
- 해결: 진입 앞 자리까지만 차 기준(민코프스키 이동), 마지막 진입 목표·방향은 손목 YOLO + 깊이로 잰 물품 기준 그대로.
- 위치: `navigation/auto_mission.py` `grasp()` ("집기 목표" 로그)

### 4-2. 손가락 여유 부족
- 원인: 손목 깊이로 잰 지름이 마스크 가장자리 때문에 약 2 cm 작게 나옴.
- 해결: `radius = max(측정값, 사양 지름/2)` (썬연료·생수 0.066 m, 휴지 0.10 m).
- 위치: `navigation/item_policy.py` `DIAMETER_M`, `radius()`

### 4-3. 팔 길이 오차 (열린 루프)
- 원인: 계획한 베이스 위치와 실제 도착 위치가 몇 cm 다른데 계획한 팔 길이를 그대로 씀.
- 해결: 뻗기 직전 실제 베이스 자세로 물품까지 앞뒤(d_along)·옆(d_side) 거리를 다시 계산해 팔 길이를 고침 ("reach check" 로그), 옆 오차가 크면 실패 처리.
- 위치: `navigation/auto_mission.py` `grasp()`
- 확인: 20/21회차 보정 +1.6 cm 로 잡기 성공, 24회차 성공.

### 4-4. 잡기 실패 후 같은 계획으로 재시도
- 해결: 잡기 확인 실패 시 손목 YOLO 로 물품을 다시 보고 새 위치로 계획 (최대 `max_tries`).
- 위치: `navigation/auto_mission.py` `serve_door`

### 4-5. 바구니 안에 넣었는데 실패로 판정 (822 mm)
- 원인: 넣은 뒤 Lynx 가 0.8 m 물러나는데, 물러나기 전 바구니 중심과 물품 위치를 비교함.
- 해결: 측정한 바구니 중심을 Lynx 좌표계로 저장 → 평가 때 지금 Lynx 자세로 다시 월드로 바꿔 비교.
- 위치: `navigation/auto_mission.py` 바구니 넣기 (`bk_local`)
- 확인: 24회차 바구니 중심에서 3.6 mm, 성공 판정.

---

## 5. UI 연동

### 5-1. 팀 UI 실행 스크립트가 옛 프로젝트를 띄움
- 원인: `inspection_ui/tools/start_isaac_ui.sh` 의 브리지 기본 경로가 `~/door_opening/ui/isaac_ui_bridge.py`.
- 해결: UI 파일은 두고 우리 `scripts/start_sim.sh --ui` 사용 (UI 서버가 꺼져 있으면 켜고 새 브리지를 넣음).

### 5-2. "차를 찾지 못함 (라이다)" — 정차 확인 실패
- 원인: 브리지 정차 확인과 미션 `wait_for_car` 가 차 옆면 직선 맞추기(`fit_car_and_doors`)인데, 로봇이 차 뒤 6 m 에서 출발해 옆면이 안 보임.
- 해결: 옆면 맞추기가 실패하면 미션과 같은 `sense_vehicle` (차량 YOLO + 라이다 차 모델)로 확인. 정차는 브리지가 확인했으니 미션은 `mission(wait_car=False, both_sides=True)` 로 시작.
- 위치: `ros2_bridge/isaac_ui_bridge.py` `announce_vehicle`, `run_inspection`

### 5-3. 차량번호 입력 칸이 잠김
- 원인: 브리지를 다시 넣어 미션이 끊기면 검사가 '진행 중' 으로 남고, UI 는 열 때 끝나지 않은 검사를 복구하며 입력 칸을 잠금.
- 해결: 브리지가 시작할 때 서버의 '진행 중' 검사를 모두 `done(중단, "Isaac 브리지 재시작으로 끊김")` 으로 닫음 → UI 결과 창 → 조치하면 입력 칸 풀림.
- 위치: `ros2_bridge/isaac_ui_bridge.py` `main()` 시작 부분

### 5-4. [검사 시작] 이 안 눌림 ("차량 정차: 대기 중")
- 원인: 조치(통과/차단)하면 서버가 정차를 끔(차가 떠난 것으로 봄). 그 장면에서 검사를 안 돌렸으면 브리지는 이미 정차를 알렸다고 보고 다시 안 알림.
- 해결: 대기 중에 서버 정차가 꺼져 있고 장면(차)이 그대로면 `vehicle stopped` 를 다시 보냄. 검사를 돌린 장면이면 장면을 새로 만들고 정차 확인(기존 동작).
- 위치: `ros2_bridge/isaac_ui_bridge.py` `main()` 루프

### 5-5. 위험물을 찾자마자 검사가 끝남 (#8, #9)
- 원인: 미션이 아니라 작업 중 브리지를 다시 넣어 진행 중 검사가 끊김 (5-3 자동 중단).
- 해결: 검사 중에는 브리지를 다시 넣지 않기. (#10 은 4곳 모두 돌고 정상 완료: 회수 1, 차 접촉 0)

### 5-6. 라이다 화면이 멈춤
- 원인: 미션 시작 전엔 누적 격자(`AUTO["grid"]`)가 없는데 장애물 계산(`_robot_layers`)이 격자를 읽다 KeyError → 매 초 실패(920회).
- 해결: 격자가 없으면 민코프스키 장애물 계산만 건너뛰고 라이다 점·로봇은 계속 그림.
- 위치: `ros2_bridge/isaac_ui_bridge.py` `view_loop`

### 5-7. 진행 상황에 라이다/경로가 안 보임
- 해결: UI 서버에 `/api/view/{lidar}` (PNG 최신 1장 메모리, 웹소켓으로 새 번호 알림), 진행 상황에 실시간 칸 1개. 브리지가 1 s 마다 차량 기준(x 오른쪽, y 앞) 위에서 본 그림을 보냄: 라이다 점(회색), 민코프스키 확장 장애물(연한 주황, 미션과 같은 높이 층·여유 8 cm, `cobs_vehicle`), 경로(초록), Stretch(파랑), Lynx(보라). 차 모델 선·'마지막 경로 계획' 칸은 요청으로 뺌.
- 위치: `inspection_ui/app/main.py`, `web/index.html`, `web/js/main.js`, `web/css/app.css`, `ros2_bridge/isaac_ui_bridge.py` `render_lidar_view`, `cobs_vehicle`, `view_loop`
- 참고: 화면이 안 보이면 브라우저 Ctrl+Shift+R.

### 5-8. 영상의 그리퍼(물품 YOLO) 칸이 멈춰 보임
- 원인: 손목 카메라는 판정할 때만 사진이 bag 에 들어감 (계속 녹화하지 않음).
- 해결: 영상 만들 때 판정 후 15 s 가 지나면 그 칸을 어둡게 하고 "마지막 판정 N초 전 (판정할 때만 갱신)" 표시.
- 위치: `scripts/bag_to_video.py` `latest_fresh`
- 근본 해결(미적용): 녹화에 `/camera/wrist/image_raw` 2 Hz 추가.

---

## 6. 데이터셋·에셋·git

### 6-1. 새 도색 Stretch 가 데이터셋에서 흰색으로 찍힘
- 원인: 새 로봇 USD 는 부품 176개가 instanceable. 데이터 생성 장면(분할 annotator 를 단 데이터 카메라)에서는 인스턴스 프로토타입의 옛 재질(흰색, 노란 손가락 끝)로 그려짐. 바인딩(`ComputeBoundMaterial`)과 셰이더 값은 새 재질(Charcoal 등)로 정상이었고, 메인 시뮬레이션 화면도 정상. (맵을 의심했으나 아님 — 맵 교체로는 그대로 흰색)
- 해결: 데이터 생성 `build()` 에서 로봇 아래 instanceable 프림을 모두 `SetInstanceable(False)` (에셋 파일은 그대로).
- 위치: `~/door_opening/scripts/data_gen_v2.py` `build()`
- 확인: 재생성한 2000장 미리보기 전부 짙은 회색 새 도색 → `~/Desktop/dataset_robot_following_2000_v2.zip`

### 6-2. `git pull` 실패 ("divergent branches")
- 원인: 로컬 main 에 원격에 없는 커밋 10개 + 원격 main 이 강제 갱신(forced update) → 이력이 갈라짐. `inspection_ui/` 는 git 밖(untracked) 폴더.
- 해결: `git branch backup-1201 main` 으로 로컬 보관 → `git reset --hard origin/main`. `inspection_ui` 는 잠시 다른 곳으로 옮겼다가 원격에 없음을 확인하고 제자리로 복구.

### 6-3. GitHub 푸시 실패 ("could not read Username")
- 원인: 이 PC 에 GitHub 인증 정보 없음.
- 해결(진행 중): `gh auth login --hostname github.com --git-protocol https --web` (브라우저 코드 로그인) → `gh auth setup-git` → `git push -u origin ksw`. 커밋은 `ksw` 브랜치 `dd32883` 에 있음.

---

## 남은 문제
- 도검류 위치 계산·위에서 잡기 (2-8)
- 정상 물품만 있는 문에서 오래 둘러보기 (3-7)
- 복귀 정확도 (21회차 0.6 m)
- PhysX 라이다가 차 앞쪽을 거의 못 봄 (차 에셋 앞쪽 충돌체 없음)
- sim-to-real: 자기 위치(오도메트리), 접촉 판정(관절 토크), 바구니 Lynx 자세 정답값 사용 → `docs/SIM2REAL_RISKS.md`
