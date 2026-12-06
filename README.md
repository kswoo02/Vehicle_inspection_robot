# 차량 검문 로봇 (Vehicle Inspection Robot)

검문소에 선 차량을 로봇 두 대가 검사하는 Isaac Sim 시뮬레이션입니다.
**Hello Robot Stretch 4**가 열린 문으로 차 안을 보고 위험물을 집어냅니다. 집은 물건은 바구니를 실은 **Lynx**에 넣습니다.
근무자는 웹 관제 화면에서 검사를 시작하고, 진행 상황과 결과를 확인한 뒤 통과·차단을 정합니다. 모든 기록은 SQLite DB에 남습니다.

| 항목 | 내용 |
|---|---|
| 시뮬레이터 | NVIDIA Isaac Sim **5.1.0** (PhysX, CPU 물리) |
| 미들웨어 | ROS 2 **Jazzy**, `ROS_DOMAIN_ID=115`, `rmw_fastrtps_cpp` |
| 인식 | Ultralytics YOLO (팀 학습 가중치 3종: 물품 분할, 차량 검출, 로봇 검출) |
| 경로 | 차 기준 상대 좌표 + 민코프스키 합(설정 공간) + A* / 가시성 그래프 |
| 관제 | FastAPI + WebSocket + SQLite, 순수 HTML/JS 화면 |
| 검사 물품 | 위험: 썬연료 · 정상: 생수, 휴지 |
| 기준 커밋 | `main` `588865a` (2026-12-06, 그리퍼·집기·보기 자세 개선) |

---

## 목차
1. [하는 일](#1-하는-일)
2. [시스템 구조](#2-시스템-구조)
3. [기능 흐름](#3-기능-흐름)
4. [저장소 구조](#4-저장소-구조)
5. [모듈 상세](#5-모듈-상세)
6. [설치](#6-설치)
7. [실행](#7-실행)
8. [결과물 (output/)](#8-결과물-output)
9. [통신 인터페이스](#9-통신-인터페이스)
10. [관제 UI와 DB](#10-관제-ui와-db)
11. [YOLO 모델](#11-yolo-모델)
12. [주요 파라미터](#12-주요-파라미터)
13. [테스트](#13-테스트)
14. [개발 메모](#14-개발-메모)
15. [알려진 한계](#15-알려진-한계)
16. [참고 문서와 외부 출처](#16-참고-문서와-외부-출처)

---

## 1. 하는 일

시나리오 1 "기본 검사와 실내 물품 회수"를 처음부터 끝까지 수행합니다.

1. 근무자가 차량번호를 입력하고 신원 확인, 하차 확인을 체크합니다.
2. 로봇이 라이다와 차량 YOLO로 차가 멈춘 것을 확인하면 [검사 시작] 버튼이 열립니다.
3. Stretch가 차 뒤 약 6 m에서 출발합니다. 머리 카메라 차량 YOLO와 라이다로 차를 찾아 옆면까지 다가갑니다.
4. 열린 문마다 손목 카메라(YOLO 분할 + 깊이)로 좌석을 두 번 봅니다(위에서 내려다보기 + 중간 높이).
   - **위험물(썬연료)**: 집어서 Lynx 바구니에 넣습니다.
   - **정상 물품(생수, 휴지)**: 집지 않고 사진과 판정만 기록합니다.
   - 팔이 닿지 않아 집지 못하면 관제 화면에 **관리자 확인 필요** 알림을 보냅니다.
5. 한쪽 문을 다 보면 차 끝을 돌아 반대편 문도 같은 방식으로 검사합니다.
6. 두 로봇이 함께 출발 위치로 돌아옵니다. 출발 위치는 차 기준 좌표로 기억해 둡니다.
7. 관제 화면에 결과 팝업이 뜹니다. 근무자는 구역별 사진과 판정을 보고 압류를 확인한 뒤 **차단** 또는 **통과**를 누릅니다.

**로봇 구성**

| 로봇 | 역할 | 센서 | 구동 |
|---|---|---|---|
| Stretch 4 (`/World/stretch`) | 탐색, 집기, 넘겨주기 | 머리 회전 라이다 2개(JT128 장착 위치, PhysX 라이다), 머리 RGB-D, 손목 RGB-D(OAK-D SR 사양) | 3륜 옴니휠 (HolonomicController) |
| Lynx + 바구니 (`/Pkg/lynx`) | 회수품 운반, Stretch 추종 | 전방 RGB-D, 2D 라이다 | 4륜 스키드 스티어 |

---

## 2. 시스템 구조

![System Architecture](docs/images/system_architecture.png)

| 구성 요소 | 위치 | 실행 환경 | 역할 |
|---|---|---|---|
| 브라우저 화면 | `inspection_ui/web/` (`index.html`, `records.html`) | 브라우저 | 검사 입력, 진행 상황, 결과 팝업, 운행기록 |
| FastAPI 서버 `:8000` | `inspection_ui/app/` (`main.py`, `service.py`, `rules.py`, `hub.py`) | UI venv (`.venv`) | REST API, WebSocket 중계, 업무 규칙 |
| SQLite | `inspection_ui/data/inspection.db`, `data/images/` | 서버 프로세스 | 검사·감지·회수·압류·알림·로봇 로그 |
| ROS 2 중계 노드 | `inspection_ui/ros2/ros_bridge.py` | UI venv + ROS 2 | 서버 `/ws/robot` ↔ `/inspection/*` 토픽 |
| 호스트 스크립트 | `pc1_simulation/scripts/` | 시스템 python3 / bash | Isaac 켜기, MCP로 코드 넣기, 녹화, 정리 |
| Isaac Kit 프로세스 | Isaac Sim 5.1 + MCP 확장 `:8766` | Isaac 내장 Python 3.11 | 장면, 물리, 미션 상태 머신, UI 브리지, Lynx 제어 |
| YOLO 서버 | `pc1_simulation/sensors/yolo_server.py` | `.venv_yolo` (stdin/stdout JSON) | items, vehicle, robot 모델 추론 |
| Lynx 비전 노드 | `pc1_simulation/scripts/lynx_vision.py` | `.venv_yolo` + ROS 2 | Lynx 카메라에서 Stretch를 찾아 거리·방위 발행 |

**통신 방식**

| 선 색 (그림) | 방식 | 쓰는 곳 |
|---|---|---|
| 파랑 | HTTP · WebSocket | 브라우저 ↔ 서버, 중계 노드 ↔ 서버(`/api/events`, `/api/images`, `/api/view/*`, `/ws/robot`) |
| 초록 | ROS 2 DDS (도메인 115) | 중계 노드 ↔ Isaac UI 브리지, Stretch ↔ Lynx 명령, Lynx 카메라·라이다, 녹화 토픽 |
| 주황 | MCP TCP `127.0.0.1:8766` | 호스트 스크립트 → Isaac (`simulation.execute_script` 로 파이썬 파일 exec) |
| 보라 | stdin/stdout | Isaac 미션 → YOLO 서버 (요청 JSON 한 줄, 결과 `.npz`) |
| 회색 | 같은 프로세스 호출 | UI 브리지 ↔ `mission()` ↔ Lynx 제어기 (모두 Kit 안 같은 네임스페이스) |

> 서버와 중계 노드는 다른 PC(운영 PC)에서 돌려도 됩니다. 두 PC의 `ROS_DOMAIN_ID`만 같게 맞추면 됩니다(`UI=remote`).

---

## 3. 기능 흐름

![Feature Flow](docs/images/feature_flow.png)

`mission()`(`navigation/auto_mission.py`)은 `AUTO["state"]` 값을 바꿔 가며 진행합니다. UI 브리지는 이 값을 한국어 문구로 바꿔 화면에 보냅니다(`STATE_KO`).

| 단계 (그림) | `AUTO["state"]` | 하는 일 | 주요 함수 |
|---|---|---|---|
| 정차 확인 | (브리지) | 재생 → 라이다 옆면 맞추기 → 실패하면 차량 YOLO + 라이다 차 모델로 확인 → `vehicle stopped` | `isaac_ui_bridge.announce_vehicle` |
| 준비 | `init`, `scan` | 자산 점검, 운동학·그리퍼 보정, 첫 라이다 한 바퀴로 점유 격자 생성 | `asset_check_runtime`, `calibrate_kin`, `GRIPPER.calibrate`, `Grid` |
| (위치 추정) | `gyro_calib` | `LOC_MODE`가 켜져 있으면 브레이크 후 30 s 자이로 바이어스 보정 (최대 3회). 보정 중에는 바퀴를 구동하지 않고 회전을 0으로 적분 | `loc_gyro_calib_begin/end` |
| 차량 접근 | `approach_car` | 머리 카메라 차량 YOLO 박스를 따라가다, 차 옆면 1.6 m 대기 자리까지 민코프스키 경로 | `approach_car_from_far`, `yolo_approach_car` |
| 문 선택 | `goto_door` | 가까운 열린 문부터. 차 모델의 문 판 앞 둘러보기 자리까지 이동 (실패 시 격자 A*) | `serve_door`, `approach_door`, `look_pose` |
| 촬영·판정 | `look` | 문당 2번 촬영: ① 리프트 1.10 m·팔 0.30 m·손목 45° 숙여 내려다보기 ② 중간 높이 0.95 m에서 30° 숙여 한 장 더. 손목 방향·팔 길이·숙임은 시트 구역이 보이는 비율로 점수를 매겨 고르고(`look_view_plan`), 두 장의 검출은 6 cm 안이면 하나로 합침. 리프트를 못 올리면 이전 3장 둘러보기로 | `look_items`, `_look_here_views`, `look_view_plan`, `item_policy.split` |
| 집기 | `plan`, `approach`, `reach`, `close`, `lift_out`, `back_out` | 자세 탐색(자세가 없으면 위에서 내려다보고 다시 잼) → 진입 앞 자리 → 직선 진입 → 진입점에서 손목 깊이로 다시 재고 IK → 물리 그리퍼로 쥐기(잘못 쥐면 들지 않음) → 쥔 동안 손 안 회전 감시(20° 넘으면 속도 0.5배) → 들고 빼기. 물품마다 최대 3번 | `grasp_item`, `GraspTask`(`grasp_task.py`), `grasp_search`, `top_look`, `reach_solve`, `GRIPPER.close` |
| 넘겨주기 | `rendezvous`, `face_lynx`, `call_lynx`, `measure_basket`, `place` | Lynx 호출 → 바구니 관측(라이다 테두리 / 자홍색 마스크) → 바구니 안쪽에 놓기 → 손가락이 멈출 때까지 대기(최대 6 s) 후 놓음 확인 → Lynx 0.8 m 후진. 넘길 자리가 없으면 Lynx를 차에서 비키게 한 뒤 한 번 더 찾음(물품마다 1번, 센서 값만 사용) | `handover`, `call_lynx_for_basket`, `locate_basket`, `GRIPPER.wait_still`, `lynx_make_room` |
| 실패 처리 | `put_back` | 넣기를 두 번 실패하면 잡았던 자리에 돌려놓고 건너뜀 기록. 집기 자세가 없어 못 집으면(`도달 불가`) 관제에 `관리자 확인 필요` 알림 | `put_back`, `isaac_ui_bridge` |
| 반대편 | `go_around` | Lynx 근접 추종 상태에서 차 끝을 크게 돌아(끝 1.8 m, 옆 1.0 m) 반대편 문 재추정 | `go_other_side`, `_go_other_side` |
| 복귀 | `return_home` | 차를 다시 인식하고, 차 기준으로 기억한 출발 위치로 Lynx와 함께 이동 | `return_home_with_lynx`, `home_wide_route` |
| 끝 | `done` / `error` | 결과 정리, `output/auto_debug_*` 저장, UI에 `done` | `save_log` |

**판정과 DB 기록**

- 판정 규칙은 `navigation/item_policy.py`에 있습니다. 썬연료는 `danger`, 생수·휴지는 `safe`입니다. 회수 정책 기본값은 `PRM["pick_policy"]="danger_only"`입니다.
- 잡는 방식은 옆에서 잡기(`side`)만 지원합니다(`GRASP_SUPPORTED`).
- 서버는 `위험` 감지가 들어오면 알림을 만들고 로봇에 `stop`(BR-16)을 보냅니다. Isaac 브리지는 `abort=True`가 붙은 `stop`만 미션 중단으로 처리하고, 나머지 문도 끝까지 검사합니다.
- 위험 판정 검사는 모든 위험 물품을 압류 처리해야 **차단**할 수 있습니다. 정상 판정은 **통과**만 가능합니다(`app/rules.py`).

---

## 4. 저장소 구조

```
Vehicle_inspection_robot/
├─ README.md                         이 문서
├─ README_설치_실행.md               2026-12-02 Lynx 버전 설치·실행 요약 (zip 배포 기준)
├─ CHANGES_20261202.txt              2026-12-02 수정 위치 목록 ([수정 2026-12-02] 주석 grep 결과)
├─ 0001-Rewrite-README-...patch      README 재작성 패치 파일 (기록용, 실행에 쓰지 않음)
├─ install.sh                        경로 바꾸기 + .venv_yolo + env_lynx.sh + 환경 점검 (sudo 없음)
├─ .gitignore                        venv, output/, DB, 로그, env_lynx.sh 제외
├─ docs/images/                      README 그림 (시스템 구조, 기능 흐름)
├─ env_snapshot/                     원래 PC 환경 기록 (버전, YOLO venv pip freeze)
├─ door_opening/scripts/             YOLO 데이터 생성(data_gen_v2.py)·robot_det 재학습 스크립트
├─ mobile_vehicle_inspection_robot_system/
│   └─ pc1_simulation/assets/lynx/   Lynx + 바구니 USD (lynx_cargo_v2.usd: RGB-D·2D 라이다 ROS 2 그래프 포함)
└─ vehicle_inspection_physx/         ★ 메인 패키지
    ├─ README.md                     패키지 개요 (2026-11-30 기준)
    ├─ COMMIT_NOTES_20261206.md      2026-12-06 그리퍼·집기·보기 자세 개선 묶음 설명 (시험 결과, 알려진 문제)
    ├─ install.sh                    패키지 단독 설치 스크립트 (구버전, 루트 install.sh 권장)
    ├─ requirements_yolo.txt         YOLO venv 최소 패키지
    ├─ 실행_명령.md / 설치_및_실행.md / 설치_및_실행_팀원원본.md   이전 실행 안내 (기록용)
    ├─ docs/                         변경·상태·트러블슈팅·sim2real 위험 기록
    ├─ shared/models/                YOLO 가중치
    ├─ pc1_simulation/               Isaac Sim 쪽 (PC1)
    │   ├─ assets/                   맵(korean_checkpoint_short.usda), 물품 USD, Lula 로봇 설명
    │   ├─ config/                   paths.py (에셋·프림 경로)
    │   ├─ world/                    장면 구성 (setup_auto.py 진입점)
    │   ├─ robots/robot1/            Stretch 4 제어·그리퍼(gripper.py)·IK·물품 측정
    │   ├─ robots/robot2/            Lynx 바퀴 제어
    │   ├─ sensors/                  라이다, 카메라·YOLO
    │   ├─ control/                  주행·센서 런타임, Lynx 제어기, 바구니 인식
    │   ├─ navigation/               미션 상태 머신, 집기(grasp_task), 위에서 보기(top_look), 차 인식, 민코프스키 경로, 판정
    │   ├─ localization/             바퀴 엔코더 + 자이로 위치 추정 (sim2real)
    │   ├─ ros2_bridge/              UI 브리지, Lynx 인계, 녹화, ROS 2 경계
    │   ├─ scripts/                  호스트 실행 스크립트, lynx_demo/
    │   ├─ tests/                    standalone / lidar / ros2 시험
    │   ├─ maps/, docs/              자리표시 (README 한 줄)
    ├─ pc2_control/                  제어 PC (PC2) 쪽: ROS 2 패키지, Roboflow 판정 서비스
    └─ external/                     원래 PC 홈 폴더 밖에서 쓰던 파일 사본
        ├─ Downloads/                차, Stretch URDF/USD, 썬연료, 생수·휴지, Lynx 패키지
        ├─ tools/isaacsim-mcp-server Isaac MCP 확장 (외부 오픈소스, MIT)
        └─ Vehicle_inspection_robot/inspection_ui   관제 서버 + 화면 + DB + ROS 2 중계
```

용량: 작업 트리 약 220 MB (USD·STL·가중치 포함), `.git` 포함 약 390 MB. 큰 파일은 Git LFS 없이 일반 커밋으로 들어 있습니다.

---

## 5. 모듈 상세

### 5.1 `pc1_simulation/world/` 장면 구성

| 파일 | 역할 |
|---|---|
| `setup_auto.py` | **진입점.** 시작 위치(`AUTO_START`: Stretch `(-0.60, -15.50, 90°)`, Lynx `(-0.60, -17.00, 90°)`), 추가 물품, 차 이동량(`CAR_SHIFT_X=-0.6`)을 정한 뒤 `setup_stretch.py`를 exec 합니다. 이어서 물리 장면을 CPU로 바꾸고(GPU dynamics 끔, MBP), 물품과 그리퍼 모델(`gripper.py`의 `GRIPPER.setup`)을 넣고, 모든 제어 모듈을 같은 네임스페이스에 exec 합니다. 연석에 충돌체를 붙이고 PhysX 라이다 2개를 답니다. 마지막에 `auto_selfcheck()`를 돌립니다. |
| `setup_stretch.py` | 메모리 스테이지에 맵을 서브레이어로 얹습니다(맵 파일 저장 안 함). 쏘나타를 놓고 문 4개를 75°로 엽니다(경첩 한계도 장면에서만 넓힘). 운전석 물품, Stretch USD 참조, Lynx 패키지 참조를 넣고 보이지 않는 충돌 바닥(`/World/CollisionGround`)을 만듭니다. `stretch.py`·`stretch_task.py`를 exec 하고 접촉 감시를 켭니다. (Surface Gripper와 손가락 마찰 설정은 2026-12-06에 빠졌고, 손끝 마찰·충돌 근사는 `gripper.py`가 설정합니다.) |
| `scene.py` | 같은 장면을 함수(`build`, `open_doors`)로 만든 헤드리스 시험용 버전 (`tests/lidar/check_jt128_scene.py`가 사용). |

장면 물품 배치 (차 기준, `CAR_SHIFT_X` 적용 전 월드 좌표):

| 프림 | 파일 | 위치 | 판정 |
|---|---|---|---|
| `SunFuel` | `external/Downloads/SunFuel(1).usdz` | 운전석 | 위험 |
| `TissueRoll` | `water_tissue_drone/tissue_roll.usda` | 운전석 | 정상 |
| `WaterBottle` | `water_bottle.usda` | 뒷좌석 (Stretch 쪽) | 정상 |
| `SunFuel_2` | `external/Downloads/SunFuel(1).usdz` | 뒷좌석 (반대편), 세움 | 위험 |
| `WaterBottle_4` | `water_bottle.usda` | 조수석 (반대편) | 정상 |

`scripts/lynx_demo/place_items.py`는 시연용으로 배치를 바꿉니다. `SunFuel_2`를 뒷좌석 `(2.0, -8.70)`으로 옮깁니다. Lynx 바구니는 자홍색으로 칠합니다(머리 카메라 마스킹용).

### 5.2 `pc1_simulation/robots/` 로봇

| 파일 | 역할 |
|---|---|
| `robot1/stretch.py` | Stretch 4 관절 명령(`command`, `move`, `arm_targets`), 물리 스텝 콜백(`_on_step`), 옴니휠 구동(`holo_setup`, `holo_drive`, 가속 0.25 m/s², 최고 0.3 m/s), 게인 비교(`check_gains_usd`, 덮어쓰지 않음), 손가락 마찰. DOF 61(롤러 48 포함), 리프트 0~1.2 m, 팔 4단 각 0~0.13 m. |
| `robot1/stretch_task.py` | 접촉 감시(`start_contact_monitor_stretch`, `contacts`), 바퀴 접지 확인, 평가용 물품 자세. 레거시 고정 좌표 집기, `kin_attach`, Surface Gripper 코드는 삭제됨. |
| `robot1/gripper.py` | **물리로 쥐기** (붙이기 없음). `GRIPPER` 객체 하나로 장면 설정(`setup`: 손끝 충돌 볼록 분해, 마찰 2.0/2.0, 비틀림 접촉 반경 18 mm, 구동 상한 7 N·m), 벌림 표 보정(`calibrate`), 벌리기(`open_for`, `open`), 쥐기(`close`: 0.3 N·m로 접촉 찾기 → 스프링형 구동 강성 25 N·m/rad, δ 0.22 rad → 5.5 N·m + 좌우 대칭 결합 50 N·m/rad), 물리 스텝마다 구동(`step`), 손 상태(`state`: 휨으로 잡힘·빈손·미끄러짐), 놓은 뒤 멈춤 대기(`wait_still`). 튜닝 근거가 `GRIP_PRM` 주석에 있습니다. |
| `robot1/grip_physical.py` | (미사용) 이전 물리 그리퍼 (δ 0.24 rad → 6 N·m). 2026-12-06부터 `setup_auto.py`가 `gripper.py`를 씁니다. 기록용으로 남김. |
| `robot1/reach_ik.py` | 진입점에서 손목 카메라로 물품을 다시 재고, 실제 베이스 자세에서 Lula FK 뉴턴법으로 리프트·팔 길이·손목 yaw를 풉니다(잔차 5 mm). |
| `robot1/item_measure.py` | 손목 깊이 점군으로 폭·높이·주축을 재서 `upright`/`lying`을 구분하고 잡는 높이·벌림을 정합니다(물품 이름별 사전 치수를 쓰지 않음). |
| `robot1/reach_top.py` | (미사용) 눕힌 길쭉한 물체 위에서 잡기. 2026-12-02부터 `setup_auto.py`에서 빠졌습니다. 기록용으로 남김. |
| `robot1/robot_jt128.py` | Hesai JT128 RTX 라이다를 라이다 링크에 다는 코드 (현재 메인 장면은 PhysX 라이다 사용, 시험용으로 남김). |
| `robot2/robot2.py` | Lynx 4륜 스키드 스티어 바퀴 속도(`wheels`), 엔코더 읽기(`wheel_sample`), 간단한 `goto`. |

### 5.3 `pc1_simulation/sensors/` 센서

| 파일 | 역할 |
|---|---|
| `physx_lidar.py` | **현재 쓰는 머리 라이다.** `RotatingLidarPhysX` 2개(360°×180°, 0.5°×2.0°, 10 Hz, 0.1~40 m). 물리 스텝마다 열을 모아 한 바퀴로 확정합니다. 충돌체만 맞힙니다. |
| `jt128_config.py`, `jt128_lidar.py` | JT128 사양 → OmniLidar 속성, RTX 점 구름 읽기. 같은 인터페이스(`LidarRig`)라 바꿔 끼울 수 있습니다. 실행에 motion BVH 인자가 필요합니다(`start_isaac_jt128.sh`). |
| `perception.py` | 카메라 사양(`CAMERA_SPECS`: 손목 OAK-D SR 80°, 머리는 레거시 D415 값), 역투영, 팀 YOLO 물품 마스크, 원통 근사 위치(`item_geometry`). |
| `yolo_server.py` | `.venv_yolo`에서 계속 도는 추론 서버. 모델은 처음 쓸 때 한 번만 올립니다. |
| `yolo_client.py` | Isaac 쪽 클라이언트. `builtins.VINSP_YOLO_CLIENT` 하나만 써서 서버가 여러 개 뜨지 않게 합니다. |
| `yolo_infer.py` | 한 장 추론용 단독 스크립트 (현재 미션에서는 안 씀). |

### 5.4 `pc1_simulation/control/` 런타임 제어

| 파일 | 역할 |
|---|---|
| `auto_sim.py` | Isaac 쪽 런타임 전체. 정책 값 `PRM`, 로봇 치수 측정(`measure_robots`), 라이다 스캔(`lidar_scan`: 자기 몸·Lynx 제외, 3 cm voxel, 지면 추정), 카메라(`setup_cams`, `capture`), 경로 추종 주행(`nav_start`, `_drive_step`: 거리 감시로 감속·정지), 빠져나오기(`escape_*`), 정지 유지(`_hold`), 코(팔·그리퍼) 모양(`nose_now`), Lynx 관측(`lynx_observation`), 시뮬레이션 시간 대기(`sim_wait`, `sim_sleep`), 궤적 기록. |
| `lynx_controller.py` | **Lynx 로컬 제어기** (ROS 2 메시지만 사용, 위치 정답 없음). 모드: `follow`(1.5 m), `follow_close`(1.15 m), `wait`, `dock`(0.45 m 접근), `reverse`(0.8 m 후진), `yield`(옆으로 비키기). 놓치면 빠져나간 쪽으로 돌며 찾기(`SEARCH_*`). 2D 라이다로 진행 방향을 검사합니다(`Scan.permits`). |
| `lynx_basket.py` | 라이다·깊이 점에서 사각 바구니 테두리를 찾고(`locate_basket`), 팔이 닿는 바구니 안쪽 점을 고릅니다(`reachable_basket`). |
| `basket_mask.py` | 자홍색 바구니 HSV 마스크와 점군 → 바구니 윗면 사각형 (Isaac 없이 시험 가능). |

### 5.5 `pc1_simulation/navigation/` 판단·경로

| 파일 | 역할 |
|---|---|
| `auto_mission.py` | **미션 상태 머신** (`mission()`). 문 처리(`serve_door`), 촬영·판정(`look_items`, 보기 자세 계획 `look_view_plan`), 집기 시도(`grasp_item` → `GraspTask`), 넘겨주기(`handover`), 넘길 자리 만들기(`lynx_make_room`), 돌려놓기(`put_back`), 반대편(`go_other_side`), 복귀(`return_home_with_lynx`), Lynx 명령(`set_lynx_mode`, `lynx_yield_visual`), 상태 조회(`auto_status`), 기록 저장(`save_log`). |
| `grasp_task.py` | **옆에서 집기 한 번** (`GraspTask.run`). 진입 → 진입점에서 손목 깊이로 다시 재서 원 맞추기 보정 → IK → 쥐기 → 잘못 쥠 판정(닿은 각 > 벌림 + 0.03 rad면 들지 않음) → 들기·빼기. 쥔 동안 손 안 물품 축을 1 s마다 재서 20° 넘게 돌면 주행 속도 0.5배(`inhand_watch`), 쥔 동안만 관절 솔버 반복을 올림(`hold_solver`). |
| `top_look.py` | 집기 자세를 못 찾으면 물품 위로 팔을 뻗고 손목을 90° 숙여 내려다보며 다시 잽니다 (물품마다 1번). |
| `collision_model.py` | 구 모델 그리퍼 충돌 판정. `COLL_PRM["use"]=False`라 현재 꺼져 있습니다. |
| `auto_core.py` | Isaac 없는 계산: 점유 격자(`Grid`), A*(`plan_path`), 차 옆면·열린 문 맞추기(`fit_car_and_doors`), 집기 자세 탐색(`grasp_search`), 진입 직선, 리프트 여유, 바구니 맞추기, 추종 논리, 3륜 역기구학. 마스트 높이 층은 원 대신 실제 마스트 단면 사각형 + 3 cm로 검사합니다(`MAST_PRM`). `WIN_PRM`, `FRAME_PRM`은 꺼져 있습니다. |
| `vehicle_perception.py` | 차량 YOLO 박스 안 점(씨앗) + 라이다 영역 성장 → `VehicleModel`(차 좌표계, 길이·폭, 열린 문 판). 옆면 밀도 봉우리로 방향을 고르고, 경첩 기준으로 재인식 흔들림을 막습니다(`anchor_to_prev`). |
| `vehicle_approach.py` | 런타임 접근. 머리 영상을 바로 세워 YOLO에 넣고(`_upright_k`), 라이다를 영상에 투영해 차 점을 고르고(실제 Stretch 4 머리는 RGB만), 구간마다 차를 다시 인식하며 민코프스키 경로로 이동합니다. 회전 안전 규칙(`_safe_turn`)도 여기 있습니다. |
| `raster_minkowski.py` | **기본 경로 계산** (`PRM["mk_mode"]="raster"`). 높이 층마다 "라이다 점 ⊕ (−그 높이의 로봇 모양)"을 격자에 칠하고 합친 뒤 A* + 직선화. 마스트 층의 로봇 모양은 마스트 사각형(`vehicle_approach.py`가 만듦)입니다. |
| `minkowski_path.py` | 다각형 버전: 차 몸체·문 판 ⊕ 로봇 원 → 가시성 그래프 최단 경로. 차 좌표계 `VehicleFrame`. |
| `item_policy.py` | 클래스 → (판정, 한국어 이름, 잡는 방식). 회수 대상 고르기(`split`). 지원하는 잡는 방식은 `GRASP_SUPPORTED=("side",)` 하나입니다. |

### 5.6 `pc1_simulation/localization/` 위치 추정 (sim2real)

| 파일 | 역할 |
|---|---|
| `estimator.py` | 옴니휠 오도메트리(`WheelOdom`), 차 기준 점군(`CarReference`), point-to-line ICP, EKF(`PoseEKF`), 직선 맞추기. numpy만 사용. |
| `runtime.py` | Isaac 안에서 미션에 붙입니다(`loc_install`). `shadow`는 추정만 기록, `est`는 제어도 추정 좌표로 합니다. 바퀴 엔코더(vx, vy) + 시뮬레이션 자이로(wz, 바이어스·잡음 모델) 적분, 정지 감지(ZUPT)로 바이어스 추정. `est`에서는 장애물 지도를 최근 10 s 점만 씁니다. `corr`이 켜져 있으면 차 옆면·문짝·경첩으로 보정합니다. 자이로 보정 중(브레이크)에는 회전을 0으로 적분합니다(2026-12-06, 보정 30 s 동안 0.68° 흐르던 문제 수정). 기록은 `output/loc/`. |

### 5.7 `pc1_simulation/ros2_bridge/` 외부 연동

| 파일 | 역할 |
|---|---|
| `isaac_ui_bridge.py` | **Isaac ↔ 관제 UI 브리지.** 장면 만들기 → 정차 확인 → [검사 시작] 대기 → `mission()` 실행 → 상태·자세(5 Hz, 차량 기준 좌표)·사진·감지·회수·접촉·완료 이벤트 전송. 1 s마다 라이다 화면 PNG(라이다 점, 확장 장애물, 경로, 두 로봇)를 보냅니다. 일시정지·재개(`InspectionPlayback`), 검사 중단, 조치 뒤 다음 차량 준비도 처리합니다. 회수 실패 사유가 `도달 불가`이면 `관리자 확인 필요` 알림을 함께 보냅니다. 전송 방식은 `UI_TRANSPORT=ros2`(`RosPoster`) 또는 HTTP(`Poster`). |
| `lynx_handover.py` | Stretch ↔ Lynx 명령 채널(`/robot2/handover/command`·`status`, JSON). Lynx 쪽 수신 노드가 `LynxController`를 돌리고 `/robot2/vision/stretch`, `/robot2/scan`을 받습니다. 타이머는 시뮬레이션 시간 기준입니다. |
| `ros2_record.py` | 녹화용 토픽 발행 (`rec_start`, `rec_stop`). YOLO 판정 화면도 발행하고 `output/yolo_vis/`에 저장합니다. |
| `ros2_io.py` | 실물 드라이버와 같은 경계(`/clock`, `/joint_states`, `/jt128/*/points` 발행, `/cmd_vel` 구독). `pc2_control`과 짝을 이루는 실험용이며 `mission()`과 같이 쓰지 않습니다. |
| `inspection_bridge.py`, `inspection_pose.py` | Roboflow 판정 서비스(`pc2_control/.../inspection_rf`)에 손목 프레임을 보내고 결과 박스를 3D로 바꿉니다. `PRM["use_roboflow"]=False`가 기본이라 평소에는 꺼져 있습니다. |

### 5.8 `pc1_simulation/scripts/` 실행 스크립트

| 파일 | 실행 위치 | 역할 |
|---|---|---|
| `lynx_demo/run_lynx_demo.sh` | 호스트 | **전체 시연 한 번에** (아래 7.1) |
| `lynx_demo/stop_lynx_demo.sh` | 호스트 | 미션 멈춤, rosbag 정상 종료(10 s 뒤 강제), Lynx 비전·중계 노드 끄기, `--video`면 mp4 |
| `lynx_demo/stage_watch.py` | 호스트 | 미션 단계와 주요 로그를 터미널에 출력, 끝나면 종료 |
| `lynx_demo/q.py` | 호스트 | Isaac 안에서 파이썬 한 줄 실행하고 stdout 출력 |
| `lynx_demo/place_items.py`, `basket_funnel.py` | Isaac | 시연 배치, 바구니 안 깔때기 판 4장(물품이 가운데로 모이게) |
| `start_sim.sh` | 호스트 | Isaac 켜기 + 장면 (`--ui`: UI 서버 + HTTP 브리지) |
| `mission.sh`, `stop.sh`, `record_bag.sh` | 호스트 | 미션 시작(`--rec`면 녹화), 멈춤, rosbag 녹화 |
| `start_mission.py` | 호스트 | 장면 + 미션 (`--setup`, `--abort`). 경로를 파일 위치로 계산 |
| `mcp_status.py` | 호스트 | 미션 상태 한 줄 (`--done`이면 끝났을 때 종료 코드 0) |
| `kit_inject.py` | 호스트 | 파이썬 파일을 MCP로 Isaac에 exec. "still starting up"이면 3 s마다 재시도 |
| `kit_setup_scene.py`, `kit_start_mission.py`, `kit_stop.py`, `kit_rec_start.py`, `kit_loc_install.py`, `kit_ui_ros2.py`, `kit_ui_ros2_lynx.py` | Isaac | 위 스크립트들이 넣는 조각 (장면, 미션 시작, 정지, 녹화, 위치 추정, ROS 2 UI 브리지) |
| `lynx_vision.py` | `.venv_yolo` + ROS 2 | Lynx RGB-D에서 `robot_det` YOLO(conf 0.5)로 Stretch를 찾고, 박스 아래쪽 베이스 영역의 깊이로 거리를 잽니다 |
| `bag_to_video.py` | ROS 2 Python | bag → mp4 2개 (접근·집기·넣기, YOLO 카메라 4분할). `full`이면 전체 구간 |
| `start_isaac_jt128.sh` | 호스트 | RTX 라이다용 motion BVH 인자를 붙여 Isaac 실행 |

### 5.9 `pc2_control/` 제어 PC (다음 단계용)

| 경로 | 역할 |
|---|---|
| `ros2_ws/src/vinsp_base/` | ament_python 패키지. `wheel_odometry`(엔코더 → `/odom`, TF), `cloud_merge`(JT128 2개 → `/jt128/points`), `kiwi.py`(URDF에서 3륜 기구학). `base.launch.py`, `localization.launch.py`(pointcloud_to_laserscan + slam_toolbox lifecycle), `bringup.launch.py`. |
| `web/backend/inspection_rf/` | 손목 프레임 → Roboflow 워크플로 → 위험/안전 판정 HTTP 서비스(`127.0.0.1:8767`). `ROBOFLOW_API_KEY` 필요. 판정 해석은 `risk.py`. |
| `config/`, `web/frontend/` | 자리표시 (화면은 `inspection_ui`를 그대로 사용) |

### 5.10 `external/Vehicle_inspection_robot/inspection_ui/` 관제

| 경로 | 역할 |
|---|---|
| `app/main.py` | FastAPI 앱: REST, WebSocket(`/ws` 브라우저, `/ws/robot` 로봇), 라이다 화면 메모리 저장(`/api/view/*`), 정적 파일 |
| `app/service.py` | 업무 로직: 검사 생성·시작(신원·하차·정차 확인), 로봇 이벤트 처리, 사진 저장, 압류, 통과·차단, 일시정지 |
| `app/rules.py` | 구역 요약, 등급 계산, 통과·차단 가능 여부 (화면 `zones.js`와 같은 규칙) |
| `app/schema.sql`, `app/db.py`, `app/seed.py`, `app/hub.py` | DB 스키마, 연결(WAL), 기준 데이터(좌석 4곳, 물품 7종), WebSocket 방송 |
| `ros2/ros_bridge.py` | ROS 2 ↔ 서버 중계 노드 |
| `web/` | `index.html`(검사), `records.html`(운행기록), `js/{main,api,render,records,zones}.js`, `css/app.css` |
| `tools/start_isaac_ui.sh`, `tools/isaac_inject.py` | 팀 UI 원래 실행 도구 (브리지 기본 경로가 옛 `~/door_opening`이라 지금은 `run_lynx_demo.sh UI=1` 사용) |
| `tests/` | pytest (DB, 규칙, 이벤트, 시작 API, 조치) |
| `docs/` | BRD v3.4 PDF, 시나리오 1 대본, 설계·계획 문서 |

### 5.11 그 밖의 폴더

| 경로 | 내용 |
|---|---|
| `external/Downloads/stretch4_urdf_v6/` | Stretch 4 공식 URDF 변환본, 옴니휠 USD(`usd/stretch4_sg4_omni.usd`, 질량 58.6 kg·롤러 48개·게인 포함), 게인표(`omni_gains.py`), 에셋 생성·점검·단독 예제 스크립트 |
| `external/Downloads/sonata_isaac_clean.usd` | 쏘나타 (문 4개 경첩 관절) |
| `external/Downloads/SunFuel(1).usdz` | 썬연료 캔 |
| `external/Downloads/water_tissue_drone/` | 생수·휴지·드론 USD (드론은 장면에서 안 씀) |
| `external/Downloads/test_picup_truck_package/` | 이전 Lynx 패키지 장면(`test_picup_truck.usd`), 차량 순찰 BehaviorScript 예제 |
| `external/tools/isaacsim-mcp-server/` | Isaac MCP 확장. `scripts/run_isaac_sim.sh`가 확장을 켠 채 Isaac을 실행합니다 |
| `mobile_vehicle_inspection_robot_system/.../lynx_cargo_v2.usd` | **시연에 쓰는 Lynx** (`VINSP_LYNX_RGBD=1`일 때). 전방 RGB-D(`/robot2/camera/*`)와 2D 라이다(`/robot2/scan`) ROS 2 그래프 포함 |
| `door_opening/scripts/` | `data_gen_v2.py`(Isaac 안에서 items 4000장, vehicle 2000장, robot 2000장 생성), `train_robot_det_v2.py`(robot_det 60 에폭 재학습) |
| `env_snapshot/` | `versions.txt`(원래 PC 버전), `venv_yolo_freeze.txt`(install.sh가 이 목록으로 설치) |

---

## 6. 설치

### 6.1 필요한 환경 (원래 PC 기준, `env_snapshot/versions.txt`)

| 항목 | 버전 |
|---|---|
| OS | Ubuntu 24.04 |
| GPU | NVIDIA, 드라이버가 CUDA 12.8 이상 지원 (원래 PC: RTX 5080 Laptop 16 GB, 드라이버 580) |
| Isaac Sim | **5.1.0 standalone** (기본 `~/isaacsim`, 다르면 `ISAACSIM_ROOT`) |
| ROS 2 | **Jazzy** `ros-jazzy-desktop`, `ros-jazzy-rosbag2-storage-mcap`, `ros-jazzy-cv-bridge` |
| 시스템 Python | 3.12 + `python3-opencv`, `python3-pil`, `python3-numpy` (영상 변환) |
| 디스크 | 저장소 약 0.4 GB + YOLO venv 약 6 GB |
| (선택) PC2 | `ros-jazzy-slam-toolbox`, `ros-jazzy-pointcloud-to-laserscan`, `ros-jazzy-robot-state-publisher` |

### 6.2 받기와 경로 바꾸기

코드 안에 원래 PC 절대경로(`/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/...`)가 들어 있습니다. **받은 뒤 반드시 `install.sh`를 한 번 실행하세요.**

```bash
git clone https://github.com/kswoo02/Vehicle_inspection_robot.git
cd Vehicle_inspection_robot
bash install.sh                                   # 경로 바꾸기 + .venv_yolo + env_lynx.sh + 점검
# ISAACSIM_ROOT=/opt/isaacsim bash install.sh     Isaac 이 ~/isaacsim 이 아닐 때
# bash install.sh --no-venv                       venv 없이 경로만 바꾸고 점검
```

`install.sh`가 하는 일:
1. 텍스트 파일 안의 원래 경로를 이 폴더 기준으로 바꿉니다. 끝에 "남은 원래 PC 경로가 든 파일: 0 개"가 나와야 정상입니다.
2. `env_lynx.sh`를 만듭니다(`ROS_DOMAIN_ID=115`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, Isaac ROS 브리지 lib 경로). 시연 스크립트가 자동으로 읽습니다.
3. `vehicle_inspection_physx/.venv_yolo`를 `env_snapshot/venv_yolo_freeze.txt`로 만듭니다(torch 2.11 cu128, ultralytics 8.4.220).
4. Isaac Sim, ROS 2, mcap, cv_bridge, GPU, venv를 점검합니다.

> `sudo`를 쓰지 않고 `~/.bashrc`도 바꾸지 않습니다.
> 경로를 바꾸면 추적 중인 파일이 수정된 상태가 됩니다(`git status`에 나옴). 이 변경은 커밋하지 마세요. 폴더를 옮겼다면 새로 받아서 다시 실행하세요.

### 6.3 관제 UI venv (UI를 쓸 때만)

```bash
cd vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui
python3 -m venv --system-site-packages .venv      # rclpy 를 쓰려면 --system-site-packages 필요
.venv/bin/pip install -r requirements.txt         # fastapi, uvicorn, websockets, pytest, httpx
```

### 6.4 사용 장비

| 구분 | 장비 | 비고 |
|---|---|---|
| Isaac Sim PC | Ubuntu 24.04, NVIDIA GPU (원래 PC: RTX 5080 Laptop 16 GB, 드라이버 580) | 장면·물리·미션·YOLO 서버·Lynx 비전 노드·녹화 |
| 관제 PC (선택) | Ubuntu 24.04 + ROS 2 Jazzy + 브라우저 | `UI=remote`일 때 FastAPI 서버와 ROS 2 중계 노드. 없으면 Isaac Sim PC에서 같이 실행(`UI=1`) |
| 네트워크 | 같은 네트워크, `ROS_DOMAIN_ID=115`, `rmw_fastrtps_cpp` | 관제 PC ↔ Isaac Sim PC는 ROS 2 DDS로만 연결 |
| 로봇 1 (시뮬레이션) | Hello Robot Stretch 4 + Stretch Gripper 4 | 3륜 옴니휠(롤러 48개), 리프트 0~1.2 m, 팔 4단 0.52 m, 손목 3축 |
| 로봇 1 센서 | 머리 회전 라이다 ×2 (JT128 장착 위치, PhysX 라이다), 머리 RGB(-D) 카메라, 손목 RGB-D (OAK-D SR 사양, 80°), IMU 자이로 모델 | 실물 Stretch 4 머리는 RGB만 있음 (15장) |
| 로봇 2 (시뮬레이션) | Husarion Lynx + 자홍색 바구니 (`lynx_cargo_v2.usd`) | 4륜 스키드 스티어 |
| 로봇 2 센서 | 전방 RGB-D 카메라, 2D 라이다 (RPLIDAR S2E OmniLidar) | `/robot2/camera/*`, `/robot2/scan` |
| 차량·물품 에셋 | 현대 쏘나타 2009 (문 4개 75°), 썬연료, 생수, 휴지 | `external/Downloads/` |

### 6.5 의존성 목록

| 파일 | 쓰는 곳 | 내용 |
|---|---|---|
| `env_snapshot/venv_yolo_freeze.txt` | `vehicle_inspection_physx/.venv_yolo` (`install.sh`가 이 목록으로 설치) | torch 2.11.0+cu128, torchvision 0.26.0+cu128, ultralytics 8.4.220, numpy 2.5.4, opencv-python 5.1.0.95, pillow 13.0.0 등 63줄 |
| `vehicle_inspection_physx/requirements_yolo.txt` | YOLO venv 최소 목록 (참고용) | ultralytics, numpy, pillow, matplotlib, polars, psutil, ultralytics-thop |
| `vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui/requirements.txt` | 관제 UI venv (`.venv`, 6.3) | fastapi, uvicorn[standard], websockets, pytest, httpx |
| `vehicle_inspection_physx/pc2_control/web/backend/inspection_rf/requirements.txt` | (선택) Roboflow 판정 서비스 | inference-sdk |
| apt | 시스템 | `ros-jazzy-desktop`, `ros-jazzy-rosbag2-storage-mcap`, `ros-jazzy-cv-bridge`, `python3-opencv`, `python3-pil`, `python3-numpy` (6.1) |
| Isaac Sim 내장 Python 3.11 | Isaac 안 코드 | numpy, scipy, omni·pxr (Isaac Sim 5.1.0에 포함, 따로 설치 없음) |

### 6.6 설치 확인 (Isaac 없이)

```bash
cd vehicle_inspection_physx/pc1_simulation
python3 -m pytest -q tests/standalone
```

---

## 7. 실행

모든 명령은 저장소 루트에서 실행합니다.

### 7.1 전체 시연 (권장)

```bash
bash vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/run_lynx_demo.sh demo1
```

스크립트가 하는 일:

| 단계 | 내용 | 로그 |
|---|---|---|
| [0] | (`UI=1`) 관제 서버 `:8000` + ROS 2 중계 노드 켜기 | `inspection_ui/data/logs/` |
| [1/7] | Isaac Sim + MCP 확장 켜기, `:8766` 열릴 때까지 대기 | `output/logs/start_sim.log`, `isaac.log` |
| [2/7] | 장면 + UI 브리지(ROS 2, RGB-D Lynx). 브리지 상태가 "대기"가 될 때까지 대기 | |
| [3/7] | 물품 배치(`place_items.py`), 바구니 깔때기(`basket_funnel.py`) | |
| [4/7] | Lynx 비전 노드(`lynx_vision.py`) 켜기 | `output/logs/lynx_vision.log` |
| [4.5] | 위치 추정 붙이기 (`LOC_MODE`, 기본 `est`) | |
| [5/7] | 녹화 토픽 켜기 + `ros2 bag record -s mcap` | `output/bags/<이름>_<시각>/` |
| [6/7] | (`GUI=0`) 화면 갱신 끄기 | |
| [7/7] | 미션 시작 (`UI=1`/`remote`면 관제 화면의 [검사 시작]을 기다림) | |

**환경 변수**

| 변수 | 기본 | 설명 |
|---|---|---|
| `UI` | `0` | `1`: 이 PC에서 관제 서버와 중계 노드를 켜고 [검사 시작]을 기다림. `remote`: 관제 PC가 따로 있음 |
| `GUI` | `1` | `0`: Isaac 화면 갱신 끔 (약 20 % 빠름, 녹화는 그대로) |
| `NO_BAG` | `0` | `1`: rosbag 녹화 안 함 |
| `LOC_MODE` | `est` | `est`: 엔코더 + 자이로 추정 좌표로 제어. `shadow`: 추정은 기록만, 제어는 정답 좌표. `off`: 정답 좌표 제어 |
| `LOC_CORR` | `0` | `1`: 차 옆면·문짝·경첩으로 위치 보정 |
| `LYNX_OBS` | `vision` | `vision`: 바구니 위치를 라이다 테두리 / 자홍색 마스크로 관측. `gt`: 시뮬레이터 정답 |
| `ROS_DOMAIN_ID` | `115` | 관제 PC와 같게 |
| `ISAACSIM_ROOT` | `~/isaacsim` | `env_lynx.sh`에 들어감 |

**진행 보기, 멈추기, 영상**

```bash
python3 -I vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/stage_watch.py vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo
python3 -I vehicle_inspection_physx/pc1_simulation/scripts/mcp_status.py
bash vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/stop_lynx_demo.sh           # 멈춤 + bag 닫기
bash vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/stop_lynx_demo.sh --video   # + 마지막 bag 을 mp4 로
```

### 7.2 관제 UI로 검사

```bash
UI=1 bash vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/run_lynx_demo.sh ui1
```

1. 브라우저에서 <http://localhost:8000/>를 엽니다. 다른 PC에서는 `http://<IP>:8000/`입니다.
2. 오른쪽 위 **서버 연결됨**, 왼쪽 **차량 정차: 정차 확인**이 보이면 준비가 끝난 것입니다.
3. 차량번호를 입력하고 **신원 확인 완료**, **하차 확인**을 체크한 뒤 **검사 시작**을 누릅니다.
4. 진행 상황에서 두 로봇 위치, 상태, 좌석별 결과, 라이다 화면, 이벤트 기록을 봅니다. **일시정지**와 **검사 중단**도 여기서 합니다.
5. 끝나면 결과 팝업에서 좌석별 사진과 판정을 확인합니다. 위험물은 압류 확인 후 **차단**, 정상은 **통과**를 누릅니다.
6. 조치가 끝나면 브리지가 장면을 새로 만들고 정차를 다시 확인합니다. 다음 차량을 바로 검사할 수 있습니다.
7. 상단 **운행기록**에서 차량번호·기간·등급으로 이전 검사를 찾습니다.

관제 PC를 따로 쓸 때(`UI=remote`), 관제 PC에서는 다음을 실행합니다.

```bash
cd vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui
env -u LD_LIBRARY_PATH .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 &
source /opt/ros/jazzy/setup.bash && source config/ros_env.sh
SERVER_URL=http://127.0.0.1:8000 .venv/bin/python ros2/ros_bridge.py
```

### 7.3 개별 실행 (디버그용)

```bash
S=vehicle_inspection_physx/pc1_simulation/scripts
bash $S/start_sim.sh                 # Isaac + 장면 (Lynx 는 이전 패키지 모델, 시각 추종 없음)
bash $S/mission.sh [--rec run1]      # 미션 시작 (+ 녹화)
bash $S/stop.sh                      # 멈춤
python3 -I $S/start_mission.py --abort
```

Isaac Script Editor에서 직접 실행하려면 다음을 붙여 넣습니다.

```python
import builtins; builtins.AUTO_NS = {"__name__": "auto_ns"}
exec(open('<저장소>/vehicle_inspection_physx/pc1_simulation/world/setup_auto.py').read(), builtins.AUTO_NS)
exec("import asyncio\nAUTO_TASK = asyncio.ensure_future(mission(wait_car=False, both_sides=True))", builtins.AUTO_NS)
# 상태: builtins.AUTO_NS["auto_status"]()   중단: builtins.AUTO_NS["AUTO"]["abort_req"] = True
```

> UI 모드에서는 `mission.sh`를 따로 실행하지 마세요. 미션이 두 번 돌면서 충돌합니다.

---

## 8. 결과물 (`output/`)

`vehicle_inspection_physx/output/` 아래에 쌓이며 Git에는 올라가지 않습니다.

| 경로 | 내용 |
|---|---|
| `logs/` | Isaac, 장면, Lynx 비전, rosbag 로그. `last_bag.txt` |
| `bags/<이름>_<MMDD_HHMMSS>/` | mcap bag (토픽 목록은 9.3절) |
| `videos/<bag 이름>/` | `bag_to_video.py` 결과 mp4 |
| `auto_debug_<시각>/` | `log.json`(결과·이벤트·상태·접촉·측정값), `traj.json`(0.25 s 궤적), `grid.npz`(지도·라이다 점), 경로 계획 그림, 손목·머리 카메라 사진(YOLO 마스크 겹침). 30 s마다 중간 저장 |
| `vehicle_inputs_<tag>/` | 차 인식 입력(영상, 점) |
| `yolo_io/` | YOLO 서버 입출력 임시 파일 |
| `yolo_vis/` | YOLO 판정 화면 PNG |
| `loc/` | 위치 추정 기록 (`loc_save`) |

관제 DB와 사진은 `inspection_ui/data/inspection.db`, `data/images/<검문번호>/`에 저장됩니다.

---

## 9. 통신 인터페이스

### 9.1 관제 (ROS 2, `std_msgs/String` JSON)

| 토픽 | 방향 | 내용 |
|---|---|---|
| `/inspection/vehicle` | Isaac → 서버 | 정차 `{"stopped": true}` |
| `/inspection/state` | Isaac → 서버 | 로봇별 상태 문구, 이벤트 |
| `/inspection/pose` | Isaac → 서버 | 로봇 위치 (차량 기준: 차 중심 원점, y 앞, x 오른쪽) |
| `/inspection/capture` | Isaac → 서버 | 촬영 결과 (`수색` / `확인 촬영`) |
| `/inspection/detection` | Isaac → 서버 | 감지 물품, 등급, 신뢰도, 3D 위치 |
| `/inspection/retrieval` | Isaac → 서버 | 회수 성공 / 실패 사유(`도달 불가`, `파지 실패`, `낙하`, `기준 초과`) |
| `/inspection/alerts` | Isaac → 서버 | 차체 접촉, 집기 불가(`관리자 확인 필요`) 등 알림 |
| `/inspection/done` | Isaac → 서버 | `완료` / `중단` + 사유 |
| `/inspection/playback` | Isaac → 서버 | 일시정지 적용 확인 |
| `/inspection/capture_image`, `/inspection/view_image` | Isaac → 서버 | `CompressedImage` PNG (메타는 `header.frame_id` JSON) |
| `/inspection/command` | 서버 → Isaac | `start`, `pause`, `resume`, `stop`(`abort`), `released` |
| `/inspection/start` | 서버 → Isaac | `std_srvs/Trigger` (브리지가 "대기" 상태일 때만 성공) |

### 9.2 Stretch ↔ Lynx

| 토픽 | 형식 | 내용 |
|---|---|---|
| `/robot2/handover/command` | String JSON | `follow`, `follow_close`, `wait`, `hold`, `stop`, `call`, `go`(0.8 m 후진), `yield`(각도·거리), `cancel` |
| `/robot2/handover/status` | String JSON | 명령 결과 (`done`, `invalid`, `busy`, `blocked`, ...) |
| `/robot2/vision/stretch` | `Vector3Stamped` | `x` 거리[m], `y` 방위[rad], `z` 신뢰도 (`lynx_vision.py` 발행) |
| `/robot2/camera/rgb`, `/depth`, `/camera_info` | Image, CameraInfo | Lynx 전방 RGB-D (`lynx_cargo_v2.usd` 그래프) |
| `/robot2/scan` | `LaserScan` | Lynx 2D 라이다 |

### 9.3 녹화 토픽 (`ros2_record.py`, stamp = 시뮬레이션 시간)

`/clock`, `/joint_states`(30 Hz), `/robot/pose`, `/lynx/pose`(10 Hz), `/mission/state`(2 Hz JSON), `/camera/head/image_raw`(2 Hz), `/lidar/points`(2 Hz, 5 cm voxel), `/yolo/vehicle/image`, `/yolo/items/image`, `/minkowski/path`.
시연 스크립트는 여기에 `/robot2/camera/rgb`, `/robot2/vision/stretch`, `/robot2/handover/command`, `/robot2/handover/status`를 더해 녹화합니다.

### 9.4 HTTP API (`inspection_ui`, `:8000`)

| 메서드 | 주소 | 설명 |
|---|---|---|
| `POST` | `/api/inspections` | 검사 생성 (차량번호, 차종, 운전자, 신원·하차 확인) |
| `POST` | `/api/inspections/{id}/start` | 시작 (신원·하차·정차가 모두 확인돼야 함) → 로봇에 `start` |
| `POST` | `/api/inspections/{id}/playback` | 일시정지 / 재개 |
| `POST` | `/api/inspections/{id}/seize` | 위험 물품 압류 완료 (`로봇 회수` / `근무자 직접`) |
| `POST` | `/api/inspections/{id}/decision` | 통과 / 차단 → 로봇에 `released` |
| `GET` | `/api/inspections`, `/api/inspections/{id}`, `/api/checkpoint`, `/api/vehicles/{plate}/history` | 조회 (차량번호·등급·기간 검색) |
| `POST` | `/api/events`, `/api/images` | 로봇 이벤트, 구역 사진 |
| `POST`/`GET` | `/api/view/{lidar\|plan}`, `/api/view/{name}.png` | 라이다 화면 (DB 저장 안 함, 최신 1장) |
| `POST` | `/api/alerts/{id}/ack` | 알림 확인 |
| `WS` | `/ws`, `/ws/robot` | 브라우저 방송, 로봇 명령 |

### 9.5 MCP (`127.0.0.1:8766`)

요청 하나는 JSON `{"type": "simulation.execute_script", "params": {"code": "..."}}`입니다. 응답의 `result.stdout`에 출력이 담깁니다. 호스트 스크립트는 모두 이 방식으로 Isaac 안에 코드를 넣습니다(`kit_inject.py`, `q.py`, `mcp_status.py`).

---

## 10. 관제 UI와 DB

**구역** (`app/seed.py`, `web/js/zones.js`: 두 파일 값이 같은지 테스트로 확인)

| 코드 | 이름 |
|---|---|
| `IN-LF` | 운전석 (좌측 앞좌석) |
| `IN-LR` | 좌측 뒷좌석 |
| `IN-RF` | 조수석 (우측 앞좌석) |
| `IN-RR` | 우측 뒷좌석 |

물품 기준 데이터: 생수·휴지 뭉치(정상), 썬연료(위험). 이 밖에 BRD 규칙 검사용 위험 물품 기준 데이터가 들어 있으며, 인식 모델은 없습니다.

**DB 테이블** (`app/schema.sql`)

| 테이블 | 내용 |
|---|---|
| `vehicles` | 차량번호, 차종, 위험 판정 누적(BR-18) |
| `inspections` | 검문번호(`INS-YYYYMMDD-0001`), 확인 항목, 상태(`준비`/`진행 중`/`완료`/`중단`), 등급, 조치, 시각 |
| `captures`, `detections`, `retrievals`, `seizures` | 촬영, 감지(박스·3D 위치), 회수 결과, 압류 |
| `alerts` | 위험 감지, 차량 움직임, 사람 접근, 로봇 간 거리, 차체 접촉, 통신 두절 |
| `robot_logs` | 로봇 위치·상태 (1 s 간격) |
| `inspection_playback`, `checkpoint`, `zones`, `item_catalog` | 일시정지 상태, 정차 상태, 기준 데이터 |

**업무 규칙** (`app/rules.py`, `app/service.py`)

- 신원 확인, 하차 확인, 차량 정차가 모두 확인돼야 시작할 수 있습니다.
- 위험 감지가 들어오면 알림을 만들고 로봇에 `stop`을 보냅니다(BR-16).
- 검사 등급은 감지된 물품 중 가장 높은 등급입니다(BR-15).
- 촬영에 실패한 구역은 정상이 되지 않습니다(BR-14). 확인 못 한 구역이 있으면 근무자가 직접 확인했다고 체크해야 통과할 수 있습니다.
- 위험 판정은 모든 위험 물품을 압류해야 차단할 수 있습니다. 위험 판정은 통과할 수 없습니다.
- 이전에 위험 이력이 있는 차량은 정밀 검사 모드로 시작합니다(BR-20).

---

## 11. YOLO 모델

`vehicle_inspection_physx/shared/models/` (모두 Isaac 렌더 이미지로 학습)

| 이름 (`yolo_server`) | 가중치 | 종류 | 클래스 | 입력 | 쓰는 곳 |
|---|---|---|---|---|---|
| `items` | `team_v1/grasp_seg_960_sunfuel_tilt/best.pt` | 분할 | `water_bottle`, `tissue_roll`, `sunfuel` (+ 쓰지 않는 클래스 1개) | 960 | 손목 카메라 물품 판정. 기울어진 썬연료 추가 학습 (30 에폭, 회전 ±15°, 상하 뒤집기 0.3, 좌우 0.5) |
| `vehicle` | `team_v1/vehicle_det/best.pt` | 검출 | `sedan`, `k511a1`, `car_door` | 640 | 머리 카메라 차량·열린 문 |
| `robot` | `team_v1/robot_det/best.pt` | 검출 | `stretch` | 640 | Lynx 카메라 Stretch 추종 (`lynx_vision.py`) |
| (미사용) | `team_v1/grasp_seg_960/best.pt` | 분할 | items와 같음 | 960 | 2026-12-04까지 쓰던 버전 (12 에폭, 회전 증강 없음) |
| (미사용) | `team_v1/grasp_seg_640/best.pt` | 분할 | items와 같음 | 640 | 이전 버전 |
| (미사용) | `bottle_seg/`, `door_seg/` | 분할 | 생수, 문·손잡이 | 640 | 이전 `door_opening` 단계. `args.yaml`, `results.csv` 포함 |

다시 만들기: Isaac 안에서 `door_opening/scripts/data_gen_v2.py`의 `DG2_start("items"|"vehicle"|"robot", N)`을 실행합니다. 학습은 `.venv_yolo`에서 합니다(`train_robot_det_v2.py` 참고). 이 스크립트는 원래 PC의 `~/door_opening/` 폴더(데이터셋, 변환 스크립트, 추가 에셋)를 기준으로 쓰여 있고, 그 폴더는 이 저장소에 없습니다.

---

## 12. 주요 파라미터

파라미터는 모두 코드 안의 상수입니다. 바꾼 곳에는 `[수정 날짜]` 주석이 달려 있고, 바로 아래 `[원본]` 주석에 원래 값이 있습니다.

| 위치 | 이름 | 값 | 의미 |
|---|---|---|---|
| `control/auto_sim.py` `PRM` | `vmax`, `amax`, `wmax` | 0.25 m/s, 0.25 m/s², 0.5 rad/s | 주행 속도 상한 |
| | `carry_vmax` | 0.15 m/s | 물품을 들고 있을 때 |
| | `stop_clear`, `slow_clear` | 0.02 m, 0.20 m | 주행 중 정지 / 감속 여유 |
| | `mk_margin` | 0.08 m | 민코프스키 추가 여유 |
| | `m_base`, `m_arm` | 0.06 m, 0.05 m | 집기 자세: 베이스-차, 팔·손-실내 최소 여유 |
| | `look_lift` | 0.75 m | 이전 3장 둘러보기의 리프트 높이 (지금은 리프트를 못 올릴 때만) |
| | `approach`, `mk_mode` | `minkowski`, `raster` | 문 접근 방식, 경로 계산 방식 |
| | `pick_policy`, `use_roboflow` | `danger_only`, `False` | 회수 대상, 클라우드 판정 |
| `world/setup_stretch.py` | `DOOR_OPEN` | ±75° | 문 열림 각도 |
| `navigation/auto_mission.py` | `LOOK_ONE` | 리프트 1.10 m, 팔 0.30 m, 손목 45° | 첫 번째 보기 (내려다보기) |
| | `LOOK_VIEW_PRM["mid"]` | 리프트 0.95 m, 손목 30° (15°, 45° 후보) | 두 번째 보기 (중간 높이) |
| | `AROUND_END`, `AROUND_SIDE` | 1.8 m, 1.0 m | 반대편으로 돌 때 차 끝·옆 거리 |
| | `HOME_MEET_DIST`, `HOME_LANE_GAP` | 1.15 m, 1.0 m | 복귀 전 Lynx 앞 거리, 문 끝 바깥 차선 거리 |
| `control/lynx_controller.py` | `FOLLOW_DEPTH`, `CLOSE_DEPTH`, `DOCK_DEPTH` | 1.5, 1.15, 0.45 m | 추종, 근접 추종, 바구니 접근 거리 |
| | `RETREAT_DISTANCE`, `SENSOR_TTL` | 0.8 m, 0.8 s | 넣은 뒤 후진, 관측 유효 시간 |
| `navigation/grasp_task.py` | `INHAND_PRM` | 1 s 주기, 20°, 0.5배 | 쥔 동안 손 안 회전 감시와 감속 |
| | `GRIP_REJECT_PRM["over_open"]` | 0.03 rad | 닿은 각이 벌림보다 이만큼 크면 잘못 쥔 것으로 보고 들지 않음 |
| `navigation/auto_core.py` | `MAST_PRM` | 사각형 + 0.03 m | 민코프스키 마스트 층 모양 |
| `robots/robot1/gripper.py` `GRIP_PRM` | `k_s`, `delta` | 25 N·m/rad, 0.22 rad | 쥐는 토크 5.5 N·m |
| | `max_force`, `k_sym` | 7 N·m, 50 N·m/rad | 손가락 구동 상한, 좌우 대칭 결합 |
| | `mu`, `torsion_r` | 2.0 / 2.0, 0.018 m | 손끝 마찰 (정지, 운동), 비틀림 접촉 반경 |
| | `slip_eps`, `empty_defl` | 0.015 rad, 0.02 rad | 미끄러짐, 빈손 판정 |
| `localization/runtime.py` `LOC_CFG` | `gyro_bias`, `grid_window` | 0.0005 rad/s, 10 s | 자이로 모델, `est` 장애물 지도 시간창 |

---

## 13. 테스트

| 묶음 | 명령 | 내용 |
|---|---|---|
| 단독 (Isaac 없음) | `cd vehicle_inspection_physx/pc1_simulation && python3 -m pytest -q tests/standalone` | `auto_core`, JT128 설정, Lynx 근접 추종, 민코프스키(다각형·격자), UI 브리지 순수 계산, 차량 인식(합성 점). 각 파일을 `python3 -I <파일>`로도 실행할 수 있습니다. 2026-12-06 기준 40개 통과, `test_auto_core.py`의 오류 2개는 pytest fixture가 없어서 생기는 것입니다(이전 커밋에서도 같음) |
| 관제 서버 | `cd .../inspection_ui && .venv/bin/pytest -q` | DB, 규칙, 이벤트, 시작 API, 조치 (테스트 함수 41개) |
| Roboflow 판정 | `python3 -I vehicle_inspection_physx/pc2_control/web/backend/inspection_rf/test_inspection_rf.py` | 응답 해석 |
| 3륜 기구학 | `python3 -I vehicle_inspection_physx/pc2_control/ros2_ws/src/vinsp_base/test/test_kiwi.py` | URDF 기구학 |
| 헤드리스 라이다 | `cd ~ && ~/isaacsim/python.sh <저장소>/vehicle_inspection_physx/pc1_simulation/tests/lidar/check_jt128_scene.py` | JT128 점 구름, 위에서 본 그림 |
| ROS 2 | `tests/ros2/odom_drift_test.py`, `wheel_sign_probe.py` | `ros2_io.py` 경계로 오도메트리·바퀴 부호 확인 (PC2 쪽) |

---

## 14. 개발 메모

- **모듈 로딩 방식.** Isaac 안의 코드는 대부분 `import`가 아니라 `exec(open(...).read(), NS)`로 하나의 공유 네임스페이스(`builtins.AUTO_NS`)에 올라갑니다. 그래서 `auto_mission.py`는 `auto_sim.py`, `stretch.py`의 함수를 정의 없이 바로 씁니다. 실행 상태는 `builtins.AUTO`(미션), `builtins.STRETCH`(관절), `builtins.ROBOT2`(Lynx), `builtins.UI_BRIDGE`(브리지)에 있습니다.
- **Isaac 없이 시험할 수 있는 모듈.** `auto_core.py`, `vehicle_perception.py`, `minkowski_path.py`, `raster_minkowski.py`, `item_policy.py`, `lynx_controller.py`, `lynx_basket.py`, `basket_mask.py`, `estimator.py`는 omni 없이 numpy/scipy만 씁니다.
- **코드 다시 읽기.** `setup_auto.py`는 시작할 때 다른 `pc1_simulation` 경로를 `sys.path`에서 빼고, `sys.modules`를 비우고, `*.cpython-311.pyc`를 지웁니다. 장면을 다시 만들면 고친 코드가 바로 반영됩니다.
- **정답 좌표 사용 범위.** 인식·경로·집기 판단은 센서 값으로 계산합니다. 시뮬레이터 정답은 시작 조건, 평가 기록, 화면 표시(차량 기준 좌표)에 씁니다. `LOC_MODE=off`이면 Stretch 자세에도 정답을 씁니다. Lynx 양보(`lynx_yield_visual`)와 복귀 만남에는 아직 Lynx 정답 위치(`lynx_pose`)를 씁니다(넘길 자리 만들기 `lynx_make_room`은 센서 값만 씀).
- **장면 파일은 저장하지 않습니다.** 맵·차·로봇 USD는 참조로만 넣고, 모든 수정(충돌체, 재질, 문 각도, 바구니 색)은 메모리 스테이지에만 합니다.
- **주석 규칙.** 바꾼 줄에는 `[수정 날짜 (사용자)]`를 달고 바로 아래 `[원본]`에 원래 코드를 남깁니다. `CHANGES_20261202.txt`는 2026-12-02 수정 위치를 모은 목록입니다.
- **GPU 메모리.** YOLO 서버가 여러 개 떠 있으면 `pkill -f yolo_server.py`로 정리합니다.
- **시뮬레이션 시간이 멈출 때.** 미션 중에는 무거운 MCP 조회(장면 전체 훑기)를 보내지 마세요. Kit 메인 루프가 막혀 물리 시간이 멈춥니다. 상태 확인은 `mcp_status.py`, `stage_watch.py`처럼 가벼운 조회만 씁니다.

더 많은 증상과 해결 방법은 `vehicle_inspection_physx/docs/TROUBLESHOOTING_20261201.md`에 있습니다.

---

## 15. 알려진 한계

**시뮬레이션과 실물의 차이** (자세한 목록: `vehicle_inspection_physx/docs/SIM2REAL_RISKS.md`)
- 머리 라이다는 PhysX 회전 라이다로, 충돌체만 봅니다. 차 에셋 앞쪽은 충돌체가 비어 있어 거의 보이지 않습니다. JT128 채널 각도는 0.74° 등간격 근사입니다.
- 머리 카메라는 RGB-D로 시뮬레이션합니다. 실제 Stretch 4 머리는 RGB만 있습니다. 차 인식은 라이다를 머리 영상에 투영하는 방식이라 실물 구성과 같습니다(`PRM["head_depth"]=False`).
- 팔을 뻗는 중 차 접촉은 PhysX 접촉 정보로 판단합니다. 실물에서는 관절 전류나 힘 센서가 필요합니다.
- 그리퍼 강성은 공식 자료가 없어 시험대에서 고른 값이고, 손끝 마찰 2.0은 Hello Robot 공식 MuJoCo 모델 값을 빌려 썼습니다. URDF 손가락이 단단한 두 손가락이라 쥐는 토크 5.5 N·m가 필요하며, 이는 서보 정격(2.0 N·m)의 약 2.8배입니다. 실물에서는 다시 맞춰야 합니다.
- YOLO 학습 데이터는 모두 Isaac 렌더입니다.
- 사람 감지와 비상 정지가 없습니다.

**동작**
- 시뮬레이션 속도는 실시간의 약 1/3~1/2입니다. 전체 시나리오는 실제 시간으로 수십 분 걸립니다.
- 바구니 관측(`LYNX_OBS=vision`)은 Lynx가 멀리 떨어지면 끊길 수 있습니다. 이때 회수 자리를 못 찾으면 물품을 제자리에 돌려놓고 건너뜀으로 기록합니다.
- 한쪽 면에서 문 2개를 처리한 뒤 새로 잡힌 문은, 차량 YOLO 차 모델에도 있을 때만 갑니다. 가짜 세 번째 문을 막기 위한 처리입니다.
- Lynx 후진 최고 속도(0.12 m/s)가 Stretch 빈손 속도(0.25 m/s)보다 느려, Stretch가 문 앞에서 멈출 때 Lynx가 팔 작업 반경 안에 있으면 임무가 멈출 수 있습니다(`COMMIT_NOTES_20261206.md`).

**저장소**
- 코드에 원래 PC 절대경로가 들어 있어 `install.sh`를 실행해야 합니다.
- `start_sim.sh --ui`의 기본 UI 경로(`$HOME/Vehicle_inspection_robot/inspection_ui`)는 `install.sh`가 바꾸지 않습니다. 그 경로로 쓰려면 `UI_DIR=<저장소>/vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui`를 지정하거나 `run_lynx_demo.sh UI=1`을 쓰세요.
- `config/paths.py`의 `DL`(`~/Downloads/`)과 `door_opening/scripts/`의 `~/door_opening/...` 경로도 `install.sh`가 바꾸지 않습니다. `config/paths.py`는 헤드리스 시험(`scene.py`, `check_jt128_scene.py`)에서만 쓰입니다.
- `inspection_ui/README.md`, `vehicle_inspection_physx/README.md`, `실행_명령.md`, `설치_및_실행*.md`, `docs/STATUS_20261130.md`는 작성 당시 기준이라 일부 내용(생수만 회수, `~/door_opening` 경로, JT128 RTX 라이다 등)이 지금 코드와 다릅니다. 실행 방법은 이 문서를 기준으로 하세요.
- `pc2_control/`과 `ros2_bridge/ros2_io.py`는 실물 이식을 위한 다음 단계 코드입니다. 현재 시연 흐름에는 들어 있지 않습니다.

---

## 16. 참고 문서와 외부 출처

**프로젝트 문서**

| 문서 | 내용 |
|---|---|
| `README_설치_실행.md` | 2026-12-02 Lynx 근접 추종·회수·함께 복귀 버전 요약 |
| `vehicle_inspection_physx/COMMIT_NOTES_20261206.md` | 2026-12-06 그리퍼·집기·보기 자세 개선 내용, 통합 시험(썬연료 2/2, 817 s, 차 접촉 0, 최대 기울기 0.53°), 알려진 문제 |
| `vehicle_inspection_physx/docs/TROUBLESHOOTING_20261201.md` | 증상 → 원인 → 해결 → 위치 (실행 환경, 인식, 경로, 집기, UI, 데이터셋) |
| `vehicle_inspection_physx/docs/SIM2REAL_RISKS.md` | sim-to-real 취약 지점과 대책 |
| `vehicle_inspection_physx/docs/CHANGES_v6_to_v7.md`, `CHANGES_grip.md` | 라이다 교체, 물리 그리퍼 도입 기록과 시험 결과 |
| `vehicle_inspection_physx/docs/STATUS_20261130.md` | 2026-11-30 상태, 회차별 검증 결과 |
| `vehicle_inspection_physx/docs/UI_PATCH_20261201.md` | 관제 UI에 넣은 라이다 화면, 검사 중단 버튼 변경 내용 |
| `inspection_ui/docs/BRD_차량검문로봇_v3_4.pdf` | 업무 요구사항 (BR 번호의 출처) |
| `inspection_ui/docs/시나리오1_실내회수_Isaac.md` | 시나리오 1 대본과 구현 여부 |

**브랜치**: `main`(이 문서 기준), `chan`, `ltj`.

**외부 에셋·도구**

| 항목 | 출처 / 라이선스 |
|---|---|
| Stretch 4 URDF | Hello Robot `hello-robot-stretch4-urdf` (Clear BSD), `external/Downloads/stretch4_urdf_v6/README.md` |
| Isaac MCP 확장 | `whats2000/isaacsim-mcp-server` (MIT), `external/tools/isaacsim-mcp-server/LICENSE` |
| Isaac Sim, ROS 2 | NVIDIA, Open Robotics (따로 설치) |
| Ultralytics YOLO | AGPL-3.0 (`.venv_yolo`에 설치) |
