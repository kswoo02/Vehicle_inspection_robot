# Hello Robot Stretch 4 (Stretch Gripper 4) : 제조사 공식 URDF

## 만든 방법
Hello Robot 공식 패키지 `hello-robot-stretch4-urdf` (2026.10.20, pip 배포, Clear BSD 라이선스)의
`SE4.xacro`를 수정 없이 변환했습니다. 인자: `batch:=francis`, `tool:=eoa_wrist_dw4_tool_sg4`.

- `urdf/stretch4_sg4.urdf` : 링크 56개, 빠진 메시 0, 뿌리 링크 1개

## 움직이는 관절
| 기능 | 관절 | 범위 |
|---|---|---|
| 바퀴 3 (전방향) | `wheel_0/1/2_joint` | 무한 회전 |
| 수직 리프트 | `lift_joint` | 0~1.2 m |
| 텔레스코픽 팔 4단 | `arm_l1~l4_joint` | 각 0~0.13 m, 합 0.52 m |
| 손목 3 | `wrist_yaw/pitch/roll_joint` | |
| 그리퍼 2 | `gripper_finger_left/right_joint` | 0~0.5 rad |

텔레스코픽 4단을 함께 늘리려면 네 관절에 같은 값을 주면 됩니다.

## 센서 (URDF에 들어 있는 링크)
3D 라이다 2개(머리, `lidar_left_link`, `lidar_right_link`), 머리 카메라 3개, 손목 깊이 카메라(`gripper_camera_link`),
바닥 감지 라인 센서 6개, IMU.

## 수치 (URDF 계산)
- 베이스 지름 약 0.43 m, 전체 높이 1.6 m
- 팔 굵기: 뿌리 쪽 9.4 x 8 cm → 끝 5.6 x 4.2 cm
- 그리퍼 끝: 팔을 다 접으면 베이스 앞에서 0.27 m, 다 펴면 0.79 m
- 팔 아랫면 높이: 리프트 최저 0.22 m, 최고 1.42 m

## 가져온 뒤
1. URDF 가져오기: Self Collision 끔, Fix Base Link 해제
2. 정지 상태에서 `scripts/set_joint_drives.py` 실행 (관절이 버티게 함)
3. 재생 후 `scripts/stretch_control.py`의 `set_lift`, `set_arm`, `set_wrist`, `set_gripper`로 조작
   그리퍼는 `set_gripper(0)` 열림, `set_gripper(1)` 닫힘. 오른쪽 손가락 한계 부호가 뒤집혀 들어와도 자동으로 맞춥니다.

## 차 안 물건 집기 예제 (standalone)
`scripts/pick_in_car_standalone.py` : Isaac Sim을 띄우고 로봇 가져오기 → 게인 설정 → 간이 차량 좌석과 캔 배치 → 위에서 내려 잡고 들어서 차 밖으로 빼기까지 자동 실행.
```
~/isaacsim/python.sh scripts/pick_in_car_standalone.py
~/isaacsim/python.sh scripts/pick_in_car_standalone.py --car_usd 팀차량.usd --car_pos 1.2 0 0 --obj 0.75 -0.1 0.50
```
베이스는 바닥에 고정합니다(바퀴 롤러 문제). 끝에 "집기 성공/실패"를 출력합니다.

## 쏘나타 운전석 위 칼 집기 (standalone)
`scripts/pick_knife_sonata.py`
```
~/isaacsim/python.sh scripts/pick_knife_sonata.py --car_usd /경로/sonata_isaac_clean.usd
```
- 로봇은 원점에 고정하고, 차를 로봇 앞에 놓습니다(180도 회전, 오른쪽 앞문이 로봇 쪽).
- 문 4개를 65도로 열고, 운전석 방석 위(쏘나타 좌표 x 0.44, y -0.04)에 칼(손잡이 + 칼날)을 놓습니다.
- 손목을 0.4 rad 숙이고, 리프트 0.585 m에서 팔을 펴서 창틀 아래로 들어간 뒤, 내려가서 손잡이를 잡고 들어서 빼냅니다.
- 잡기 직전에 실제 손가락 위치를 읽어 팔 길이와 높이를 한 번 보정하고, 단계마다 계획과의 차이를 출력합니다.
- 이 경로는 차 에셋의 충돌 형상과 로봇 URDF로 미리 검사했습니다(충돌 없음, 가장 가까운 곳 0.7~1.9 cm).
- 주의: 에셋의 `body__black` 안에 앞문 창틀 부품(높이 약 0.91~1.40 m)이 차체에 붙어 있어 문을 열어도 문 위쪽이 막혀 있습니다.

## 게인 계산 (set_joint_drives.py v6 값)

v5까지는 URDF 관성만으로 강성을 정해 팔과 손목이 출렁였습니다. v6은 "최대 힘에 도달하는 오차"로 강성을 정하고, 짐 2.5 kg을 든 가장 무거운 경우로 감쇠를 잡았습니다.

| 관절 | 강성 | 감쇠 | 최대 힘 | 기준 |
|---|---|---|---|---|
| 리프트 | 48,100 N/m | 1,200 N·s/m | 90 N | 중력 처짐 1 mm |
| 팔 1~4단 | 4,000 N/m | 260 N·s/m | 20 N | 오차 5 mm에서 최대 힘 |
| 손목 yaw | 100 N·m/rad | 8.0 | 5 N·m | 오차 0.05 rad에서 최대 토크 |
| 손목 pitch | 115 N·m/rad | 7.0 | 5 N·m | 중력 처짐 0.005 rad |
| 손목 roll | 100 N·m/rad | 1.5 | 5 N·m | 오차 0.05 rad에서 최대 토크 |
| 손가락 | 500 N·m/rad | 10 | 5 N·m | 손끝 약 26 N |

- 손목·손가락에는 armature(0.01 / 0.005)를 넣고, 솔버 반복 횟수를 위치 32, 속도 4로 올립니다.
- **주의: Isaac Sim 에서는 아래 "질량 보정"을 먼저 하세요. 보정 후 실측 게인은 "옴니휠 버전" 표에 있습니다.**
- 손목 최대 토크 5 N·m로는 팔을 수평으로 둔 채 약 1.5 kg까지만 들 수 있습니다(손목에서 손끝까지 0.29 m).
- Isaac Sim에서 직접 돌려 검증하지 못했습니다. Gain Tuner 창의 계단 입력으로 확인하세요.
- pick_knife_sonata.py와 pick_in_car_standalone.py는 스크립트 안에 예전 값을 따로 갖고 있습니다.

## 넘어짐 계산 (URDF 질량 기준, `넘어짐_검토` 표는 대화 참고)
- 어떤 자세에서도 가만히 서 있을 때는 넘어지지 않습니다(무게중심이 바퀴 삼각형 안).
- 움직일 때 가장 불리한 경우: 팔 다 펴고 리프트 최고에 2.5 kg을 들고 팔 방향으로 급정거 → 약 1.0 m/s^2 넘는 감속에서 넘어짐.
- 그래서 팔을 편 채로 이동하지 말고, 이동 가감속은 0.5 m/s^2 이하로 두기를 권합니다.

## 알아둘 점
- 전방향 바퀴의 롤러가 물리 형상으로 따로 있지 않습니다(바퀴 하나가 통짜 충돌 형상). Isaac Sim에서 바퀴만 돌려서는 옆으로 미끄러지지 않을 수 있습니다.
  처음에는 베이스 속도를 직접 주는 방식으로 이동시키는 것이 간단합니다.
- 실내 전용 제품입니다(IP20, 10~30°C).
- 팔 끝 들 수 있는 무게 2.5 kg(편 상태), 4 kg(접은 상태).
- 팔이 지상 0.22 m 밑으로 내려가지 않아 차 밑에는 못 들어갑니다.
- Isaac Sim에서 직접 열어 보지는 못했습니다.

## 옴니휠 버전 (v6-omni, 2026-11-28 Isaac Sim 5.1 에서 직접 시험함)

원본 URDF 는 바퀴 충돌 형상이 롤러 없는 통짜 원판이라 옴니휠로 동작하지 않습니다(아래 시험표의 "원본").
바퀴마다 자유 회전 롤러 16개(2열 x 8개, 구 반지름 2.5 cm, 22.5도 엇갈림)를 붙였습니다. Isaac Sim Kaya 예제와 같은 방식입니다.

| 파일 | 내용 |
|---|---|
| `urdf/stretch4_sg4_omni.urdf` | 롤러 48개 추가 (링크 104, 관절 103). 바퀴 질량에서 롤러 질량만큼 뺌 |
| `usd/stretch4_sg4_omni.usd` | **통짜 파일**: 메시·게인·롤러 마찰 재질·바퀴 옴니휠 속성까지 한 파일 (9.1 MB) |
| `scripts/make_omni_urdf.py` | 원본 URDF -> 옴니휠 URDF |
| `scripts/build_omni_usd.py` | URDF -> 게인 넣은 단일 USD (`~/isaacsim/python.sh scripts/build_omni_usd.py`) |
| `scripts/test_omni_drive.py` | 내장 HolonomicController 로 전진/옆/대각/회전 시험 |
| `scripts/omni_gains.py` | 게인 한 곳 관리 (build 와 demo 가 함께 씀) |
| `scripts/demo_record.py` | 게인 확인 + 내장 Gain Tuner Step 테스트 + 정사각형 주행을 녹화 (`--out 폴더`) |

### 질량 보정 (중요)
원본 URDF 에는 `<inertial>` 이 없는 링크가 23개(센서·광학 프레임, grasp_center_link 등) 있습니다.
Isaac Sim 5.1 URDF importer 는 이런 링크에 **1.0 kg** 을 넣어서 총질량이 58.6 -> 81.6 kg 이 되고,
그리퍼 끝에 가짜 4 kg 이 붙습니다(리프트 정지 하중 48 -> 87 N, 손목 pitch 중력 토크 0.6 -> 5.3 N·m).
`make_omni_urdf.py` 가 이 23개 링크에 0.001 kg 을 넣어 막습니다.
보정 후 실측: 총질량 58.58 kg, 리프트 아래 4.905 kg, 리프트 정지 하중 48.2 N, 손목 pitch 중력 토크 0.58 N·m.

### USD 에 들어간 게인 (`scripts/omni_gains.py`, Isaac Sim 5.1 Step 시험으로 확인)
최대 힘은 넘어짐 상한(팔 각 단 <= 30 N, 리프트 <= 100 N, 손목 <= 5 N·m) 안의 v6 값 그대로입니다. 바꾼 것은 팔 감쇠 하나입니다.

| 관절 | 강성 | 감쇠 | 최대 힘 | 최대 속도 | Step 시험 (오버슈트 / 정착 시간 / 최종 오차) |
|---|---|---|---|---|---|
| 리프트 | 48,100 N/m | 1,200 | 90 N | 0.5 m/s | 0.4% / 0.70 s / 1.1 mm (0.3 <-> 0.6 m) |
| 팔 1~4단 | 4,000 N/m | **600** (v6 260) | 20 N | 0.7 m/s | 0% / 0.52 s / 0.01 mm (각 단 0 <-> 0.10 m) |
| 손목 yaw | 100 N·m/rad | 8 | 5 N·m | 12 rad/s | 0% / 0.30 s / 0 |
| 손목 pitch | 115 N·m/rad | 7 | 5 N·m | **3 rad/s** | 0.9% / 0.28 s / 0.005 rad (중력 처짐) |
| 손목 roll | 100 N·m/rad | 1.5 | 5 N·m | 12 rad/s | 1.0% / 0.09 s / 0.0002 rad |
| 손가락 | 500 N·m/rad | 10 | 5 N·m | | 0% / 0.06 s |
| 바퀴 | 0 (속도 구동) | 20 | 30 N·m | | |
| 롤러 48개 | 구동 없음 | | | | 자유 회전 |

- 팔: 감쇠 260 이면 오버슈트 22.6%. 최대 힘을 20 -> 25 -> 30 N 으로 올려도 똑같아서 힘은 원인이 아니었고, 감쇠 600 에서 0%.
- 리프트를 0 에서 0.6 m 로 한 번에 올리면 URDF 속도 제한(0.5 m/s) 때문에 1.5 s 시점에 1.1 cm 남습니다.
  리프트를 움직인 뒤에는 오차 5 mm 이하를 확인하고 팔을 움직이세요.
- 이전 버전에서 올렸던 리프트 200 N, 손목 20 N·m 는 가짜 4 kg 때문이었고, 질량 보정 후 필요 없어져 되돌렸습니다.
바퀴 관절에 `isaacmecanumwheel:radius = 0.1`, `isaacmecanumwheel:angle = -90` 기록.

HolonomicController 설정 (test_omni_drive.py 참고)
- `mecanum_angles = -90`(+90 이면 앞뒤가 뒤집힘), `wheel_axis = [0,0,1]`, `linear_gain = 1.5`, `angular_gain = -0.0908`
- `max_linear_speed` 는 반드시 실제 값(예 1.0)으로. 기본값 1e20 이면 내부 계산이 무너짐

시험 결과 (명령 3초, 바닥 마찰 기본값, 질량 보정 후. "원본" 열은 질량 보정 전 원본 URDF)

| 명령 | 기대 | 원본 | 옴니 |
|---|---|---|---|
| 전진 0.2 m/s | x 0.60 m | x -0.12, yaw -5° | x 0.56, y 0.00, yaw 0° |
| 옆 0.2 m/s | y 0.60 m | y -0.07, yaw -8° | y 0.57, x 0.00, yaw 0° |
| 대각 | x,y 0.42 m | -0.06, -0.03, yaw -19° | 0.39, 0.40, yaw 1° |
| 회전 0.5 rad/s | 86° | 53° | 81° |

이동량이 기대의 약 90% 인 것은 롤러 미끄러짐과 출발 가속 구간 때문입니다. 정확한 위치가 필요하면 위치 피드백으로 보정하세요.
