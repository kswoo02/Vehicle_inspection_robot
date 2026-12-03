# 차량 검문 로봇: Lynx 근접 추종·회수·함께 복귀 버전 (2026-12-02)

Stretch가 차 안의 위험물(썬연료)을 집어 Lynx 바구니에 넣습니다. 끝나면 두 로봇이 같이 출발 위치로 돌아옵니다.
이 PC에서 실제로 돌린 코드, 에셋, 파라미터, 실행 스크립트를 모두 담았습니다.

## 1. 폴더 구성
| 경로 | 내용 |
|---|---|
| `vehicle_inspection_physx/` | **메인**. 시뮬, 미션, Lynx 제어 코드와 YOLO 모델(`shared/models`) |
| `vehicle_inspection_physx/external/` | 원래 PC의 홈 폴더 밖에서 쓰던 파일 사본 |
| ├ `external/Downloads/` | 차(sonata), Stretch URDF/USD, 썬연료, 생수·휴지, 바구니 |
| └ `external/tools/isaacsim-mcp-server` | Isaac MCP 확장 (127.0.0.1:8766) |
| `mobile_vehicle_inspection_robot_system/` | Lynx 로봇과 바구니 USD (`pc1_simulation/assets/lynx/lynx_cargo_v2.usd`) |
| `vehicle_inspection_sim2real/` | 별도 실물 이전용 ROS 2 참고 구현 |
| `door_opening/` | YOLO 학습 데이터 생성 및 학습 스크립트 |
| `env_snapshot/` | 원래 PC 환경 기록: 버전, YOLO venv 패키지 목록(`pip freeze`) |
| `CHANGES_20261202.txt` | 이번에 바꾼 코드 위치 (`[수정 2026-12-02]` 주석. 바로 아래 `[원본]`에 원래 코드가 있음) |

2026-12-03 최종 ZIP 기준 정리: 이전 고정 경로 시뮬레이션(`stretch4_checkpoint_sim/`), 구버전 긴 맵, 이전 PC의 Isaac 사용자 설정을 제외했습니다(복구 기준 커밋 `06c9898`). 실행 기록(`output/`), 관제 DB·촬영 이미지, 테스트 캐시와 가상환경은 Git에 올리지 않습니다.

최종 ZIP의 위치 추정 코드(`pc1_simulation/localization/`), 바구니 마스킹(`control/basket_mask.py`), 관제 변경을 포함합니다. 시연 기본 설정은 `LOC_MODE=est`, `LOC_CORR=0`입니다. `LOC_MODE=shadow`는 추정 기록만, `LOC_MODE=off`는 기존 시뮬레이터 자세 기반 제어입니다. `UI=1`로 시연을 실행하면 관제 화면에서 검사 시작을 기다립니다. 관제 UI 가상환경은 `inspection_ui/requirements.txt`로 별도 설치합니다.

## 2. 필요한 환경 (원래 PC 기준, `env_snapshot/versions.txt`)
| 항목 | 버전 |
|---|---|
| OS | Ubuntu 24.04 |
| GPU | NVIDIA GPU (원래 PC: RTX 5080 Laptop 16 GB), 드라이버 580 (CUDA 12.8 이상) |
| Isaac Sim | **5.1.0 standalone**. 기본 위치 `~/isaacsim`, 다르면 `ISAACSIM_ROOT=<위치>` |
| ROS 2 | **Jazzy** (`ros-jazzy-desktop`, `ros-jazzy-rosbag2-storage-mcap`, `ros-jazzy-cv-bridge`) |
| 디스크 | 압축 푼 폴더 약 0.5 GB + YOLO venv 약 6 GB |

Isaac Sim과 ROS 2는 용량과 라이선스 문제로 zip에 넣을 수 없어서 따로 설치해야 합니다.

## 3. 설치 (처음 한 번)
```bash
unzip vehicle_inspection_lynx_20261202.zip -d ~/
cd ~/vehicle_inspection_lynx_20261202
bash install.sh                 # 경로 바꾸기 + YOLO venv(원래 PC와 같은 버전) + 환경 점검
# ISAACSIM_ROOT=/다른/위치 bash install.sh     Isaac 이 ~/isaacsim 이 아닐 때
# bash install.sh --no-venv                    venv 없이 경로만 바꾸고 점검
```
- 코드 안의 원래 PC 경로(`/home/rokey/...`)를 압축 푼 폴더 기준으로 모두 바꿉니다.
- 경로를 바꾸고 나면 원래 경로 정보는 사라집니다. 폴더를 옮길 때는 zip을 새로 풀고 다시 실행하세요.
- `sudo`를 쓰지 않고 `~/.bashrc`도 바꾸지 않습니다.
  - ROS 설정은 `env_lynx.sh`에 들어 있고, 시연 스크립트가 자동으로 읽습니다.
  - 원래 PC 값: `ROS_DOMAIN_ID=115`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, Isaac ROS 브리지 lib 경로
- 설치를 확인하려면 (Isaac 없이):
  `cd vehicle_inspection_physx/pc1_simulation && python3 -m pytest -q tests/standalone`

## 4. 시연 실행
```bash
bash vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/run_lynx_demo.sh demo1          # 전체 시연 + rosbag 녹화
GUI=0 bash vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/run_lynx_demo.sh demo1    # 화면 갱신 끄고 (약 20 % 빠름)
python3 -I vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/stage_watch.py vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo   # 단계 보기
bash vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/stop_lynx_demo.sh --video       # 멈춤 + bag 닫기 + mp4
```
실행 순서:
1. Isaac Sim과 MCP 확장 켜기
2. 맵, 차, Stretch, Lynx와 바구니 올리기 + UI 브리지
3. 물품 배치: 운전석 썬연료, 뒷좌석 썬연료 하나 더(도검류 자리), 도검류는 맵 밖으로
4. Lynx 비전(YOLO) 켜기
5. 녹화 토픽 켜기 + `ros2 bag record` 시작
6. 미션 시작

결과는 `vehicle_inspection_physx/output/` 아래에 저장됩니다(bags, videos, logs).

## 5. 이번 버전에서 바뀐 동작 (2026-12-02)
- **Lynx 시각 추종**
  - 목표가 화면 가장자리로 빠져나가면 그쪽으로 돌면서 다시 찾습니다(`SEARCH_*`).
  - 길을 막고 있으면 "비키기" 명령으로 비켜 줍니다(`yield`).
- **Lynx 라이다**: 열린 방향에서 들어오는 0.0 값을 "모름"이 아니라 "비어 있음"으로 처리합니다. 예전에는 이 값 때문에 계속 `obstacle_or_unknown`으로 멈췄습니다.
- **반대편 건너가기**: 차 끝에서 1.8 m, 옆면에서 1.0 m 떨어져서 크게 돕니다(`AROUND_END`, `AROUND_SIDE`).
- **물품을 건너뛴 뒤**: 차에 붙어 있지 않도록 똑바로 뒤로 빠집니다(`back_off_after_skip`).
- **Lynx 회수 위치 찾기**: 후보를 400개까지 검사합니다. 예전에는 60개라 B쪽에서 위치를 못 찾았습니다.
- **복귀할 때 Lynx를 데리고 갑니다** (`return_home_with_lynx`).
  1. Stretch가 먼저 Lynx 앞 1.15 m까지 다가갑니다.
  2. 열린 문 끝에서 1 m 더 바깥 차선으로 나가서 차 끝까지 갑니다.
  3. 출발 위치로 갑니다. 구간마다 Lynx가 따라붙었는지 확인합니다.
- 파라미터는 모두 코드 안 상수입니다. 위치는 `CHANGES_20261202.txt`에 있습니다.
