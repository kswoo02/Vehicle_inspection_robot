# Stretch 4 차량 검문 시뮬레이션 (Isaac Sim 5.1)

Stretch 4 로봇이 검문소에 선 차량의 문 4곳(P1 운전석, P2 왼쪽 뒤, P4 오른쪽 뒤, P5 조수석)을 차례로 검사합니다. 위험 물품(생수)을 찾으면 집어서 옆의 바구니 로봇에 넣고, 검사가 끝나면 같은 길로 돌아옵니다.

이 폴더 하나에 실행 코드, 로봇 2대(Stretch 4, Lynx 바구니 로봇), 맵, 차량, 생수·휴지 에셋, 설정, 설명서가 모두 들어 있습니다.

> **지금 상태 (2026-11-29):** 1~3단계(이동·정적 검사·전체 검문 순서·시점 촬영)는 돕니다. 4단계는 물리 집기가 아직 미완성이라 P1 집기에서 [FAIL]로 멈춥니다. 자세한 내용은 [docs/STATUS.md](docs/STATUS.md)에 있습니다.
> **YOLO 팀:** [yolo_kit/README_YOLO.md](yolo_kit/README_YOLO.md)부터 보세요. 카메라 사양, 정답 마스크 데이터 뽑기(`./run.sh 3`), 지금 가중치의 약점, 새 모델 연결 방법이 있습니다.

![4단계 시연 장면 (위 카메라 + 손목 카메라)](docs/example_step4.png)

## 1. 필요 환경

| 항목 | 조건 | 확인한 환경 |
|---|---|---|
| OS | Ubuntu 22.04 / 24.04 (x86_64) | Ubuntu 24.04.5 |
| GPU | NVIDIA RTX (RT 코어 필요, 카메라 렌더링) | RTX 5080 Laptop |
| VRAM | 8 GB 이상 권장 | 16 GB |
| 드라이버 | 570 이상 권장 | 580.178.04 |
| Isaac Sim | **5.1.0 standalone** | 5.1.0 |
| 디스크 | 패키지 약 100 MB + Isaac Sim + 실행 결과 1~2 GB (녹화 프레임) | |

**Isaac Sim 설치:** NVIDIA에서 Isaac Sim 5.1.0 standalone(Linux zip)을 받아 원하는 곳에 압축을 풉니다(예: `~/isaacsim`). 그 폴더에 `python.sh`가 있으면 됩니다.
- 처음 한 번은 `~/isaacsim/isaac-sim.selector.sh`나 `python.sh`를 실행해 확장 다운로드와 셰이더 캐시를 받아 두세요.
- Isaac Sim 파이썬에는 **아무것도 설치하지 않습니다.**

## 2. 설치 순서
```bash
unzip stretch4_checkpoint_sim_<날짜>.zip
cd stretch4_checkpoint_sim
bash setup/setup.sh /경로/isaacsim     # config/paths.yaml 에 Isaac Sim 경로 기록
bash setup/check_env.sh                # OS, GPU, 드라이버, Isaac Sim 버전, 에셋 확인
```
- 경로 설정은 `config/paths.yaml` 한 곳에만 있습니다. Isaac Sim 경로, 결과 폴더, 선택 가상환경 경로가 들어 있습니다.
- 선택 사항 두 가지는 별도 가상환경으로 만듭니다. Isaac Sim 파이썬과는 무관합니다.
  - `bash setup/setup.sh /경로/isaacsim --video`: 녹화를 webm으로 만들 때(OpenCV)
  - `bash setup/setup.sh /경로/isaacsim --yolo`: YOLO 검출기를 쓸 때(ultralytics, torch). 기본 검출기는 `ground_truth`라 없어도 4단계가 돕니다.

## 3. 실행 (단계별)
```bash
./run.sh 1     # 1단계: 장면 + 로봇 + 카메라, 5 s 정지·직선 이동 확인
./run.sh 2     # 2단계: 자리 확인 + 전 구간 정적 검사 + P1 문 검사
./run.sh 3     # 3단계: 전체 순서 (P1 -> P2 -> P4 -> P5 -> 복귀)
./run.sh 4     # 4단계: 검출 + 위험 물품 집기·바구니 넣기 + 복귀 (녹화 포함)
./run.sh 4 --window   # 창을 띄워 보기 (헤드리스 대신)
```
`run.sh`를 쓰지 않을 때는 다음과 같습니다.
```bash
PYTHONUNBUFFERED=1 /경로/isaacsim/python.sh scripts/main.py --step 4 --headless
```
- 4단계는 시뮬레이션으로 약 550 s가 걸립니다. 실제 시간은 GPU에 따라 15~30분이고, 녹화 때문에 조금 느립니다.
- 첫 실행은 셰이더 캐시 때문에 시작까지 몇 분 더 걸립니다.

## 4. 결과 확인
| 무엇 | 어디 |
|---|---|
| 전체 로그 | `output/step<N>.log` |
| 단계 결과 | 로그 끝의 `[RESULT] 4단계 통과` 또는 `[RESULT] 4단계 실패` |
| 실패 원인 | `[FAIL] 단계 / 조건 / 측정값` 한 줄 (첫 [FAIL]이 원인) |
| 녹화 프레임 | `output/step4/video_frames/` (위 카메라 + 손목 카메라 JPEG, `index.csv`에 시각·단계) |
| 영상 (webm) | `bash tools/make_video.sh` → `output/video/demo_*.webm` (`--video` 설치 필요) |
| 카메라 사진·깊이 | `output/step4/P1_v5_mat_wrist_rgb.png` 등 |
| 이동 기록 | `output/step4/trace.csv` (0.25 s마다 옆 오차·뒤처짐) |
| 베이스 원인 기록 | `output/step4/base_drift_<자리>.csv` |

통과 실행의 로그에는 아래 줄들이 차례로 나옵니다.
```
[main] [위험 물품 처리 완료] P1 WaterBottle: 방법 kinematic, 운반 중 최대 미끄러짐 0.01 cm
[main] [위험 물품 처리 완료] P5 WaterBottle_3: ...
[main]    P1 복귀 통과 (t=546.3 s)
[RESULT] 4단계 통과
```

## 5. 자주 막히는 곳
- **첫 실행이 오래 걸림:** 셰이더 캐시를 만드는 중입니다. 몇 분 기다리면 됩니다.
- **헤드리스에서 끝난 뒤 멈춤:** `app.close()`가 멈추는 문제가 있어서, 헤드리스는 결과를 출력한 뒤 `os._exit`로 바로 종료하게 해 두었습니다.
  - 실행 중 시뮬레이션 시간이 실제 60 s 동안 늘지 않으면 `[FAIL] 멈춤`을 출력하고 스스로 끝납니다.
- **느림 / 메모리 부족:** 다른 Isaac Sim이 GPU를 쓰고 있지 않은지 확인하세요(`nvidia-smi`). `check_env.sh`도 알려 줍니다.
- **맵 파일을 저장하면 안 되는 이유:**
  - 코드는 원본 맵을 서브레이어로만 얹고, 실행 중 스테이지(메모리)에서만 바꿉니다. 바구니 로봇 추가, 문 열기, 바닥 충돌체 끄기가 여기에 해당합니다.
  - 창 모드에서 저장하면 이런 실행 중 변경이 원본 `assets/scene/korean_checkpoint(1).usda`에 섞여, 다음 실행의 사전 확인이 깨집니다.
- **경로 오류:** 모든 경로는 패키지 폴더 기준입니다. 폴더를 옮겼다면 `bash setup/setup.sh /경로/isaacsim`만 다시 실행하세요.

## 6. 현재 한계 (자세한 내용은 [docs/STATUS.md](docs/STATUS.md))
- **집기:** 물리적 집기(손가락 마찰)를 완성하는 중이고 아직 통과하지 못했습니다. kinematic 부착(시뮬레이션 처리)은 꺼 두었습니다.
- **검출:** 정답 검출기(`ground_truth`, 인스턴스 분할)가 기본입니다. YOLO는 `scripts/stretch_safe/config.py`의 `DETECTOR = "yolo"`로 바꿔 쓸 수 있지만, 위에서 본 병을 잘 못 알아봅니다.
- **P2·P4(뒷좌석 바닥):** 수평 접근으로 집을 수 없어 생수를 두지 않고 '집기 불가'로 기록합니다. 시험 생수는 P1·P5 바닥 2개입니다.
- **접근:** 접근 알고리즘이 없습니다. 차량 좌표에 고정된 자리 4곳으로 갑니다.
- **바구니 로봇:** 처음부터 세워 둔 상태입니다. 호출과 도착은 임시 신호(로그)입니다.

## 7. 폴더 구조
```
stretch4_checkpoint_sim/
  README.md               이 설명서
  run.sh                  단계 실행 (config/paths.yaml 의 Isaac Sim 사용)
  setup/                  check_env.sh, setup.sh, requirements_yolo.txt, requirements_video.txt
  config/paths.yaml       PC 마다 다른 값 (Isaac Sim 경로 등)
  assets/
    robot/stretch4/       stretch4_sg4_omni.usd (질량 보정·게인·옴니휠 롤러 포함), URDF, meshes, Lula 설명, omni_gains.py
    robot/lynx_basket/    Lynx + 바구니 장면 (basket_robot_scene.usd, lynx/, laundry_basket/)
    scene/                맵 korean_checkpoint(1).usda, 차량 sonata_isaac_clean.usd, items/ (생수·휴지)
    models/yolo/          YOLO 가중치·추론 스크립트 (선택)
  scripts/                main.py, scene/, sensors/, stretch_safe/ (설정·안전 구동), mission/ (검문 흐름)
  tools/                  집기 가능 영역·시점 설계·바닥 확인·그리퍼 확인·바구니 확인·영상 인코딩·결과 데이터
  yolo_kit/               YOLO 팀용 안내(README_YOLO.md)와 손목 카메라 샘플 (rgb·depth·정답 인스턴스)
  docs/RULES.md           확정 규칙과 근거
  docs/STATUS.md          현재 상태와 미해결 과제
```

## 8. 에셋 출처
| 에셋 | 출처 |
|---|---|
| Stretch 4 USD·URDF (질량 보정, 옴니휠, 게인) | 이 프로젝트 (Hello Robot Stretch 4 URDF 기반) |
| 맵 `korean_checkpoint(1).usda` | 팀 제작 |
| 생수·휴지 `items/` | 팀 제작 (`assets/scene/items/README.md`) |
| 차량 `sonata_isaac_clean.usd` | 외부 모델을 팀에서 변환 (원본 라이선스 확인 필요) |
| Lynx 로봇, 빨래 바구니, 트럭 문(glb) | 외부 배포물 (원본 라이선스 확인 필요) |
| YOLO 가중치 `bottle_seg` | 팀 학습 |
