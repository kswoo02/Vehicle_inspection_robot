# YOLO 팀용 안내

이 폴더와 패키지 전체로 할 수 있는 일은 세 가지입니다.
1. 시뮬레이션 손목 카메라 영상을 정답 분할 마스크와 함께 뽑기
2. 지금 가중치가 어떤 영상에서 약한지 확인하기
3. 새 모델을 시뮬레이션 검문 흐름에 연결하기

## 1. 카메라
| 항목 | 값 |
|---|---|
| 카메라 | 손목 RGB-D (`gripper_stereo_camera_color_optical_frame`, D415 화각 기준) |
| 해상도 | 640 × 360 |
| 수평 화각 | 69.4° (초점 거리 = 320 / tan(34.7°) ≈ 462 px) |
| 깊이 | `distance_to_image_plane` [m], 유효 0.3 ~ 4 m |
| 설정 위치 | `scripts/stretch_safe/config.py` 의 `Cameras` |

## 2. 클래스
- **위험 물품 클래스:** `HAZARD_CLASSES = ["water_bottle"]` (config.py)
- **물품 에셋:** `assets/scene/items/`. 시맨틱 라벨은 `water_bottle`, `tissue_roll`, `mini_drone`입니다. 크기와 질량은 `items/README.md`에 있습니다.

## 3. 학습 데이터 뽑기 (정답 마스크 포함)
```bash
./run.sh 3      # 전체 자리를 순서대로 돌며 각 시점을 촬영합니다 (집기 없음)
```
- 결과는 `output/step3/`에 시점마다 아래 파일로 남습니다.

  | 파일 | 내용 |
  |---|---|
  | `P1_v5_mat_wrist_rgb.png` | 컬러 영상 |
  | `..._depth.npy` | 깊이 [m], float32, 360 × 640 |
  | `..._instance.npy` | 인스턴스 id 영상, uint32 |
  | `..._instance_labels.json` | id → prim 경로 대응 |

  예를 들어 `"57": "/World/Items/WaterBottle/Visuals/Body"`이면 id 57이 생수 픽셀입니다. 이 마스크를 YOLO-seg 라벨로 바꾸면 됩니다.
- 생수 위치와 개수는 `config.py`의 `Scene.items`에서 바꿉니다. 형식은 이름 → (파일, x, y, z, yaw) [m, deg]입니다. 위치를 여러 가지로 바꾸며 뽑으면 학습에 도움이 됩니다.
- 자리별 시점(팔·리프트·손목 각도)은 `config.py`의 `Inspection.views`에 있습니다.

`samples/`에는 지난 실행에서 뽑은 P1 시점 영상이 있습니다(rgb·depth·instance). 이 샘플은 라벨 json을 저장하기 전에 뽑은 것이라 json이 없습니다. 위 명령으로 새로 뽑으면 json까지 함께 생깁니다.

## 4. 지금 가중치의 약점 (꼭 보세요)
- **가중치:** `assets/models/yolo/best.pt` (bottle_seg), 추론 스크립트 `assets/models/yolo/yolo_infer.py`

| 영상 | 점수 (기준 0.35) |
|---|---|
| `samples/P1_v5_mat_wrist_rgb.png` (위에서 내려다본 생수, 또렷하게 보임) | **0.089** |
| 병뚜껑만 화면 아래에 걸친 영상 | 0.231 |
| 차 밖 배경 오검출 | 0.085 |

- 손목 카메라는 아래로 숙이거나 가까이서 보는 시점이 많습니다(매트·시트 시점). 이런 시점에서 본 병, 일부만 보이는 병, 손가락이 가린 병을 학습에 넣어야 합니다.
- 지금 시뮬레이션은 정답 검출기(`DETECTOR = "ground_truth"`, 인스턴스 분할)를 기본으로 씁니다.

## 5. 새 모델 연결 (인터페이스)
- **검출 인터페이스:** `scripts/mission/detector.py`
  ```
  detect(rgb, depth, cam) -> [ {"class": str, "mask": bool HxW, "score": float} ]
  ```
- **YOLO 구현:** `YoloDetector`가 별도 가상환경의 파이썬으로 `yolo_infer.py`를 subprocess로 부릅니다. Isaac Sim 파이썬에는 아무것도 설치하지 않습니다.
  - 입력: `python yolo_infer.py <weights.pt> <rgb.png> <out.npz> [conf]`
  - 출력 npz: `masks` (N,H,W) uint8, `cls` (N,), `conf` (N,), `names`
- **바꾸는 순서:**
  1. `bash setup/setup.sh <Isaac Sim 경로> --yolo` 를 실행합니다. `.venv_yolo`에 `setup/requirements_yolo.txt`가 설치됩니다.
  2. 새 가중치를 `assets/models/yolo/best.pt`에 둡니다(또는 config `HazardDetect.weights`).
  3. `config.py`에서 `DETECTOR = "yolo"`로 바꿉니다.
  4. `./run.sh 4` 를 실행합니다. 로그의 `[검출] P1_v5_mat: ... -> 위험 [...]` 줄에서 점수를 확인합니다.
- **검출 품질 기준 (config):**
  - 신뢰도 0.35
  - 최소 마스크 60 px (YOLO) / 300 px (정답)
  - 마스크가 화면 가장자리 20 px 안에 닿으면 '잘림'으로 보고 다음 시점으로 넘깁니다.
  - 추정 위치가 차량 실내 상자 밖이면 '오검출'로 기록합니다.
