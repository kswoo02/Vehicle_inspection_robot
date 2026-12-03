# 복사본 vehicle_inspection_physx_grip: 그리퍼 튜닝 적용 (2026-11-30)

원본 `vehicle_inspection_physx` 는 고치지 않았다. 이 폴더는 원본을 복사한 뒤 아래만 바꿨다.
근거 시험: `stretch4_checkpoint_sim/tools/gripper_bench_kit.py`, 결과 `stretch4_checkpoint_sim/output/gripper_bench/RESULTS.md`.

## 1. 경로
원본 경로(`/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/`, `/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/`)가 박혀 있던 .py/.sh 14개를 이 폴더 경로로 바꿈
(안 바꾸면 복사본이 원본 파일을 불러옴). setup_auto.py 의 V7_ROOT 도 이 폴더.

## 2. 물리로 쥐기 (kin_attach 없음)
| 파일 | 바뀐 것 |
|---|---|
| `pc1_simulation/robots/robot1/grip_physical.py` (새 파일) | 튜닝값 GRIP_PRM, 재생 전 그리퍼 모델(손끝 안쪽 옆면 패드, 손가락 본체 충돌 끔, 패드 마찰 1.5/1.3, 비틀림 0.01, 재질 없는 물품에 0.5/0.4), 손가락 제어(접촉 찾기 토크 0.3, 상한 6 s → 스프링형 강성 25·감쇠 1.0·접촉 −0.10 rad + 대칭 결합 50), 시뮬레이션 시간 기준 멈춤(양쪽), 휨 기반 잡힘 판정, 미끄러짐 판정(더 닫힘 0.005 rad), 패드 간격 표로 벌림 계산 (0.15 rad 이상 구간만, 그 아래는 패드가 엇갈림) |
| `pc1_simulation/world/setup_auto.py` | 물품 배치 뒤(재생 전) grip_physical.py 를 불러오고 setup_gripper_model 호출 |
| `pc1_simulation/robots/robot1/stretch.py` | `PAD_IN_GRASP` −0.025 → **+0.010** (잡는 위치 = 그리퍼 몸체 x 0.245 m, 사용자 지정). `_on_step` 에서 손가락 제어 호출 |
| `pc1_simulation/navigation/auto_mission.py` `grasp()` | 벌림 = 패드 면 간격(지름 + 양쪽 15 mm), 닫기 = grip_close_physical, 판정 = 휨 ≥ 0.5 δ, **kin_attach 제거**, 들기·수축 중 미끄러짐 판정 → 실패면 열고 물러남 |
| 같은 파일 `_look_here` | 클래스 치수 사용: 썬연료 지름 64.4 mm(추정값은 radius_est 로 기록), 잡는 높이 = 무게중심 0.078 m |
| 같은 파일 `calibrate_gripper` | 11단계로 재고 패드 면 간격 표(pad_gap_tab) 추가 |
| 같은 파일 `put_back`, `handover` | `kin_release` 대신 `release_item`(손가락 제어 끄기) 후 열기. 바구니 판정은 평가용 이름 없으면 생략 |
| `pc1_simulation/navigation/item_policy.py` | `DIMS = {"sunfuel": (0.0644, 0.078)}`, `dims()` |
| `pc1_simulation/navigation/auto_core.py` `grasp_search` | `item["com_h"]` 가 있으면 그 높이에서 잡기 (grasp_frac 0.6 대신) |
| `pc1_simulation/robots/robot1/stretch_task.py` | `kin_attach` 는 호출되면 오류 (원본은 `_kin_attach_original` 로 기록만) |

## 3. 확인
- 단독 시험 6개 (test_auto_core, test_jt128_config, test_minkowski_path, test_raster_minkowski, test_ui_bridge, test_vehicle_perception) 모두 통과.
- Isaac 미션 실행 (차 있음, 2026-11-30): 그리퍼 코드까지 도달한 1회는 '허공'을 "안 잡힘"으로 정확히 판정. 썬연료는 접근 문제(차 모델 흔들림,
  장애물 여유 2~7 cm 에서 출발 못 함 - 원본 base 와 같은 문제, 그리퍼 범위 밖)로 진입 위치가 28 cm 어긋나 집지 못함.
- 받침대 시험 (차 없음, 복사본 grasp() 그대로 호출, 정답 위치만 알려 줌):
  - 1차 5회: 4/5. 실패 1회는 접촉 찾기 3 s 상한에 걸려 잡았는데 "안 잡힘" 오판 → touch_max 6 s 로 수정 (사용자 승인).
  - 수정 후 5회 (시험 11~15): **5/5 통과.** 휨 0.0998~0.1008 rad (설계 0.10), 들기 27.3~27.4 mm·기울기 0.75~0.93°,
    베이스 옆 왕복 중 상대 이동 0.3~0.8 mm. kin_attach 없이 물리로만.
  - 참고: grasp() 진입·리프트 자리 찾기로 베이스가 시도마다 뒤로 밀림(10회 46 cm), 처음 자리로 돌아갈 때 6.7~7.4 cm 오차 (주행 쪽 기록).

## 4. 주의
- 잡는 위치 0.245 는 시험대(받침대, 차 없음)에서 고른 값. 차 안에서는 문·좌석 때문에 grasp_search 가 다른 자세를 고를 수 있음.
- 시험대에서 팔 방향 바깥쪽 오차 +10 mm 는 실패 → 인식·다가가기 오차를 약 +5 mm 안으로.
- 쥐는 힘·강성은 공식 자료가 없어 가정 모델 값. 손가락 모양에 묶인 값은 실물에 그대로 옮기지 말 것.
