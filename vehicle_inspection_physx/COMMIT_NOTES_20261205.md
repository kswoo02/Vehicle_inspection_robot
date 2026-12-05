# 커밋 묶음 2026-12-05 (그리퍼·집기·보기 자세)

기준: 팀 main `4817817` (= 9f9ad8b + README). 이 zip 은 **바뀐 파일과 새 파일만** 들어 있습니다 (저장소 경로 그대로, `vehicle_inspection_physx/` 아래에 풀면 됨).

## 시험 (이 코드 그대로)
- 통합 1회 (2026-12-05 17:51~18:17, 헤드리스, 처음부터): 운전석·운전석 뒤·조수석 뒤 3/3 바구니 안. 기록 `pc1_simulation/tests/grasp/README.md` 4절.
- 단위 시험 (이 폴더에서): slip_rate, grip_reject, line_away, margin_log, mast_rect, mk_mast, cm_cyl, cm_grow 모두 PASS.
  cm_split (10 분+), cm_exec_wp / cm_d0 (스냅샷 필요) 은 이번에 안 돌림.
- 통합을 돌린 코드와 다른 곳 (병합 때 팀 쪽을 고름, 동작 차이 없음으로 판단):
  `world/setup_stretch.py` 다시 불러올 때 `kin` 도 지움 (팀 main), `world/setup_auto.py` SunFuel_2 경로 = 저장소 경로.

## 뺀 것 (아직 구현 중)
- `navigation/door_scan.py`: 문 앞 라이다 덩어리 판정. 미션 흐름에 연결 안 됨 (파일 머리 주석 "연결은 사용자 확인 후").
- 시험 폴더의 진단·임시 파일, 로컬 백업(`pc1_simulation/backups/`), 시험 결과(gn_data, logs).

## 파일 안에 남아 있지만 꺼져 있는 것 (구현 중, 동작 영향 없음)
- `navigation/collision_model.py` `COLL_PRM["use"]=False`: 새 충돌 판정을 집기 계획(`auto_core` grasp_search)에 연결하는 길. 보기 자세 판정(`look_pose_safe`, `look_view_plan`)은 이 모듈을 직접 씀.
- `navigation/auto_core.py` `WIN_PRM["use"]=False`, `FRAME_PRM["use"]=False`: 문 창·문틀 윤곽 판정 시도 (12-04).
  빼려면 해당 코드를 지워야 해서 시험한 코드와 달라짐 → 이번에는 그대로 둠.

## 오늘 추가된 것
- `navigation/auto_mission.py` `LOOK_VIEW_PRM`, `look_view_inputs`, `look_view_plan`, `_look_here_views`: 한 장 보기 자세를
  후보(베이스 ±30° x 팔 0~0.3 x 손목 30/45/60°, 손목 yaw 는 시트 구역을 향하게) -> 거르기(주행기 `_turn_free`, `collision_model.path_check`, 손목 한계) -> 점수(시트 구역 보이는 비율 - 움직임) 로 고름.
  계산은 `plan_in_thread` (별도 스레드, 약 1 s). 못 찾으면 2위 자세로 한 번 더. 후보가 없으면 이전 판정(`look_pose_safe`).
