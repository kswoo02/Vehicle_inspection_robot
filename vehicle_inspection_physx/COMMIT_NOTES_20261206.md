# 커밋 묶음 2026-12-06 (우리 코드 수정만, 시험 코드 없음)

기준: 팀 main `af75bf2` (= 12-05 커밋을 되돌린 것, 코드는 `4817817` 과 같음).
**바뀐 파일과 새 파일만** 들어 있습니다. 저장소 경로 그대로라 저장소 루트에서 풀면 됩니다. 시험 폴더(`tests/grasp`)는 넣지 않았습니다.

## 시험 (이 코드 그대로)
- 통합: 기본 임무 전체, 팀 실행 `scripts/lynx_demo/run_lynx_demo.sh` (LOC_MODE=est, 헤드리스), 2026-12-06 07:23~07:50.
  운전석·반대편 뒷좌석 썬연료 2/2 바구니 안, 임무 817 s (시뮬), 차 접촉 없음, 최대 기울기 0.53°.
- 단위: 팀 `tests/standalone` 40 통과 (`test_auto_core.py` 오류 2개는 팀 main 에서도 같음 - pytest fixture 없음).
  집기 단위 시험 slip_rate, grip_reject, line_away, margin_log, mast_rect, mk_mast, cm_cyl, cm_grow 통과.
  cm_split / cm_exec_wp / cm_d0 (Isaac 파이썬, 오래 걸림) 은 이번에 안 돌림.
- 통합을 돌린 코드와 다른 곳 (팀 쪽을 고름): `world/setup_stretch.py` 다시 불러올 때 `kin` 도 지움 (팀 main),
  `world/setup_auto.py` SunFuel_2 경로 = 저장소 경로.

## 12-05 묶음 이후 바뀐 것
- `navigation/auto_mission.py`
  - 넘길 자리가 없으면 Lynx 를 차에서 비키게 한 뒤 한 번 더 찾음 (`lynx_make_room`, 물품마다 한 번).
    Lynx 위치는 센서 값만 씀 (바구니 관측 + Lynx 카메라 bearing), 정답 좌표 안 씀. 팀 Lynx 제어의 `yield` 명령 사용.
  - 바구니에 놓은 뒤 손가락이 다 열릴 때까지 (`GRIPPER.wait_still`) 기다린 뒤 놓음 확인 (전에는 1.5 s 고정 -> 덜 열린 채 팔을 빼 임무 오류).
  - 보기: 중간 높이(0.95 m) 두 번째 보기, 두 장 검출 합침, `look_view_plan` 후보·점수 보기 자세.
- `navigation/grasp_task.py`: 쥔 동안 손 안 회전 감시 -> 속도 낮춤, 마지막 접근 보정 (진입점에서 손목 카메라로 다시 잼),
  쥔 동안만 로봇 관절 솔버 반복 올림 (월드 물리 주기는 그대로), 원통 축 맞추기 개선.
- `robots/robot1/stretch.py`: 손 안 회전 감시가 낮춘 비율(`T_["slow"]`)로 최고 속도·가감속을 같이 낮춤 (비상 정지는 그대로).
- `control/auto_sim.py`: 자이로 보정 중(브레이크) 제자리 유지 구동을 하지 않음 (바퀴 목표 0).
- `localization/runtime.py`: 자이로 보정 중에는 회전 0 으로 적분 (보정 30 s 동안 0.68° 흐르던 것).

## 뺀 것
- `navigation/door_scan.py` (미션 흐름에 연결 안 됨, 구현 중).
- 시험 폴더, 진단 파일, 로컬 백업, 시험 결과.

## 꺼져 있는 것 (파일 안에 있음, 동작 영향 없음)
- `collision_model.py` `COLL_PRM["use"]=False`, `auto_core.py` `WIN_PRM` / `FRAME_PRM` `use=False`.

## 알려진 문제 (이번 묶음에서 안 고침)
- Lynx 따라가기 후진 최고 0.12 m/s < Stretch 빈손 0.25 m/s: Stretch 가 Lynx 쪽으로 가다 문 앞에서 hold 할 때 Lynx 가 팔 작업 반경 안이면 `set_lynx_mode` 가 임무를 멈춤 (12-06 2회차 1번).
  후진을 0.25 로 올리면 Lynx 가 3.5 m 까지 물러나 관측을 잃어 넘기기 실패 -> 되돌림.
- 팀 코드의 정답 `lynx_pose` 사용 (lynx_yield_visual, 복귀 만남) 은 그대로.
