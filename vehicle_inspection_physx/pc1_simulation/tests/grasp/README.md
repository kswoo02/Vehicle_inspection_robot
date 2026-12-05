# 집기(grasp) 기능 시험 — 2026-12-05

모듈 코드와 분리된 시험 코드입니다. 시험은 **원본 모듈 함수**(`approach_door`, `look_pose`+`nav`(A*), `grasp_item`, `handover` …)를 그대로 부르고,
시험 쪽은 **시작 상태 만들기와 기록만** 합니다. 시험 전용 설정은 아래 "시험 전용 (미션 조건 아님)"에 모았습니다.

```
tests/grasp/
  unit/    Isaac 없이 도는 단위 시험 (모듈 파일에서 함수만 꺼내 씀)
  unit/data/  단위 시험 고정 데이터 (실제 실행 기록)
  isaac/   켜진 Isaac 안에서 도는 함수·통합 시험 (MCP 127.0.0.1:8766)
```

## 1. 단위 시험 (Isaac 없이)

`pc1_simulation/tests/grasp` 에서:

| 기능 | 모듈 | 명령 | 확인하는 것 |
|---|---|---|---|
| 미끄러짐 감시 (속도 판정) | `navigation/grasp_task.py` `slip_check`, `SLIP_GUARD_PRM` | `python3 -I unit/slip_rate_unit_test.py` | 느린 손가락 처짐(0.0025 rad/s)은 안 걸림, 잘 쥔 실제 기록 안 걸림, 실제 미끄러짐(뒷문 7) 1.5 s 에 걸림, 경계값 |
| 쥠 거부 (접촉 각) | `grasp_task.py` `GRIP_REJECT_PRM`, `auto_core.py` | `python3 -I unit/grip_reject_unit_test.py` | 열린 각 + 0.03 넘으면 들지 않음 |
| 정렬 이동 허용 (멀어지는 이동) | `grasp_task.py` `line_ok`, `LINE_AWAY_PRM` | `python3 -I unit/line_away_unit_test.py` | 여유가 2 mm 넘게 줄지 않으면 허용 |
| 정렬 여유 기록 | `grasp_task.py` `_margin_log` | `python3 -I unit/margin_log_unit_test.py` | 기록 값 = 판정 값, 막힌 위치 `line_t` |
| 마스트 사각형 여유 | `navigation/auto_core.py` | `python3 -I unit/mast_rect_unit_test.py` | 마스트를 원이 아닌 사각형으로 |
| 민코프스키 마스트 | `navigation/raster_minkowski.py` | `python3 -I unit/mk_mast_unit_test.py` | 출발점 판정 |
| 충돌 모델: 원통 거리 | `navigation/collision_model.py` | `~/isaacsim/python.sh unit/cm_cyl_test.py` | 쥔 캔(원통)까지 정확한 거리 |
| 충돌 모델: 물품 점 키우기 | 같음 | `~/isaacsim/python.sh unit/cm_grow_test.py` | 캔 위·아래 경계, 노즐 점 |
| 충돌 모델: 나눠 계산 = 한 번에 | 같음 | `~/isaacsim/python.sh unit/cm_split_test.py` | 결과 같음 (오래 걸림, 10 분 이상) |
| 실행 경유점 판정 | `collision_model.grasp_waypoints_exec`, `reach_ik.tilt_approach` | `~/isaacsim/python.sh unit/cm_exec_wp_test.py <snap.pkl>...` | 저장된 실제 집기 상태로 판정 (스냅샷은 `isaac/gn_data/snaps/` 에 시험 때 자동 저장) |
| 접근 거리 d0 | 같음 | `~/isaacsim/python.sh unit/cm_d0_test.py <snap.pkl>...` | 같음 |

- `collision_model` 은 처음 쓸 때 구 모델 캐시 `external/Downloads/stretch4_urdf_v6/urdf/spheres_v1.npz` 를 만듭니다 (약 10 분, URDF 보다 오래되면 다시 만듦).
- 모듈을 고친 뒤 Isaac 에서 다시 불러 쓸 때는 `__pycache__/*.pyc` 를 지우세요 (예전 pyc 를 읽은 적 있음).

## 2. Isaac 함수·통합 시험

모든 Isaac 스크립트는 `isaac/mcp_exec.py` 로 보냅니다. `mcp_exec.py` 가 `VINSP_TEST_DIR` / `VINSP_SIM` / `VINSP_LOG_DIR` 경로를 넘기므로 PC 마다 경로를 고칠 필요가 없습니다.

```bash
cd vehicle_inspection_physx/pc1_simulation/tests/grasp/isaac
bash run_scene_hl.sh                         # 1) 헤드리스 Isaac + 시험 장면 + 시험 함수 불러오기 + 시트 평평
python3 -I mcp_exec.py drive1m.py            # 2) 성공 판정 보조: 잡은 뒤 1 m 후진
python3 -I mcp_exec.py handover_call.py      #    1 m 뒤 원본 handover() (바구니 로봇 호출~넣기)
python3 -I mcp_exec.py phys_set.py           #    물리 120 Hz + 캔 솔버 64/8 (시험 전용, 아래 참고)
python3 -I mcp_exec.py door_reset.py         #    문 4개 열림 각도 되돌림
python3 -I mcp_exec.py base_watch.py         #    0.1 s 기록 (베이스·캔·손 정답 위치, 기울기)
python3 -I mcp_exec.py door_watch.py         #    문이 밀리면 기록
python3 -I mcp_exec.py sg_metric3.py         # 3) 시험 자리 고르기 (아래 표)
python3 -I mcp_exec.py tg_seat_split_h.py    # 4) 시작
python3 -I mcp_exec.py sg_r.py               #    진행 확인 (done True 까지)
python3 -I mcp_exec.py base_watch_dump.py    # 5) 기록 저장 -> logs/20261205_base_watch.json
python3 -I metric_report.py gn_data/seat_split.json logs/20261205_base_watch.json logs/metric   # 6) 그림·표
python3 -I mcp_exec.py quit.py               # Isaac 닫기
```

| 시험 자리 스크립트 | 내용 |
|---|---|
| `sg_metric3.py` | 통합 검증 환경 자리 3곳 (A 앞, A 뒤, B 뒤) 각 1회, 바구니 넣기까지 (`HC_MODE="full"`) |
| `sg_integ8.py` | A 앞 1 + A 뒤 6/7/8 + B 뒤 6'/7'/8' (B 앞은 `skip_bfront.py` 로 뺌: 열린 문 판과 캐리지 높이 여유 없음) |
| `sg_integ_rr.py` | **통합 1회**: 미션 장면 물품 3곳 (운전석, 운전석 뒤, 조수석 뒤), 처음부터 바구니 넣기까지. 끝나면 `car_save.py` 로 찾은 차·문 앞 자세 저장 |
| `sg_metric_rr.py` | **성능 지표 task**: 위 3곳을 한 task 로 각 N 회 (`builtins.MR_N`, 기본 3). `car_save.py` 결과로 시작 (아래) |

### 성능 지표 task (문 앞부터, 미션 조건 아님)
그리퍼 지표(잡기·운반·바구니, 기울기, 잡을 때 오차)는 문 앞에 선 뒤부터 생기므로 주행·스캔은 뺍니다.
```bash
python3 -I mcp_exec.py sg_integ_rr.py; python3 -I mcp_exec.py tg_seat_split_h.py   # 통합 1회 (done True 까지)
python3 -I mcp_exec.py car_save.py                                                # 차 + 3곳 문 앞 자세 -> gn_data/integ_rr_car.pkl
python3 -I mcp_exec.py sg_metric_rr.py; python3 -I mcp_exec.py tg_seat_split_h.py # 지표 task (새로 띄운 Isaac 에서도 다시 스캔 안 함)
```
시험 쪽 옵션 (`tg_seat_split_h.py`): `SG_PRESET_CAR` 저장한 차 사용, `SG_DOOR_START` + 문마다 `stand_pose` = 원본 `approach_door` 가 선 자세로 베이스를 옮김,
`SG_LYNX_PLACE`(기본 켬) Lynx 를 로봇 뒤 1.3 m 로 옮김 (베이스만 옮기면 Lynx 가 차 반대편에 남아 handover 가 "회수 위치에 오지 못함"),
`SG_KEEP_CAR` 앞 실행의 차 재사용, `SG_START_SIDE="B"` 반대편에서 시작, `SG_LOOK_ONLY` 한 장 보기만.

흐름 (`tg_seat_split_h.py`): 출발점 → `go_door` (원본 스캔 + `sense_vehicle` → `approach_door` 또는 `look_pose`+`nav`, Lynx follow → hold) → B 쪽이면 원본 `go_other_side` →
캔 놓기 → `_look_here` (한 장 보기, 보기 자세 계획 `look_view_plan`) → `run_grasp` = 원본 `grasp_item()` (시험은 hook 으로 기록만) → 1 m 후진 → 원본 `handover()`.

### 판정
- **잡기 성공** = 50 mm 이상 들어 올림 **그리고** 1 m 후진 뒤에도 손 안 (캔-손 거리 변화 < 30 mm + 쥠 표시).
- **바구니 안** = 원본 `handover()` 평가 (Isaac 정답: 바구니 직사각형 안 + 테두리 아래).
- 쥔 상태 기울기는 기록만 함 (실패 기준 아님).

### 결과 그림 (`metric_report.py`)
① 성공 횟수 3가지 (잡기 / Lynx 호출까지 운반 유지 / 바구니 안) ② 쥔 뒤~바구니에 놓기 직전 캔 기울기 시계열
③ 잡을 때 오차 (검출 오차: 잰 캔 중심-실제, 잡는 점 오차: 손-계획, 캔 지름 64.4 mm 대비 %).

### 함수 단위 Isaac 시험
| 기능 | 명령 | 내용 |
|---|---|---|
| 보기 자세 팔 충돌 판정 | `python3 -I mcp_exec.py look_safe_unit.py` | 문 유리에 닿던 자리에서 팔을 줄인 자세 선택 (`look_pose_safe`, 이제 계획 실패 때만) |
| 보기 자세 계획 (`look_view_plan`) | `python3 -I mcp_exec.py look_view_unit.py` | 지금 자리에서 후보 84 (베이스 ±30° x 팔 4 x 손목 30/45/60°) -> 회전·충돌·손목 한계 거르기 -> 시트 구역 보이는 비율 점수. 별도 스레드(`plan_in_thread`) 약 1 s. 로봇 안 움직임 |
| 보기 측정 진단 | `cap_diag.py` (켜기) -> `cap_diag_an.py` | 찍는 순간 프레임 + Isaac 정답 저장 -> 카메라 자세·마스크·깊이 단계별 오차 |
| 보기 자세 재현 | `look_repro.py` (`LR_CASES`) / `lv_coll_diag.py` | 정한 자리·자세로 원본 `_look_here` / 후보별 충돌 링크·거리 |
| 충돌 모델 FK = Isaac | `python3 -I mcp_exec.py cm_fk_test.py` | 무작위 자세 51개, 링크 위치 오차 ≤ 0.11 mm |
| 충돌 모델 접촉 예측 | `python3 -I mcp_exec.py cm_contact_test.py` | 손끝이 타이어에 닿기 전 여유 ≤ 0 |
| 그리퍼 쥐기 | `python3 -I mcp_exec.py gf_unit_test.py` | `robots/robot1/gripper.py` 쥐기 |
| 쥔 뒤 회전 진단 | `python3 -I mcp_exec.py slip_diag.py` / `hold_angle.py` | 캔이 손 안에서 도는 각 (정답 값) |

## 3. 시험 전용 (미션 조건 아님)
- `phys_set.py`: 물리 120 Hz, 캔 솔버 64/8. 원래 월드(60 Hz, 16/1)에서는 쥔 캔이 4 s 에 19° 돎 (PhysX 정밀도). 팀 월드에 넣을지는 결정 필요. 되돌리기 `phys_orig.py`.
- `flat_seat.py` / `seat_recook.py`: 시트 윗면 점만 평평하게 (텍스처 유지, 파일 저장 안 함). 차 USD 는 그대로.
- 시험 장면 차 x 1.6 (미션 장면 2.2) → 자리 좌표는 -0.6 m 옮긴 값.
- `base_watch.py`, `door_watch.py`, `hold_angle.py`, `slip_diag.py`: Isaac 정답 값 기록용. 미션 코드에는 없음.

## 4. 알려진 것
- `unit/slip_rate_unit_test.py` 의 "오판" 사례는 원래 기록(6' 1차)이 덮여 없어져 같은 처짐 속도의 합성 시계열로 대신함. 같은 속도로 10 s 넘게 처지면 누적 상한 0.025 에 걸림 (설계대로).
- `unit/margin_log_unit_test.py` 기대값은 `LINE_AWAY_PRM` 반영해 고침 (막히는 곳 t=0 → 0.5~0.6).
- 2026-12-05 통합 1회 (`sg_integ_rr.py`, 헤드리스, 처음부터): 운전석·운전석 뒤·조수석 뒤 **3/3 바구니 안** (처음 보기 위치 오차 10.8 / 13.9 / 14.0 mm).
  오전 지표 시험의 A 뒤·B 뒤 실패는 시험이 Lynx follow/hold 를 안 불러서였음 (고침). B 뒤 "썬연료 못 찾음"은 열린 문 판 가림 + 이전 보기 판정이 손목 수평을 고름 → `look_view_plan` 으로 해결.
- 한 번(오래 켜 둔 GUI 세션) B 뒤 처음 보기 위치가 0.5 m 틀림 → 집기 계획이 거부해 "집기 자세 없음"으로 안전하게 멈춤. 같은 자리·자세로 9회 재현 안 됨 (10~14 mm), 원인 미확인 → `cap_diag.py` 로 감시.
- 문 앞이 좁은 자리에서는 보기 후보 다수가 충돌 판정 경계(0~7 mm)에 몰림. 계획 후보가 0 이면 이전 판정(`look_pose_safe`)으로 넘어가 손목 수평으로 볼 수 있음 (통합·지표에서는 아직 0 이 된 적 없음).
