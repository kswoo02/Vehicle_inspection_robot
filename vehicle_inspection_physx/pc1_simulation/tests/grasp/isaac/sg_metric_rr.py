# [지표 task 2026-12-05 사용자 "그리퍼쪽에서 뽑아야할 성능 지표에 필요한 task 만 남겨서 ... 2개를 묶어서 하나의 task"]
#   운전석(A 앞 1.20,-7.75) + 운전석 뒤(A 뒤 1.25,-8.70) + 조수석 뒤(B 뒤 2.00,-8.70) 를 한 task 로, 각 N 회.
#   시작 상태(미션 조건 아님): 통합 실행(integ_rr)이 찾은 차 + 원본 approach_door 가 실제로 선 자세로 베이스를 옮김. 주행·스캔 없음.
#   그 뒤 원본 그대로: 캔 놓기 -> _look_here(look_view_plan) -> grasp_item -> 1 m 후진 -> handover(바구니 넣기까지).
import builtins, pickle
N = getattr(builtins, "MR_N", 3)
C = pickle.load(open(VINSP_TEST_DIR + "gn_data/integ_rr_car.pkl", "rb"))
sp = {r["key"]: r["look_base"] for r in C["rows"]}
builtins.SG_PRESET_CAR = {k: C[k] for k in ("car", "car2", "car_log", "car2_log") if C.get(k) is not None}
builtins.SG_DOORS = [
    dict(name="front", stand=(-0.55, -7.80, 0.0), stand_pose=sp.get("A_front"), cases=[('seat', 1.20, -7.75, 'U')] * N),
    dict(name="rear", stand=(-0.55, -8.65, 0.0), stand_pose=sp.get("A_rear"), cases=[('seat', 1.25, -8.70, 'U')] * N),
    dict(name="rear", side="B", stand=(3.75, -8.65, 3.14159), stand_pose=sp.get("B_rear"), cases=[('seat', 2.00, -8.70, 'U')] * N),
]
builtins.SG_DOOR_START = True; builtins.SG_KEEP_CAR = False; builtins.SG_LOOK_ONLY = False
builtins.HC_MODE = "full"
builtins.SG_TAG = "metric_rr_20261205"; builtins.SG_DIAG = False; builtins.SG_MISSION_APPROACH = True
print("@@ metric_rr N", N, "stand", sp)
