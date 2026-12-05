# [통합 2026-12-05 사용자 "통합 1회 ... 운전석하고 조수석 뒷쪽에 놓고"] 미션 장면 물품 자리 (차 x 2.2 -> 시험 장면 1.6, -0.6 m)
#   [사용자 "그건 3가지 아니야?"] 미션 장면 물품 3곳: 운전석 = A 앞 썬연료 (1.80,-7.75) -> (1.20,-7.75)
#   운전석 뒤 = A 뒤 물병 자리 (1.85,-8.70) -> (1.25,-8.70) / 조수석 뒤 = B 뒤 썬연료_2 (2.60,-8.70) -> (2.00,-8.70). 각 1회, 바구니 넣기까지.
#   처음부터: A 쪽 출발 -> 스캔 -> approach_door -> 보기(look_view_plan) -> grasp_item -> 1 m -> handover, 원본 go_other_side 로 B 쪽.
import builtins
builtins.SG_DOORS = [
    dict(name="front", stand=(-0.55, -7.80, 0.0), cases=[('seat', 1.20, -7.75, 'U')]),
    dict(name="rear", stand=(-0.55, -8.65, 0.0), cases=[('seat', 1.25, -8.70, 'U')]),
    dict(name="rear", side="B", stand=(3.75, -8.65, 3.14159), cases=[('seat', 2.00, -8.70, 'U')]),
]
builtins.HC_MODE = "full"
builtins.SG_TAG = "integ_rr_20261205"; builtins.SG_DIAG = False; builtins.SG_MISSION_APPROACH = True
builtins.SG_START = (-2.0, -8.2, 0.0); builtins.SG_START_SIDE = "A"; builtins.SG_LOOK_ONLY = False; builtins.SG_KEEP_CAR = False
print("@@ integ_rr", [(d.get("side", "A"), d["cases"][0][1:3]) for d in builtins.SG_DOORS])
