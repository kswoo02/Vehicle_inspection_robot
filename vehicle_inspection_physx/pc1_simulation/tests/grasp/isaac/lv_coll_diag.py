# [진단 2026-12-05, 시험 쪽만] 보기 자세 후보가 충돌로 빠지는 이유: look_view_plan 을 원본 그대로 부르되 CM.path_check 를 감싸 결과(worst, link, 어느 경유점)를 기록.
#   로봇 안 움직임. 베이스는 입력값으로만 줌 (+20° 재현 때 자리).
import builtins, math, copy, numpy as np
g = builtins.AUTO_NS; M = g["serve_door"].__globals__
CM = M["_coll_mod"](); orig = CM.path_check; REC = []
def pc_wrap(cloud, seq, z0, *a, **k):
    r = orig(cloud, seq, z0, *a, **k); REC.append({kk: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for kk, v in r.items() if kk in ("ok", "worst", "link", "i", "idx", "seg", "where", "pt", "which")}); return r
P0 = copy.deepcopy(M["LOOK_VIEW_PRM"])
out = []
try:
    CM.path_check = pc_wrap
    car = builtins.SG_CUR_CAR; q = dict(M["q_named"]())
    for th in (3.096, 3.080):
        for dy in (20, 10, 0, -20):
            for e in (0.0, 0.1, 0.2, 0.3):
                M["LOOK_VIEW_PRM"].update(dyaw_deg=(dy,), ext=(e,), pitch_deg=(30.0,), min_vis=0.0)
                REC.clear()
                plan, rec = M["look_view_plan"](1.10, car, (4.092, -8.709, th), q, {dy: True})
                out.append((th, dy, e, rec["n_coll"], REC[-1] if REC else None, plan[0]["vis"] if plan else None))
finally:
    CM.path_check = orig; M["LOOK_VIEW_PRM"].clear(); M["LOOK_VIEW_PRM"].update(P0)
for o in out: print("@@", o)
