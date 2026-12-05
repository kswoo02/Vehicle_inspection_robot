# [지표 기준 2026-12-05 사용자 "마지막에 뒤로 빠지면서 ... 1m 주행까지 포함시켜"] 시험 쪽만 (모듈 안 바꿈).
#   run_grasp 를 감싸서, 들기 성공(50 mm 이상 + 쥠)이면 그 자세 그대로 차에서 멀어지는 쪽(로봇 뒤)으로 1 m 직진 후 1 s 멈춤.
#   그 뒤 캔이 아직 손 안(손 중심에서 6 cm 안)인지 Isaac 실제 위치로 확인 -> rec["drive1m"]. 주행 중 손 안 회전은 hold_angle 의 by_state["drive1m"].
#   돌고 있는 루프도 g["run_grasp"] 를 부를 때 찾으므로 바로 적용됨.
import builtins, math, numpy as np
g = builtins.AUTO_NS; A = g['AUTO']
DRV = dict(dist=1.0, v=0.15, hold_r=0.06)
orig = getattr(g['run_grasp'], "_orig", g['run_grasp'])
def _can_hand():
    p, _ = g['_rp']("/World/Items/SunFuel").get_world_pose(); T = np.asarray(g['pose'](g['ROOT'] + "/grasp_center_link"), float)
    return float(np.linalg.norm(np.asarray(p, float) - T[:3, 3]))   # 캔 중심 - 손 중심 [m]
async def run_grasp_1m(item, K, rec, o0):
    r = await orig(item, K, rec, o0)
    lifted = [t_.get("lifted_mm") for t_ in rec.get("tries", []) if t_.get("lifted_mm") is not None]
    if not (lifted and lifted[-1] is not None and lifted[-1] >= 50 and A.get("held") is not None):
        rec["drive1m"] = dict(done=False, why="들기 실패라 주행 안 함"); return r
    x, y, th = g['base_pose2d'](); d0 = _can_hand()
    st0 = A.get("state"); A["state"] = "drive1m"
    ok = await g['straight']((x - DRV["dist"] * math.cos(th), y - DRV["dist"] * math.sin(th)), th, DRV["v"], nose=None, final=True, tag="drive1m")
    await g['sim_sleep'](1.0)
    x1, y1, _ = g['base_pose2d'](); d1 = _can_hand()
    rec["drive1m"] = dict(done=True, drive_ok=bool(ok), moved_m=round(math.hypot(x1 - x, y1 - y), 3), can_hand_mm_before=round(d0 * 1000, 1), can_hand_mm_after=round(d1 * 1000, 1),
                          held_after=bool(abs(d1 - d0) < DRV["hold_r"] / 2 and A.get("held") is not None), held_flag=A.get("held") is not None)
    # [버그 수정 2026-12-05] 캔 원점은 바닥이라(손에서 약 90 mm) d1 < 6 cm 판정이 늘 거짓 -> 주행 전후 거리 변화(3 cm 안) + 쥠 표시로.
    #   [이전] held_after=bool(d1 < DRV["hold_r"])
    A["state"] = st0
    return r
run_grasp_1m._orig = orig
g['run_grasp'] = run_grasp_1m
print("@@ drive1m on", DRV, g['run_grasp'].__name__)
