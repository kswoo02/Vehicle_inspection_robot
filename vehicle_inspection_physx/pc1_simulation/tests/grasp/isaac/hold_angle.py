# [지표 보조 2026-12-05 사용자 "빠지기 직전이면 사실상 떨어진 것과 다르지 않아"] 쥔 동안 손 안 캔 회전·밀림의 최댓값과 놓기 직전 값만 (시험 쪽, 판정 안 바꿈).
#   Isaac 실제 캔 자세(can_watch 의 can()) 를 손(grasp_center_link) 좌표로. 쥔 순간을 0 으로. 사례마다 builtins.HOLD_ANG 에 한 줄.
import builtins, asyncio, math, json, numpy as np, omni.kit.app
g = builtins.AUTO_NS; A = g['AUTO']
assert hasattr(builtins, "CAN_W"), "can_watch 먼저"
cw = builtins.CAN_W_FN if hasattr(builtins, "CAN_W_FN") else None
import importlib
def can():
    p, q = g['_rp']("/World/Items/SunFuel").get_world_pose(); w, x, y, z = [float(v) for v in q]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return np.asarray(p, float), R[:, 2]
def in_hand(o, a):
    T = np.asarray(g['pose'](g['ROOT'] + "/grasp_center_link"), float); R = T[:3, :3]; return R.T @ (o - T[:3, 3]), R.T @ a
H = builtins.HOLD_ANG = getattr(builtins, "HOLD_ANG", [])
if getattr(builtins, "HOLD_TASK", None) is not None: builtins.HOLD_TASK.cancel()
async def _run():
    app = omni.kit.app.get_app(); ref = None; cur = None; t_last = 0.0
    while True:
        await app.next_update_async()
        t = float(A.get("t", 0.0))
        if t - t_last < 0.1: continue
        t_last = t
        held = bool(A.get("held"))
        try:
            o, a = can(); ph, ah = in_hand(o, a)
        except Exception:
            continue
        if held and ref is None:
            ref = (ph, ah); cur = dict(case=getattr(builtins, "SG", {}).get("phase"), n_rows=len(getattr(builtins, "SG", {}).get("rows", [])), t0=round(t, 1), max_deg=0.0, max_mm=0.0, by_state={})
        if held and ref is not None:
            d_deg = math.degrees(math.acos(min(1.0, abs(float(ah @ ref[1]))))); d_mm = float(np.linalg.norm(ph - ref[0])) * 1000
            st = str(A.get("state")); cur["max_deg"] = round(max(cur["max_deg"], d_deg), 1); cur["max_mm"] = round(max(cur["max_mm"], d_mm), 1)
            w_deg = math.degrees(math.acos(min(1.0, abs(float(a[2])))))     # [2026-12-05] 캔 축의 월드 기울기 (손이 숙였다 펴질 때 캔이 매달려 수직 유지하면 손 안 회전만 커 보임)
            cur["max_world_tilt"] = round(max(cur.get("max_world_tilt", 0.0), w_deg), 1); cur["world_tilt_last"] = round(w_deg, 1)
            cur["by_state"][st] = round(max(cur["by_state"].get(st, 0.0), d_deg), 1); cur["last_deg"] = round(d_deg, 1); cur["last_mm"] = round(d_mm, 1); cur["last_state"] = st; cur["t1"] = round(t, 1)
        if not held and ref is not None:
            cur["can_z_end"] = round(float(o[2]), 3); H.append(cur); ref = None
            json.dump(H, open(VINSP_LOG_DIR + "20261205_hold_angle.json", "w"), ensure_ascii=False, indent=1)
builtins.HOLD_TASK = asyncio.ensure_future(_run())
print("@@ hold_angle on", len(H))
