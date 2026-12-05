# [시험 보조 2026-12-05 사용자 "바구니 로봇 추종 안전거리 탓에 인도를 타고 올라가면서 많이 흔들려서"] 0.1 s 마다 로봇 베이스 높이·기울기, 단계, 캔(정답값),
#   손가락 각도 기록 -> 인도 턱(x 5.0, 높이 0.135 m)을 지나는지, 그때 캔/손이 흔들리는지 확인. 시험 전용 (통합 때 제외). builtins.BASE_W, base_watch_dump.py 로 저장.
import builtins, asyncio, math, numpy as np, omni.usd, omni.kit.app
from pxr import UsdGeom
g = builtins.AUTO_NS
st = omni.usd.get_context().get_stage()
BF = "/World/stretch/base_footprint"
builtins.BASE_W = W = dict(on=True, s=[])
if getattr(builtins, "BASE_TASK", None) is not None:
    builtins.BASE_TASK.cancel()
async def _run():
    app = omni.kit.app.get_app(); t_last = -1.0
    while W["on"]:
        await app.next_update_async()
        t = float(g["AUTO"].get("t", 0.0))
        if t - t_last < 0.1:
            continue
        t_last = t
        try:
            M = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath(BF)))
            q = g["q_named"]()
            cax = None
            try:
                cp, ca = g["truth"](); cax = ca
                can = [round(float(v), 4) for v in cp] + [round(math.degrees(math.acos(min(1.0, abs(float(ca[2]))))), 1)]
            except Exception:
                can = None
            W["s"].append([round(t, 2), g["AUTO"].get("state"), round(float(M[3, 0]), 3), round(float(M[3, 1]), 3), round(float(M[3, 2]), 4),
                           round(float(g["tilt_deg"]()), 2), can, round(float(q.get("gripper_finger_left_joint", 0.0)), 4),
                           round(float(q.get("lift_joint", 0.0)), 3), bool(g["AUTO"].get("held") is not None),
                           [round(float(v), 4) for v in np.asarray(g["pose"](g["ROOT"] + "/grasp_center_link"), float)[:3, 3]],   # [2026-12-05 지표] 손 중심 (잡는 점 오차용)
                           [round(float(v), 3) for v in np.asarray(cax, float)] if cax is not None else None])                        # 캔 축 (바닥->뚜껑)
        except Exception as e:
            W["err"] = str(e)[:200]
builtins.BASE_TASK = asyncio.ensure_future(_run())
print("@@ base watch on")
