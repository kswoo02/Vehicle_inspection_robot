# [시험 보조 2026-12-04] 문 각도 감시: 0.5 s 마다 4 문 각도, 1° 넘게 바뀌면 그때의 시험 단계·로봇 상태·접촉 수를 builtins.DOOR_W 에 기록
import builtins, asyncio, math, numpy as np, omni.usd, omni.kit.app
from pxr import UsdGeom
g = builtins.AUTO_NS
st = omni.usd.get_context().get_stage()
CAR = [str(p.GetParent().GetPath()) for p in st.Traverse() if p.GetName() == "door_rr"][0]
def angs():
    xc = UsdGeom.XformCache(); Mc = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(CAR))); o = {}
    for d in ("door_fr", "door_rr", "door_fl", "door_rl"):
        M = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(CAR + "/" + d)))
        o[d] = round(math.degrees(math.atan2(np.cross(Mc[0, :3], M[0, :3])[2], Mc[0, :3] @ M[0, :3])), 1)
    return o
builtins.DOOR_W = W = dict(on=True, events=[], last=angs())
if getattr(builtins, "DOOR_TASK", None) is not None:
    builtins.DOOR_TASK.cancel()
async def _run():
    app = omni.kit.app.get_app(); t_last = 0.0
    while W["on"]:
        await app.next_update_async()
        t = float(g["AUTO"].get("t", 0.0))
        if t - t_last < 0.5:
            continue
        t_last = t
        a = angs()
        ch = {d: (W["last"][d], a[d]) for d in a if abs(a[d] - W["last"][d]) > 1.0}
        if ch:
            D = getattr(builtins, "SG_D", None) or {}
            ct = g["contacts"]()["car_touch"]
            W["events"].append(dict(t=round(t, 1), change=ch, state=g["AUTO"].get("state"), phase=(getattr(builtins, "SG", None) or {}).get("phase"),
                                    base=np.round(g["base_pose2d"](), 3).tolist(), q={k: round(v, 3) for k, v in g["q_named"]().items() if k in ("lift_joint", "wrist_pitch_joint")},
                                    touch={k: v["n"] for k, v in ct.items()}, last_log=str(g["AUTO"]["log"][-1])[:160]))
            W["last"] = a
builtins.DOOR_TASK = asyncio.ensure_future(_run())
print("@@ door watch on", W["last"])
