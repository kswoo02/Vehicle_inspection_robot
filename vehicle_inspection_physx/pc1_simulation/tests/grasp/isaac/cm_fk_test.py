# [시험 2026-12-04] collision_model 순기구학 검증 (설계 7-②): 무작위 관절값에서 FK 링크 위치·자세 vs Isaac(USD) 링크.
#   관절값과 USD 위치는 같은 순간에 읽음 -> 제어가 목표를 따라가는지는 상관없음. 팔은 짧게(차에 안 닿게), 끝나면 원래 관절로.
import builtins, asyncio, math, json, importlib.util
import numpy as np
import omni.usd
from pxr import UsdGeom, Usd
g = builtins.AUTO_NS
R = builtins.CMT = dict(done=False, rows=[], err=None)
spec = importlib.util.spec_from_file_location("collision_model", VINSP_SIM + "navigation/collision_model.py")
cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
builtins.CM = cm
robot = cm.Robot()
st = omni.usd.get_context().get_stage()
paths = {}
for p in st.Traverse():
    if str(p.GetPath()).startswith("/World/stretch/") and p.GetName() in cm.GROUP or p.GetName() == "base_footprint" and str(p.GetPath()).startswith("/World/stretch"):
        paths.setdefault(p.GetName(), p.GetPath())
def world(path):
    M = UsdGeom.Xformable(st.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    T = np.array(M, float).T
    T[:3, :3] /= np.linalg.norm(T[:3, :3], axis=0, keepdims=True)
    return T
async def _go():
    try:
        a = g["art"](); names = list(a.dof_names); q0 = np.array(a.get_joint_positions(), float)
        rng = np.random.default_rng(20261204)
        idx = {n: names.index(n) for n in ("lift_joint", "arm_l1_joint", "arm_l2_joint", "arm_l3_joint", "arm_l4_joint", "wrist_yaw_joint", "wrist_pitch_joint", "wrist_roll_joint", "gripper_finger_left_joint", "gripper_finger_right_joint")}
        for k in range(51):
            if k > 0:
                q = q0.copy()
                q[idx["lift_joint"]] = rng.uniform(0.3, 1.1)
                for n in ("arm_l1_joint", "arm_l2_joint", "arm_l3_joint", "arm_l4_joint"):
                    q[idx[n]] = rng.uniform(0.0, 0.04)
                q[idx["wrist_yaw_joint"]] = rng.uniform(-1.0, 3.0); q[idx["wrist_pitch_joint"]] = rng.uniform(-1.0, 1.5); q[idx["wrist_roll_joint"]] = rng.uniform(-3.0, 1.0)
                q[idx["gripper_finger_left_joint"]] = q[idx["gripper_finger_right_joint"]] = rng.uniform(0.0, 0.5)
                a.set_joint_positions(q)
                await g["sim_sleep"](0.05)
            qn = dict(zip(names, [float(v) for v in a.get_joint_positions()]))
            Tb = world(paths["base_footprint"])
            base = (float(Tb[0, 3]), float(Tb[1, 3]), math.atan2(Tb[1, 0], Tb[0, 0]))
            W = robot.fk(qn, base, float(Tb[2, 3]))
            dp, da = {}, {}
            for n, pth in paths.items():
                if n == "base_footprint" or n not in W:
                    continue
                Tu = world(pth)
                dp[n] = float(np.linalg.norm(Tu[:3, 3] - W[n][:3, 3]))
                c = (np.trace(Tu[:3, :3].T @ W[n][:3, :3]) - 1) / 2
                da[n] = math.degrees(math.acos(max(-1.0, min(1.0, c))))
            R["rows"].append(dict(k=k, pos_max_mm=round(max(dp.values()) * 1000, 2), pos_worst=max(dp, key=dp.get), ang_max_deg=round(max(da.values()), 3), ang_worst=max(da, key=da.get), tilt=round(float(g["tilt_deg"]()), 2)))
        a.set_joint_positions(q0); await g["sim_sleep"](0.3)
    except Exception:
        import traceback; R["err"] = traceback.format_exc()[-800:]
    R["done"] = True
asyncio.ensure_future(_go())
print("@@ started links", len(paths), sorted(paths)[:4])
