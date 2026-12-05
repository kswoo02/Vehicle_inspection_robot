# [시험 보조 2026-12-04] 밀려 닫힌 뒷문(door_rr)을 장면 설정 각도(-75°)로 되돌림: 경첩 축 둘레로 (목표 - 지금) 만큼 돌려 강체 자세로 놓음
import builtins, math, numpy as np, omni.usd
from pxr import UsdGeom, UsdPhysics, Gf
from isaacsim.core.prims import SingleRigidPrim
st = omni.usd.get_context().get_stage(); xc = UsdGeom.XformCache()
CAR = [str(p.GetParent().GetPath()) for p in st.Traverse() if p.GetName() == "door_rr"][0]
TGT = {"door_rr": -75.0, "door_fr": -75.0, "door_rl": 75.0, "door_fl": 75.0}
def ang(d):
    Mc = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(CAR))); M = np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(CAR + "/" + d)))
    return math.degrees(math.atan2(np.cross(Mc[0, :3], M[0, :3])[2], Mc[0, :3] @ M[0, :3]))
out = {}
for d, tg in TGT.items():
    a0 = ang(d)
    if abs(a0 - tg) < 1.0:
        out[d] = round(a0, 1); continue
    j = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(f"{CAR}/joints/{d}_hinge"))
    b0 = st.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0]); M0 = xc.GetLocalToWorldTransform(b0)
    hp = M0.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
    ax = M0.TransformDir(Gf.Rotation(Gf.Quatd(j.GetLocalRot0Attr().Get())).TransformDir(Gf.Vec3d(0, 1, 0))).GetNormalized()
    door = st.GetPrimAtPath(f"{CAR}/{d}")
    # 각 부호: 열 때 open_doors 가 쓰는 같은 축·부호 -> (목표 - 지금) 만큼 더 돌림 (z 성분 부호로 맞춤)
    delta = (tg - a0) * (1.0 if ax[2] >= 0 else -1.0)
    Mw = xc.GetLocalToWorldTransform(door) * Gf.Matrix4d().SetTranslate(-hp) * Gf.Matrix4d().SetRotate(Gf.Rotation(ax, float(delta))) * Gf.Matrix4d().SetTranslate(hp)
    p = Mw.ExtractTranslation(); q = Mw.ExtractRotationQuat()
    rp = SingleRigidPrim(str(door.GetPath()))
    rp.set_world_pose(position=np.array([p[0], p[1], p[2]]), orientation=np.array([q.GetReal(), *q.GetImaginary()]))
    rp.set_linear_velocity(np.zeros(3)); rp.set_angular_velocity(np.zeros(3))
    out[d] = (round(a0, 1), "->", tg)
print("@@ door reset", out)
