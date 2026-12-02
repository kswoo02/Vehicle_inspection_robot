"""장면 만들기 (Isaac Sim 5.1). 맵은 메모리 스테이지에 서브레이어로만 얹고 저장하지 않는다.

SCENARIO 는 '시나리오 초기 조건'(차 정차 위치, 로봇 출발 위치, 문 열림)이다. 로봇 제어 코드는 이 값을 읽지 않는다.
"""
import math

from pc1_simulation.config import paths as P

SCENARIO = dict(
    car=(2.2, -7.9, 180.0),                       # x, y, yaw(deg)
    doors={"door_fr": -75.0, "door_rr": -75.0, "door_fl": 75.0, "door_rl": 75.0},   # [수정 2026-12-02] 문 75° (손가락-뒷문 접촉 여유)
    # [원본] doors={"door_fr": -70.0, "door_rr": -70.0, "door_fl": 70.0, "door_rl": 70.0},
    robot=(-0.40, -9.60, 90.0),                   # 차 옆 빈 차선
    lynx=(-1.60, -9.60, 90.0),
    lynx_wheel_z=0.140,
    lynx_pkg_offset=1.4422142825435929,           # 패키지 장면 원점 기준 Lynx 위치 (setup_stretch.py 와 같음)
)


def build(stage=None, scenario=None, with_lynx=True):
    """새 메모리 스테이지에 맵 + 차 + Stretch(v6) + Lynx. 반환 stage."""
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    S = dict(SCENARIO, **(scenario or {}))
    ctx = omni.usd.get_context()
    if stage is None:
        ctx.new_stage()
        stage = ctx.get_stage()
    assert stage.GetRootLayer().anonymous, "맵 파일을 직접 열지 않는다 (메모리 스테이지에만 편집)"
    lay = Sdf.Layer.Find(P.MAP_USD)
    if lay:
        lay.Reload(force=True)
    stage.GetRootLayer().subLayerPaths.append(P.MAP_USD)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetEditTarget(stage.GetRootLayer())

    # 차
    UsdGeom.Scope.Define(stage, "/World/Vehicles")
    car = UsdGeom.Xform.Define(stage, P.CAR_PRIM)
    car.GetPrim().GetReferences().AddReference(P.CAR_USD)
    cx, cy, cyaw = S["car"]
    car.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 0.0))
    car.AddRotateZOp().Set(float(cyaw))
    # 차 에셋 루트에는 자체 xformOp:rotateX (Y-up -> Z-up) 가 있다. 순서에서 빠지면 차가 옆으로 눕는다 (setup_stretch.py 와 같은 순서)
    car.GetXformOpOrderAttr().Set(["xformOp:translate", "xformOp:rotateZ", "xformOp:rotateX"])
    open_doors(stage, S["doors"])

    # Stretch 4 (v6 USD 참조, 수정 없음)
    rx = UsdGeom.Xform.Define(stage, P.ROBOT_PRIM)
    rx.GetPrim().GetReferences().AddReference(P.ROBOT_USD)
    rx.ClearXformOpOrder()
    x, y, yaw = S["robot"]
    rx.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0))
    rx.AddRotateZOp().Set(float(yaw))

    # Lynx + 바구니 (패키지 장면의 /World 참조, 지면·트럭 문은 끔)
    if with_lynx:
        pkg = UsdGeom.Xform.Define(stage, P.LYNX_PRIM)
        pkg.GetPrim().GetReferences().AddReference(P.LYNX_SCENE, "/World")
        lx, ly, lyaw = S["lynx"]
        c, s = math.cos(math.radians(lyaw)), math.sin(math.radians(lyaw))
        o = S["lynx_pkg_offset"]
        pkg.AddTranslateOp().Set(Gf.Vec3d(lx - c * o, ly - s * o, S["lynx_wheel_z"]))
        pkg.AddRotateZOp().Set(float(lyaw))
        for off in (P.LYNX_PRIM + "/GroundPlane", P.LYNX_PRIM + "/sonata_trunk_doors"):
            if stage.GetPrimAtPath(off):
                stage.GetPrimAtPath(off).SetActive(False)

    # 보이지 않는 바닥 충돌면 (맵 도로 충돌체와 원기둥 접촉 문제 회피, setup_stretch.py 와 같음)
    pl = UsdGeom.Plane.Define(stage, "/World/CollisionGround")
    pl.CreateAxisAttr("Z")
    pl.CreateWidthAttr(200.0)
    pl.CreateLengthAttr(200.0)
    UsdPhysics.CollisionAPI.Apply(pl.GetPrim())
    UsdGeom.Imageable(pl).MakeInvisible()
    return stage


def open_doors(stage, doors):
    """경첩 축 기준으로 문을 연다 (장면 설정)."""
    from pxr import Gf, UsdGeom, UsdPhysics
    xc = UsdGeom.XformCache(0)
    for d, deg in doors.items():
        j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{P.CAR_PRIM}/joints/{d}_hinge"))
        # [수정 2026-12-02] 에셋 경첩 한계(0~±70°)보다 크게 열면 물리가 70° 로 밀어냄 -> 장면에서만 한계를 연 각도까지 넓힘 (.usd 파일은 그대로)
        lo, hi = float(j.GetLowerLimitAttr().Get() or 0.0), float(j.GetUpperLimitAttr().Get() or 0.0)
        if deg > hi:
            j.GetUpperLimitAttr().Set(float(deg))
        if deg < lo:
            j.GetLowerLimitAttr().Set(float(deg))
        # [원본] (한계 그대로)
        b0 =stage.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
        M0 = xc.GetLocalToWorldTransform(b0)
        hp = M0.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
        ax = M0.TransformDir(Gf.Rotation(Gf.Quatd(j.GetLocalRot0Attr().Get())).TransformDir(Gf.Vec3d(0, 1, 0))).GetNormalized()
        door = stage.GetPrimAtPath(f"{P.CAR_PRIM}/{d}")
        Mw = xc.GetLocalToWorldTransform(door) * Gf.Matrix4d().SetTranslate(-hp) * \
            Gf.Matrix4d().SetRotate(Gf.Rotation(ax, float(deg))) * Gf.Matrix4d().SetTranslate(hp)
        local = Mw * xc.GetLocalToWorldTransform(door.GetParent()).GetInverse()
        xf = UsdGeom.Xformable(door)
        xf.GetXformOpOrderAttr().Set(["xformOp:transform"])
        door.GetAttribute("xformOp:transform").Set(local)
