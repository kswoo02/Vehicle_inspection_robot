"""장면 구성 (팀원 문열기 프로젝트 setup_stretch.py 의 맵 구성 부분만 가져옴: 도로, 차량, 문 열림, 물품, 조명, 물리 재질)

- 맵 파일은 빈 메모리 스테이지에 서브레이어로만 얹는다 (맵 파일을 열거나 저장하지 않음)
- 차량: 쏘나타 참조, 문 4개를 경첩 축 기준으로 한계각까지 열어 둠
  센터 콘솔 박스·글러브 박스는 차 에셋에 열린 모양으로 들어 있음 (따로 여는 관절 없음)
- 바닥: 보이지 않는 지면 충돌 평면(z=0) + 아스팔트 마찰 (확정 0.8 / 0.7)
- 로봇: 공식 URDF 변환본(stretch4.usd) 참조
임무·로봇 제어 코드는 넣지 않는다.
"""
import math
import os
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema

from stretch_safe.config import SCENE, GROUND, ASSET


def _stage():
    import omni.usd
    return omni.usd.get_context().get_stage()


def new_stage_with_map(scene=SCENE):
    import omni.usd
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    assert stage.GetRootLayer().anonymous
    map_path = scene.data_dir + scene.map_file
    lay = Sdf.Layer.Find(map_path)
    if lay:
        lay.Reload(force=True)
    stage.GetRootLayer().subLayerPaths.append(map_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetEditTarget(stage.GetRootLayer())
    return stage


def add_vehicle(stage, scene=SCENE):
    UsdGeom.Scope.Define(stage, "/World/Vehicles")
    car = UsdGeom.Xform.Define(stage, scene.car_path)
    car.GetPrim().GetReferences().AddReference(scene.data_dir + scene.car_file)
    car.AddTranslateOp().Set(Gf.Vec3d(*scene.car_pos))
    car.AddRotateZOp().Set(scene.car_yaw_deg)
    car.GetXformOpOrderAttr().Set(["xformOp:translate", "xformOp:rotateZ", "xformOp:rotateX"])
    return car


def open_doors(stage, scene=SCENE):
    """경첩 조인트의 경첩점·축으로 문을 돌려 둠 [기존 방식 그대로]"""
    xc = UsdGeom.XformCache(0)
    for d, deg in scene.doors_open_deg.items():
        j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{scene.car_path}/joints/{d}_hinge"))
        b0 = stage.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
        M0 = xc.GetLocalToWorldTransform(b0)
        hp = M0.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
        ax = M0.TransformDir(Gf.Rotation(Gf.Quatd(j.GetLocalRot0Attr().Get())).TransformDir(Gf.Vec3d(0, 1, 0))).GetNormalized()
        door = stage.GetPrimAtPath(f"{scene.car_path}/{d}")
        Mw = xc.GetLocalToWorldTransform(door) * Gf.Matrix4d().SetTranslate(-hp) * \
            Gf.Matrix4d().SetRotate(Gf.Rotation(ax, deg)) * Gf.Matrix4d().SetTranslate(hp)
        local = Mw * xc.GetLocalToWorldTransform(door.GetParent()).GetInverse()
        xf = UsdGeom.Xformable(door)
        xf.GetXformOpOrderAttr().Set(["xformOp:transform"])
        door.GetAttribute("xformOp:transform").Set(local)
        UsdPhysics.DriveAPI.Get(j.GetPrim(), "angular").GetTargetPositionAttr().Set(deg)


def add_items(stage, scene=SCENE):
    UsdGeom.Scope.Define(stage, "/World/Items")
    for name, (f, x, y, z, yaw) in scene.items.items():
        it = UsdGeom.Xform.Define(stage, f"/World/Items/{name}")
        it.GetPrim().GetReferences().AddReference(scene.data_dir + scene.items_dir + f)
        it.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        it.AddRotateZOp().Set(yaw)


def add_ground(stage, scene=SCENE, ground=GROUND):
    """보이지 않는 지면 충돌 평면 z=0 [기존: 맵 도로 박스와 원기둥 충돌체 접촉 실패 대책] + 아스팔트 마찰 [확정]"""
    pl = UsdGeom.Plane.Define(stage, scene.ground_path)
    pl.CreateAxisAttr("Z"); pl.CreateWidthAttr(200.0); pl.CreateLengthAttr(200.0)
    UsdPhysics.CollisionAPI.Apply(pl.GetPrim())
    UsdGeom.Imageable(pl).MakeInvisible()
    mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/Asphalt")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(ground.static_friction)
    pm.CreateDynamicFrictionAttr().Set(ground.dynamic_friction)
    pm.CreateRestitutionAttr().Set(0.0)
    UsdShade.MaterialBindingAPI.Apply(pl.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
    road = stage.GetPrimAtPath("/World/Road")                       # 맵 도로 충돌체에도 같은 재질 (덮어쓰기는 메모리 레이어에만)
    if road:
        UsdShade.MaterialBindingAPI.Apply(road).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    return pl


def disable_collision(stage, path):
    """실행 중 스테이지에서만 충돌 끔 (원본 맵 저장 안 함). 반환: 바뀐 뒤 collisionEnabled"""
    prim = stage.GetPrimAtPath(path)
    assert prim and prim.HasAPI(UsdPhysics.CollisionAPI), path
    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
    return UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()


def add_robot(stage, scene=SCENE, asset=ASSET):
    """[확정] v6 omni USD 를 참조로 넣음 (URDF import 안 함). 시작 자세는 [기존 AUTO_START]
    articulation root = <prim>/base_footprint, 관절 = <prim>/joints/<이름>"""
    usd = asset.path(asset.usd)
    assert os.path.exists(usd), usd
    from isaacsim.core.utils.stage import add_reference_to_stage
    add_reference_to_stage(usd, asset.prim_path)
    rx = UsdGeom.Xform(stage.GetPrimAtPath(asset.prim_path))
    x, y, yaw = scene.robot_start
    rx.ClearXformOpOrder()
    rx.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0))
    rx.AddRotateZOp().Set(yaw)
    return asset.prim_path


def build_scene(scene=SCENE):
    """반환: dict(stage, car, robot)"""
    stage = new_stage_with_map(scene)
    add_vehicle(stage, scene)
    open_doors(stage, scene)
    add_items(stage, scene)
    add_ground(stage, scene)
    robot = add_robot(stage, scene)
    return dict(stage=stage, car=scene.car_path, robot=robot)
