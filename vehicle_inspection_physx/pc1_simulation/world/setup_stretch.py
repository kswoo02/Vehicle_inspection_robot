"""Stretch 4 + 차 안 물품 장면 (Isaac Sim 5.1, MCP execute_script 로 exec). 파일은 저장하지 않는다.

- 맵 + 쏘나타, 운전석 앞문(door_fr)을 경첩 한계까지 열어 둔다(장면 설정).
- 물품 2개(생수/휴지)를 운전석 시트에 놓는다 (드론은 제외: 사용자 결정).
- Stretch 4 (v6 옴니휠 USD, /World/stretch) 를 열린 앞문 옆 빈 차선에 둔다.
"""
import builtins
import math

import omni.kit.commands
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

# [수정] 새 맵 (같은 도로를 짧게 자른 판, 2026-11-30 사용자 제공) - 패키지 안 사본. 서브레이어로만, 저장 금지
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
MAP = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/assets/maps/korean_checkpoint_short.usda"
# [원본] MAP = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/assets/maps/korean_checkpoint_short.usda"
# [원본] MAP = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/korean_checkpoint(1).usda"
CAR = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/sonata_isaac_clean.usd"
CARP = "/World/Vehicles/Sonata"
# ---- 로봇 에셋 (v6 옴니휠): URDF import 하지 않고 USD 를 참조로 넣는다 ----
import os as _os
STRETCH_DIRS = [_os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6"),
                "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6"]       # zip 에 같이 넣은 사본 (fix_paths.sh 가 $HOME 으로 바꿈)
STRETCH_DIR = next((d for d in STRETCH_DIRS if _os.path.exists(_os.path.join(d, "usd", "stretch4_sg4_omni.usd"))), None)
if STRETCH_DIR is None:
    _src = next((d for d in STRETCH_DIRS if _os.path.exists(_os.path.join(d, "scripts", "build_omni_usd.py"))), None)
    raise FileNotFoundError("stretch4_sg4_omni.usd 없음: %s\n" % STRETCH_DIRS +
                            ("USD 만들기: cd ~ && ~/isaacsim/python.sh %s/scripts/build_omni_usd.py" % _src if _src else
                             "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6_omni.zip 을 /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads 에 풀어 주세요"))
STRETCH_ASSET = dict(dir=STRETCH_DIR, usd=_os.path.join(STRETCH_DIR, "usd", "stretch4_sg4_omni.usd"),
                     urdf=_os.path.join(STRETCH_DIR, "urdf", "stretch4_sg4_omni.urdf"),       # Lula 를 쓸 때 이 URDF (롤러는 cspace 제외)
                     gains=_os.path.join(STRETCH_DIR, "scripts", "omni_gains.py"))
builtins.STRETCH_ASSET = STRETCH_ASSET
STRETCH_ROOT = builtins.STRETCH_ROOT = "/World/stretch"     # articulation root: /World/stretch/base_footprint, 관절: /World/stretch/joints/<이름>
ITEMS_DIR = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/water_tissue_drone/"
ITEMS = {  # 이름: (파일, x, y, z, yaw)  운전석 쪽. 로봇 팔이 닿는 x <= 1.95 안쪽
    # [수정] 시나리오 1 물품 (위험물만 회수): 운전석에 썬연료(위험) + 휴지(안전). 생수는 뒷좌석으로 (setup_auto EXTRA_ITEMS)
    "SunFuel": ("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/SunFuel(1).usdz", 1.80, -7.75, 0.581 + 0.015, 0.0),  # 운전석 시트
    # [원본] "WaterBottle": ("water_bottle.usda", 1.80, -7.75, 0.581 + 0.015, 0.0),  # 운전석 시트
    "TissueRoll": ("tissue_roll.usda", 1.80, -7.98, 0.581 + 0.015, 0.0),    # 운전석 시트
}
ROBOT_START = (-0.30, -7.86, 0.0)    # 열린 운전석 앞문 옆 빈 차선, 차를 바라봄(+x)
ROBOT_YAW = 0.0
DOOR_OPEN = {"door_fr": -75.0, "door_rr": -75.0, "door_fl": 75.0, "door_rl": 75.0}   # 문 모두 열림 (사용자)  [수정 2026-12-02] 75°
# [원본] DOOR_OPEN = {"door_fr": -70.0, "door_rr": -70.0, "door_fl": 70.0, "door_rl": 70.0}   # 문 모두 열림 (사용자)
# 로봇 2: 패키지의 Lynx + 바구니 (참조만, 파일 수정 없음)
PKG = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/test_picup_truck_package/Downloads/"
PKG_SCENE = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/test_picup_truck_package/cobot3_ws/isaacpjt/M0609/scenes/test_picup_truck.usd"
LYNX_START = (-1.6, -9.6, 0.140)      # Lynx 바퀴 중심 높이 = 바퀴 반지름 0.135 + 5 mm (패키지 장면에서 바퀴 중심 z=0)
LYNX_YAW = 0.0

ROBOT_USD = STRETCH_ASSET["usd"]

omni.timeline.get_timeline_interface().stop()
for _k in ("DOOR_ROBOT", "STRETCH"):
    for _s in ("sub", "base_sub", "contact_sub"):
        builtins.__dict__.get(_k, {}).pop(_s, None)
ctx = omni.usd.get_context()
# 맵 파일을 직접 열지 않는다: 빈 메모리 스테이지에 서브레이어로만 얹어, 편집/물리 기록이 맵 파일로 가지 않게 한다.
# (맵 파일은 sublayer 로만 참조하고 절대 저장하지 않는다)
ctx.new_stage()
stage = ctx.get_stage()
assert stage.GetRootLayer().anonymous
_lay = Sdf.Layer.Find(MAP)
if _lay:
    _lay.Reload(force=True)
stage.GetRootLayer().subLayerPaths.append(MAP)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
stage.SetEditTarget(stage.GetRootLayer())

if not stage.GetPrimAtPath(CARP):
    UsdGeom.Scope.Define(stage, "/World/Vehicles")
    car = UsdGeom.Xform.Define(stage, CARP)
    car.GetPrim().GetReferences().AddReference(CAR)
    car.AddTranslateOp().Set(Gf.Vec3d(2.2 + globals().get("CAR_SHIFT_X", 0.0), -7.9, 0.0))   # [수정] 시나리오 이동량 ([원본] 2.2)
    car.AddRotateZOp().Set(180.0)
    car.GetXformOpOrderAttr().Set(["xformOp:translate", "xformOp:rotateZ", "xformOp:rotateX"])

# 문 열기 (경첩 축 기준 회전)
xc = UsdGeom.XformCache(0)
for d, deg in DOOR_OPEN.items():
    j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{CARP}/joints/{d}_hinge"))
    # [수정 2026-12-02] 에셋 경첩 한계(0~±70°)보다 크게 열면 물리가 70° 로 밀어냄 -> 장면에서만 한계를 연 각도까지 넓힘 (.usd 파일은 그대로)
    _lo, _hi = float(j.GetLowerLimitAttr().Get() or 0.0), float(j.GetUpperLimitAttr().Get() or 0.0)
    if deg > _hi:
        j.GetUpperLimitAttr().Set(float(deg))
    if deg < _lo:
        j.GetLowerLimitAttr().Set(float(deg))
    # [원본] (한계 그대로)
    b0 = stage.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
    M0 = xc.GetLocalToWorldTransform(b0)
    hp = M0.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
    ax = M0.TransformDir(Gf.Rotation(Gf.Quatd(j.GetLocalRot0Attr().Get())).TransformDir(Gf.Vec3d(0, 1, 0))).GetNormalized()
    door = stage.GetPrimAtPath(f"{CARP}/{d}")
    Mw = xc.GetLocalToWorldTransform(door) * Gf.Matrix4d().SetTranslate(-hp) * \
        Gf.Matrix4d().SetRotate(Gf.Rotation(ax, deg)) * Gf.Matrix4d().SetTranslate(hp)
    local = Mw * xc.GetLocalToWorldTransform(door.GetParent()).GetInverse()
    xf = UsdGeom.Xformable(door)
    xf.GetXformOpOrderAttr().Set(["xformOp:transform"])
    door.GetAttribute("xformOp:transform").Set(local)

# 물품
UsdGeom.Scope.Define(stage, "/World/Items")
for name, (f, x, y, z, yaw) in ITEMS.items():
    it = UsdGeom.Xform.Define(stage, f"/World/Items/{name}")
    it.GetPrim().GetReferences().AddReference(f if f.startswith("/") else ITEMS_DIR + f)   # [수정] 절대 경로 허용
    it.AddTranslateOp().Set(Gf.Vec3d(x + globals().get("CAR_SHIFT_X", 0.0), y, z))   # [수정] 차와 같이 이동 ([원본] x)
    it.AddRotateZOp().Set(yaw)

# Stretch 4 (v6 옴니): USD 를 참조로 넣는다. 질량 보정 / 롤러 / 게인이 USD 안에 있다.
robot_path = STRETCH_ROOT
rx = UsdGeom.Xform.Define(stage, robot_path)
rx.GetPrim().GetReferences().AddReference(ROBOT_USD)
rx.ClearXformOpOrder()
rx.AddTranslateOp().Set(Gf.Vec3d(*ROBOT_START))
rx.AddRotateZOp().Set(ROBOT_YAW)
# fix_base 없음 (베이스는 바퀴로 움직인다). 롤러 48개는 자유 회전 - 명령을 주지 않는다.

# Lynx + 바구니: 패키지 장면의 /World 를 통째로 참조한다(바구니 고정 관절, 충돌체, 바퀴 구동 등 패키지 설정 그대로).
# 패키지 안의 지면/차는 끈다. 참조 안의 관절 경로는 /Pkg 아래로 자동 변환된다.
pkg = UsdGeom.Xform.Define(stage, "/Pkg")
_demo_lynx = globals().get("LYNX_DEMO_SCENE")
pkg.GetPrim().GetReferences().AddReference(str(_demo_lynx or PKG_SCENE), "/World")
LYNX_ASSET_OFFSET = (1.4422142825435929, 0.0, 0.0)
if _demo_lynx:
    # ROS 2 RGB·깊이 카메라에 Lynx 전방 카메라의 기본 렌즈 설정을 적용한다.
    _front_camera = "/Pkg/lynx/front_camera_link"
    _default_lens = UsdGeom.Camera.Get(stage, f"{_front_camera}/_")
    _rgbd_camera = UsdGeom.Camera.Get(stage, f"{_front_camera}/rgbd_camera")
    if not (_default_lens and _rgbd_camera):
        raise RuntimeError(f"Lynx 전방 카메라 프림을 찾을 수 없습니다: {_demo_lynx}")
    _rgbd_camera.GetFocalLengthAttr().Set(_default_lens.GetFocalLengthAttr().Get())
    _rgbd_camera.GetHorizontalApertureAttr().Set(_default_lens.GetHorizontalApertureAttr().Get())
    _rgbd_camera.GetVerticalApertureAttr().Set(_default_lens.GetVerticalApertureAttr().Get())

    pkg.ClearXformOpOrder()
    _lynx_base = stage.GetPrimAtPath("/Pkg/lynx/base_link")
    if not _lynx_base:
        raise RuntimeError(f"Lynx 베이스 프림을 찾을 수 없습니다: {_demo_lynx}")
    LYNX_ASSET_OFFSET = UsdGeom.XformCache().GetLocalToWorldTransform(_lynx_base).ExtractTranslation()
    LYNX_START = (LYNX_START[0], LYNX_START[1], LYNX_ASSET_OFFSET[2])
    for _prim in list(pkg.GetPrim().GetChildren()):
        if _prim.IsA(UsdPhysics.Scene):
            _prim.SetActive(False)
pkg.AddTranslateOp().Set(Gf.Vec3d(*(xyz - offset for xyz, offset in zip(LYNX_START, LYNX_ASSET_OFFSET))))
# ROS 2 카메라/라이다 그래프는 사용하고 바퀴는 기존 PhysX 제어기 한 곳에서만 구동한다.
for _off in ("/Pkg/GroundPlane", "/Pkg/sonata_trunk_doors", "/Pkg/lynx/ROS2_Drive_Graph"):
    if stage.GetPrimAtPath(_off):
        stage.GetPrimAtPath(_off).SetActive(False)

# 보이지 않는 충돌 평면(z=0): 맵 도로 충돌체(84 m 박스)와 원기둥 충돌체 접촉이 실패해
# Lynx 바퀴/생수가 도로에 파묻히는 현상(확인됨)을 막는다. 맵 파일은 건드리지 않음.
_pl = UsdGeom.Plane.Define(stage, "/World/CollisionGround")
_pl.CreateAxisAttr("Z"); _pl.CreateWidthAttr(200.0); _pl.CreateLengthAttr(200.0)
UsdPhysics.CollisionAPI.Apply(_pl.GetPrim())
UsdGeom.Imageable(_pl).MakeInvisible()

from isaacsim.core.simulation_manager import SimulationManager as _SM
_SM._on_stop(None)
print("stretch scene ready:", robot_path)

# 제어 보정과 충돌 감시 (정지 상태에서 설정해야 articulation 이 유효하게 유지됨)
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
exec(open("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/robots/robot1/stretch.py").read(), globals())
# [원본] exec(open("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/robots/robot1/stretch.py").read(), globals())
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
exec(open("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/robots/robot1/stretch_task.py").read(), globals())
# [원본] exec(open("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/robots/robot1/stretch_task.py").read(), globals())
for _k in ("sub", "art", "traj", "base", "seq_sub", "seq", "plan", "contact_sub", "kin", "usd_ops_ok", "carry_prims", "attached", "attach_check", "carry"):
    T_.pop(_k, None)
# 게인은 USD 에 들어 있다 (omni_gains.py 와 비교만, 덮어쓰지 않음)
_gain_bad = check_gains_usd()
print("[asset] 게인:", "omni_gains.py 와 같음" if not _gain_bad else _gain_bad)
set_finger_friction()        # 손가락 고무 마찰 재질 (게인 아님)
# Surface Gripper (Isaac 5.1 공식 기능): 그리퍼 손바닥에 부착점(D6 관절)을 두고, 닫을 때 앞쪽 물체를 엔진이 붙잡는다.
# 직접 만든 고정 관절은 런타임에 상대 위치가 반영되지 않아 계산이 폭주함(확인) -> 공식 기능으로 대체.
from usd.schema.isaac import robot_schema as _rs
import numpy as _np
_xc = UsdGeom.XformCache(0)
_body = stage.GetPrimAtPath(ROOT + "/quick_connect_interface_link")
_gc = stage.GetPrimAtPath(ROOT + "/grasp_center_link")
_Mb = _np.array(_xc.GetLocalToWorldTransform(_body)).T
_Mg = _np.array(_xc.GetLocalToWorldTransform(_gc)).T
_rel = _np.linalg.inv(_Mb) @ _Mg                       # 그리퍼 몸체 -> 잡는 점
_app = _rel[:3, 0] / _np.linalg.norm(_rel[:3, 0])     # 접근 방향(잡는 점 x 축)을 몸체 좌표로
_palm = _rel[:3, 3] - _app * 0.05                     # 잡는 점 5 cm 뒤(손가락 사이 빈 공간)에서 앞으로 찾는다. 8 cm 는 몸체 안이라 못 찾음(확인)
_z = _np.array([0, 0, 1.0])
_ax = _np.cross(_z, _app); _ang = _np.arccos(_np.clip(_z @ _app, -1, 1))
_q = Gf.Rotation(Gf.Vec3d(*_ax.tolist()), float(_np.degrees(_ang))).GetQuat() if _np.linalg.norm(_ax) > 1e-6 else Gf.Quatd(1, 0, 0, 0)
UsdGeom.Scope.Define(stage, "/World/SurfaceGripper")
_sg = _rs.CreateSurfaceGripper(stage, "/World/SurfaceGripper/Gripper")
_sg.GetAttribute("isaac:maxGripDistance").Set(0.12)
_sg.GetAttribute("isaac:retryInterval").Set(0.3)
_sg.GetAttribute("isaac:shearForceLimit").Set(1000.0)
_sg.GetAttribute("isaac:coaxialForceLimit").Set(1000.0)
_ap = UsdPhysics.Joint.Define(stage, "/World/SurfaceGripper/AttachPalm").GetPrim()
_rs.ApplyAttachmentPointAPI(_ap)
# 5.1 헬퍼 버그: 스키마 이름 대신 상수명 "ATTACHMENT_POINT_API" 를 붙임(확인) -> 올바른 이름으로 교체
_ap.RemoveAppliedSchema("ATTACHMENT_POINT_API")
_ap.AddAppliedSchema("IsaacAttachmentPointAPI")
_ap.GetAttribute("isaac:forwardAxis").Set("Z")
_ap.GetAttribute("isaac:clearanceOffset").Set(0.01)
_j = UsdPhysics.Joint(_ap)
_j.CreateBody0Rel().SetTargets([ROOT + "/quick_connect_interface_link"])
_j.CreateLocalPos0Attr(Gf.Vec3f(*_palm.tolist())); _j.CreateLocalRot0Attr(Gf.Quatf(_q))
_j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); _j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
_j.CreateExcludeFromArticulationAttr(True)
_j.CreateJointEnabledAttr(False)   # body1 이 비어 있을 때 켜 두면 손바닥이 월드에 고정됨 -> 엔진이 붙잡을 때 켬(시험으로 확인)
for _dof, (_lo, _hi) in {"transX": (1, -1), "transY": (1, -1), "transZ": (0, 0.01), "rotX": (-3, 3), "rotY": (-3, 3), "rotZ": (-3, 3)}.items():
    _l = UsdPhysics.LimitAPI.Apply(_ap, _dof); _l.CreateLowAttr(_lo); _l.CreateHighAttr(_hi)
for _dof, (_k, _c) in {"transZ": (5000, 100), "rotX": (100, 0), "rotY": (100, 0), "rotZ": (10000, 0)}.items():
    _d = UsdPhysics.DriveAPI.Apply(_ap, _dof); _d.CreateStiffnessAttr(_k); _d.CreateDampingAttr(_c)
_sg.GetRelationship("isaac:attachmentPoints").SetTargets([_ap.GetPath()])
start_contact_monitor_stretch(apply_api=True)
_SM._on_stop(None)
print("gains + contact monitor ready")
