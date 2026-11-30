# Stretch 4 옴니휠 URDF -> 게인까지 넣은 단일(통짜) USD 만들기  (Isaac Sim 5.1)
#
# 실행: ~/isaacsim/python.sh scripts/build_omni_usd.py
#       ~/isaacsim/python.sh scripts/build_omni_usd.py --urdf urdf/stretch4_sg4.urdf --out /tmp/orig.usd   (비교용)
#
# 하는 일
#   1) 새 스테이지에 URDF 가져오기 (베이스 고정 해제, 자기 충돌 끔, fixed 관절 유지)
#   2) 관절 게인(= Gain Tuner 에서 보는 Stiffness/Damping/Max Force) 을 USD 에 직접 기록
#        팔·리프트·손목·그리퍼: v6 값을 Isaac Sim 실측으로 고친 값 (README "v6-omni 게인" 참고)
#        바퀴: 속도 구동(강성 0, 감쇠 WHEEL_KD)
#        롤러: 구동 제거(자유 회전) - Isaac Sim Kaya 예제와 같은 방식
#   3) 바퀴 관절에 isaacmecanumwheel:radius / angle 속성 기록 (HolonomicRobotUsdSetup 이 읽는 값)
#   4) 롤러 충돌에 마찰 재질, 솔버 반복 횟수 설정
#   5) 메시까지 모두 평탄화(flatten)한 단일 .usd 로 저장 -> 이 파일 하나만 옮기면 됨
#
# 원본 지도/씬 파일은 건드리지 않는다: 매번 새 스테이지를 만들고 결과는 --out 에만 쓴다.

import argparse, math, os

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--urdf", default=os.path.join(here, "..", "urdf", "stretch4_sg4_omni.urdf"))
ap.add_argument("--out", default=os.path.join(here, "..", "usd", "stretch4_sg4_omni.usd"))
args = ap.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import omni.kit.commands, omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Sdf, Gf
from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.asset.importer.urdf")
app.update()

D2R = math.pi / 180.0
import sys
sys.path.insert(0, here)
from omni_gains import GAINS, VMAX, WHEEL_KD, WHEEL_TMAX   # 게인은 omni_gains.py 한 곳에서 관리
# 바퀴: 속도 구동. 토크 = KD * (목표속도 - 현재속도).  KD 20 N·m·s/rad 이면 0.1 rad/s 오차에 2 N·m.
WHEEL_R, MECANUM_ANGLE = 0.100, -90.0      # 옴니휠: 롤러 축이 바퀴 축과 90도 (부호는 주행 시험으로 확인: +90 이면 앞뒤가 뒤집힘)
SOLVER_POS, SOLVER_VEL = 32, 4

omni.usd.get_context().new_stage()
app.update()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

_, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
cfg.merge_fixed_joints = False
cfg.fix_base = False
cfg.self_collision = False
cfg.import_inertia_tensor = True
cfg.make_default_prim = True
cfg.create_physics_scene = False
cfg.distance_scale = 1.0
ok, art_path = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=os.path.abspath(args.urdf),
                                         import_config=cfg, get_articulation_root=True)
app.update()
robot_root = "/" + art_path.strip("/").split("/")[0]
print("[가져오기] articulation root:", art_path, " 로봇 루트:", robot_root)

# 롤러 마찰 재질
mat_path = robot_root + "/Looks/roller_rubber"
mat = UsdShade.Material.Define(stage, mat_path)
pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr().Set(1.0)
pm.CreateDynamicFrictionAttr().Set(0.9)
pm.CreateRestitutionAttr().Set(0.0)
PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set("max")

n = {"gain": 0, "wheel": 0, "roller": 0, "roller_col": 0}
for prim in list(stage.Traverse()):
    name = prim.GetName()
    rev, pri = prim.IsA(UsdPhysics.RevoluteJoint), prim.IsA(UsdPhysics.PrismaticJoint)
    if rev or pri:
        typ = "angular" if rev else "linear"
        s = D2R if rev else 1.0          # USD 회전 관절 게인은 도(deg) 단위
        if "_roller_" in name:
            prim.RemoveAPI(UsdPhysics.DriveAPI, typ)          # 자유 회전
            for a in [a for a in prim.GetAttributes() if a.GetName().startswith("drive:")]:
                prim.RemoveProperty(a.GetName())
            PhysxSchema.PhysxJointAPI.Apply(prim).CreateJointFrictionAttr().Set(0.0)
            n["roller"] += 1
        elif name in ("wheel_0_joint", "wheel_1_joint", "wheel_2_joint"):
            d = UsdPhysics.DriveAPI.Apply(prim, typ)
            d.CreateTypeAttr().Set("force")
            d.CreateStiffnessAttr().Set(0.0)
            d.CreateDampingAttr().Set(WHEEL_KD * s)
            d.CreateMaxForceAttr().Set(WHEEL_TMAX)
            d.CreateTargetVelocityAttr().Set(0.0)
            prim.CreateAttribute("isaacmecanumwheel:radius", Sdf.ValueTypeNames.Float).Set(WHEEL_R)
            prim.CreateAttribute("isaacmecanumwheel:angle", Sdf.ValueTypeNames.Float).Set(MECANUM_ANGLE)
            n["wheel"] += 1
        elif name in GAINS:
            kp, kd, fmax, arm = GAINS[name]
            d = UsdPhysics.DriveAPI.Apply(prim, typ)
            d.CreateTypeAttr().Set("force")
            d.CreateStiffnessAttr().Set(kp * s)
            d.CreateDampingAttr().Set(kd * s)
            d.CreateMaxForceAttr().Set(fmax)
            if not d.GetTargetPositionAttr().HasAuthoredValue():
                d.CreateTargetPositionAttr().Set(0.0)
            if arm > 0:
                PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr().Set(arm)
            if name in VMAX:      # 관절 최대 속도 (USD 회전 관절은 deg/s)
                PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr().Set(VMAX[name] / s)
            n["gain"] += 1
    # 롤러 충돌 형상에 재질 부착
    if prim.HasAPI(UsdPhysics.CollisionAPI) and "_roller_" in str(prim.GetPath()):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        n["roller_col"] += 1

art = stage.GetPrimAtPath(art_path)
pa = PhysxSchema.PhysxArticulationAPI.Apply(art)
pa.CreateSolverPositionIterationCountAttr().Set(SOLVER_POS)
pa.CreateSolverVelocityIterationCountAttr().Set(SOLVER_VEL)
pa.CreateEnabledSelfCollisionsAttr().Set(False)
print("[설정]", n)

# 단일 파일로 저장 (메시·재질 포함 평탄화)
out = os.path.abspath(args.out)
os.makedirs(os.path.dirname(out), exist_ok=True)
flat = stage.Flatten()
flat.Export(out)
# 기본 prim 지정 확인
chk = Usd.Stage.Open(out)
if not chk.GetDefaultPrim():
    chk.SetDefaultPrim(chk.GetPrimAtPath(robot_root)); chk.GetRootLayer().Save()
print("[저장]", out, f"{os.path.getsize(out)/1e6:.1f} MB", "defaultPrim:", chk.GetDefaultPrim().GetPath(), flush=True)
# headless 에서 app.close() 가 멈추는 경우가 있어 저장 후 바로 종료
os._exit(0)
