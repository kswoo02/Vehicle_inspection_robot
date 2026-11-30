# Stretch 4: 쏘나타 에셋 운전석 위 칼 집기 - Isaac Sim 5.x standalone
#
# 실행 (stretch4 폴더에서):
#   ~/isaacsim/python.sh scripts/pick_knife_sonata.py --car_usd /경로/sonata_isaac_clean.usd
# 옵션:
#   --urdf      stretch4_sg4.urdf 경로 (기본: ../urdf/stretch4_sg4.urdf)
#   --headless  창 없이 실행
#
# 무엇을 하나
#   1) 로봇은 원점에 고정(바퀴 롤러 문제 때문), 쏘나타를 로봇 앞에 놓음
#      (차 오른쪽 앞문 쪽이 로봇을 보게 180도 돌림. 칼이 팔 닿는 자리에 오도록 차 위치를 계산)
#   2) 문 4개를 엶 (에셋의 문 경첩 관절 한계 안에서 65도)
#   3) 운전석 방석 위에 칼(손잡이 + 칼날)을 놓음. 손잡이는 문 쪽, 칼날은 차 안쪽.
#   4) 리프트 -> 손목 40도 숙임 -> 팔 폄 -> 내려감 -> 손잡이 잡기 -> 들기 -> 팔 접어 차 밖으로
#   5) 단계마다 계획 위치와 실제 손가락 위치를 비교해 출력하고, 잡기 직전에 한 번 보정
#
# 경로는 오프라인에서 이 차 에셋의 충돌 형상과 로봇 URDF로 미리 검사했습니다(충돌 없음).
#   중요: 에셋의 body__black 안에 앞문 창틀 부품(높이 약 0.91~1.40 m)이 차체에 붙어 있어,
#   문을 열어도 문 위쪽 절반이 막혀 있습니다. 그래서 팔은 높이 0.91 m 아래로만 들어갑니다.
# Isaac Sim에서 직접 돌려 검증하지 못했습니다. 오류가 나면 터미널 출력을 그대로 보내 주세요.

import argparse, math, os

parser = argparse.ArgumentParser()
here = os.path.dirname(os.path.abspath(__file__))
parser.add_argument("--urdf", default=os.path.join(here, "..", "urdf", "stretch4_sg4.urdf"))
parser.add_argument("--car_usd", required=True)
parser.add_argument("--headless", action="store_true")
args = parser.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": args.headless})

import numpy as np
import omni.kit.commands
import omni.usd
from pxr import UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Gf
from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.asset.importer.urdf")
from isaacsim.core.api import World
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.stage import add_reference_to_stage

RENDER = not args.headless

# ---------------- 로봇 치수 (URDF로 계산) ----------------
PITCH = 0.4                              # 손목 숙임 [rad] (약 23도)
TIP0 = np.array([0.439, -0.0874, 0.065]) # 이 손목 각도, 리프트 0, 팔 0일 때 손끝 중심 (손가락 거의 닫힘)

GRIP_OPEN, GRIP_CLOSE = 0.5, 0.0         # 손가락 관절 [rad]: 0.5 = 약 188 mm 열림, 0 = 닫힘

# ---------------- 칼과 차 배치 ----------------
# 칼 손잡이 중심: 쏘나타 좌표 (x=0.44, y=-0.04), 운전석 방석 윗면 z=0.581
KNIFE_CAR = np.array([0.44, -0.04])
SEAT_Z = 0.581
HANDLE = (0.12, 0.028, 0.025)            # 손잡이 길이, 폭, 높이 [m]
BLADE = (0.18, 0.030, 0.003)
ARM_GRASP = 0.326                        # 잡을 때 팔 연장 [m]
TIP_GRASP_Z = 0.607                      # 잡을 때 손끝 중심 높이 (손잡이 위쪽 절반)
LIFT_SAFE = 0.585                        # 차 안으로 들어갈 때 리프트 (팔 윗면 0.885 m < 창틀 0.913 m)
# 칼이 로봇 기준 (TIP0.x + ARM_GRASP, TIP0.y) 에 오도록 차를 놓음 (차는 180도 회전)
knife_robot_xy = np.array([TIP0[0] + ARM_GRASP, TIP0[1]])
CAR_T = knife_robot_xy + KNIFE_CAR       # 180도 회전: 로봇 = -차 + T  ->  T = 로봇 + 차
LIFT_GRASP = TIP_GRASP_Z - TIP0[2]

GAINS = {  # 이름: (강성, 감쇠, 최대 힘)  직선 N/m, 회전 N·m/rad
    "lift_joint": (48100.0, 971.0, 200.0),
    "arm_l1_joint": (438.0, 58.4, 100.0), "arm_l2_joint": (391.0, 52.1, 100.0),
    "arm_l3_joint": (346.0, 46.2, 100.0), "arm_l4_joint": (305.0, 40.7, 100.0),
    "wrist_yaw_joint": (8.8, 0.704, 20.0), "wrist_pitch_joint": (115.0, 1.99, 20.0),
    "wrist_roll_joint": (2.0, 0.07, 20.0),
    "gripper_finger_left_joint": (16.0, 0.23, 20.0), "gripper_finger_right_joint": (16.0, 0.23, 20.0),
    "wheel_0_joint": (0.0, 20.0, 50.0), "wheel_1_joint": (0.0, 20.0, 50.0), "wheel_2_joint": (0.0, 20.0, 50.0),
}
D2R = math.pi / 180.0

world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0)
world.scene.add_default_ground_plane()
stage = omni.usd.get_context().get_stage()

# ---------------- 1) 로봇 가져오기 (원점, 베이스 고정) ----------------
_, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
cfg.merge_fixed_joints = False
cfg.fix_base = True
cfg.self_collision = False
cfg.make_default_prim = False
cfg.distance_scale = 1.0
cfg.create_physics_scene = False
_, robot_path = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=os.path.abspath(args.urdf),
                                          import_config=cfg, get_articulation_root=True)
top = "/" + robot_path.strip("/").split("/")[0]
print("[로봇] 경로:", robot_path)

joint_prims, link_paths = {}, {}
for prim in stage.Traverse():
    p = str(prim.GetPath())
    if not p.startswith(top):
        continue
    link_paths.setdefault(prim.GetName(), p)
    rev, pri = prim.IsA(UsdPhysics.RevoluteJoint), prim.IsA(UsdPhysics.PrismaticJoint)
    if (rev or pri) and prim.GetName() in GAINS:
        kp, kd, fmax = GAINS[prim.GetName()]
        drv = UsdPhysics.DriveAPI.Apply(prim, "angular" if rev else "linear")
        s = D2R if rev else 1.0
        drv.CreateTypeAttr().Set("force")
        drv.CreateStiffnessAttr().Set(kp * s)
        drv.CreateDampingAttr().Set(kd * s)
        drv.CreateMaxForceAttr().Set(fmax)
        if prim.GetName().startswith(("gripper", "wrist")):
            PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr().Set(0.001)
        joint_prims[prim.GetName()] = prim
print("[게인] 설정한 관절:", len(joint_prims))

def limit_sign(name):
    j = UsdPhysics.RevoluteJoint(joint_prims[name])
    lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
    print(f"[한계] {name}: {lo:.1f} ~ {hi:.1f} 도")
    return 1.0 if abs(hi) >= abs(lo) else -1.0
SIGN_L = limit_sign("gripper_finger_left_joint")
SIGN_R = limit_sign("gripper_finger_right_joint")

# 손가락 미끄럼 방지: 손가락 끝에 높은 마찰 재질
grip_mat = PhysicsMaterial("/World/materials/grip", static_friction=1.5, dynamic_friction=1.2, restitution=0.0)
PhysxSchema.PhysxMaterialAPI.Apply(grip_mat.prim).CreateFrictionCombineModeAttr().Set("max")
def bind_physics_material(path):
    prim = stage.GetPrimAtPath(path)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(grip_mat.prim),
                                                 UsdShade.Tokens.weakerThanDescendants, "physics")
for n in ("gripper_fingertip_left_link", "gripper_fingertip_right_link",
          "gripper_finger_left_link", "gripper_finger_right_link"):
    if n in link_paths:
        bind_physics_material(link_paths[n])

# ---------------- 2) 쏘나타 배치, 문 열기 ----------------
# 에셋의 /sonata 는 자체 회전(rotateX 90)을 갖고 있어서, 바깥에 빈 Xform을 하나 두고 그걸 옮김
car_root = UsdGeom.Xform.Define(stage, "/World/car_root")
car_api = UsdGeom.XformCommonAPI(car_root)
car_api.SetTranslate(Gf.Vec3d(float(CAR_T[0]), float(CAR_T[1]), 0.0))
car_api.SetRotate(Gf.Vec3f(0.0, 0.0, 180.0))
add_reference_to_stage(os.path.abspath(args.car_usd), "/World/car_root/sonata")
CAR = "/World/car_root/sonata"
print(f"[차량] 위치 x={CAR_T[0]:.3f} y={CAR_T[1]:.3f}, 180도 회전 (오른쪽 앞문이 로봇 쪽)")
for door, target in (("door_fl_hinge", 65.0), ("door_rl_hinge", 65.0), ("door_fr_hinge", -65.0), ("door_rr_hinge", -65.0)):
    jp = stage.GetPrimAtPath(CAR + "/joints/" + door)
    if not jp.IsValid():
        print("[경고] 문 관절 없음:", door); continue
    d = UsdPhysics.DriveAPI.Apply(jp, "angular")
    d.CreateStiffnessAttr().Set(1000.0)
    d.CreateDampingAttr().Set(100.0)
    d.CreateMaxForceAttr().Set(1.0e5)
    d.CreateTargetPositionAttr().Set(target)

# ---------------- 3) 칼 ----------------
kx, ky = -KNIFE_CAR[0] + CAR_T[0], -KNIFE_CAR[1] + CAR_T[1]
knife = UsdGeom.Xform.Define(stage, "/World/knife")
UsdGeom.XformCommonAPI(knife).SetTranslate(Gf.Vec3d(float(kx), float(ky), SEAT_Z + HANDLE[2] / 2 + 0.003))
UsdPhysics.RigidBodyAPI.Apply(knife.GetPrim())
UsdPhysics.MassAPI.Apply(knife.GetPrim()).CreateMassAttr(0.20)
def box(path, size, offset, color):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    api = UsdGeom.XformCommonAPI(c)
    api.SetTranslate(Gf.Vec3d(*offset)); api.SetScale(Gf.Vec3f(*size))
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    bind_physics_material(path)
box("/World/knife/handle", HANDLE, (0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
# 칼날은 로봇에서 먼 쪽(+x, 차 안쪽)
box("/World/knife/blade", BLADE, (HANDLE[0] / 2 + BLADE[0] / 2, 0.0, -HANDLE[2] / 2 + BLADE[2] / 2), (0.8, 0.8, 0.85))
print(f"[칼] 손잡이 중심 로봇 기준 x={kx:.3f} y={ky:.3f} (운전석 방석 위)")

# ---------------- 4) 시작 ----------------
robot = world.scene.add(SingleArticulation(prim_path=robot_path, name="stretch"))
# 위치 측정용: 물리 엔진에서 직접 읽도록 강체(RigidPrim)로 등록
def rigid(path, name):
    return world.scene.add(SingleRigidPrim(prim_path=path, name=name))
tipL = rigid(link_paths["gripper_fingertip_left_link"], "tipL")
tipR = rigid(link_paths["gripper_fingertip_right_link"], "tipR")
pivL = rigid(link_paths["gripper_finger_left_link"], "pivL")
pivR = rigid(link_paths["gripper_finger_right_link"], "pivR")
wrist = rigid(link_paths["wrist_roll_link"], "wrist")
knife_x = rigid("/World/knife", "knife")
world.reset()
idx = {n: i for i, n in enumerate(robot.dof_names)}
CTRL = ["lift_joint", "arm_l1_joint", "arm_l2_joint", "arm_l3_joint", "arm_l4_joint",
        "wrist_yaw_joint", "wrist_pitch_joint", "wrist_roll_joint",
        "gripper_finger_left_joint", "gripper_finger_right_joint"]
CIDX = np.array([idx[n] for n in CTRL])

pitch_sign = 1.0
def pose(lift, arm, pitch, grip):
    e = arm / 4.0
    return np.array([lift, e, e, e, e, 0.0, pitch_sign * pitch, 0.0, SIGN_L * grip, SIGN_R * grip])

def hold(target, seconds):
    for _ in range(int(seconds / world.get_physics_dt())):
        robot.apply_action(ArticulationAction(joint_positions=target, joint_indices=CIDX))
        world.step(render=RENDER)

def move(target, seconds):
    start = robot.get_joint_positions()[CIDX].copy()
    n = max(1, int(seconds / world.get_physics_dt()))
    for k in range(n):
        a = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / n)
        robot.apply_action(ArticulationAction(joint_positions=start + a * (target - start), joint_indices=CIDX))
        world.step(render=RENDER)
    hold(target, 0.5)

def tip_mid():
    return (tipL.get_world_pose()[0] + tipR.get_world_pose()[0]) / 2.0

def report(label, planned=None):
    t = tip_mid(); k = knife_x.get_world_pose()[0]
    s = f"   [{label}] 손끝 {np.round(t, 3)}  칼 {np.round(k, 3)}"
    if planned is not None:
        s += f"  계획과 차이 {np.round(t - planned, 3)}"
    print(s)

print("문 여는 중 (3초)")
hold(pose(0.3, 0.0, 0.0, GRIP_OPEN), 3.0)
k0 = knife_x.get_world_pose()[0].copy()
print("[칼] 시작 위치", np.round(k0, 3))

print("1. 리프트를 안전 높이로");          move(pose(LIFT_SAFE, 0.0, 0.0, GRIP_OPEN), 2.0)
print("2. 손목 숙이기");                    move(pose(LIFT_SAFE, 0.0, PITCH, GRIP_OPEN), 1.0)
# 손목 방향 확인: 손끝이 손목보다 낮아야 함. 아니면 가져오기에서 부호가 뒤집힌 것.
if tip_mid()[2] > wrist.get_world_pose()[0][2]:
    pitch_sign = -1.0
    print("   [보정] 손목 숙임 방향이 반대로 들어옴 -> 부호 뒤집음")
    move(pose(LIFT_SAFE, 0.0, PITCH, GRIP_OPEN), 1.0)

print("3. 팔 펴서 칼 위로 (창틀 아래로 통과)")
move(pose(LIFT_SAFE, ARM_GRASP, PITCH, GRIP_OPEN), 3.0)
planned_above = np.array([TIP0[0] + ARM_GRASP, TIP0[1], TIP0[2] + LIFT_SAFE])
report("칼 위", planned_above)

# 보정: 손가락 회전축(열고 닫아도 안 움직이는 점)의 실제 위치로, 닫았을 때 손끝 위치를 추정해 x, z를 맞춤
PIVOT_TO_TIP_CLOSED = np.array([0.1768, 0.0, -0.0748])   # 손목 0.4 rad, 손가락 닫힘 (URDF 계산)
piv = (pivL.get_world_pose()[0] + pivR.get_world_pose()[0]) / 2.0
tip_est = piv + PIVOT_TO_TIP_CLOSED                       # 지금 리프트(LIFT_SAFE)에서 닫았을 때 손끝
kp_now = knife_x.get_world_pose()[0]
target_tip = np.array([kp_now[0], kp_now[1], TIP_GRASP_Z])
err = target_tip - tip_est
arm_fix = float(np.clip(ARM_GRASP + err[0], 0.0, 0.52))
lift_fix = float(np.clip(LIFT_SAFE + err[2], 0.0, LIFT_SAFE))   # 리프트는 내리기만(창틀 때문에 올리지 않음)
print(f"   [보정] 손끝 추정 {np.round(tip_est, 3)}, 목표 {np.round(target_tip, 3)}, 차이 {np.round(err, 3)}")
print(f"   [보정] 팔 {ARM_GRASP:.3f} -> {arm_fix:.3f} m, 잡기 리프트 {LIFT_GRASP:.3f} -> {lift_fix:.3f} m")
if abs(err[1]) > 0.015:
    print(f"   [주의] 좌우 차이 {err[1]*100:.1f} cm. 베이스가 고정이라 좌우는 보정하지 못함")

print("4. 팔 위치 보정");                   move(pose(LIFT_SAFE, arm_fix, PITCH, GRIP_OPEN), 1.0)
print("5. 내려가기");                       move(pose(lift_fix, arm_fix, PITCH, GRIP_OPEN), 1.5)
report("잡기 직전", target_tip)
print("6. 손잡이 잡기");                    move(pose(lift_fix, arm_fix, PITCH, GRIP_CLOSE), 1.5)
hold(pose(lift_fix, arm_fix, PITCH, GRIP_CLOSE), 0.5)
print("7. 들어 올리기");                    move(pose(LIFT_SAFE, arm_fix, PITCH, GRIP_CLOSE), 1.5)
report("들기 후")
print("8. 팔 접어 차 밖으로");              move(pose(LIFT_SAFE, 0.0, PITCH, GRIP_CLOSE), 3.0)
report("차 밖")

k1 = knife_x.get_world_pose()[0]
lifted = k1[2] - k0[2]
moved_out = k0[0] - k1[0]
ok = lifted > 0.03 and moved_out > 0.15
print(f"[결과] 칼 높이 변화 {lifted*100:.1f} cm, 차 밖으로 {moved_out*100:.1f} cm ->", "집기 성공" if ok else "집기 실패")

while app.is_running() and RENDER:
    robot.apply_action(ArticulationAction(joint_positions=pose(LIFT_SAFE, 0.0, PITCH, GRIP_CLOSE), joint_indices=CIDX))
    world.step(render=True)
app.close()
