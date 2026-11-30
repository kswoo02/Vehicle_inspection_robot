# Stretch 4: 차량 안(좌석 위) 물건 집기 - Isaac Sim 5.x standalone 예제
#
# 실행:  ~/isaacsim/python.sh pick_in_car_standalone.py
#        ~/isaacsim/python.sh pick_in_car_standalone.py --car_usd /경로/sedan.usd --car_pos 1.2 0 0 --obj 0.75 -0.10 0.50
#   --urdf   : stretch4_sg4.urdf 경로 (기본: 이 파일 기준 ../urdf/stretch4_sg4.urdf)
#   --car_usd: 팀 차량 USD (없으면 좌석·문턱·지붕만 있는 간이 차량 모형을 만듦)
#   --obj    : 물건(부탄가스 캔 크기 원기둥)을 놓을 바닥 중심 좌표 x y z [m] (z = 놓이는 면 높이)
#   --headless
#
# 동작 순서
#   1) URDF 가져오기 (베이스 고정, 자기 충돌 끔)  2) 관절 게인 설정  3) 차량·물건 배치
#   4) 로봇을 물건 앞에 둠 (팔을 0.35 m 펴면 닿는 자리)
#   5) 리프트 올림 -> 손목을 아래로 -> 팔 폄 -> 그리퍼 열고 내려감 -> 닫기 -> 들어 올림 -> 팔 접음
#   6) 물건이 5 cm 이상 들렸는지 출력
#
# 가정과 한계
#   - 베이스는 바닥에 고정합니다. 전방향 바퀴 롤러가 URDF에 없어 바퀴로는 옆걸음이 안 되기 때문입니다.
#   - 물건 위치는 알고 있다고 가정합니다(카메라 검출 결과가 들어갈 자리). 위에서 내려 잡습니다.
#   - 로봇 좌표: 팔은 +x로 늘어나고, 그리퍼 중심은 베이스 중심에서 y = -0.0874 m 옆에 있습니다(URDF 계산).
#   - Isaac Sim에서 직접 돌려 검증하지 못했습니다. API 이름은 Isaac Sim 5.x 기준입니다.

import argparse, math, os, sys

parser = argparse.ArgumentParser()
here = os.path.dirname(os.path.abspath(__file__))
parser.add_argument("--urdf", default=os.path.join(here, "..", "urdf", "stretch4_sg4.urdf"))
parser.add_argument("--car_usd", default="")
parser.add_argument("--car_pos", type=float, nargs=3, default=[0.0, 0.0, 0.0])
parser.add_argument("--obj", type=float, nargs=3, default=[0.80, 0.0, 0.50])
parser.add_argument("--headless", action="store_true")
args = parser.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": args.headless})

import numpy as np
import omni.kit.commands
import omni.usd
from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf
from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.asset.importer.urdf")
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicCylinder
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.stage import add_reference_to_stage

# ---------------- URDF로 계산한 로봇 치수 ----------------
GRASP_Y = -0.0874      # 그리퍼 중심의 베이스 기준 y
TIP_X0 = 0.1709        # 손목을 아래로(pitch +90도) 했을 때, 팔 0 m에서 손끝 x
TIP_Z0 = -0.1114       # 같은 자세, 리프트 0 m에서 손끝 z
PITCH_DOWN = math.pi / 2
ARM_USE = 0.35         # 물건 위에서 팔을 얼마나 펼지 [m] (0~0.52)
GRIP_OPEN = 0.5        # 손가락 관절 각 [rad] : 0 = 닫힘, 0.5 = 약 188 mm 열림

# 관절 게인 (README "게인 계산" 참고). 손가락은 캔을 들 만큼 쥐는 힘(약 15 N)을 기준으로 올림.
GAINS = {  # name: (강성, 감쇠, 최대 힘)   직선 N/m, 회전 N·m/rad
    "lift_joint": (48100.0, 971.0, 200.0),
    "arm_l1_joint": (438.0, 58.4, 100.0), "arm_l2_joint": (391.0, 52.1, 100.0),
    "arm_l3_joint": (346.0, 46.2, 100.0), "arm_l4_joint": (305.0, 40.7, 100.0),
    "wrist_yaw_joint": (8.8, 0.704, 20.0), "wrist_pitch_joint": (115.0, 1.99, 20.0),
    "wrist_roll_joint": (0.481, 0.0319, 20.0),
    "gripper_finger_left_joint": (16.0, 0.23, 20.0), "gripper_finger_right_joint": (16.0, 0.23, 20.0),
    "wheel_0_joint": (0.0, 20.0, 50.0), "wheel_1_joint": (0.0, 20.0, 50.0), "wheel_2_joint": (0.0, 20.0, 50.0),
}

world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0)
world.scene.add_default_ground_plane()
stage = omni.usd.get_context().get_stage()

# ---------------- 1) URDF 가져오기 ----------------
_, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
cfg.merge_fixed_joints = False
cfg.fix_base = True
cfg.self_collision = False
cfg.make_default_prim = False
cfg.distance_scale = 1.0
cfg.create_physics_scene = False
ok, robot_path = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=os.path.abspath(args.urdf),
                                           import_config=cfg, get_articulation_root=True)
print("[가져오기] 로봇 경로:", robot_path)
top_path = "/" + robot_path.strip("/").split("/")[0]

# ---------------- 2) 관절 게인 ----------------
D2R = math.pi / 180.0
joint_prims = {}
for prim in stage.Traverse():
    if not str(prim.GetPath()).startswith(top_path):
        continue
    rev, pri = prim.IsA(UsdPhysics.RevoluteJoint), prim.IsA(UsdPhysics.PrismaticJoint)
    if not (rev or pri) or prim.GetName() not in GAINS:
        continue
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

def finger_sign(name):
    # 오른쪽 손가락은 URDF 좌표가 뒤집혀 있어 가져올 때 한계 부호가 바뀔 수 있음 -> 실제 한계로 방향 결정
    j = UsdPhysics.RevoluteJoint(joint_prims[name])
    lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
    print(f"[그리퍼] {name} 한계 {lo:.1f} ~ {hi:.1f} 도")
    return 1.0 if abs(hi) >= abs(lo) else -1.0
SIGN_L = finger_sign("gripper_finger_left_joint")
SIGN_R = finger_sign("gripper_finger_right_joint")

# ---------------- 3) 차량과 물건 ----------------
ox, oy, oz = args.obj
CAN_R, CAN_H = 0.034, 0.20            # 부탄가스 캔 크기
if args.car_usd:
    add_reference_to_stage(os.path.abspath(args.car_usd), "/World/car")
    UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/car")).SetTranslate(Gf.Vec3d(*args.car_pos))
    print("[차량] 팀 차량 USD 사용:", args.car_usd)
else:
    # 간이 모형: 문이 열린 쪽에서 본 앞좌석. 문턱(차 옆면)은 물건보다 0.30 m 앞.
    side_x = ox - 0.30
    FixedCuboid("/World/car/sill", position=np.array([side_x + 0.08, oy, 0.20]), scale=np.array([0.16, 0.9, 0.40]), color=np.array([0.3, 0.3, 0.35]))
    FixedCuboid("/World/car/seat", position=np.array([ox + 0.05, oy, (oz - 0.10) / 2 + 0.05]), scale=np.array([0.55, 0.55, oz - 0.10 + 0.10]), color=np.array([0.2, 0.2, 0.25]))
    FixedCuboid("/World/car/roof", position=np.array([ox + 0.20, oy, 1.30]), scale=np.array([1.0, 1.2, 0.05]), color=np.array([0.6, 0.6, 0.65]))
    FixedCuboid("/World/car/back", position=np.array([ox + 0.40, oy, 0.85]), scale=np.array([0.10, 0.55, 0.70]), color=np.array([0.2, 0.2, 0.25]))
    print("[차량] 간이 차량 모형 사용 (좌석 윗면 높이 %.2f m)" % oz)
grip_mat = PhysicsMaterial("/World/materials/grip", static_friction=1.2, dynamic_friction=1.0, restitution=0.0)
can = world.scene.add(DynamicCylinder("/World/can", position=np.array([ox, oy, oz + CAN_H / 2 + 0.002]),
                                      radius=CAN_R, height=CAN_H, mass=0.3, color=np.array([0.9, 0.2, 0.1]),
                                      physics_material=grip_mat))
PhysxSchema.PhysxMaterialAPI.Apply(stage.GetPrimAtPath("/World/materials/grip")).CreateFrictionCombineModeAttr().Set("max")

# ---------------- 4) 로봇 위치 ----------------
base_x = ox - TIP_X0 - ARM_USE
base_y = oy - GRASP_Y
UsdGeom.XformCommonAPI(stage.GetPrimAtPath(top_path)).SetTranslate(Gf.Vec3d(base_x, base_y, 0.0))
print(f"[로봇] 베이스 위치 x={base_x:.3f} y={base_y:.3f} (팔 {ARM_USE} m 펴면 물건 위)")

robot = world.scene.add(SingleArticulation(prim_path=robot_path, name="stretch"))
world.reset()
names = list(robot.dof_names)
idx = {n: i for i, n in enumerate(names)}
print("[관절]", names)

CTRL = ["lift_joint", "arm_l1_joint", "arm_l2_joint", "arm_l3_joint", "arm_l4_joint",
        "wrist_yaw_joint", "wrist_pitch_joint", "wrist_roll_joint",
        "gripper_finger_left_joint", "gripper_finger_right_joint"]
CIDX = np.array([idx[n] for n in CTRL])

def pose(lift, arm, pitch, grip):
    e = arm / 4.0
    return np.array([lift, e, e, e, e, 0.0, pitch, 0.0, SIGN_L * grip, SIGN_R * grip])

def move(target, seconds):
    start = robot.get_joint_positions()[CIDX].copy()
    steps = max(1, int(seconds / world.get_physics_dt()))
    for k in range(steps):
        a = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / steps)      # 부드러운 시작·정지
        robot.apply_action(ArticulationAction(joint_positions=start + a * (target - start), joint_indices=CIDX))
        world.step(render=not args.headless)
    for _ in range(int(0.5 / world.get_physics_dt())):            # 자리 잡을 시간
        robot.apply_action(ArticulationAction(joint_positions=target, joint_indices=CIDX))
        world.step(render=not args.headless)

# 리프트 값 계산: 손끝 높이 = TIP_Z0 + lift
grasp_tip_z = oz + CAN_H - 0.07           # 캔 윗면에서 7 cm 아래를 잡음
lift_grasp = grasp_tip_z - TIP_Z0
lift_above = lift_grasp + 0.12            # 캔 위 12 cm에서 접근
lift_carry = lift_grasp + 0.20
for name, v in (("접근", lift_above), ("잡기", lift_grasp)):
    if not 0.0 <= v <= 1.2:
        print(f"[경고] {name} 리프트 값 {v:.3f} m 가 범위(0~1.2)를 벗어남"); 
print(f"[계획] 리프트 접근 {lift_above:.3f} / 잡기 {lift_grasp:.3f} / 운반 {lift_carry:.3f} m, 팔 {ARM_USE} m")

for _ in range(60):
    world.step(render=not args.headless)
z0 = can.get_world_pose()[0][2]

print("1. 리프트 올리기 (팔 접은 채)");        move(pose(lift_carry, 0.0, 0.0, GRIP_OPEN), 2.0)
print("2. 손목을 아래로");                       move(pose(lift_carry, 0.0, PITCH_DOWN, GRIP_OPEN), 1.0)
print("3. 팔 펴서 물건 위로");                   move(pose(lift_above, ARM_USE, PITCH_DOWN, GRIP_OPEN), 2.5)
print("4. 내려가기");                            move(pose(lift_grasp, ARM_USE, PITCH_DOWN, GRIP_OPEN), 1.5)
print("5. 그리퍼 닫기");                         move(pose(lift_grasp, ARM_USE, PITCH_DOWN, 0.0), 1.5)
print("6. 들어 올리기");                         move(pose(lift_carry, ARM_USE, PITCH_DOWN, 0.0), 2.0)
print("7. 팔 접어서 차 밖으로");                 move(pose(lift_carry, 0.0, PITCH_DOWN, 0.0), 2.5)

z1 = can.get_world_pose()[0][2]
print(f"[결과] 물건 높이 {z0:.3f} -> {z1:.3f} m :", "집기 성공" if z1 - z0 > 0.05 else "집기 실패")

while app.is_running() and not args.headless:
    robot.apply_action(ArticulationAction(joint_positions=pose(lift_carry, 0.0, PITCH_DOWN, 0.0), joint_indices=CIDX))
    world.step(render=True)
app.close()
