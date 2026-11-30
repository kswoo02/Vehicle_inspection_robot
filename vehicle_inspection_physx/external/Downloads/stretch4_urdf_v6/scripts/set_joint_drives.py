# Stretch 4 관절 구동 설정 v6 (Isaac Sim 5.x)  - 흐물거림 보정판
#
# 쓰는 법: 로봇을 불러온 뒤 "정지 상태"에서 Run -> Play.  (standalone 에서는 world.reset() 전에 exec)
#
# v5 와 달라진 점
#   v5 는 URDF 관성만으로 강성을 정해서(고유진동수 15~25 rad/s) 팔·손목이 부드럽게 출렁였다.
#   v6 은 "최대 힘에 도달하는 오차"로 강성을 정한다: 팔 5 mm, 손목 0.05 rad 만 벗어나도 최대 힘으로 되돌린다.
#   감쇠는 가장 무거운 경우(짐 2.5 kg, 팔 다 폄)의 관성으로 임계감쇠를 잡아, 짐을 들어도 출렁이지 않는다.
#   최대 힘은 넘어짐 방지 규칙 그대로다(팔 20 N, 리프트 90 N, 손목 5 N·m, 그리퍼 5 N·m).
#   관성이 아주 작은 손목·손가락 관절에는 armature 를 넣고, 솔버 반복 횟수를 올린다.

import math
import omni.usd
from pxr import Usd, UsdPhysics, PhysxSchema

D2R = math.pi / 180.0
# 이름 -> (종류, 강성, 감쇠, 최대 힘, armature)
#   직선: N/m, N·s/m, N      회전: N·m/rad, N·m·s/rad, N·m (아래에서 도 단위로 변환)
RULES = {
    "lift_joint":                 ("position", 48100.0, 1200.0, 90.0, 0.0),    # 처짐 1 mm, 짐 포함 7.4 kg 임계감쇠
    "arm_l1_joint":               ("position", 4000.0,  260.0,  20.0, 0.0),    # 5 mm 오차에서 20 N
    "arm_l2_joint":               ("position", 4000.0,  260.0,  20.0, 0.0),
    "arm_l3_joint":               ("position", 4000.0,  260.0,  20.0, 0.0),
    "arm_l4_joint":               ("position", 4000.0,  260.0,  20.0, 0.0),
    "wrist_yaw_joint":            ("position", 100.0,   8.0,    5.0,  0.01),   # 0.05 rad 오차에서 5 N·m
    "wrist_pitch_joint":          ("position", 115.0,   7.0,    5.0,  0.01),   # 처짐 0.005 rad
    "wrist_roll_joint":           ("position", 100.0,   1.5,    5.0,  0.01),
    "gripper_finger_left_joint":  ("position", 500.0,   10.0,   5.0,  0.005),
    "gripper_finger_right_joint": ("position", 500.0,   10.0,   5.0,  0.005),
    "wheel_0_joint":              ("velocity", 0.0,     20.0,   50.0, 0.0),
    "wheel_1_joint":              ("velocity", 0.0,     20.0,   50.0, 0.0),
    "wheel_2_joint":              ("velocity", 0.0,     20.0,   50.0, 0.0),
}
SOLVER_POS_ITERS, SOLVER_VEL_ITERS = 32, 4

stage = omni.usd.get_context().get_stage()
done, skipped = [], []
for prim in stage.Traverse():
    rev, pri = prim.IsA(UsdPhysics.RevoluteJoint), prim.IsA(UsdPhysics.PrismaticJoint)
    if not (rev or pri):
        continue
    name = prim.GetName()
    if name not in RULES:
        skipped.append(name); continue
    kind, kp, kd, fmax, arm = RULES[name]
    drv = UsdPhysics.DriveAPI.Apply(prim, "angular" if rev else "linear")
    s = D2R if rev else 1.0
    drv.CreateTypeAttr().Set("force")
    drv.CreateStiffnessAttr().Set(kp * s)
    drv.CreateDampingAttr().Set(kd * s)
    drv.CreateMaxForceAttr().Set(fmax)
    if kind == "velocity":
        drv.CreateTargetVelocityAttr().Set(0.0)
    elif not drv.GetTargetPositionAttr().HasAuthoredValue():
        drv.CreateTargetPositionAttr().Set(0.0)
    if arm > 0:
        PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr().Set(arm)
    done.append(name)

# 솔버 반복 횟수: 텔레스코픽 4단처럼 길게 이어진 관절은 기본값(낮음)에서 늘어지듯 보인다
roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
for p in roots:
    api = PhysxSchema.PhysxArticulationAPI.Apply(p)
    api.CreateSolverPositionIterationCountAttr().Set(SOLVER_POS_ITERS)
    api.CreateSolverVelocityIterationCountAttr().Set(SOLVER_VEL_ITERS)

print("구동 설정:", len(done), "개", done)
print("articulation root:", [str(p.GetPath()) for p in roots])
print("건드리지 않은 관절:", skipped)
