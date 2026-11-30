# Stretch 4 간단 조작 (set_joint_drives.py 실행 후, 재생 중에 Script Editor에서 사용)
#   set_lift(0.75)      리프트 높이 0~1.2 m
#   set_arm(0.40)       팔 연장 0~0.52 m (4단에 똑같이 나눔)
#   set_wrist(yaw, pitch, roll)  도 단위
#   set_gripper(0~1)    0 열림, 1 닫힘
#
# 그리퍼 주의: URDF에서 오른쪽 손가락 관절은 좌표가 뒤집혀(x축 180도) 있어서,
#   Isaac Sim이 가져올 때 한계값 부호가 반대로 바뀔 수 있습니다(예: 0~28.6도 -> -28.6~0도).
#   그러면 같은 +값을 줬을 때 한쪽은 한계에 막혀 안 움직입니다.
#   그래서 아래 함수는 각 관절의 실제 한계값을 읽어서 방향을 맞춥니다.
# 주의: Isaac Sim에서 직접 검증하지 못했습니다.

import math
import omni.usd
from pxr import UsdPhysics

def _prim(name):
    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        if prim.GetName() == name and (prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint)):
            return prim
    raise RuntimeError(name + " 관절을 찾지 못함")

def _drive(name):
    p = _prim(name)
    return UsdPhysics.DriveAPI.Get(p, "angular" if p.IsA(UsdPhysics.RevoluteJoint) else "linear")

def _limits(name):
    p = _prim(name)
    j = UsdPhysics.RevoluteJoint(p) if p.IsA(UsdPhysics.RevoluteJoint) else UsdPhysics.PrismaticJoint(p)
    return j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()

def set_lift(m):
    _drive("lift_joint").GetTargetPositionAttr().Set(max(0.0, min(1.2, m)))

def set_arm(m):
    each = max(0.0, min(0.52, m)) / 4.0
    for i in range(1, 5):
        _drive(f"arm_l{i}_joint").GetTargetPositionAttr().Set(each)

def set_wrist(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    _drive("wrist_yaw_joint").GetTargetPositionAttr().Set(yaw_deg)
    _drive("wrist_pitch_joint").GetTargetPositionAttr().Set(pitch_deg)
    _drive("wrist_roll_joint").GetTargetPositionAttr().Set(roll_deg)

def set_gripper(close_amount):
    # URDF 기준: 0 rad = 손가락 끝이 맞닿음(닫힘), 0.5 rad = 약 188 mm 벌어짐(열림)
    a = max(0.0, min(1.0, float(close_amount)))
    open_deg = math.degrees(0.5) * (1.0 - a)
    for n in ("gripper_finger_left_joint", "gripper_finger_right_joint"):
        lo, hi = _limits(n)
        sign = 1.0 if abs(hi) >= abs(lo) else -1.0     # 한계가 음수 쪽이면 방향을 뒤집음
        _drive(n).GetTargetPositionAttr().Set(sign * open_deg)
        print(n, "한계", round(lo, 1), "~", round(hi, 1), "도 -> 목표", round(sign * open_deg, 1), "도")

def show_gripper():
    for n in ("gripper_finger_left_joint", "gripper_finger_right_joint"):
        print(n, "한계", _limits(n))

show_gripper()
set_gripper(0.0)   # 열기.  닫기: set_gripper(1.0)
