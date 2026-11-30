# Stretch 4 옴니휠 주행 시험 (Isaac Sim 5.1, 내장 HolonomicController 사용)
#
# 실행: ~/isaacsim/python.sh scripts/test_omni_drive.py --usd usd/stretch4_sg4_omni.usd --headless
#
# 바닥 위에 로봇을 놓고, 몸체 기준 명령을 차례로 준 뒤 실제 이동량을 잰다.
#   전진 0.2 m/s, 옆(+y) 0.2 m/s, 대각, 제자리 회전 0.5 rad/s  - 각 3초
# 옴니휠이 제대로면: 전진/옆/대각 모두 약 0.6 m, 회전 약 86도, 다른 축 오차는 작아야 한다.
#
# HolonomicController 설정 근거 (컨트롤러 소스 holonomic_controller.py 의 QP 정의를 그대로 풀면)
#   바퀴 3개가 120도 간격이면 최소 노름 해에서 실제 속도 = 명령 / 1.5  -> linear_gain = 1.5
#   회전 제약 행은 sum(r_i^2) * yaw  -> angular_gain = 3 * 0.174^2 = 0.0908
#   max_linear_speed 기본값 1e20 은 내부에서 명령을 1e20 으로 나눠 수치가 무너지므로 실제 값으로 준다.
#   회전 방향 부호는 USD 관절 축 방향에 따라 달라지므로 처음 0.5초 시험으로 맞춘다.

import argparse, math, os
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--usd", default=os.path.join(here, "..", "usd", "stretch4_sg4_omni.usd"))
ap.add_argument("--headless", action="store_true")
ap.add_argument("--secs", type=float, default=3.0)
args = ap.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": args.headless})

import numpy as np
import omni.usd
from pxr import UsdPhysics
from scipy.spatial.transform import Rotation as R
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.wheeled_robots.controllers.holonomic_controller import HolonomicController

DT = 1.0 / 120.0
world = World(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=1.0 / 60.0)
world.scene.add_default_ground_plane()
add_reference_to_stage(os.path.abspath(args.usd), "/World/stretch")
stage = omni.usd.get_context().get_stage()
art_path = next(str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
robot = world.scene.add(SingleArticulation(art_path, name="stretch"))
world.reset()

names = robot.dof_names
WHEELS = ["wheel_0_joint", "wheel_1_joint", "wheel_2_joint"]
widx = np.array([names.index(w) for w in WHEELS])
print("[정보] DOF", len(names), "바퀴 인덱스", widx.tolist(), flush=True)

# URDF 의 바퀴 관절 원점 (base_link 기준). 관절 축 = 관절 프레임 z
URDF_WHEELS = {  # xyz, rpy
    "wheel_0_joint": ((0.150688, 0.087, 0.072), (-math.pi / 2, 0, 2.094395)),
    "wheel_1_joint": ((-0.150688, 0.087, 0.072), (-math.pi / 2, 0, -2.094395)),
    "wheel_2_joint": ((0.0, -0.174, 0.072), (-math.pi / 2, 0, 0.0)),
}
pos = np.array([URDF_WHEELS[w][0] for w in WHEELS])
quats = []
for w in WHEELS:
    q = R.from_euler("xyz", URDF_WHEELS[w][1]).as_quat()      # x y z w
    quats.append([q[3], q[0], q[1], q[2]])                     # w x y z (Isaac 순서)
r_sq = float(np.sum(pos[:, 0] ** 2 + pos[:, 1] ** 2))

def make_ctrl(yaw_sign):
    return HolonomicController(
        name="stretch_omni", wheel_radius=np.array([0.1, 0.1, 0.1]), wheel_positions=pos,
        wheel_orientations=np.array(quats), mecanum_angles=np.array([-90.0, -90.0, -90.0]),
        wheel_axis=np.array([0, 0, 1]), up_axis=np.array([0, 0, 1]),
        max_linear_speed=1.0, max_angular_speed=1.5, max_wheel_speed=15.0,
        linear_gain=1.5, angular_gain=yaw_sign * r_sq)

def base_pose():
    p, q = robot.get_world_pose()
    yaw = R.from_quat([q[1], q[2], q[3], q[0]]).as_euler("xyz")[2]
    return np.array(p), yaw

def run(ctrl, cmd, secs):
    """몸체 기준 [vx, vy, wz] 를 secs 초 동안 주고 몸체 기준 이동량을 돌려준다"""
    p0, y0 = base_pose()
    for _ in range(int(secs / DT)):
        a = ctrl.forward(np.array(cmd, dtype=float))
        v = np.zeros(len(names)); v[widx] = a.joint_velocities
        robot.apply_action(ArticulationAction(joint_velocities=v[widx], joint_indices=widx))
        world.step(render=not args.headless)
    p1, y1 = base_pose()
    d = R.from_euler("z", -y0).apply(p1 - p0)       # 시작 자세 기준으로 회전
    dyaw = math.degrees((y1 - y0 + math.pi) % (2 * math.pi) - math.pi)
    return d, dyaw, p1[2]

def stop(secs=1.0):
    for _ in range(int(secs / DT)):
        robot.apply_action(ArticulationAction(joint_velocities=np.zeros(3), joint_indices=widx))
        world.step(render=not args.headless)

stop(1.5)   # 내려앉기
p, _ = base_pose()
print(f"[정지] 베이스 높이 {p[2]:.4f} m", flush=True)

# 회전 부호 맞추기
_, dy, _ = run(make_ctrl(+1.0), [0, 0, 0.5], 0.5)
yaw_sign = 1.0 if dy > 0 else -1.0
print(f"[보정] 0.5 rad/s 0.5초 -> {dy:+.1f}도  => yaw 부호 {yaw_sign:+.0f}", flush=True)
stop()
ctrl = make_ctrl(yaw_sign)

T = args.secs
tests = [("전진 +x 0.2 m/s", [0.2, 0, 0]), ("옆 +y 0.2 m/s", [0, 0.2, 0]),
         ("대각 0.14/0.14", [0.1414, 0.1414, 0]), ("후진 -x 0.2 m/s", [-0.2, 0, 0]),
         ("회전 +0.5 rad/s", [0, 0, 0.5])]
print(f"\n{'명령':<18}{'기대 dx':>8}{'기대 dy':>8}{'기대 yaw':>9} |{'실제 dx':>8}{'실제 dy':>8}{'실제 yaw':>9}{'높이':>8}")
ok_all = True
for label, cmd in tests:
    d, dyaw, z = run(ctrl, cmd, T)
    ex, ey, eyaw = cmd[0] * T, cmd[1] * T, math.degrees(cmd[2] * T)
    print(f"{label:<18}{ex:8.3f}{ey:8.3f}{eyaw:9.1f} |{d[0]:8.3f}{d[1]:8.3f}{dyaw:9.1f}{z:8.3f}", flush=True)
    lin_err = math.hypot(d[0] - ex, d[1] - ey)
    if lin_err > 0.15 or abs(dyaw - eyaw) > 20:
        ok_all = False
    stop()
print("\n[결과]", "옴니휠 동작 정상" if ok_all else "옴니휠 동작 비정상 (기대값과 차이 큼)", flush=True)
os._exit(0)
