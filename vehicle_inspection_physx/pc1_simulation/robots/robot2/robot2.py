"""로봇 2 (Lynx + 바구니) 주행: 4륜 스키드 스티어를 바퀴 속도로 제어 (Isaac Sim 5.1, MCP execute_script 로 exec).

goto(x, y): 목표를 향해 제자리 회전 -> 직진(방향 보정) -> 도착 시 정지. car.py 와 같은 방식.
follow(get_target, ...): 목표점을 매 스텝 갱신하는 추종(다음 단계에서 사용).
"""
import builtins
import math

import numpy as np
from omni.physx import get_physx_interface
from scipy.spatial.transform import Rotation as Rot

L_ROOT = "/Pkg/lynx"
L_ART = "/Pkg/lynx/base_link"
WHEEL_R = 0.1348
TRACK = 0.456
LEFT = ["fl_wheel_joint", "rl_wheel_joint"]
RIGHT = ["fr_wheel_joint", "rr_wheel_joint"]

R2 = builtins.__dict__.setdefault("ROBOT2", {})


def art2():
    from isaacsim.core.prims import SingleArticulation
    a = R2.get("art")
    ok = False
    if a is not None:
        try:
            ok = a.is_valid() and a.dof_names is not None
        except Exception:
            ok = False
    if not ok:
        a = SingleArticulation(L_ART)
        a.initialize()
        R2["art"] = a
    return a


def pose2d():
    t = get_physx_interface().get_rigidbody_transformation(L_ROOT + "/base_link")
    Rm = Rot.from_quat(t["rotation"]).as_matrix()
    return t["position"][0], t["position"][1], math.atan2(Rm[1, 0], Rm[0, 0])


def wheels(v, w):
    """차체 속도 v (m/s), 회전 w (rad/s) -> 좌우 바퀴 각속도."""
    from isaacsim.core.utils.types import ArticulationAction
    a = art2()
    wl = (v - w * TRACK / 2) / WHEEL_R * R2.get("sign", 1.0)
    wr = (v + w * TRACK / 2) / WHEEL_R * R2.get("sign", 1.0)
    idx = [a.dof_names.index(n) for n in LEFT + RIGHT]
    a.apply_action(ArticulationAction(joint_velocities=np.array([wl, wl, wr, wr]), joint_indices=np.array(idx)))


def wheel_sample():
    """Read the four Lynx wheel encoder angles."""
    a = art2()
    indices = np.array([a.dof_names.index(name) for name in LEFT + RIGHT])
    return a.get_joint_positions(joint_indices=indices)


def wheels_still():
    a = art2()
    indices = np.array([a.dof_names.index(name) for name in LEFT + RIGHT])
    return bool(np.all(np.abs(a.get_joint_velocities(joint_indices=indices)) * WHEEL_R < 0.01))


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _step(dt):
    g = R2.get("goal")
    if not g:
        return
    x, y, th = pose2d()
    if "target_fn" in g:
        g["xy"] = g["target_fn"]()
        if g["xy"] is None:              # 목표 없음 = 정지
            wheels(0, 0)
            return
    gx, gy = g["xy"]
    dx, dy = gx - x, gy - y
    dist = math.hypot(dx, dy)
    if dist < g["tol"]:
        wheels(0, 0)
        if "target_fn" not in g:
            R2["goal"] = None
            R2["done"] = True
        return
    err = _wrap(math.atan2(dy, dx) - th)
    if g["turning"] and abs(err) < math.radians(5):
        g["turning"] = False
    elif not g["turning"] and abs(err) > math.radians(25):
        g["turning"] = True
    if g["turning"]:
        wheels(0.0, max(-g["wmax"], min(g["wmax"], 2.0 * err)))
    else:
        v = min(g["vmax"], 0.8 * dist) * max(0.0, math.cos(err))
        g["v"] = min(v, g.get("v", 0.0) + g["amax"] * dt)        # 가속 제한
        wheels(g["v"], 2.0 * err)


def ensure2():
    if R2.get("sub") is None:
        R2["sub"] = get_physx_interface().subscribe_physics_step_events(_step)


def goto(x, y, tol=0.03, vmax=0.4, wmax=0.8, amax=0.5):
    ensure2()
    R2["goal"] = dict(xy=(x, y), tol=tol, vmax=vmax, wmax=wmax, amax=amax, turning=True, v=0.0)
    R2["done"] = False


def stop():
    R2["goal"] = None
    wheels(0, 0)
