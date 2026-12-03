"""접근 마지막 단계: 캔 기준 재측정 + IK (팔·손목 yaw·리프트) [2026-11-30, 복사본 vehicle_inspection_physx_grip_official 전용]

- 진입점에서 손목 카메라로 캔을 다시 봐서 위치를 고친다 (차 모델이 흔들려도 캔 기준).
- 실제 도착한 base_link 자세에서 checkpoint mission/hazard.py ToolSolver 와 같은 방식으로 다시 푼다:
  리프트 = 높이로, 팔 길이·손목 yaw = 수평 위치로 (Lula FK 수치 미분 뉴턴법, 손목 pitch 0). 잔차 5 mm, 손목 yaw |.| <= 0.10 rad.
  [checkpoint config GRASP.solve_tol 0.005, yaw_hold 0.10] Lula 설명 파일은 checkpoint 사본 (assets/robot/lula), URDF 는 v6 omni (md5 같음).
- 맞추는 점 = 패드 (grasp_center_link + PAD_IN_GRASP, 잡는 위치 0.245).
setup_auto.py 가 같은 전역 공간에 exec 한다 (pose, ROOT, PAD_IN_GRASP, PERC, capture, AUTO, T_).
"""
import math as _rm
import os as _ros
import numpy as _rn

REACH_PRM = dict(
    solve_tol=0.005,      # [checkpoint 선정] 잔차 상한 [m]
    yaw_hold=0.10,        # [checkpoint 확정] 손목 yaw 상한 [rad]
    relocate_max=0.10,    # [선정] 재측정 위치가 처음 추정보다 이보다 멀면 믿지 않음 (다른 물품일 수 있음) [m]
    car_jump_max=0.10,    # [선정] 차 모델 갱신으로 집기 목표가 이보다 크게 바뀌면 그 갱신은 버림 [m]
)
LULA_YAML = SIM + "assets/robot/lula/stretch4_robot_description.yaml"
LULA_URDF = _ros.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6/urdf/stretch4_sg4_omni.urdf")


def _lula():
    k = T_.get("lula")
    if k is None:
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
        k = LulaKinematicsSolver(robot_description_path=LULA_YAML, urdf_path=LULA_URDF)
        T_["lula"] = k
        T_["lula_names"] = list(k.get_joint_names())
    return k


def _lq(lift, arm, wyaw):
    v = {"lift_joint": lift, "wrist_yaw_joint": wyaw, "wrist_pitch_joint": 0.0, "wrist_roll_joint": 0.0,
         **{"arm_l%d_joint" % i: arm / 4 for i in range(1, 5)}}
    _lula()
    return _rn.array([v[n] for n in T_["lula_names"]])


def tool_world(Tb, lift, arm, wyaw):
    """base_link 월드 자세 Tb 에서 관절값 -> 패드 점 (월드)."""
    p, R = _lula().compute_forward_kinematics("grasp_center_link", _lq(lift, arm, wyaw))
    T = _rn.eye(4); T[:3, :3] = _rn.asarray(R); T[:3, 3] = _rn.asarray(p)
    T = Tb @ T
    return T[:3, 3] + T[:3, :3] @ PAD_IN_GRASP


def reach_solve(target, wyaw0=0.0):
    """[ToolSolver 방식] 실제 base_link 자세에서 패드가 target(월드 x, y, z) 에 오는 (리프트, 팔, 손목 yaw)."""
    P = REACH_PRM
    Tb = pose(ROOT + "/base_link")
    target = _rn.asarray(target, float)
    z0 = float(tool_world(Tb, 0.0, 0.0, 0.0)[2])
    lift = float(target[2] - z0)
    x = _rn.array([0.3, wyaw0], float)
    h = 1e-4
    for _ in range(8):
        r = tool_world(Tb, lift, x[0], x[1])[:2] - target[:2]
        J = _rn.column_stack([(tool_world(Tb, lift, x[0] + h, x[1])[:2] - target[:2] - r) / h,
                              (tool_world(Tb, lift, x[0], x[1] + h)[:2] - target[:2] - r) / h])
        x = x - _rn.linalg.solve(J, r)
    res = float(_rn.linalg.norm(tool_world(Tb, lift, x[0], x[1]) - target))
    ok = (0.0 <= lift <= 1.2 and 0.0 <= x[0] <= 0.52 and abs(x[1]) <= P["yaw_hold"] and res <= P["solve_tol"])
    return dict(ok=bool(ok), lift=round(lift, 4), arm=round(float(x[0]), 4), wrist_yaw=round(float(x[1]), 4), residual_mm=round(res * 1000, 2))


def fk_check():
    """시작 확인: 지금 관절값의 Lula FK 패드 점 vs 시뮬레이터 패드 점 차이 [mm]."""
    q = q_named()
    Tb = pose(ROOT + "/base_link")
    p_fk = tool_world(Tb, q["lift_joint"], sum(q["arm_l%d_joint" % i] for i in range(1, 5)), q["wrist_yaw_joint"])
    p_sim = pad_world()[0]
    return round(float(_rn.linalg.norm(p_fk - p_sim)) * 1000, 2)


async def relocate_item(item, item_cls):
    """[접근 1번] 진입점에서 손목 카메라로 같은 클래스 물품을 다시 찾아 중심을 고친다. 지름은 클래스 사전값으로 보정.
    반환 (새 중심 또는 None, 진단)."""
    P = REACH_PRM
    try:
        fr = await capture(("wrist",))
        f = fr["wrist"]
        PERC["item_masks_yolo"](f)
    except Exception as ex:                                   # noqa: BLE001
        return None, dict(why="촬영/검출 실패 %r" % ex)
    from pc1_simulation.navigation import item_policy as IP
    dims = IP.dims(item_cls)
    cam = _rn.asarray(f["T_wc"], float)[:3, 3]
    best = None
    for c, conf, m in PERC["S"].get("yolo_items_dets", []):
        if c != item_cls:
            continue
        geo = PERC["item_geometry"]({c: [m]}, f)
        if c not in geo:
            continue
        g = geo[c]
        ctr = _rn.asarray(g["center"], float)
        if dims:                                              # 추정 반지름 대신 사전 반지름: 시선 방향으로 (r_class - r_est) 만큼 옮김
            v = ctr - cam[:2]
            v = v / max(float(_rn.linalg.norm(v)), 1e-6)
            ctr = ctr + v * (dims[0] / 2 - g["radius"])
        d = float(_rn.linalg.norm(ctr - _rn.asarray(item["center"], float)))
        if best is None or d < best[1]:
            best = (ctr, d, conf)
    if best is None:
        return None, dict(why="손목 카메라에서 %s 못 찾음" % item_cls)
    if best[1] > P["relocate_max"]:
        return None, dict(why="재측정 위치가 %.3f m 떨어짐 (다른 물품일 수 있음)" % best[1])
    return best[0], dict(moved_m=round(best[1], 4), conf=round(float(best[2]), 3))
