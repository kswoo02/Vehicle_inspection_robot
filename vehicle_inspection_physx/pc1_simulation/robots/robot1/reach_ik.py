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


def _lq(lift, arm, wyaw, pitch=0.0, roll=0.0):
    # [2026-12-03 사용자] pitch·roll 인자 추가 (기운·누운 물체). 기본값 0 -> 이전과 같음
    v = {"lift_joint": lift, "wrist_yaw_joint": wyaw, "wrist_pitch_joint": pitch, "wrist_roll_joint": roll,
         **{"arm_l%d_joint" % i: arm / 4 for i in range(1, 5)}}
    _lula()
    return _rn.array([v[n] for n in T_["lula_names"]])


def tool_world(Tb, lift, arm, wyaw, pitch=0.0, roll=0.0):
    """base_link 월드 자세 Tb 에서 관절값 -> 패드 점 (월드). [2026-12-03] pitch·roll 기본 0 (이전과 같음)."""
    p, R = _lula().compute_forward_kinematics("grasp_center_link", _lq(lift, arm, wyaw, pitch, roll))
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


def solve_wrist_at(tool, bh, target, iters=8):
    """[2026-12-04 근본 해법 1구간] 손목 고정 IK 의 계산부 (FK 를 바꿔 끼움). tool(lift, arm) -> 패드 점 (월드), bh = 팔이 뻗는 수평 방향.
    reach_solve_wrist (실행, Lula FK) 와 계획기(collision_model FK) 가 같은 반복을 씀. 반환 (lift, arm, err)."""
    target = _rn.asarray(target, float)
    lift, arm = 0.5, 0.3
    for _ in range(iters):
        pt = tool(lift, arm)
        lift += float(target[2] - pt[2])
        pt = tool(lift, arm)
        arm += float((target - pt) @ bh)
    return lift, arm, target - tool(lift, arm)


def tilt_approach(tool, bh, tgt, finger_dir, radius, n=8, d_extra=0.07, item=None, d0=None):
    """[2026-12-04 사용자 "근본적인 해법 ... 이렇게 가자"] 위에서·비스듬히(그리고 Fetch 후보 전부) 잡는 진입 규칙을 한 곳에서:
    진입점 = 잡는 점 - (반지름 + d_extra) x 손가락 방향, 진입점 -> 잡는 점 직선을 n 단계 IK.
    실행기(GraspTask.reach_tilt)와 계획기(_coll_pick 경유점)가 같이 부름 -> 계획이 검사하는 동작 = 실행 동작 (P3).
    반환 dict(pre_xyz, pre=(lift, arm), line=[(lift, arm) x n] (마지막 = 잡는 점), d0)."""
    tgt = _rn.asarray(tgt, float); fd = _rn.asarray(finger_dir, float)
    # [2026-12-05 사용자 "다양한 각도에서도 제대로 동작"] 진입점 거리 = 잡는 점에서 손가락 반대쪽으로 잰 물품 끝까지 + d_extra.
    #   물품 원통(가운데 c, 축 a, 길이 L(뚜껑·노즐 포함), 반지름 r)의 u = -손가락 방향 쪽 끝 = (c - 잡는 점)·u + L/2 |a·u| + r sqrt(1 - (a·u)^2).
    #   옆 잡기(u 수평, 축에 수직, 잡는 점 = 가운데): = r -> 이전과 같음. 위에서 잡기: 잡는 점 ~ 노즐 끝 + 7 cm (손가락이 캔 위에서 내려옴).
    #   d0 를 주면 그대로 (실행기는 계획이 정한 값을 따름: 계획 = 실행).
    #   [이전] d0 = 반지름 + d_extra (위에서 잡기면 진입점이 캔 높이 안 -> 뻗다가 노즐을 침, 뒷문 6번 강제 실행 2026-12-04)
    if d0 is None:
        if item is not None:
            c_, a_, L_, r_ = item
            u = -fd / max(float(_rn.linalg.norm(fd)), 1e-9); a_ = _rn.asarray(a_, float); a_ = a_ / max(float(_rn.linalg.norm(a_)), 1e-9)
            au = abs(float(a_ @ u))
            ext = float((_rn.asarray(c_, float) - tgt) @ u) + 0.5 * float(L_) * au + float(r_) * (max(0.0, 1.0 - au * au)) ** 0.5
            d0 = max(ext, float(radius)) + float(d_extra)
        else:
            d0 = float(radius) + float(d_extra)
    d0 = float(d0)
    pre = tgt - d0 * fd
    l0, a0, _ = solve_wrist_at(tool, bh, pre)
    line = []
    for t in _rn.linspace(0.0, 1.0, n + 1)[1:]:
        l_, a_, _ = solve_wrist_at(tool, bh, pre + (tgt - pre) * t)
        line.append((float(l_), float(a_)))
    return dict(pre_xyz=pre, pre=(float(l0), float(a0)), line=line, d0=d0)


def reach_solve_wrist(target, wrist):
    """[2026-12-03 사용자] 손목 (yaw, pitch, roll) 을 고정하고 리프트·팔 길이로 패드를 target 의 높이·팔 방향에 맞춘다.
    옆으로 남는 오차는 돌려준다 (베이스로 메움: align 이 영역 안에서 옮김). reach_solve 의 손목 고정형.
    반환 dict(ok, lift, arm, err (월드 target - 패드), residual_mm)."""
    Tb = pose(ROOT + "/base_link")
    target = _rn.asarray(target, float)
    bh = Tb[:3, 0].copy(); bh[2] = 0.0; bh /= max(float(_rn.linalg.norm(bh)), 1e-9)
    # [2026-12-04] 반복 계산은 solve_wrist_at 하나로 (계획기와 같은 함수). [이전] 같은 8 회 반복을 여기서 직접
    lift, arm, e = solve_wrist_at(lambda l_, a_: tool_world(Tb, l_, a_, *wrist), bh, target)
    ok = 0.0 <= lift <= 1.2 and 0.0 <= arm <= 0.52
    return dict(ok=bool(ok), lift=round(float(lift), 4), arm=round(float(arm), 4), err=e, residual_mm=round(float(_rn.linalg.norm(e)) * 1000, 2))
