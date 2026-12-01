"""[2026-12-01, bench 복사본] 눕힌 길쭉한 물체(도검류) 잡기 - 시험대에서 검증한 방식을 미션에 넣음.

시험대 결과 (대검, 4.5 N·m, 마찰 0.85): 들기 5/5, 운반 6/6.
  1. 베이스가 멈춘 뒤 IK (wait_base_still)          - straight() 도착 뒤에도 베이스가 13 mm·1.7° 더 움직임
  2. 손목 45° (pitch 0.785), 직선 접근을 16 단계로 나눔 - joints() 는 리프트 먼저·팔 나중으로 움직여 비스듬한 접근이 꺾임
  3. 잡는 점 = 가장 넓은 곳(가드)에서 손잡이 쪽으로 (두께 절반 + 컵 반지름 + 3 mm) - 컵이 가드와 겹치지 않는 가장 가까운 곳
물품 이름은 쓰지 않는다: 측정 점군에서 긴 축, 가장 넓은 곳, 받침면, 손잡이 쪽(로봇에 가까운 끝, 사용자 규칙: 손잡이는 늘 문 쪽)을 잰다.
setup_auto.py 가 같은 전역 공간에 exec 한다 (item_measure.py 다음).
"""
import math as _tm
import numpy as _tn

TOP_PRM = dict(
    pitch=0.785,          # [시험대] 손목 45°
    line_steps=16,        # [시험대] 접근 직선 단계 수 (단계마다 리프트 변화 < lift_tol 5 mm)
    app_back=0.06,        # [시험대] 접근 시작: 접근 방향으로 6 cm 뒤
    app_up=0.02,          # [시험대] 접근 시작: 2 cm 위
    low_clear=0.002,      # [시험대] 컵 가장자리 ~ 받침면 여유 [m]
    guard_gap=0.003,      # [시험대] 컵 가장자리 ~ 가드 여유 [m]
    pre_extra=0.008,      # [시험대] 미리 벌림 = 쥘 폭 + 이 값
    arm_target=0.45,      # [미션] 팔 길이 목표 (시험대 0.40: 차 옆에서는 베이스가 차에 더 붙지 못해 길게)
    arm_lo=0.03, arm_hi=0.50, yaw_max=0.35,
    lift_up=0.10,         # [시험대] 잡은 뒤 들기 [m]
    carry_ext=0.05,       # [시험대] 운반 팔 길이 (0 이면 손잡이 끝이 몸통 쪽으로)
    bin_w=0.005,          # 긴 축 방향 폭 측정 간격 [m]
    seg_above=0.003,      # 받침면 위 이 높이부터 물체 점
)


def _lq_p(lift, arm, wyaw, pitch, roll=0.0):
    v = {"lift_joint": lift, "wrist_yaw_joint": wyaw, "wrist_pitch_joint": pitch, "wrist_roll_joint": roll,
         **{"arm_l%d_joint" % i: arm / 4 for i in range(1, 5)}}
    _lula()
    return _tn.array([v[n] for n in T_["lula_names"]])


def _tool_p(Tb, lift, arm, wyaw, pitch, roll=0.0):
    p, R = _lula().compute_forward_kinematics("grasp_center_link", _lq_p(lift, arm, wyaw, pitch, roll))
    T = _tn.eye(4); T[:3, :3] = _tn.asarray(R); T[:3, 3] = _tn.asarray(p)
    T = Tb @ T
    return T[:3, 3] + T[:3, :3] @ PAD_IN_GRASP, T[:3, :3]


def solve_top(target, pitch):
    """손목 pitch 고정, 리프트·팔·손목 yaw 로 공구점(grasp_center + PAD_IN_GRASP)을 target 에."""
    Tb = pose(ROOT + "/base_link")
    x = _tn.array([0.35, 0.0]); lift = 0.5
    for _ in range(3):
        lift = lift + (target[2] - _tool_p(Tb, lift, x[0], x[1], pitch)[0][2])
        for _ in range(8):
            r = _tool_p(Tb, lift, x[0], x[1], pitch)[0][:2] - target[:2]
            h = 1e-4
            J = _tn.column_stack([(_tool_p(Tb, lift, x[0] + h, x[1], pitch)[0][:2] - target[:2] - r) / h,
                                  (_tool_p(Tb, lift, x[0], x[1] + h, pitch)[0][:2] - target[:2] - r) / h])
            x = x - _tn.linalg.solve(J, r)
    p, R = _tool_p(Tb, lift, x[0], x[1], pitch)
    return dict(lift=float(lift), arm=float(x[0]), yaw=float(x[1]), res_mm=round(float(_tn.linalg.norm(p - target)) * 1000, 2))


def _grasp_R(pitch):
    Tb = pose(ROOT + "/base_link")
    _, Rg = _lula().compute_forward_kinematics("grasp_center_link", _lq_p(0.5, 0.3, 0.0, pitch))
    return Tb[:3, :3] @ _tn.asarray(Rg)


def _grasp_R_yaw(pitch, wyaw):
    Tb = pose(ROOT + "/base_link")
    _, Rg = _lula().compute_forward_kinematics("grasp_center_link", _lq_p(0.5, 0.3, wyaw, pitch))
    return Tb[:3, :3] @ _tn.asarray(Rg)


def solve_top_yaw(target, pitch, wyaw):
    """[2026-12-01] 손목 yaw 고정 (칼 방향에 맞춤): 리프트 = 높이, 팔 = 베이스 앞 방향. 남는 옆 오차는 베이스로 메움.
    반환 dict(lift, arm, lat (베이스 옆 방향 남은 오차 [m], + 는 베이스 왼쪽), res_mm)."""
    Tb = pose(ROOT + "/base_link")
    bh = Tb[:2, 0] / max(float(_tn.linalg.norm(Tb[:2, 0])), 1e-9); bs = _tn.array([-bh[1], bh[0]])
    lift, arm = 0.5, 0.35
    for _ in range(6):
        pt = _tool_p(Tb, lift, arm, wyaw, pitch)[0]
        lift += float(target[2] - pt[2])
        pt = _tool_p(Tb, lift, arm, wyaw, pitch)[0]
        arm += float((target[:2] - pt[:2]) @ bh)
    pt = _tool_p(Tb, lift, arm, wyaw, pitch)[0]
    e = target - pt
    return dict(lift=float(lift), arm=float(arm), yaw=float(wyaw), lat=float(e[:2] @ bs), res_mm=round(float(_tn.linalg.norm(e)) * 1000, 2))


def _cups_now():
    return [pose(ROOT + "/gripper_fingertip_%s_link" % sd)[:3, :3] @ T_["pad_local"][sd] + pose(ROOT + "/gripper_fingertip_%s_link" % sd)[:3, 3]
            for sd in ("left", "right")]


def measure_lying(P, base_xy):
    """눕힌 물체 점군 -> 긴 축, 받침면, 가장 넓은 곳(가드), 잡는 점. 반환 dict 또는 None (이유 why)."""
    R = TOP_PRM
    P = _tn.asarray(P, float)
    if len(P) < 30:
        return dict(why="점 부족 %d" % len(P))
    zs = _tn.percentile(P[:, 2], 3)                                    # 받침면 (가장 낮은 점들)
    hist, edges = _tn.histogram(P[:, 2], bins=_tn.arange(P[:, 2].min(), P[:, 2].max() + 0.004, 0.002))
    zs = float(min(zs, edges[int(_tn.argmax(hist))] + 0.001)) if len(hist) else float(zs)
    Q = P[P[:, 2] > zs + R["seg_above"]]
    if len(Q) < 20:
        return dict(why="받침면 위 점 부족 %d" % len(Q))
    c0 = Q[:, :2].mean(0)
    w_, V = _tn.linalg.eigh(_tn.cov((Q[:, :2] - c0).T))
    ax = V[:, 1]
    if float((c0 - _tn.asarray(base_xy, float)) @ ax) < 0:              # 긴 축 방향: 로봇에서 멀어지는 쪽 (+)
        ax = -ax
    lat = _tn.array([-ax[1], ax[0]])
    s = (Q[:, :2] - c0) @ ax; t = (Q[:, :2] - c0) @ lat
    bins = _tn.arange(s.min(), s.max() + R["bin_w"], R["bin_w"])
    W = []
    for b in bins:
        m = (s >= b) & (s < b + R["bin_w"])
        W.append(float(_tn.percentile(t[m], 97) - _tn.percentile(t[m], 3)) if m.sum() >= 3 else _tn.nan)
    W = _tn.asarray(W)
    if _tn.isfinite(W).sum() < 5:
        return dict(why="폭 측정 부족")
    ig = int(_tn.nanargmax(W))
    wmax = float(W[ig])
    wide = _tn.where(_tn.isfinite(W) & (W > 0.7 * wmax))[0]
    near = [i for i in wide if abs(i - ig) <= 3]
    s_guard_near = float(bins[min(near)])                               # 가장 넓은 곳의 손잡이(로봇) 쪽 가장자리
    s_grasp = s_guard_near - GRASP_PHYS_TOP["cup_r"] - R["guard_gap"]
    m = _tn.abs(s - s_grasp) < 0.010
    if m.sum() < 3:
        return dict(why="잡는 곳 점 부족")
    w_grip = float(_tn.percentile(t[m], 97) - _tn.percentile(t[m], 3))
    z_top = float(_tn.percentile(Q[m, 2], 90))
    t_mid = float((_tn.percentile(t[m], 97) + _tn.percentile(t[m], 3)) / 2)
    xy = c0 + ax * s_grasp + lat * t_mid
    return dict(axis=ax, support_z=zs, guard_w=wmax, grip_w=w_grip, center_z=(zs + z_top) / 2, top_z=z_top,
                point=_tn.r_[xy, (zs + z_top) / 2], s_guard=s_guard_near, s_grasp=s_grasp, n=int(len(Q)),
                s_min=float(_tn.percentile(s, 1)), s_max=float(_tn.percentile(s, 99)))


GRASP_PHYS_TOP = dict(cup_r=0.0179)   # [공식 메시] 흡착컵 반지름


async def grasp_lying(item, item_cls, plan, me, px, py, yaw, bx, by):
    """눕힌 물체 잡기 (손목 45°, 직선 접근). 성공하면 AUTO['held'] 를 채우고 팔을 운반 자세로. 반환 (성공, 이유)."""
    K = AUTO["kin"]; Rp = TOP_PRM
    base0 = base_pose2d()
    ml = measure_lying(me["P"], base0[:2]) if me is not None and me.get("P") is not None else dict(why="측정 없음")
    log("눕힌 물체 측정", **{k: (_tn.round(v, 4).tolist() if isinstance(v, _tn.ndarray) else (round(v, 4) if isinstance(v, float) else v)) for k, v in ml.items()})
    if "why" in ml:
        return False, "눕힌 물체 측정 실패: %s" % ml["why"]
    try:
        _ip = _attach_prim(item_cls)[0]
        log("eval before reach (top)", grasp_est=_tn.round(ml["point"], 3).tolist(), item_truth=_tn.round(item_pose(_ip)[:3], 3).tolist() if _ip else None)
    except Exception:
        pass
    ok = await straight((bx, by), yaw, PRM["v_final"], nose=None, final=True, tag="final_top")
    if not ok:
        return False, "최종 진입 정지 (거리 감시)"
    await wait_base_still(tag="grasp_top")
    # 쥘 폭 -> 손가락 각도, 컵 중간점 (grasp 좌표)
    tab = sorted(AUTO.get("pad_gap_tab", []), key=lambda t_: t_[0])
    i_min = min(range(len(tab)), key=lambda i_: tab[i_][1]); tab = tab[i_min:]
    qs_, gs_ = [t_[0] for t_ in tab], [t_[1] for t_ in tab]
    w = float(ml["grip_w"])
    q_con = float(_tn.interp(w, gs_, qs_)); q_pre = float(_tn.interp(w + Rp["pre_extra"], gs_, qs_))
    grip_off()
    move(vrot=1.0, **{j: q_con for j in GRIP_J}); await sim_sleep(0.8)
    Gi = _tn.linalg.inv(pose(GRASP)); cL, cR = _cups_now()
    m_g = (Gi @ _tn.r_[(cL + cR) / 2, 1.0])[:3]
    p = Rp["pitch"]
    hc = _tn.asarray(ml["point"], float)
    zc = max(float(hc[2]), float(ml["support_z"]) + GRASP_PHYS_TOP["cup_r"] + Rp["low_clear"])
    sol = None
    # [2026-12-01 사용자] 칼이 놓인 각도만큼 손목 yaw 를 꺾어 들어감: 그리퍼 진입 방향 = 칼 긴 축 (손가락이 손잡이를 직각으로 쥠).
    #   손목 yaw 가 위치 맞추기에 쓰이지 않으므로 남는 옆 오차·팔 길이는 베이스를 옮겨 맞춘다 (홀로노믹).
    k_ang = float(_tm.atan2(ml["axis"][1], ml["axis"][0]))
    for _try in range(3):
        x, y, th = base_pose2d()
        wy = float(_tn.clip(wrap(k_ang - th), -Rp["yaw_max"], Rp["yaw_max"]))
        Rw = _grasp_R_yaw(p, wy); o = Rw @ (m_g - PAD_IN_GRASP)
        Ptgt = _tn.array([hc[0], hc[1], zc]) - o
        sol = solve_top_yaw(Ptgt, p, wy)
        log("IK (top, 칼 방향 yaw)", **sol, knife_deg=round(_tm.degrees(k_ang), 1), base_deg=round(_tm.degrees(th), 1), try_=_try)
        if abs(sol["lat"]) < 0.003 and Rp["arm_lo"] <= sol["arm"] <= Rp["arm_hi"] and abs(wrap(k_ang - th)) <= Rp["yaw_max"]:
            break
        bh = _tn.array([_tm.cos(th), _tm.sin(th)]); bs = _tn.array([-bh[1], bh[0]])
        d_al = float(_tn.clip(sol["arm"], Rp["arm_lo"], Rp["arm_hi"]) - Rp["arm_target"]) if not (Rp["arm_lo"] <= sol["arm"] <= Rp["arm_hi"]) else 0.0
        th_new = th if abs(wrap(k_ang - th)) <= Rp["yaw_max"] else wrap(k_ang - _tm.copysign(Rp["yaw_max"] * 0.8, wrap(k_ang - th)))
        goal = _tn.array([x, y]) + bh * (sol["arm"] - Rp["arm_target"] if d_al else 0.0) + bs * sol["lat"]
        await joints(**arm_targets(ext=0.0))
        if not await straight((float(goal[0]), float(goal[1])), th_new, 0.08, nose=None, final=True, tag="top_base_fix"):
            return False, "베이스 맞추기 이동 실패"
        await wait_base_still(tag="top_base_fix")
        sol = None
    if sol is None:
        return False, "눕힌 물체: 팔이 닿는 자세 없음"
    app = Rw[:, 0]
    P_a = Ptgt - app * Rp["app_back"] + _tn.array([0, 0, Rp["app_up"]])
    pre = solve_top_yaw(P_a, p, wy)
    n0 = _car_touch_count()
    AUTO["state"] = "reach"
    move(vrot=1.0, **{j: q_pre for j in GRIP_J})
    await joints(**arm_targets(lift=pre["lift"] + 0.04))
    await joints(**arm_targets(pitch=p, yaw=pre["yaw"]))
    await joints(vlin=0.05, **arm_targets(ext=pre["arm"]))
    await joints(vlin=0.03, **arm_targets(lift=pre["lift"]))
    if _car_touch_count() > n0:
        return await _top_abort(px, py, yaw, "접근 시작 중 차 접촉")
    for k_ in range(1, Rp["line_steps"] + 1):                           # 직선 접근 (리프트·팔·yaw 같이)
        s_k = solve_top_yaw(P_a + (Ptgt - P_a) * (k_ / Rp["line_steps"]), p, wy)
        await joints(vlin=0.02, **arm_targets(lift=s_k["lift"], ext=s_k["arm"], yaw=s_k["yaw"]))
    await sim_sleep(0.3)
    cL, cR = _cups_now(); e = (cL + cR) / 2 - _tn.array([hc[0], hc[1], zc])
    log("reach check (top)", cup_err_mm=_tn.round(e * 1000, 1).tolist(), touches=_car_touch_count() - n0)
    if _car_touch_count() > n0:
        return await _top_abort(px, py, yaw, "뻗는 중 차 접촉")
    AUTO["state"] = "close"
    gc = await grip_close_physical()
    AUTO["grip_check"] = dict(gc, expect_dia=round(w, 4), open=round(q_pre, 3))
    log("grip close", **AUTO["grip_check"])
    if not gc["held"]:
        return await _top_abort(px, py, yaw, "잡기 확인 실패 %s" % AUTO["grip_check"])
    prim, dpad = _attach_prim(item_cls)
    if prim is not None and dpad > 0.25:
        prim = None
    item = dict(item, center=hc[:2].copy(), radius=w / 2, z_bot=float(ml["support_z"]), z_top=float(ml["top_z"]))
    plan = dict(plan, z=zc, lift=sol["lift"], ext=sol["arm"], ext_pre=pre["arm"], top=True)
    # [2026-12-01 사용자] 넘겨줄 때 손목을 다시 세움 (pitch 0): 손잡이 끝(로봇 쪽)이 (잡는 점 - 끝) x sin(pitch) 만큼 내려감 -> 넘겨줄 높이 계산용
    hang_up = (ml["s_grasp"] - ml["s_min"]) * _tm.sin(p) + 0.02
    AUTO["held"] = dict(prim=prim, cls=item_cls, item=item, plan=plan, q_hold=gc["q"], top_pitch=p, hang_upright=float(hang_up))
    AUTO["state"] = "lift_out"
    await joints(vlin=0.05, **arm_targets(lift=sol["lift"] + Rp["lift_up"]))
    hs = hand_state(gc["q"])
    if hs["state"] != "held":
        log("grip slip while lifting", hand=hs, q_hold=gc["q"])
        return await _grasp_slip_fail(item_cls, px, py, yaw, "들기 중 %s" % ("놓침" if hs["state"] == "empty" else "미끄러짐"))
    await joints(vlin=GRIP_PRM["retract_v"] / 4, **arm_targets(ext=Rp["carry_ext"]))
    await joints(**arm_targets(yaw=0.0))
    hs = hand_state(gc["q"])
    if hs["state"] != "held":
        log("grip slip while retracting", hand=hs, q_hold=gc["q"])
        return await _grasp_slip_fail(item_cls, px, py, yaw, "수축 중 %s" % ("놓침" if hs["state"] == "empty" else "미끄러짐"))
    if _car_touch_count() > n0:
        log("contact while pulling out", touches=_car_touch_count() - n0)
    return True, "ok"


async def _top_abort(px, py, yaw, why):
    grip_off()
    command(**{j: GRIP_MAX for j in GRIP_J})
    await sim_sleep(0.3)
    x, y, th = base_pose2d()
    await joints(vlin=0.05, **arm_targets(lift=q_named()["lift_joint"] + 0.04))
    await fold_arm()
    await straight((px, py), yaw, 0.10, nose=None, final=True, tag="back_after_top_fail")
    return False, why


def plan_top(item, grid, kin, into_yaw, discs=(), m_base=0.05, yaw_span_deg=20, yaw_step_deg=5):
    """[2026-12-01] 시험대에서 쓴 대검 잡기 자세를 그대로 미션 자세로: 손목 45°, 팔 길이 arm_target 일 때 공구점이 잡는 점에 오도록
    베이스를 놓는다 (옆 잡기용 grasp_search 대신 - 그것은 팔을 물체 높이로 넣는다고 보고 문턱·좌석 충돌로 모든 후보를 버림).
    베이스 여유만 검사 (팔은 물체보다 높이 들어가고, 실제 접근에서 차 접촉을 감시). 반환 plan dict 또는 None."""
    Rp = TOP_PRM
    T0 = _tn.eye(4); T0[2, 3] = kin["base_z"]
    cx, cy = item["center"]
    z_t = float(item["z_bot"]) + GRASP_PHYS_TOP["cup_r"] + Rp["low_clear"]
    best = None
    yaw0 = into_yaw
    if item.get("axis") is not None:                                  # [2026-12-01 사용자] 칼 긴 축 방향으로 베이스를 둠 (손목 yaw 여유 남김)
        k = _tm.atan2(float(item["axis"][1]), float(item["axis"][0]))
        if _tm.cos(wrap(k - into_yaw)) < 0:
            k = wrap(k + _tm.pi)
        if abs(wrap(k - into_yaw)) <= _tm.radians(45):
            yaw0 = k
    for arm in (Rp["arm_target"], Rp["arm_target"] + 0.03, Rp["arm_target"] - 0.03, Rp["arm_hi"] - 0.01):
        # 리프트: 공구점 높이 = z_t
        lift = 0.6
        for _ in range(3):
            pt = _tool_p(T0, lift, arm, 0.0, Rp["pitch"])[0]
            lift += z_t - pt[2]
        pt = _tool_p(T0, lift, arm, 0.0, Rp["pitch"])[0]
        for dyaw in _tn.arange(-yaw_span_deg, yaw_span_deg + 1e-6, yaw_step_deg):
            yaw = wrap(yaw0 + _tm.radians(dyaw))
            Rm = rot2(yaw)
            base = _tn.array([cx, cy]) - Rm @ pt[:2]
            if not grid.inside(base):
                continue
            c_base = grid.clearance_with(base, discs) - kin["r_base"]
            if c_base < m_base:
                continue
            fwd = Rm @ _tn.array([1.0, 0.0])
            pre = None
            for d in _tn.arange(0.20, 1.2, 0.05):                      # 진입 시작점: 뒤로 곧게
                b = base - fwd * d
                if grid.inside(b) and grid.clearance_with(b, discs) - kin["r_base"] >= m_base + 0.06:
                    pre = b; break
            if pre is None:
                continue
            score = min(c_base, 0.15) - 0.002 * abs(dyaw) - 0.2 * abs(arm - Rp["arm_target"])
            if best is None or score > best["score"]:
                best = dict(base=(float(base[0]), float(base[1]), float(yaw)), pre_base=(float(pre[0]), float(pre[1]), float(yaw)),
                            lift=float(lift), ext=float(arm), ext_pre=float(max(kin["ext_min"], arm - 0.10)), z=float(z_t),
                            score=float(score), clear=dict(base=round(float(c_base), 3), arm=None, grip=None), yaw_off_deg=float(dyaw), top=True)
    return best
