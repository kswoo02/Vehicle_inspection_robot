"""[sim2real 2026-12-03] Isaac 안에서 실행: Stretch 위치 추정을 미션에 붙인다 (AUTO_NS 에 exec).

    loc_install("shadow")  추정만 돌리고 기록 (제어는 정답 좌표 그대로) -> 위험 없이 정확도 검증
    loc_install("est")     제어도 추정 좌표로 (정답 좌표는 평가 기록에만)
    loc_save()             기록 저장 (output/loc/)

추정 = 바퀴 엔코더(vx, vy) + IMU 자이로(wz) 적분, 미션이 멈춰서 차를 볼 때(vehicle_perception.build) 차 기준 보정:
  처음 본 차(문 경첩 위치, 옆면 방향)를 기준으로 기억 -> 다시 볼 때 어긋남 = 내 위치 오차 -> 로봇 자세를 바로잡는다.
  경첩이 다시 보이면 길이 방향까지, 안 보이면 방향·가로만 고친다 (길이 방향은 안 보이므로 그대로).

정답 좌표 사용: (1) 출발 자세 = 미션 좌표 원점 정의 (한 번), (2) 평가 기록, (3) 라이다 점·링크 자세를 로봇 기준으로
되돌릴 때 (= 실물의 순기구학 + 센서 외부 보정과 같은 정보). 제어 판단에는 쓰지 않는다.
"""
import builtins as _lb
import math as _lm
import os as _los
import time as _lt

import numpy as _ln

from pc1_simulation.localization import estimator as _LE

LOC = _lb.__dict__.setdefault("LOC", {})

LOC_CFG = dict(
    enc_sign=(-1.0, -1.0, -1.0),        # 바퀴 순기구학 축 부호 (기록 293 s 로 확인)
    enc_gain=(0.992, 0.976, 1.0),       # 미끄럼 보정 (vx, vy): 실측 비율. wz 는 자이로를 쓰므로 1
    gyro=True,                          # IMU 자이로로 회전 (False 면 엔코더 회전)
    gyro_bias=0.0005,                   # 자이로 바이어스 rad/s (0.03 deg/s, MEMS 정지 보정 후 수준)
    gyro_noise=0.005,                   # 자이로 백색잡음 rad/s (스텝마다)
    # 자이로 모델: 몸체가 실제로 돈 각도 변화 / dt + 바이어스 + 잡음 (실물 자이로가 재는 양).
    #   PhysX 강체 각속도는 옴니휠 롤러 접촉의 위치 보정이 빠져 실제 회전과 다름 (90 s: 순회전 0.1° vs 적분 -9°) -> 쓰지 않음.
    ref_min_doors=2,                    # 기준 차를 잡을 최소 문 수 [2026-12-03 v2: 1 -> 2]
    ref_max_dist=3.5,                   # 기준 차는 이 거리 안에서만 잡음 (멀리서 본 차는 부정확) [v2]
    zupt_wheel=0.02,                    # 바퀴 3개 모두 |w| < 이 값(rad/s)이면 정지 후보 [v7: 0.005 는 정지를 거의 못 잡음]
    zupt_gate=0.002,                    # [v7] 엔코더 회전 |wz_enc| 가 이보다 작아야 정지 (자이로 값으로 거르면 잡음에 막힘)
    grid_window=10.0,                   # [v7] est: 장애물 지도는 최근 이 시간(s) 점만 (누적 지도는 위치 오차로 번짐)
    zupt_bmax=0.003,                    # [v6] 바이어스 추정 상한 rad/s
    zupt_hold=0.5,                      # 정지가 이만큼(s) 이어지면 자이로 바이어스 추정 + 회전 0 [v2]
    zupt_alpha=0.02,                    # 바이어스 추정 갱신 비율 (스텝마다) [v2]
    line_on=True,                       # 매 스캔 차 옆면 직선 보정 [v2]
    line_gate=0.15,                     # 기준선 근처 점 (m)
    line_z=(0.35, 0.85),                # 옆면 높이 띠 (지면 기준, 창문 아래) [v2]
    line_min_pts=30, line_sig_phi_deg=0.6, line_sig_d=0.015,
    line_door_pad=0.15,                 # 문 구간(경첩~문 끝) 앞뒤 여유: 열린 문 점 제외
    door_on=True,                       # [v3] 열린 문짝 직선으로 길이 방향 보정
    door_gate=0.04, door_min_pts=15, door_sig_phi_deg=0.6, door_sig_d=0.012,   # [v4] 1.0°/2 cm -> 0.6°/1.2 cm
    door_z=(0.30, 1.00),                # [v5] 0.25~1.15 는 문 안쪽 트림·창틀까지 섞임 (맞춤 4.5 cm)
    door_ref_pts=60,                    # [v4] 문짝 기준선: 여러 스캔 모아 이만큼 넘으면 만듦
    ref_window=10.0,                    # [v4] 기준 차를 잡은 뒤 이 시간 동안 기준선 계속 만들 수 있음
    hinge_tol=0.40,                     # 같은 경첩으로 볼 거리 (m)
    max_dyaw_deg=8.0, max_shift=0.40,   # 한 번 보정 상한 (넘으면 버리고 기록만)
    log_period=0.1,
)


def _T2(x, y, th):
    c, s = _lm.cos(th), _lm.sin(th)
    return _ln.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def _pose2_from(M):
    return float(M[0, 2]), float(M[1, 2]), _lm.atan2(M[1, 0], M[0, 0])


def _gt_base2d():
    M = LOC["gt_pose"](ROOT + "/base_link")
    return float(M[0, 3]), float(M[1, 3]), _lm.atan2(M[1, 0], M[0, 0])


def _C2():
    """정답 월드 -> 추정(미션) 좌표 평면 변환 (3x3). 지금 이 순간의 정답 자세와 추정 자세로."""
    return _T2(*LOC["ekf"].pose) @ _ln.linalg.inv(_T2(*_gt_base2d()))


def _apply2(T, P):
    """3x3 평면 변환을 (N,2) 또는 (N,3) 점에 (z 그대로)."""
    P = _ln.asarray(P, float)
    if P.ndim == 1:
        return _apply2(T, P[None])[0]
    if len(P) == 0:
        return P.copy()
    Q = P.copy()
    Q[:, :2] = P[:, :2] @ T[:2, :2].T + T[:2, 2]
    return Q


def _C4(T):
    M = _ln.eye(4)
    M[:2, :2] = T[:2, :2]
    M[:2, 3] = T[:2, 2]
    return M


# ----------------------------------------------------------------------------------------------
# 물리 스텝: 예측 + 기록
# ----------------------------------------------------------------------------------------------
def _loc_step(dt):
    L = LOC
    try:
        a = art()
        qd = a.get_joint_velocities()
        w = [float(qd[i]) for i in L["wheel_idx"]]
        v = L["odom"].body_vel(w)
        wz = float(v[2])
        if LOC_CFG["gyro"]:
            th_now = _gt_base2d()[2]                     # 센서 모델 내부에서만 (추정기에는 잡음 섞인 회전 속도만 감)
            th_prev = L.get("gyro_th_prev", th_now)
            L["gyro_th_prev"] = th_now
            wz = _LE.wrap(th_now - th_prev) / dt if dt > 0 else 0.0
            wz += LOC_CFG["gyro_bias"] + (L["rng"].normal(0, LOC_CFG["gyro_noise"]) if LOC_CFG["gyro_noise"] else 0.0)
            # [v2] 정지(바퀴 3개 모두 멈춤)가 이어지면: 회전이 없으므로 자이로 평균 = 바이어스 -> 추정해서 빼고, 회전은 0
            if max(abs(x) for x in w) < LOC_CFG["zupt_wheel"]:
                L["still_t"] = L.get("still_t", 0.0) + dt
            else:
                L["still_t"] = 0.0
            # [v9 2026-12-03 사용자] 자이로 바이어스: 미션 시작 직후 5 s 정지 구간(calib_on)에서만 평균 내고 고정 (실물 일반 방식).
            #   v8: 출발 정지 구간이 0.6 s(샘플 5개)뿐이라 잡음(0.005)에 묻혀 -0.000117 (실제 +0.0005) -> 2°/분 드리프트
            #   v9 실측: "정지" 중에도 차체가 실제로 -0.00095 rad/s 로 천천히 돎(옴니휠 정지 유지 크리프), 바퀴도 |w|>0.02 라 정지 판정 0개.
            #   -> 자이로 평균만 내면 실제 회전까지 바이어스로 들어감. 기준을 엔코더 회전으로: 바이어스 = 평균(자이로 - 엔코더 wz)
            #   v9.1 실측: 정지 중 엔코더 회전 +0.023 (바퀴 헛돎), 실제 -0.0008 -> 엔코더 기준 불가. v9.2: 브레이크로 몸체를 세우고 자이로 평균
            if L.get("calib_on"):
                L["calib_sum"] += wz
                L["calib_n"] += 1
                L["calib_enc"] = L.get("calib_enc", 0.0) + float(v[2])
                L["calib_wmax"] = max(L.get("calib_wmax", 0.0), max(abs(x) for x in w))
                wz = L["gyro_b"]                                 # [2026-12-06] 보정 중(브레이크로 세움)은 회전 0 으로 적분 (바이어스를 아직 몰라 30 s 에 0.68° 흐르던 것)
                #   [이전] 보정 중에도 wz - gyro_b(=0) 를 적분 -> 출발 yaw 오차 0.68° (시험 gyro_calib_diag.py)
            wz -= L["gyro_b"]
        L["ekf"].predict((float(v[0]), float(v[1]), wz), dt)
        if LOC_CFG["line_on"] and L.get("ref") is not None:
            _line_step()
        L["t"] += dt
        if L["t"] >= L["next_log"]:
            L["next_log"] = L["t"] + LOC_CFG["log_period"]
            g = _gt_base2d()
            e = L["ekf"].pose
            L["rows"].append((round(L["t"], 3), g[0], g[1], g[2], e[0], e[1], e[2], L["n_corr"], L["n_line"], L["gyro_b"]))
            st = AUTO.get("state")
            if not L["phases"] or L["phases"][-1][1] != st:            # [v4] 미션 단계 바뀐 시각
                L["phases"].append((round(L["t"], 3), st))
    except Exception as ex:
        L["err"] = repr(ex)


# ----------------------------------------------------------------------------------------------
# [v2] 매 스캔 차 옆면 직선 보정
# ----------------------------------------------------------------------------------------------
def _line_step():
    """새 라이다 한 바퀴가 오면 차 고정 직선들로 보정:
      옆면 직선 -> 방향 + 가로,  열린 문짝 직선(차 축과 비스듬) -> 길이 방향까지  [v3 2026-12-03 문짝 추가].
    기준선은 처음(기준 차를 잡을 때) 또는 경첩 보정 직후 5 s 안에만 새로 만든다 (그 순간 추정이 가장 정확).
    문짝은 두께가 있어 보는 쪽마다 앞/뒷면이 다름 -> (문, 로봇이 있는 쪽) 별로 따로 기억."""
    L = LOC
    rig = AUTO.get("lidar_rig")
    if rig is None:
        return
    gen = tuple(u.scans for u in rig.units.values())
    if gen == L["scan_gen"]:
        return
    L["scan_gen"] = gen
    scan = getattr(rig, "_loc_orig_scan", rig.scan_world)
    Pw = scan()                                                   # 정답 월드 (센서 자세로 쌓인 한 바퀴)
    if Pw is None or len(Pw) < 50:
        return
    gz = AUTO.get("ground_z", 0.0)
    zlo = min(LOC_CFG["line_z"][0], LOC_CFG["door_z"][0])
    zhi = max(LOC_CFG["line_z"][1], LOC_CFG["door_z"][1])
    z = Pw[:, 2] - gz
    Pw = Pw[(z > zlo) & (z < zhi)]
    if len(Pw) < 50:
        return
    Pc = Pw if L["mode"] == "shadow" else _apply2(_C2(), Pw)      # 자기 몸(팔) 점 제외 (self_mask 는 제어 좌표 점)
    try:
        Pw = Pw[~self_mask(Pc)]
    except Exception:
        pass
    z = Pw[:, 2] - gz
    gb = _gt_base2d()                                             # 로봇 기준으로 되돌림 (= 실물 순기구학·외부보정)
    Pb_all = _apply2(_ln.linalg.inv(_T2(*gb)), Pw)[:, :2]
    side_m = (z > LOC_CFG["line_z"][0]) & (z < LOC_CFG["line_z"][1])
    door_m = (z > LOC_CFG["door_z"][0]) & (z < LOC_CFG["door_z"][1])
    R = L["ref"]
    can_new = (L["t"] - R["t"] <= LOC_CFG["ref_window"]) or (L["t"] - L["last_hinge_t"] <= 5.0)
    _side_line(Pb_all[side_m], R, can_new)
    if LOC_CFG.get("door_on", True):
        _door_lines(Pb_all[door_m], R, can_new)


def _ref_axes(R):
    a = _ln.array([_lm.cos(R["yaw"]), _lm.sin(R["yaw"])])
    return a, _ln.array([-a[1], a[0]])


def _line_update(Pb_sel, Lr, sig_phi_deg, sig_d, counter):
    """로봇 기준 점들에 직선 맞춤 -> 기준선 Lr(미션 좌표) 로 EKF 갱신."""
    L = LOC
    ekf = L["ekf"]
    e = ekf.pose
    f = _LE.fit_line(Pb_sel)
    if f is None or f[3] > 0.025 or f[4] < LOC_CFG["line_min_pts"] * 0.6:
        return None
    phi_b, nb, db, rms, ni = f
    nr_b = _LE.rot2(-e[2]) @ Lr["n"]
    if nb @ nr_b < 0:
        nb, db = -nb, -db
    ok, d2 = ekf.update_line(Lr["phi"], Lr["n"], Lr["d"], phi_b, db, _lm.radians(sig_phi_deg), sig_d)
    L[counter] = L.get(counter, 0) + (1 if ok else 0)
    if not ok:
        L["n_line_rej"] += 1
    return ok


def _side_line(Pb, R, can_new):
    L = LOC
    e = L["ekf"].pose
    Pe = _apply2(_T2(*e), Pb)
    a, n = _ref_axes(R)
    q = Pe - R["c"]
    qx, qy = q @ a, q @ n
    keep = _ln.abs(qx) < R["length"] / 2 - 0.25                   # 범퍼 둥근 끝 제외
    for lo, hi in R["spans"]:
        keep &= ~((qx > lo) & (qx < hi))
    side = 1 if (_ln.array(e[:2]) - R["c"]) @ n > 0 else -1        # 로봇이 있는 쪽 옆면
    if side not in R["lines"]:
        if not can_new:
            return
        m = keep & (qy * side > 0) & (qy * side < 1.6)
        if m.sum() < LOC_CFG["line_min_pts"]:
            return
        ys = qy[m] * side                                         # 옆면 = 히스토그램 봉우리
        h, ed = _ln.histogram(ys, bins=_ln.arange(0.3, 1.61, 0.02))
        k = int(_ln.argmax(h))
        y0 = 0.5 * (ed[k] + ed[k + 1])
        mm = m & (_ln.abs(qy * side - y0) < 0.06)
        f = _LE.fit_line(Pe[mm])
        if f is None or f[3] > 0.02 or f[4] < LOC_CFG["line_min_pts"]:
            return
        phi, nl, dl, rms, ni = f
        if nl @ n * side < 0:
            nl, dl = -nl, -dl
        R["lines"][side] = dict(phi=phi, n=nl, d=dl)
        L["events"].append(dict(sim_t=round(L["t"], 2), line_ref="side%+d" % side, rms=round(rms, 4), n=ni))
        return
    Lr = R["lines"][side]
    m = keep & (_ln.abs(Pe @ Lr["n"] - Lr["d"]) < LOC_CFG["line_gate"])
    if m.sum() >= LOC_CFG["line_min_pts"]:
        _line_update(Pb[m], Lr, LOC_CFG["line_sig_phi_deg"], LOC_CFG["line_sig_d"], "n_line")


def _door_lines(Pb, R, can_new):
    """열린 문짝: 경첩 ~ 문 끝 선분 근처 점에 직선. 법선이 차 길이 방향 성분을 가져 길이 방향 위치를 고친다."""
    L = LOC
    e = L["ekf"].pose
    Pe = _apply2(_T2(*e), Pb)
    for i, dr in enumerate(R["doors"]):
        h, v, Ld = dr["h"], dr["v"], dr["len"]
        nrm = _ln.array([-v[1], v[0]])
        view = 1 if (_ln.array(e[:2]) - h) @ nrm > 0 else -1      # 문짝 어느 면을 보나
        key = (i, view)
        t = (Pe - h) @ v
        seg = (t > 0.10) & (t < Ld - 0.05)                         # 경첩 근처(차체와 섞임) 제외
        if key not in R["dlines"]:
            if not can_new:
                continue
            m = seg & (_ln.abs((Pe - h) @ nrm) < 0.12)
            if m.sum() < LOC_CFG["door_min_pts"]:
                continue
            rv = ((Pe[m] - h) @ nrm) * view                       # [v5] 보이는 앞면만 (두께·안쪽 트림 제외): 맞춤 4.5 -> ~1 cm
            face = _ln.percentile(rv, 80)
            Pf = Pe[m][_ln.abs(rv - face) < 0.02]
            if len(Pf) < LOC_CFG["door_min_pts"]:
                continue
            f = _LE.fit_line(Pf)
            if f is None or f[3] > 0.015 or f[4] < LOC_CFG["door_min_pts"]:
                continue
            phi, nl, dl, rms, ni = f
            if abs(nl @ nrm) < 0.9:                                # 문짝 방향과 안 맞음
                continue
            R["dlines"][key] = dict(phi=phi, n=nl, d=dl, h=h, v=v, len=Ld)
            L["events"].append(dict(sim_t=round(L["t"], 2), line_ref="door%d/%+d" % (i, view), rms=round(rms, 4), n=ni))
            continue
        Lr = R["dlines"][key]
        m = seg & (_ln.abs(Pe @ Lr["n"] - Lr["d"]) < LOC_CFG["door_gate"])
        if m.sum() >= LOC_CFG["door_min_pts"]:
            _line_update(Pb[m], Lr, LOC_CFG["door_sig_phi_deg"], LOC_CFG["door_sig_d"], "n_door")


# ----------------------------------------------------------------------------------------------
# 차 기준 보정 (vehicle_perception.build 감싸기)
# ----------------------------------------------------------------------------------------------
def _half(a):
    """차 방향은 앞뒤 구분이 흔들릴 수 있음 -> (-90°, 90°]."""
    a = _LE.wrap(a)
    if a > _lm.pi / 2:
        a -= _lm.pi
    elif a <= -_lm.pi / 2:
        a += _lm.pi
    return a


def _hinges_w(model):
    return [model.frame.to_world([d["hinge"]])[0] for d in model.doors]


def _car_error(raw):
    """기준 차 대비 새로 본 차(추정 좌표)의 어긋남 T_err (참 -> 추정 좌표). 반환 (T_err 3x3, info dict) 또는 (None, why)."""
    R = LOC["ref"]
    dyaw = _half(raw.frame.yaw - R["yaw"])
    a = _ln.array([_lm.cos(R["yaw"]), _lm.sin(R["yaw"])])
    n = _ln.array([-a[1], a[0]])
    c_r = R["c"]
    Rm = _LE.rot2(dyaw)
    # 경첩 짝: 회전을 되돌린 새 경첩 vs 기준 경첩
    pairs = []
    for h in _hinges_w(raw):
        h0 = Rm.T @ (h - c_r) + c_r
        dd = [_ln.linalg.norm(h0 - q) for q in R["hinges"]]
        if dd and min(dd) < LOC_CFG["hinge_tol"]:
            pairs.append((h0, R["hinges"][int(_ln.argmin(dd))]))
    if pairs:
        t = _ln.mean([h0 - q for h0, q in pairs], axis=0)      # 길이·가로 모두 (경첩은 차에 고정된 점)
        how = "hinge%d" % len(pairs)
    else:
        return None, "no_hinge (옆면은 매 스캔 직선 보정이 맡음)"
    if abs(_lm.degrees(dyaw)) > LOC_CFG["max_dyaw_deg"] or _ln.linalg.norm(t) > LOC_CFG["max_shift"]:
        return None, "too_large dyaw=%.1f shift=%.3f" % (_lm.degrees(dyaw), _ln.linalg.norm(t))
    # x_e = R(dyaw)(x - c_r) + c_r + R(dyaw) t   (t 는 회전 되돌린 좌표에서 잰 값)
    T = _ln.eye(3)
    T[:2, :2] = Rm
    T[:2, 2] = c_r - Rm @ c_r + Rm @ t
    return T, dict(how=how, dyaw_deg=round(_lm.degrees(dyaw), 2), shift=_ln.round(t, 3).tolist())


def _door_spans(raw):
    """문이 차지하는 차 길이 방향 구간 (차 좌표 x): 경첩 ~ 문 길이만큼 (방향 모름 -> 양쪽)."""
    sp = []
    for d in raw.doors:
        hx = float(d["hinge"][0])
        ln_ = float(d.get("length", 1.0))
        sp.append((hx - ln_ - LOC_CFG["line_door_pad"], hx + ln_ + LOC_CFG["line_door_pad"]))
    return sp


def _set_ref(raw, why):
    LOC["ref"] = dict(c=_ln.array(raw.frame.c, float), yaw=float(raw.frame.yaw), width=float(raw.width),
                      length=float(raw.length), hinges=_hinges_w(raw), lines={}, spans=_door_spans(raw),
                      doors=[dict(h=raw.frame.to_world([d["hinge"]])[0], v=raw.frame.R @ _ln.asarray(d["dir"], float),
                                  len=float(d["length"])) for d in raw.doors], dlines={}, dacc={}, t=LOC["t"])
    LOC["events"].append((round(LOC["t"], 2), "ref", why, len(raw.doors)))
    log("[loc] 기준 차 기억", doors=len(raw.doors), c=_ln.round(raw.frame.c, 3).tolist(), yaw_deg=round(_lm.degrees(raw.frame.yaw), 1))


def _build_wrapped(car_seed, door_seeds, lidar, ground=0.0, prev=None, viewer_xy=None, axis_prior=None):
    L = LOC
    orig = L["orig_build"]
    try:
        C = _ln.eye(3) if L["mode"] == "est" else _C2()           # 미션 입력 좌표 -> 추정 좌표
        seed_e = _apply2(C, car_seed)
        doors_e = [_apply2(C, d) for d in door_seeds]
        lid_e = _apply2(C, lidar)
        view_e = None if viewer_xy is None else _apply2(C, _ln.asarray(viewer_xy, float))
        ax_e = None if axis_prior is None else axis_prior + _lm.atan2(C[1, 0], C[0, 0])
        raw, why = orig(seed_e, doors_e, lid_e, ground=ground, prev=None, viewer_xy=view_e, axis_prior=ax_e)
        T = None
        if raw is not None:
            if L.get("ref") is None:
                e_ = L["ekf"].pose
                dist_ = float(_ln.linalg.norm(_ln.array(e_[:2]) - raw.frame.c))
                if len(raw.doors) >= LOC_CFG["ref_min_doors"] and dist_ <= LOC_CFG["ref_max_dist"]:
                    _set_ref(raw, "near %.2f m" % dist_)
            else:
                T, info = _car_error(raw)
                g = _gt_base2d()
                e0 = L["ekf"].pose
                if T is not None:
                    Ti = _ln.linalg.inv(T)
                    xn, yn, thn = _pose2_from(Ti @ _T2(*e0))
                    L["ekf"].x = _ln.array([xn, yn, thn])
                    L["ekf"].P = _ln.diag([1e-4, 1e-4, 3e-5])
                    L["n_corr"] += 1
                    L["last_hinge_t"] = L["t"]
                    # 새로 보인 경첩(반대편 등)을 기준에 추가 (보정한 좌표로)
                    for dd in raw.doors:
                        h_t = _apply2(Ti, raw.frame.to_world([dd["hinge"]])[0])
                        if all(_ln.linalg.norm(h_t - q) > LOC_CFG["hinge_tol"] for q in L["ref"]["hinges"]):
                            L["ref"]["hinges"].append(h_t)
                            v_t = Ti[:2, :2] @ (raw.frame.R @ _ln.asarray(dd["dir"], float))   # [v3] 문짝도 기준에
                            L["ref"]["doors"].append(dict(h=h_t, v=v_t, len=float(dd["length"])))
                e1 = L["ekf"].pose
                rec = dict(sim_t=round(L["t"], 2), ok=T is not None, info=info if T is not None else T,
                           why=None if T is not None else info,
                           err_before_cm=round(100 * _lm.hypot(e0[0] - g[0], e0[1] - g[1]), 1) if L["mode"] == "est" else None,
                           err_after_cm=round(100 * _lm.hypot(e1[0] - g[0], e1[1] - g[1]), 1) if L["mode"] == "est" else None)
                if L["mode"] == "shadow":                          # shadow: 정답 좌표로 오차 (평가)
                    rec["err_before_cm"] = round(100 * _lm.hypot(e0[0] - g[0], e0[1] - g[1]), 1)
                    rec["err_after_cm"] = round(100 * _lm.hypot(e1[0] - g[0], e1[1] - g[1]), 1)
                L["events"].append(rec)
                log("[loc] 차 기준 보정", **rec)
        if L["mode"] == "est" and T is not None:                   # 보정한 좌표로 미션 모델을 만든다
            Ti = _ln.linalg.inv(T)
            car_seed = _apply2(Ti, car_seed)
            door_seeds = [_apply2(Ti, d) for d in door_seeds]
            lidar = _apply2(Ti, lidar)
            viewer_xy = None if viewer_xy is None else _apply2(Ti, _ln.asarray(viewer_xy, float))
            if axis_prior is not None:
                axis_prior = axis_prior + _lm.atan2(Ti[1, 0], Ti[0, 0])
    except Exception as ex:
        L["err_build"] = repr(ex)
        log("[loc] 보정 오류 (미션은 그대로)", err=repr(ex))
    return orig(car_seed, door_seeds, lidar, ground=ground, prev=prev, viewer_xy=viewer_xy, axis_prior=axis_prior)


# ----------------------------------------------------------------------------------------------
# 설치 / 저장
# ----------------------------------------------------------------------------------------------
def _setup_imu():
    try:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.sensors.physics")
        from isaacsim.sensors.physics import IMUSensor
        p = ROOT + "/base_link/loc_imu"
        imu = IMUSensor(prim_path=p, name="loc_imu", frequency=60)
        imu.initialize()
        return imu, None
    except Exception as ex:
        return None, repr(ex)


def loc_gyro_calib_begin():
    LOC.update(calib_on=True, calib_sum=0.0, calib_n=0, calib_enc=0.0, calib_wmax=0.0, calib_th0=_gt_base2d()[2], calib_t0=LOC["t"])


def loc_gyro_calib_end():
    LOC["calib_on"] = False
    if LOC.get("calib_n", 0) > 0:
        LOC["gyro_b"] = LOC["calib_sum"] / LOC["calib_n"]
    LOC["calib_done"] = True
    n = max(LOC.get("calib_n", 0), 1)
    dt = max(LOC["t"] - LOC.get("calib_t0", LOC["t"]), 1e-6)
    diag = dict(wheel_max=round(LOC.get("calib_wmax", 0.0), 4), enc_wz=round(LOC.get("calib_enc", 0.0) / n, 6),                       # 진단용 (보정에는 안 씀)
                gt_wz=round(_LE.wrap(_gt_base2d()[2] - LOC.get("calib_th0", 0.0)) / dt, 6))
    LOC["events"].append(dict(sim_t=round(LOC["t"], 2), gyro_calib=round(LOC["gyro_b"], 6), n=LOC.get("calib_n", 0), **diag))
    return LOC["gyro_b"], LOC.get("calib_n", 0), diag


def loc_install(mode="shadow", corr=True):
    """corr=False: 차 기준 보정(옆면·문짝·경첩) 끔 -> 엔코더+자이로만, 차 재인식은 미션 기존 로직이 맡음."""
    import omni.physx
    assert mode in ("shadow", "est")
    old = LOC.get("sub")
    LOC.clear()
    LOC_CFG_local = dict(LOC_CFG)
    LOC["mode"] = mode
    LOC["cfg"] = LOC_CFG_local
    LOC["corr"] = bool(corr)
    LOC_CFG["line_on"] = bool(corr)
    LOC_CFG["door_on"] = bool(corr)
    LOC["gt_pose"] = globals().get("_loc_gt_pose") or pose          # 원래 정답 pose (덮기 전)
    globals()["_loc_gt_pose"] = LOC["gt_pose"]
    a = art()
    LOC["wheel_idx"] = [a.get_dof_index(n) for n in WHEEL_J]
    LOC["odom"] = _LE.WheelOdom(wheel_spec(), sign=LOC_CFG["enc_sign"], gain=LOC_CFG["enc_gain"])
    LOC["ekf"] = _LE.PoseEKF(_gt_base2d())                           # 출발 자세 = 미션 좌표 원점 정의
    LOC["imu"], LOC["imu_err"] = None, None              # IMU 센서 프림은 재생 전에만 유효 -> 강체 각속도 자이로 모델 사용
    LOC["rng"] = _ln.random.default_rng(0)
    LOC.update(t=0.0, next_log=0.0, rows=[], events=[], n_corr=0, ref=None, n_line=0, n_line_rej=0, gyro_b=0.0,
               still_t=0.0, scan_gen=None, last_hinge_t=-1e9, phases=[], calib_done=False, calib_on=False, calib_sum=0.0, calib_n=0)
    # 차 인식 모듈: 지금 다시 불러온 뒤 build 를 감싼다 (미션이 나중에 다시 불러오지 않게 표시)
    VA.pop("_reloaded", None)
    _M, V = _vm_mods()
    LOC["V"] = V
    LOC["orig_build"] = V.build if not getattr(V.build, "_loc", False) else getattr(V.build, "_orig", V.build)
    if corr:
        _build_wrapped._loc = True
        _build_wrapped._orig = LOC["orig_build"]
        V.build = _build_wrapped
    else:
        V.build = LOC["orig_build"]                                # 미션 차 인식 그대로
    LOC["sub"] = omni.physx.get_physx_interface().subscribe_physics_step_events(_loc_step)
    if mode == "est":
        _install_overrides()
        _install_grid_window()
    log("[loc] 설치", mode=mode, corr=bool(corr), gyro="model(bias %.4f, noise %.3f)" % (LOC_CFG["gyro_bias"], LOC_CFG["gyro_noise"]) if LOC_CFG["gyro"] else "encoder",
        start=_ln.round(LOC["ekf"].pose, 3).tolist())
    return dict(mode=mode, corr=bool(corr), gyro=LOC_CFG["gyro"])


def _install_grid_window():
    """[v7] 원본 Grid 는 점을 누적만 함 (정답 좌표에선 문제없음). 추정 좌표는 시간이 지나며 조금씩 틀어지므로
    같은 차가 여러 겹으로 번져 두꺼워짐 -> 팔 여유 부족('집기 자세 없음'). 최근 grid_window 초 점으로만 다시 만든다.
    '맵 없이 지금 보이는 것만' 과도 맞음. 원본 코드는 그대로, 클래스 메서드만 감쌈 (loc_uninstall 에서 되돌림)."""
    G = AUTO_NS_get("Grid")
    if G is None or getattr(G.add_points, "_loc", False):
        return
    orig = G.add_points

    def add_points_win(self, P, keep3d=True, max3d=60000):
        P = _ln.asarray(P, float).reshape(-1, 3)
        if len(P):
            v = _ln.floor(P / 0.03).astype(_ln.int64)                    # 3 cm 복셀로 줄여 보관
            _, idx = _ln.unique(v, axis=0, return_index=True)
            P = P[_ln.sort(idx)]
        t = LOC["t"]
        win = self.__dict__.setdefault("_loc_win", [])
        win.append((t, P, keep3d))
        W = LOC_CFG["grid_window"]
        if win[0][0] < t - W - 2.0:                                        # 2 s 마다 묶어서 다시 만듦
            self._loc_win = win = [w for w in win if w[0] >= t - W]
            for Lr in self.layers:
                Lr[:] = False
            self.pts3 = _ln.zeros((0, 3))
            n = 0
            for _, Q, k in win:
                n = orig(self, Q, k, max3d)
            LOC["n_grid_rebuild"] = LOC.get("n_grid_rebuild", 0) + 1
            return n
        return orig(self, P, keep3d, max3d)

    add_points_win._loc = True
    add_points_win._orig = orig
    G.add_points = add_points_win
    LOC["grid_cls"] = G


def AUTO_NS_get(name):
    import builtins as _b
    return getattr(_b, "AUTO_NS", {}).get(name)


def _install_overrides():
    """제어가 보는 모든 월드 자세·라이다 점을 추정 좌표로 (정답 월드 -> 추정 좌표 C 를 곱함)."""
    gt_pose = LOC["gt_pose"]

    def pose_est(path):
        return _C4(_C2()) @ gt_pose(path)
    globals()["pose"] = pose_est
    rig = AUTO["lidar_rig"]
    if not hasattr(rig, "_loc_orig_scan"):
        rig._loc_orig_scan = rig.scan_world

    def scan_est(*args, **kw):
        P = rig._loc_orig_scan(*args, **kw)
        return _apply2(_C2(), P) if len(P) else P
    rig.scan_world = scan_est
    if "_loc_gt_lynx" not in globals():
        globals()["_loc_gt_lynx"] = lynx_pose

    def lynx_pose_est():
        x, y, th = globals()["_loc_gt_lynx"]()
        return _pose2_from(_C2() @ _T2(x, y, th))
    globals()["lynx_pose"] = lynx_pose_est
    LOC["overrides"] = True


def loc_uninstall():
    if LOC.get("overrides"):
        globals()["pose"] = LOC["gt_pose"]
        rig = AUTO["lidar_rig"]
        if hasattr(rig, "_loc_orig_scan"):
            rig.scan_world = rig._loc_orig_scan
        if "_loc_gt_lynx" in globals():
            globals()["lynx_pose"] = globals()["_loc_gt_lynx"]
    if LOC.get("V") is not None and LOC.get("orig_build") is not None:
        LOC["V"].build = LOC["orig_build"]
    G = LOC.get("grid_cls")
    if G is not None and getattr(G.add_points, "_loc", False):
        G.add_points = G.add_points._orig
    LOC["sub"] = None


def _car_rel_errors():
    """[v4] 차 기준 오차: 기준 차를 잡은 순간의 추정-정답 차이(T_off)는 차 위치에도 똑같이 들어가므로 빼고 비교.
    미션은 차 기준으로 움직이므로 이 값이 제어에 실제로 중요한 오차. 반환 (t, 위치 cm, 방향 deg) 배열 또는 None."""
    R = _ln.array([r[:7] for r in LOC.get("rows", [])], float)
    ref = LOC.get("ref")
    if ref is None or not len(R):
        return None
    i0 = int(_ln.searchsorted(R[:, 0], ref["t"]))
    if i0 >= len(R):
        return None
    Toff = _T2(*R[i0, 4:7]) @ _ln.linalg.inv(_T2(*R[i0, 1:4]))
    Ti = _ln.linalg.inv(Toff)
    out = []
    for r in R[i0:]:
        D = _ln.linalg.inv(_T2(*r[1:4])) @ (Ti @ _T2(*r[4:7]))
        out.append((r[0], _lm.hypot(D[0, 2], D[1, 2]) * 100, abs(_lm.degrees(_lm.atan2(D[1, 0], D[0, 0])))))
    return _ln.array(out)


def _stats(v):
    return dict(mean=round(float(v.mean()), 2), p95=round(float(_ln.percentile(v, 95)), 2), max=round(float(v.max()), 2),
                now=round(float(v[-1]), 2))


def loc_summary():
    R = _ln.array([r[:7] for r in LOC.get("rows", [])], float)
    if not len(R):
        return dict(n=0, err=LOC.get("err"))
    out = dict(mode=LOC["mode"], t=round(LOC["t"], 1), n_corr=LOC["n_corr"], n_line=LOC.get("n_line"),
               n_door=LOC.get("n_door", 0), n_grid_rebuild=LOC.get("n_grid_rebuild", 0), n_line_rej=LOC.get("n_line_rej"), gyro_b=round(LOC.get("gyro_b", 0.0), 6),
               err=LOC.get("err"), err_build=LOC.get("err_build"))
    E = _car_rel_errors()
    if E is not None and len(E):
        out["car_pos_cm"], out["car_yaw_deg"] = _stats(E[:, 1]), _stats(E[:, 2])
        ph = LOC.get("phases", [])                                 # 단계별 (차 기준) 위치 오차 최대/평균
        per = {}
        for k, (t0, st) in enumerate(ph):
            t1 = ph[k + 1][0] if k + 1 < len(ph) else 1e9
            m = (E[:, 0] >= t0) & (E[:, 0] < t1)
            if m.any():
                d = per.setdefault(st, [0.0, 0.0, 0])
                d[0] = max(d[0], float(E[m, 1].max()))
                d[1] += float(E[m, 1].sum())
                d[2] += int(m.sum())
        out["by_phase_cm"] = {st: dict(max=round(d[0], 1), mean=round(d[1] / d[2], 1)) for st, d in per.items()}
    ep = _ln.hypot(R[:, 4] - R[:, 1], R[:, 5] - R[:, 2]) * 100            # (참고) 시뮬 정답 대비
    out["world_pos_cm"] = _stats(ep)
    return out


def loc_save(tag=None):
    import json
    d = _los.path.join(V7_ROOT, "output", "loc")
    _los.makedirs(d, exist_ok=True)
    tag = tag or _lt.strftime("%m%d_%H%M%S")
    p = _los.path.join(d, "loc_%s_%s" % (LOC.get("mode"), tag))
    _ln.savetxt(p + ".csv", _ln.array(LOC["rows"], float), delimiter=",", fmt="%.5f",
                header="t,gt_x,gt_y,gt_yaw,est_x,est_y,est_yaw,n_corr,n_line,gyro_b", comments="")
    with open(p + "_summary.json", "w") as f:
        json.dump(dict(summary=loc_summary(), events=LOC["events"], phases=LOC.get("phases"), cfg={k: v for k, v in LOC_CFG.items()}), f, ensure_ascii=False, indent=1, default=str)
    return p
