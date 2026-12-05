"""집기 직전 물품 측정 -> 모양 -> 잡는 방식·위치·벌림 [2026-12-01, 변형 tip 복사본]

물품마다 값을 미리 정해 두지 않고(item_policy.DIMS 를 쓰지 않음), 손목 카메라(OAK-D SR) 깊이 점군으로 재서 정한다.
  - 측정: 폭(시선에 수직), 높이(바닥·윗면), 중심, 주축(세로/가로), 길이
  - 모양: upright(세운 물체: 옆에서) / lying(눕힌 길쭉한 물체: 위에서) / unknown
  - 규칙(GRASP_RULE): 잡는 높이·축 위치·벌림 여유. 모든 물품에 공통이며 시험대에서 튜닝한다.
setup_auto.py 가 같은 전역 공간에 exec 한다 (PERC, capture, GRIP_PRM).
"""
import numpy as _mn

GRASP_RULE = dict(
    side_h_frac=0.60,     # [사용자 결정 2026-12-01] 옆에서 잡는 높이 = 바닥 + 측정 높이 x 이 값 (무게중심 위를 잡아 놓치지 않게). [이전] 0.40
    top_axis_frac=0.0,    # [시작값] 위에서 잡는 점 = 측정 중심 + 긴 축 x (길이 x 이 값) (튜닝 대상)
    depth_frac=0.60,      # [사용자 2026-12-03] Fetch 후보 경로: 컵이 닿는 곳 = 손이 들어가는 쪽 면에서 물품 두께의 60% 지점 (썬연료 66 mm -> 가운데보다 6.6 mm 깊이)
    depth_off=-0.011,     # [사용자 결정 2026-12-01] 잡는 깊이 = 측정 폭을 쥘 때의 흡착컵 중심선 + 이 값 [m] (- 는 손바닥 쪽). [이전] -0.014 (미션 3회 중 운반 중 놓침), 그 전 -0.004
                          #   시험대 썬연료 3회씩: -4 mm 3/3(점수 4.0) / 0 mm 1/3 / +4 mm 0/3 / +8 mm 1/3. 확인 5회 4/5 (합계 7/8)
    width_bias=0.0051,    # [측정 2026-12-03] 손목 깊이로 잰 폭이 실제보다 작은 양 [m]: 썬연료 60회 평균 60.9 mm (표준편차 1.6) vs 에셋 66.0 mm
    upright_ratio=1.3,    # [선정] 높이 / 폭 >= 이 값 이고 주축이 세로면 upright
    lying_ratio=2.0,      # [선정] 길이 / 폭 >= 이 값 이고 높이 < lying_h_max 면 lying
    lying_h_max=0.04,     # [선정] 눕힌 물체 최대 높이 [m]
    # [수정 2026-12-02 사용자] 단검 제외 (measure_top 전용) [원본] top_seg_above=0.003,  # [선정] 위에서 볼 때 받침면 위 이 높이부터 물체 (얇은 칼날 5.6 mm 포함)
    # [수정 2026-12-02 사용자] 단검 제외 (measure_top 전용) [원본] top_r_obj=0.20,       # [선정] 위에서 볼 때 물체 점을 모을 반경 [m] (긴 물체 23 cm)
    min_pts=40,           # [선정] 측정에 쓸 최소 점 수
    mask_grow_px=6,       # [선정] YOLO 마스크 넓힘 [px] (가장자리가 안쪽으로 나오는 것 보정)
    depth_band=0.05,      # [선정] 넓힌 마스크에서 남길 깊이 범위: 마스크 중앙 깊이 ± 이 값 [m]
    # [2026-12-03 사용자] 기운·누운 물체: 상태 이름표 없이 3D 긴 축 기울기 θ 로 잡는 자세를 정한다 (손목 pitch = θ, 닫는 방향 = 축에 수직·수평).
    tilt_min_deg=15.0,    # [측정 result_tilt_4] 서 있는 캔의 축 측정 오차 5.3~6.0° -> 이보다 작으면 서 있는 것으로 보고 지금 옆 잡기 그대로 (pitch 0)
    shell_off=0.6366,     # [기하] 보이는 반쪽 원통 면의 점 중심은 축에서 2r/π 만큼 카메라 쪽 -> 축 = 점 중심 + 이 값 x r (카메라 반대쪽)
)


def measure_item(frame, mask, cam=None):
    """마스크 + 깊이 -> 측정 dict 또는 None. 점은 가장자리 1 px 만 깎는다 (가까운 거리에서는 배경 섞임이 작음)."""
    # [official 2026-12-01] YOLO 마스크는 가장자리가 안쪽으로 좁게 나온다 (시험대 썬연료 폭 55 mm vs 실제 64.4 mm).
    #   마스크를 넓힌 뒤 깊이가 이어지는 점만 남긴다 (마스크 중앙 깊이 ±5 cm): 물체 이름과 무관한 기하 보정.
    #   [이전] 마스크를 1 px 깎아서 그대로 씀
    from scipy.ndimage import binary_dilation
    m0 = _mn.asarray(mask, bool)
    d = frame["depth"]
    dm = d[m0 & _mn.isfinite(d)]
    if dm.size < GRASP_RULE["min_pts"]:
        return None
    d_med = float(_mn.median(dm))
    m = binary_dilation(m0, iterations=GRASP_RULE.get("mask_grow_px", 6)) & _mn.isfinite(d) & (_mn.abs(d - d_med) < GRASP_RULE.get("depth_band", 0.05))
    P, _ = PERC["_backproject"](m, d, frame["T_wc"], cam=cam or frame.get("cam"))
    return measure_points(P, _mn.asarray(frame["T_wc"], float)[:3, 3])


def segment_depth(frame, near_xy=None, r_obj=0.15, dmax=1.0, above=0.01):
    """[물품 이름 없이] 깊이만으로 물체 점 분리: 앞쪽에서 가장 넓은 수평면(받침면)을 찾고, 그 위로 솟은 점 덩어리 중
    near_xy (없으면 카메라 광축) 에 가장 가까운 것. 반환 월드 점 (N,3) 또는 빈 배열."""
    d = frame["depth"]
    m = _mn.isfinite(d) & (d > 0)
    P, _ = PERC["_backproject"](m, d, frame["T_wc"], cam=frame.get("cam"))
    T = _mn.asarray(frame["T_wc"], float); camp = T[:3, 3]
    P = P[_mn.linalg.norm(P - camp, axis=1) < dmax]
    try:
        P = P[~self_mask(P)]
    except Exception:
        pass
    if len(P) < 200:
        return _mn.zeros((0, 3))
    hist, edges = _mn.histogram(P[:, 2], bins=_mn.arange(P[:, 2].min(), P[:, 2].max() + 0.005, 0.005))
    zs = float(edges[int(_mn.argmax(hist))] + 0.0025)                      # 가장 많은 점이 모인 높이 = 받침면
    A = P[P[:, 2] > zs + above]                                            # above: 받침면에서 이만큼 위부터 물체 (얇은 물체는 작게)
    if len(A) < GRASP_RULE["min_pts"]:
        return _mn.zeros((0, 3))
    if near_xy is None and abs(float(T[2, 2])) > 0.8:                      # 아래를 보는 카메라: 광축이 받침면과 만나는 점
        t = (zs - camp[2]) / T[2, 2]
        near_xy = (camp + T[:3, 2] * t)[:2]
    if near_xy is None:                                                     # 광축(수평 방향) 에 가장 가까운 솟은 점들에서 시작
        fx = T[:3, 2][:2]; fx = fx / max(float(_mn.linalg.norm(fx)), 1e-6)
        rel = A[:, :2] - camp[:2]
        ahead = rel @ fx > 0.05
        if not ahead.any():
            return _mn.zeros((0, 3))
        lat = _mn.abs(rel[:, 0] * fx[1] - rel[:, 1] * fx[0])
        lat[~ahead] = 9.0
        near_xy = _mn.median(A[_mn.argsort(lat)[:30], :2], axis=0)
    c = _mn.asarray(near_xy, float)
    for _ in range(3):                                                      # 가까운 점 덩어리로 중심 수렴
        sel = A[_mn.linalg.norm(A[:, :2] - c, axis=1) < r_obj]
        if len(sel) < GRASP_RULE["min_pts"]:
            return _mn.zeros((0, 3))
        c = _mn.median(sel[:, :2], axis=0)
    return sel


def measure_points(P, camp):
    """물체 점(월드) + 카메라 위치 -> 측정 dict 또는 None."""
    P = _mn.asarray(P, float)
    if len(P) < GRASP_RULE["min_pts"]:
        return None
    camp = _mn.asarray(camp, float)
    z_bot, z_top = float(_mn.percentile(P[:, 2], 1)), float(_mn.percentile(P[:, 2], 99))
    H = z_top - z_bot
    XY = P[:, :2]
    c0 = XY.mean(0)
    C = _mn.cov((XY - c0).T)
    w_, V = _mn.linalg.eigh(C)
    ax_long = V[:, 1]                                              # 수평 주축
    v = c0 - camp[:2]; v = v / max(float(_mn.linalg.norm(v)), 1e-6)  # 수평 시선
    s = _mn.array([-v[1], v[0]])                                   # 시선에 수직 (옆)
    width_view = float(_mn.percentile(XY @ s, 99) - _mn.percentile(XY @ s, 1))
    L_long = float(_mn.percentile(XY @ ax_long, 99) - _mn.percentile(XY @ ax_long, 1))
    ax_short = _mn.array([-ax_long[1], ax_long[0]])
    W_short = float(_mn.percentile(XY @ ax_short, 99) - _mn.percentile(XY @ ax_short, 1))
    R = GRASP_RULE
    if H >= R["upright_ratio"] * width_view and H > 0.05:
        shape = "upright"
        r = width_view / 2
        front = float(_mn.percentile(XY @ v, 5))                   # 보이는 앞면 (시선 방향 좌표)
        lat = float((_mn.percentile(XY @ s, 99) + _mn.percentile(XY @ s, 1)) / 2)
        center = v * (front + r) + s * lat                         # 둥근 단면 가정: 앞면에서 반지름만큼 안쪽
        width = width_view
    elif H < R["lying_h_max"] and L_long >= R["lying_ratio"] * max(W_short, 1e-3):
        shape = "lying"
        center = c0
        width = W_short
    else:
        shape = "unknown"
        center = c0
        width = width_view
    me = dict(shape=shape, center=_mn.asarray(center, float), width=float(width), height=float(H), z_bot=z_bot, z_top=z_top,
              axis=ax_long, length=L_long, n=int(len(P)), P=P)   # [bench 2026-12-01] P: 눕힌 물체 잡기(가드 찾기)용
    me.update(tilt_axis(P, camp))
    if me["theta"] >= _mn.radians(R["tilt_min_deg"]):              # [2026-12-03] 기운·누운 물체: 축 기준 중심·폭 (서 있는 물체는 위 값 그대로)
        me.update(center=me["center3"][:2], width=me["width_ax"], shape="tilted")
    return me


def tilt_axis(P, camp):
    """[2026-12-03 사용자] 물체 점 -> 3D 긴 축 (위쪽이 +), 기울기 θ (수직에서), 축 위 가운데 점, 축에 수직인 폭, 보이는 길이.
    근거: 썬연료는 길이:지름 = 3:1 이라 점군 주성분(PCA)의 첫 축이 원통 축 (result_tilt_4: 두 시점 중 하나는 8.3° 이내).
    가운데 점: 보이는 반쪽 면의 점 중심은 축에서 2r/π 만큼 카메라 쪽 -> 그만큼 카메라 반대쪽으로 옮김 (GRASP_RULE shell_off).
    ev1: 첫 축 분산 비율 (작으면 축이 흐림)."""
    R = GRASP_RULE
    P = _mn.asarray(P, float)
    c0 = P.mean(0)
    w, V = _mn.linalg.eigh(_mn.cov((P - c0).T))
    a = V[:, 2] * (1.0 if V[2, 2] >= 0 else -1.0)
    theta = float(_mn.arccos(min(1.0, abs(float(a[2])))))
    v = c0 - _mn.asarray(camp, float)
    vp = v - (v @ a) * a
    n = vp / max(float(_mn.linalg.norm(vp)), 1e-9)                 # 축에 수직, 카메라에서 멀어지는 쪽
    s = _mn.cross(a, n)
    t = (P - c0) @ s
    width = float(_mn.percentile(t, 99) - _mn.percentile(t, 1)) + float(R["width_bias"])
    u = (P - c0) @ a
    u0, u1 = float(_mn.percentile(u, 1)), float(_mn.percentile(u, 99))
    c3 = c0 + n * (R["shell_off"] * width / 2) + a * ((u0 + u1) / 2) + s * float((_mn.percentile(t, 99) + _mn.percentile(t, 1)) / 2)
    return dict(axis3=a, theta=theta, center3=c3, width_ax=width - float(R["width_bias"]), length_vis=u1 - u0,
                ev1=float(w[2] / max(float(w.sum()), 1e-12)))


def grasp_from_measure(me):
    """측정 -> 잡는 방식(mode), 잡는 점(x, y, z), 긴 축 (벌림은 GRIPPER.open_for). 규칙만 쓰고 물품 이름은 쓰지 않는다."""
    R = GRASP_RULE
    if me["shape"] == "tilted":                                    # [2026-12-03 사용자] 축 가운데를 축에 수직으로 잡는다 (손목 pitch = θ)
        return dict(mode="tilt", point=_mn.asarray(me["center3"], float), axis=me["axis3"], theta=me["theta"])
    if me["shape"] == "upright":
        z = me["z_bot"] + R["side_h_frac"] * me["height"]
        return dict(mode="side", point=_mn.r_[me["center"], z], axis=me["axis"])
    if me["shape"] == "lying":
        p = me["center"] + me["axis"] * (R["top_axis_frac"] * me["length"])
        z = me["z_bot"] + me["height"] / 2
        return dict(mode="top", point=_mn.r_[p, z], axis=me["axis"])
    return dict(mode=None, point=None, axis=me["axis"])


def hand_mask(P):
    """[2026-12-03 사용자] 지금 손(손목 pitch 축 ~ 손끝, 벌린 손가락 폭) 안의 점: 팔을 뻗고 손목을 돌린 실제 자세(순기구학)로.
    머리 카메라 점에서 뻗은 손·손가락을 지운다 (self_mask 의 팔 상자는 손목 수평 기준이고 위아래 높이 제한이 없어 물품까지 지움)."""
    P = _mn.asarray(P, float).reshape(-1, 3)
    try:
        q = q_named()
        Rh = pose(ROOT + "/base_link")[:3, :3] @ wrist_rot((q["wrist_yaw_joint"], q["wrist_pitch_joint"], q["wrist_roll_joint"]))
        T = (P - pad_world()[0]) @ Rh
        gl = float(AUTO["kin"].get("grip_len", 0.306))
        return (T[:, 0] > -gl - 0.03) & (T[:, 0] < 0.05) & (_mn.abs(T[:, 1]) < 0.10) & (_mn.abs(T[:, 2]) < 0.05)
    except Exception:
        return _mn.zeros(len(P), bool)


VIEW_MOVE_TOL = (0.01, 0.0087)   # [선정] 베이스가 이만큼(1 cm, 0.5°) 넘게 움직였으면 이전 시점 점을 버림 (정지 판정 wait_base_still 보다 넉넉히)
VIEW_KEEP = 4             # [선정] 쌓아 둘 최근 시점 수 (물품이 옮겨지면 옛 점은 씨앗 원통 둘레 거르기에서 빠짐)


async def measure_best(item_cls, near_xy=None, max_d=0.12):
    """손목 카메라로 같은 클래스 마스크들을 재서 near_xy 에 가장 가까운 측정을 돌려준다. 반환 (측정 또는 None, 진단).
    [2026-12-03 사용자, B 방식] 손목 YOLO 마스크 점(씨앗) + 머리 카메라 점 + 앞 시점 점(AUTO["obj_views"]) -> 원통 맞추기 (measure_views).
    팔을 뻗은 채 찍어도 카메라 자세는 찍을 때의 실제 자세, 머리 점에서 손은 hand_mask 로 지운다. 실패하면 이전 방식(measure_item)."""
    try:
        fr = await capture(("wrist", "head"))
        f = fr["wrist"]
        PERC["item_masks_yolo"](f)
    except Exception as ex:                                       # noqa: BLE001
        return None, dict(why="촬영/검출 실패 %r" % ex)
    w_dets = list(PERC["S"].get("yolo_items_dets", []))          # 머리 검출이 덮어쓰기 전에 손목 결과 보관
    AUTO["last_measure_frame"] = dict(rgb=f["rgb"], masks=[m for c, _, m in w_dets if c == item_cls])   # 디버그 이미지용 (GraspTask.measure)
    cand = []
    for c, conf, m in w_dets:
        if c != item_cls:
            continue
        sd, nc = seed_points(f, m, with_core=True)
        if len(sd) < GRASP_RULE["min_pts"]:
            continue
        d = 0.0 if near_xy is None else float(_mn.linalg.norm(_mn.median(sd[:, :2], axis=0) - _mn.asarray(near_xy, float)))
        cand.append((d, sd, m, conf, nc))
    best = None
    if cand:
        d, sd, m, conf, nc = min(cand, key=lambda t: t[0])
        # [2026-12-03 사용자] 머리 카메라도 YOLO: 같은 물품 마스크가 있으면 이름표 붙은 점만 (없으면 이전처럼 근처 점)
        hl = head_item_points(fr.get("head"), item_cls, _mn.median(sd, axis=0)) if "head" in fr else None
        if hl is not None:
            hp = hl[0]
        else:
            hp = near_points(fr["head"], _mn.median(sd, axis=0), FUSE_RULE["size_max"]) if "head" in fr else _mn.zeros((0, 3))
        hp = hp[~hand_mask(hp)]
        # [2026-12-03 사용자] 이전 시점 점은 그때의 베이스 자세 기준 -> 베이스가 움직였으면 어긋난 채 섞임. 움직였으면 버리고 지금 영상의 점만 쓴다.
        #   베이스가 그대로인 시점끼리(둘러보기: 리프트·손목만 바꿈)는 이전처럼 합침. [이전] 항상 최근 VIEW_KEEP 시점을 합침
        _b = base_pose2d()
        _b0 = AUTO.get("obj_views_base")
        _moved = _b0 is None or float(_mn.hypot(_b[0] - _b0[0], _b[1] - _b0[1])) > VIEW_MOVE_TOL[0] or abs(float(wrap(_b[2] - _b0[2]))) > VIEW_MOVE_TOL[1]
        prev = [] if _moved else (AUTO.get("obj_views") or [])[-(VIEW_KEEP - 1):]
        views = prev + [(sd, [hp], nc)]
        me, why, iv = measure_views(views)
        if me is not None:
            AUTO["obj_views"] = views
            AUTO["obj_views_base"] = tuple(float(v) for v in _b)
            dd = 0.0 if near_xy is None else float(_mn.linalg.norm(me["center"] - _mn.asarray(near_xy, float)))
            best = (me, dd, conf)
            src = "fused(시점 %d/%d, 머리 %s %d)" % (iv + 1, len(views), "YOLO" if hl is not None else "근처", len(hp))
            me["certain"], me["certain_why"] = two_camera_check(sd, nc, None if hl is None else hl[0])
        else:
            me = measure_item(f, m)                               # 원통 맞추기 실패 -> 이전 방식
            if me is not None:
                dd = 0.0 if near_xy is None else float(_mn.linalg.norm(me["center"] - _mn.asarray(near_xy, float)))
                best = (me, dd, conf)
                src = "yolo(이전 방식: %s)" % why
    if best is None:                                              # YOLO 가 못 찾으면 깊이만으로 (물품 이름 없이) 앞의 물체를 잰다
        me = measure_points(segment_depth(f, near_xy), _mn.asarray(f["T_wc"], float)[:3, 3])
        if me is not None:
            d = 0.0 if near_xy is None else float(_mn.linalg.norm(me["center"] - _mn.asarray(near_xy, float)))
            best = (me, d, 0.0); src = "depth"
    if best is None:
        return None, dict(why="손목 카메라에서 %s 측정 못 함 (YOLO·깊이 모두)" % item_cls)
    if near_xy is not None and best[1] > max_d:
        return None, dict(why="측정 위치가 %.3f m 떨어짐" % best[1])
    me = best[0]
    return me, dict(src=src, shape=me["shape"], width_mm=round(me["width"] * 1000, 1), height_mm=round(me["height"] * 1000, 1),
                    moved_m=round(best[1], 4), conf=round(float(best[2]), 3), n=me["n"])


# ==============================================================================================
# [2026-12-03 사용자] 점군 기반 측정 (B 방식 1단계): 물체를 숫자 몇 개로 줄이기 전에 '물체 점' 을 모은다.
#   손목 YOLO 마스크 점(씨앗) + 다른 카메라(머리)·다른 시점의 점 -> 겹치는 점은 버리고 새 면만 보탬 -> 원통 맞추기로 물체 점만 가림.
#   근거: 여러 시점 점군을 합치면 한 시점보다 잘 잡음 (Morrison et al. 2018 Multi-View Picking 이 인용한 선행 결과 +9%),
#         원통은 RANSAC 으로 축·반지름을 구함 (Sensors 21(12):4064). 시험 (75° 기운 캔, 둘러보기 자리): 손목만 10.3° -> 머리 합침 2.1°.
#   아직 흐름에 연결하지 않음 (시험 tg_fuse_body.py 로 먼저 확인).
FUSE_RULE = dict(
    size_max=0.20,        # [기준] 집는 물품의 가장 긴 길이 상한 [m] (썬연료 198 mm). 씨앗 깊이 범위 = ± (이 값 / 2 + 2 cm)
    merge_d=0.010,        # [선정] 이 거리 안에 이미 점이 있으면 겹치는 점으로 보고 버림 [m]
    cyl_r=(0.015, 0.060), # [선정] 맞출 원통 반지름 범위 [m] (손가락 최대 벌림 167 mm 의 절반 안)
    cyl_tol=0.005,        # [선정] 원통 면에서 이 거리 안이면 원통 위의 점 [m] (손목 깊이 잡음 2~4 mm)
    n_dir=300,            # [선정] 축 방향 후보 수 (반구 고르게, 간격 약 7°)
    n_tri=40,             # [선정] 방향마다 원 후보 수 (세 점으로 원 하나)
    seed_min=0.5,         # [선정] 씨앗 점 중 이 비율 이상이 원통 위에 있어야 인정
    near_pad=0.015,       # [선정] 보탤 점은 씨앗 원통 면에서 이 거리 안의 것만 [m] (받침면 점이 딸려 오지 않게)
    span_min=1.5,         # [선정] 씨앗 원통 면의 축 방향 길이가 지름 x 이 값보다 짧으면 끝면 위주로 보고 믿지 않음
)


def seed_points(frame, mask, with_core=False):
    """손목 YOLO 마스크 -> 씨앗 점 (월드). 깊이 범위는 반지름이 아니라 물체 길이 기준 (기운 물체의 앞뒤가 잘리지 않게).
    with_core: (점, 핵심 점 수) 를 돌려줌. 핵심 점 = 넓히지 않은 마스크 안 + 마스크 깊이 가운데값 ±5 cm (앞쪽에 놓음).
    [result_lying_b2] 넓힌 마스크·넓은 깊이 범위에 들어온 시트 모서리(캔과 같은 굵기의 둥근 면)에 원통이 맞춰져 가운데가 11 cm 틀림
    -> 원통 고르기 점수는 핵심 점으로만 매긴다 (fit_cylinder n_score)."""
    from scipy.ndimage import binary_dilation
    m0 = _mn.asarray(mask, bool)
    d = frame["depth"]
    dm = d[m0 & _mn.isfinite(d)]
    if dm.size < GRASP_RULE["min_pts"]:
        return _mn.zeros((0, 3))
    band = FUSE_RULE["size_max"] / 2 + 0.02
    dmed = float(_mn.median(dm))
    m = binary_dilation(m0, iterations=GRASP_RULE.get("mask_grow_px", 6)) & _mn.isfinite(d) & (_mn.abs(d - dmed) < band)
    core = m & m0 & (_mn.abs(d - dmed) < GRASP_RULE.get("depth_band", 0.05))
    Pc, _ = PERC["_backproject"](core, d, frame["T_wc"], cam=frame.get("cam"))
    Pr, _ = PERC["_backproject"](m & ~core, d, frame["T_wc"], cam=frame.get("cam"))
    Pc, Pr = _mn.asarray(Pc, float).reshape(-1, 3), _mn.asarray(Pr, float).reshape(-1, 3)
    P = _mn.vstack([Pc, Pr])
    return (P, len(Pc)) if with_core else P


def near_points(frame, c, r):
    """한 카메라 깊이 영상에서 점 c 둘레 r 안의 점 (월드). 이름표 없이 위치만으로 고름 (머리 카메라는 YOLO 가 캔을 못 찾음)."""
    d = frame["depth"]
    if _mn.asarray(d).ndim != 2:
        return _mn.zeros((0, 3))
    P, _ = PERC["_backproject"](_mn.isfinite(d) & (d > 0), d, frame["T_wc"], cam=frame.get("cam"))
    P = _mn.asarray(P, float)
    return P[_mn.linalg.norm(P - _mn.asarray(c, float), axis=1) < r]


def merge_points(A, B, d=None):
    """A 에 B 중 새 점만 보탬 (A 의 어느 점과도 d 넘게 떨어진 점). 반환 (합친 점, 보탠 점 수)."""
    from scipy.spatial import cKDTree
    A, B = _mn.asarray(A, float).reshape(-1, 3), _mn.asarray(B, float).reshape(-1, 3)
    if len(B) == 0:
        return A, 0
    if len(A) == 0:
        return B, len(B)
    dd, _ = cKDTree(A).query(B)
    new = B[dd > (FUSE_RULE["merge_d"] if d is None else d)]
    return _mn.vstack([A, new]), int(len(new))


def _circle_score(Q, tri, r_lim, tol):
    """평면 점 Q(N,2) 와 세 점 묶음 tri(K,3) -> 원 K 개의 (중심, 반지름, 원 위 점 수)."""
    a, b, c = Q[tri[:, 0]], Q[tri[:, 1]], Q[tri[:, 2]]
    dd = 2 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1]) + c[:, 0] * (a[:, 1] - b[:, 1]))
    ok = _mn.abs(dd) > 1e-9
    dd = _mn.where(ok, dd, 1.0)
    a2, b2, c2 = (a ** 2).sum(1), (b ** 2).sum(1), (c ** 2).sum(1)
    ux = (a2 * (b[:, 1] - c[:, 1]) + b2 * (c[:, 1] - a[:, 1]) + c2 * (a[:, 1] - b[:, 1])) / dd
    uy = (a2 * (c[:, 0] - b[:, 0]) + b2 * (a[:, 0] - c[:, 0]) + c2 * (b[:, 0] - a[:, 0])) / dd
    C = _mn.c_[ux, uy]
    r = _mn.linalg.norm(a - C, axis=1)
    ok &= (r > r_lim[0]) & (r < r_lim[1])
    dist = _mn.abs(_mn.linalg.norm(Q[None, :, :] - C[:, None, :], axis=2) - r[:, None])
    n = (dist < tol).sum(1)
    n[~ok] = 0
    return C, r, n


def _plane_basis(a):
    h = _mn.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else _mn.array([0, 1.0, 0])
    e1 = _mn.cross(a, h); e1 /= _mn.linalg.norm(e1)
    return e1, _mn.cross(a, e1)


def fit_cylinder(P, n_seed=None, rng=None, n_score=None):
    """점군 P 에 원통 맞추기 (법선 없이): 축 방향 후보마다 축에 수직인 평면에 점을 내려 원을 찾고, 원 위 점이 가장 많은 방향을 고름.
    n_seed: P 의 앞 n_seed 개가 씨앗(YOLO 마스크) 점. 반환 dict(axis, r, c_axis, on(원통 위 점), seed_frac, n_on) 또는 None."""
    R = FUSE_RULE
    P = _mn.asarray(P, float)
    if len(P) < GRASP_RULE["min_pts"]:
        return None
    rng = rng or _mn.random.RandomState(0)
    Ssrc = P[:n_score] if n_score and n_score >= GRASP_RULE["min_pts"] else P   # 점수는 핵심 점으로만 (seed_points with_core)
    S = Ssrc if len(Ssrc) <= 700 else Ssrc[rng.choice(len(Ssrc), 700, replace=False)]
    c0 = S.mean(0)
    k = _mn.arange(R["n_dir"]) + 0.5                                   # 반구 고르게 (피보나치 격자)
    zz = k / R["n_dir"]; ph = k * _mn.pi * (3 - 5 ** 0.5)
    dirs = _mn.c_[_mn.sqrt(1 - zz ** 2) * _mn.cos(ph), _mn.sqrt(1 - zz ** 2) * _mn.sin(ph), zz]

    def best_for(a, n_tri):
        e1, e2 = _plane_basis(a)
        Q = _mn.c_[(S - c0) @ e1, (S - c0) @ e2]
        C, r, n = _circle_score(Q, rng.randint(0, len(S), (n_tri, 3)), R["cyl_r"], R["cyl_tol"])
        i = int(_mn.argmax(n))
        return int(n[i]), C[i], float(r[i]), (e1, e2)

    best = None
    for a in dirs:
        n, C, r, E = best_for(a, R["n_tri"])
        if best is None or n > best[0]:
            best = (n, a, C, r, E)
    for _ in range(2):                                                 # 고른 방향 둘레를 촘촘히 (±6°, 그다음 ±2°)
        span = _mn.radians(6.0) if _ == 0 else _mn.radians(2.0)
        e1, e2 = _plane_basis(best[1])
        for du in _mn.linspace(-span, span, 5):
            for dv in _mn.linspace(-span, span, 5):
                a = best[1] + du * e1 + dv * e2; a /= _mn.linalg.norm(a)
                n, C, r, E = best_for(a, R["n_tri"] * 2)
                if n > best[0]:
                    best = (n, a, C, r, E)
    n, a, C, r, (e1, e2) = best
    if a[2] < 0:
        a = -a
    Q = _mn.c_[(P - c0) @ e1, (P - c0) @ e2]
    on = _mn.abs(_mn.linalg.norm(Q - C, axis=1) - r) < R["cyl_tol"]
    if on.sum() >= 10:                                                 # 원 위 점으로 최소제곱 원 (Kasa)
        A = _mn.c_[2 * Q[on], _mn.ones(int(on.sum()))]
        sol, *_ = _mn.linalg.lstsq(A, (Q[on] ** 2).sum(1), rcond=None)
        C2, r2 = sol[:2], float(_mn.sqrt(max(sol[2] + sol[:2] @ sol[:2], 1e-9)))
        if R["cyl_r"][0] < r2 < R["cyl_r"][1]:
            C, r = C2, r2
            on = _mn.abs(_mn.linalg.norm(Q - C, axis=1) - r) < R["cyl_tol"]
    c_axis = c0 + C[0] * e1 + C[1] * e2
    ns = len(P) if n_seed is None else int(n_seed)
    return dict(axis=a, r=float(r), c_axis=c_axis, on=on, n_on=int(on.sum()), seed_frac=float(on[:ns].mean()) if ns else 0.0)


def _axial_run(u_on, u_seed, bin_w=0.01, frac=0.3):
    """원통 면 위 점의 축 방향 범위: 씨앗이 있는 곳에서 이어진 구간만 (1 cm 칸, 칸의 점 수가 가운데값의 frac 이상인 동안).
    원통을 길게 늘인 면이 받침면과 만나는 곳의 점이 범위를 늘리지 않게 한다 (합성 시험: 축 가운데가 19~25 mm 밀림 -> 2 mm)."""
    lo = float(u_on.min())
    h, e = _mn.histogram(u_on, bins=_mn.arange(lo, float(u_on.max()) + bin_w, bin_w))
    if len(h) == 0:
        return lo, float(u_on.max())
    i = int(_mn.clip((u_seed - lo) // bin_w, 0, len(h) - 1))
    need = max(2.0, frac * float(_mn.median(h[h > 0])))
    i0 = i1 = i
    while i0 > 0 and h[i0 - 1] >= need:
        i0 -= 1
    while i1 < len(h) - 1 and h[i1 + 1] >= need:
        i1 += 1
    sel = u_on[(u_on >= e[i0]) & (u_on <= e[i1 + 1])]
    return float(_mn.percentile(sel, 1)), float(_mn.percentile(sel, 99))


def measure_fused(seed, extra=(), camp=None, n_core=None):
    """씨앗 점 + 보탤 점 묶음들 -> 원통 맞추기 -> 측정 dict (measure_points 와 같은 키 + P_obj, fit) 또는 (None, 이유).
    extra: 다른 카메라·시점의 점 (near_points). 겹치는 점은 버린다. 물체 점 = 원통 면 위 점 + 원통 안쪽 점 (끝면)."""
    R = FUSE_RULE
    seed = _mn.asarray(seed, float).reshape(-1, 3)
    if len(seed) < GRASP_RULE["min_pts"]:
        return None, "씨앗 점 부족 %d" % len(seed)
    # [result_fuse_1 수정] 먼저 씨앗(YOLO 가 고른 점)만으로 원통을 맞추고, 보탤 점은 그 원통 둘레의 것만 받아 다시 맞춘다.
    #   [이전] 씨앗 + 둘레 20 cm 의 머리 카메라 점을 한꺼번에 맞춤 -> 시트 점이 많아 엉뚱한 원통이 뽑힘 (12 중 9 실패)
    nc = n_core if n_core and n_core >= GRASP_RULE["min_pts"] else len(seed)
    fit0 = fit_cylinder(seed, n_seed=nc, n_score=nc)
    if fit0 is None or fit0["seed_frac"] < R["seed_min"]:
        return None, "원통 맞추기 실패 (씨앗 중 원통 위 %.2f)" % (0.0 if fit0 is None else fit0["seed_frac"])
    u_s = (seed - fit0["c_axis"]) @ fit0["axis"]
    span = float(_mn.percentile(u_s[fit0["on"]], 99) - _mn.percentile(u_s[fit0["on"]], 1))
    if span < R["span_min"] * 2 * fit0["r"]:
        # [result_fuse_2] 끝면 위주로 보이면 원통 면이 짧아 축이 엉뚱하게 나옴 (x 90° 수평: 축 오차 88.8°, 보이는 길이 63 mm < 폭 72 mm)
        # [result_lying_b1 수정] 그때는 씨앗을 '위치'로만 쓰고, 씨앗 둘레(물품 반 길이 + 2 cm)의 다른 카메라 점까지 합쳐 원통을 맞춘다.
        #   맞춘 원통의 축 선분이 씨앗 가운데를 지나야 인정. [이전] 바로 실패 -> 머리 카메라가 몸통 전체(509 점)를 봐도 쓰지 못함
        # [result_lying_c1 수정] 둘레 점을 통째로 맞추면 캔이 걸친 시트 볼스터(둥근 면)에 원통이 맞춰짐 (길이 264 mm, 씨앗에서 60 mm 벗어남).
        #   -> 축 방향 후보 (씨앗 원통 축, 씨앗 핵심 점의 판 법선 = 끝면이면 축) 마다 씨앗에서 그 방향으로 뻗은 관(반지름 + 1.2 cm, 길이 size_max)
        #      안의 다른 카메라 점만 모으고, 원통 면 위 점이 가장 많은 후보로 다시 맞춘다. 맞춘 축이 후보와 25° 넘게 다르면 버림.
        core = seed[:nc]
        sc = core.mean(0)
        wv, Vv = _mn.linalg.eigh(_mn.cov((core - sc).T))
        cands = [fit0["axis"]] + ([Vv[:, 0]] if wv[0] / max(float(wv.sum()), 1e-12) < 0.08 else [])
        E_all = _mn.vstack([_mn.asarray(E, float).reshape(-1, 3) for E in extra]) if len(extra) else _mn.zeros((0, 3))
        best2 = None
        for a0 in cands:
            for sg in (1.0, -1.0):
                n_ = sg * _mn.asarray(a0, float) / _mn.linalg.norm(a0)
                d = E_all - sc
                u = d @ n_
                rad = _mn.linalg.norm(d - _mn.outer(u, n_), axis=1)
                K_ = E_all[(rad < fit0["r"] + 0.012) & (u > -0.01) & (u < R["size_max"])]
                if len(K_) < GRASP_RULE["min_pts"]:
                    continue
                f2 = fit_cylinder(K_)
                if f2 is None or math_acos_deg(abs(float(f2["axis"] @ n_))) > 25.0:
                    continue
                if best2 is None or f2["n_on"] > best2[0]["n_on"]:
                    best2 = (f2, K_)
        if best2 is None:
            return None, "끝면 위주 (원통 면 길이 %.0f mm < 지름 x %.1f), 관 안 다른 카메라 점으로도 원통 없음" % (span * 1000, R["span_min"])
        fit2, K_ = best2
        P2 = _mn.vstack([seed, K_])
        d2 = P2 - fit2["c_axis"]
        on2 = _mn.abs(_mn.linalg.norm(d2 - _mn.outer(d2 @ fit2["axis"], fit2["axis"]), axis=1) - fit2["r"]) < R["cyl_tol"]
        return _finish_fused(P2, fit2["axis"], fit2["r"], fit2["c_axis"], on2, len(seed),
                             dict(r=round(fit2["r"], 4), n_on=int(fit2["n_on"]), seed_frac=None, added=[len(K_)], n_all=int(len(P2)), end_on=True),
                             run=False)
    P, added = seed, []
    d0 = seed - fit0["c_axis"]; us = (d0 @ fit0["axis"])[fit0["on"]]
    for E in extra:
        E = _mn.asarray(E, float).reshape(-1, 3)
        if len(E):
            de = E - fit0["c_axis"]; ue = de @ fit0["axis"]
            re = _mn.linalg.norm(de - _mn.outer(ue, fit0["axis"]), axis=1)
            # [result_fuse_2 수정] 축 방향으로는 '물품 최대 길이' 안까지만 받음 (씨앗 범위 + 남은 길이). [이전] 양쪽으로 size_max 씩 더 받아
            #   누운 캔 원통의 연장선이 받침면과 닿는 줄의 점이 들어와 길이 197~287 mm, 가운데가 축 방향으로 32~70 mm 밀림
            E = E[(re < fit0["r"] + R["near_pad"]) & (ue > us.max() - R["size_max"]) & (ue < us.min() + R["size_max"])]
        P, k = merge_points(P, E)
        added.append(k)
    fit = fit_cylinder(P, n_seed=nc) if sum(added) else fit0
    if fit is None or fit["seed_frac"] < R["seed_min"]:
        fit, P, added = fit0, seed, [0 for _ in added]               # 보탠 점이 맞춤을 흐리면 씨앗만으로
    a, r, ca = fit["axis"], fit["r"], fit["c_axis"]
    return _finish_fused(P, a, r, ca, fit["on"], len(seed), dict(r=round(r, 4), n_on=fit["n_on"], seed_frac=round(fit["seed_frac"], 3),
                                                                 added=added, n_all=int(len(P))))


def math_acos_deg(c):
    return float(_mn.degrees(_mn.arccos(min(1.0, max(-1.0, c)))))


def _finish_fused(P, a, r, ca, on, n_seed, fitinfo, run=True):
    """원통 (축 a, 반지름 r, 축 위 점 ca) + 점 -> 측정 dict. 축 방향 범위는 씨앗에서 이어진 원통 면 구간 (_axial_run)."""
    R = FUSE_RULE
    if a[2] < 0:
        a = -a
    d = P - ca
    u = d @ a
    rad = _mn.linalg.norm(d - _mn.outer(u, a), axis=1)
    us = u[:n_seed][on[:n_seed]] if on[:n_seed].any() else u[:n_seed]
    if run:
        u0, u1 = _axial_run(u[on], float(_mn.median(us)))
    else:                                                          # 끝면 위주: 관(물품 길이 안)으로 이미 거른 점 -> 원통 면 점 전체 범위 (씨앗·다른 카메라 점 밀도가 달라 이어진 구간이 끊김)
        u0, u1 = float(_mn.percentile(u[on], 1)), float(_mn.percentile(u[on], 99))
    obj = (rad < r + R["cyl_tol"]) & (u > u0 - 0.01) & (u < u1 + 0.01)
    Po = P[obj]
    if len(Po) < 10:
        return None, "물품 점 부족 %d" % len(Po)
    c3 = ca + a * ((u0 + u1) / 2)
    theta = float(_mn.arccos(min(1.0, abs(float(a[2])))))
    ah = _mn.array([a[0], a[1]]); ah = ah / max(float(_mn.linalg.norm(ah)), 1e-9)
    me = dict(shape="tilted" if theta >= _mn.radians(GRASP_RULE["tilt_min_deg"]) else "upright",
              center=c3[:2].copy(), width=2 * r, height=float(_mn.percentile(Po[:, 2], 99) - _mn.percentile(Po[:, 2], 1)),
              z_bot=float(_mn.percentile(Po[:, 2], 1)), z_top=float(_mn.percentile(Po[:, 2], 99)), axis=ah, length=u1 - u0,
              n=int(len(Po)), P=Po, P_all=P, axis3=a, theta=theta, center3=c3, width_ax=2 * r, length_vis=u1 - u0, fit=fitinfo)
    return me, None


def measure_views(views):
    """[2026-12-03] 여러 시점 측정 합치기: views = [(씨앗 점, [보탤 점들])]. 씨앗마다 맞춰 보고 원통 면이 가장 길게 보인 시점을 씨앗으로,
    나머지 시점의 씨앗·보탤 점은 그 원통 둘레의 것만 보탠다. [result_fuse_2] 첫 시점을 무조건 씨앗으로 쓰면 끝면 위주 시점이 전체를 망침
    (x 90°: 두 시점 합친 축 오차 88.7°). 반환 (측정, 이유, 고른 시점 번호)."""
    best, whys = None, []
    views = [tuple(v) + (None,) * (3 - len(v)) for v in views]       # (씨앗, 보탤 점들, 핵심 점 수)
    for i, (sd, ex, nc) in enumerate(views):
        me, why = measure_fused(sd, ex, n_core=nc)                   # [result_lying_b1] 끝면 위주 시점도 자기 머리 점으로 살릴 수 있게
        whys.append(why)
        if me is not None and (best is None or me["length_vis"] > best[0]["length_vis"]):
            best = (me, i)
    if best is None:
        return None, "; ".join(w for w in whys if w), None
    i = best[1]
    extra = list(views[i][1])
    for k, (sd, ex, nc) in enumerate(views):
        if k != i:
            extra += [sd] + list(ex)
    me, why = measure_fused(views[i][0], extra, n_core=views[i][2])
    return (me, why, i) if me is not None else (best[0], None, i)


# ==============================================================================================
# [2026-12-03 사용자] 머리 카메라 YOLO + 두 카메라 일치 확인 + (불확실하면) 위에서 내려다보기 측정 (top_look.py 가 부름)
HEAD_RULE = dict(
    pick_r=0.15,          # [선정] 머리 마스크 점 가운데가 손목 씨앗 가운데에서 이 거리 안이면 같은 물품 [m]
    erode_px=1,           # [근거: 마스크는 가장자리에서 옆 면으로 번짐 -> 깎아서 씀 (ObjectCarver 2024 등)] 머리 마스크 깎기 [px]
    agree_deg=10.0,       # [선정] 두 카메라 축 차이 허용 [deg] (측정 성공 기준과 같은 값)
    agree_m=0.02,         # [선정] 두 카메라 가운데 차이 허용 [m]
)


def labeled_points(frame, mask, erode_px=1, cam=None):
    """마스크(깎아서) + 마스크 깊이 가운데값 ± (size_max/2 + 2 cm) 안 점 (월드)."""
    from scipy.ndimage import binary_erosion
    m = _mn.asarray(mask, bool)
    if erode_px > 0:
        m = binary_erosion(m, iterations=int(erode_px))
    d = _mn.asarray(frame["depth"])
    dm = d[m & _mn.isfinite(d)]
    if dm.size < GRASP_RULE["min_pts"]:
        return _mn.zeros((0, 3))
    m = m & _mn.isfinite(d) & (_mn.abs(d - float(_mn.median(dm))) < FUSE_RULE["size_max"] / 2 + 0.02)
    P, _ = PERC["_backproject"](m, d, frame["T_wc"], cam=cam or frame.get("cam"))
    return _mn.asarray(P, float).reshape(-1, 3)


def head_item_points(frame, item_cls, near_c):
    """머리 RGB 에 YOLO -> 같은 클래스 마스크 중 near_c(손목 씨앗 가운데)에 가까운 것의 점. 반환 (점, 신뢰도) 또는 None."""
    if frame is None or _mn.asarray(frame.get("depth")).ndim != 2:
        return None
    try:
        PERC["item_masks_yolo"](frame)
    except Exception:                                             # noqa: BLE001
        return None
    best = None
    for c, conf, m in PERC["S"].get("yolo_items_dets", []):
        if c != item_cls:
            continue
        P = labeled_points(frame, m, HEAD_RULE["erode_px"], cam=frame.get("cam", "head"))
        if len(P) < GRASP_RULE["min_pts"]:
            continue
        d = float(_mn.linalg.norm(_mn.median(P, axis=0) - _mn.asarray(near_c, float)))
        if d < HEAD_RULE["pick_r"] and (best is None or d < best[2]):
            best = (P, float(conf), d)
    return None if best is None else best[:2]


def two_camera_check(sd, nc, hp):
    """손목만으로 맞춘 원통과 머리(이름표 점)만으로 맞춘 원통이 같은가 -> (확실한가, 이유).
    한 카메라만 있거나 끝면 위주·이전 방식이면 불확실 (그럴 때 위에서 내려다보기)."""
    R = HEAD_RULE
    if hp is None or len(hp) < GRASP_RULE["min_pts"]:
        return False, "머리 카메라 검출 없음"
    mw, ww = measure_fused(sd, [], n_core=nc)
    mh, wh = measure_fused(hp, [], n_core=len(hp))
    if mw is None or mh is None:
        return False, "한 카메라 원통 실패 (손목: %s / 머리: %s)" % (ww, wh)
    if mw.get("fit", {}).get("end_on") or mh.get("fit", {}).get("end_on"):
        return False, "끝면 위주"
    aw, ah = _mn.asarray(mw["axis3"], float), _mn.asarray(mh["axis3"], float)
    dang = float(_mn.degrees(_mn.arccos(min(1.0, abs(float(aw @ ah))))))
    dc = float(_mn.linalg.norm(_mn.asarray(mw["center3"], float) - _mn.asarray(mh["center3"], float)))
    ok = dang <= R["agree_deg"] and dc <= R["agree_m"]
    return ok, "두 카메라 축 차 %.1f° 가운데 차 %.0f mm" % (dang, dc * 1000)
