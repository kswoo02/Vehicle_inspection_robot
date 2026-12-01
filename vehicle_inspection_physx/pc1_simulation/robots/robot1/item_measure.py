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
    open_margin=0.015,    # [기존 값] 벌림: 패드 간격 = 측정 폭 + 양쪽 이 값
    depth_off=-0.011,     # [사용자 결정 2026-12-01] 잡는 깊이 = 측정 폭을 쥘 때의 흡착컵 중심선 + 이 값 [m] (- 는 손바닥 쪽). [이전] -0.014 (미션 3회 중 운반 중 놓침), 그 전 -0.004
                          #   시험대 썬연료 3회씩: -4 mm 3/3(점수 4.0) / 0 mm 1/3 / +4 mm 0/3 / +8 mm 1/3. 확인 5회 4/5 (합계 7/8)
    upright_ratio=1.3,    # [선정] 높이 / 폭 >= 이 값 이고 주축이 세로면 upright
    lying_ratio=2.0,      # [선정] 길이 / 폭 >= 이 값 이고 높이 < lying_h_max 면 lying
    lying_h_max=0.04,     # [선정] 눕힌 물체 최대 높이 [m]
    top_seg_above=0.003,  # [선정] 위에서 볼 때 받침면 위 이 높이부터 물체 (얇은 칼날 5.6 mm 포함)
    top_r_obj=0.20,       # [선정] 위에서 볼 때 물체 점을 모을 반경 [m] (긴 물체 23 cm)
    min_pts=40,           # [선정] 측정에 쓸 최소 점 수
    mask_grow_px=6,       # [선정] YOLO 마스크 넓힘 [px] (가장자리가 안쪽으로 나오는 것 보정)
    depth_band=0.05,      # [선정] 넓힌 마스크에서 남길 깊이 범위: 마스크 중앙 깊이 ± 이 값 [m]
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
    return dict(shape=shape, center=_mn.asarray(center, float), width=float(width), height=float(H), z_bot=z_bot, z_top=z_top,
                axis=ax_long, length=L_long, n=int(len(P)), P=P)   # [bench 2026-12-01] P: 눕힌 물체 잡기(가드 찾기)용


def grasp_from_measure(me):
    """측정 -> 잡는 방식(mode), 잡는 점(x, y, z), 벌림 폭, 긴 축. 규칙만 쓰고 물품 이름은 쓰지 않는다."""
    R = GRASP_RULE
    if me["shape"] == "upright":
        z = me["z_bot"] + R["side_h_frac"] * me["height"]
        return dict(mode="side", point=_mn.r_[me["center"], z], open_w=me["width"] + 2 * R["open_margin"], axis=me["axis"])
    if me["shape"] == "lying":
        p = me["center"] + me["axis"] * (R["top_axis_frac"] * me["length"])
        z = me["z_bot"] + me["height"] / 2
        return dict(mode="top", point=_mn.r_[p, z], open_w=me["width"] + 2 * R["open_margin"], axis=me["axis"])
    return dict(mode=None, point=None, open_w=None, axis=me["axis"])


async def measure_best(item_cls, near_xy=None, max_d=0.12):
    """손목 카메라로 같은 클래스 마스크들을 재서 near_xy 에 가장 가까운 측정을 돌려준다. 반환 (측정 또는 None, 진단)."""
    try:
        fr = await capture(("wrist",))
        f = fr["wrist"]
        PERC["item_masks_yolo"](f)
    except Exception as ex:                                       # noqa: BLE001
        return None, dict(why="촬영/검출 실패 %r" % ex)
    best = None
    for c, conf, m in PERC["S"].get("yolo_items_dets", []):
        if c != item_cls:
            continue
        me = measure_item(f, m)
        if me is None:
            continue
        d = 0.0 if near_xy is None else float(_mn.linalg.norm(me["center"] - _mn.asarray(near_xy, float)))
        if best is None or d < best[1]:
            best = (me, d, conf)
    src = "yolo"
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


def cup_x_now():
    """지금 손가락 각도에서 흡착컵 중심(기준점)의 그리퍼 좌표 x (grasp_center_link 기준, 손가락 방향) [m]."""
    Gi = _mn.linalg.inv(pose(GRASP))
    xs = []
    for sd in ("left", "right"):
        Tf = pose(ROOT + "/gripper_fingertip_%s_link" % sd)
        c = Tf[:3, :3] @ T_["pad_local"][sd] + Tf[:3, 3]
        xs.append(float((Gi @ _mn.r_[c, 1.0])[0]))
    return float(_mn.mean(xs))


def apply_grasp_depth(width):
    """[official 2026-12-01] 잡는 깊이를 고정값이 아니라 측정 폭에서 정한다: 그 폭을 쥘 때 손가락 각도 -> 컵 중심선 x + depth_off.
    PAD_IN_GRASP(잡는 점)와 운동학 상수 PAD_X0 를 함께 옮긴다. 반환 진단 dict."""
    global PAD_IN_GRASP
    gt = sorted(AUTO.get("pad_gap_tab") or [], key=lambda t: t[0])
    ct = sorted(AUTO.get("cup_x_tab") or [], key=lambda t: t[0])
    if not gt or not ct:
        return dict(applied=False, why="표 없음")
    i0 = min(range(len(gt)), key=lambda i: gt[i][1])                  # 간격 최소 각도부터 (그 아래는 손가락이 엇갈림)
    qs, gs = [t[0] for t in gt[i0:]], [t[1] for t in gt[i0:]]
    q_hold = float(_mn.interp(float(width), gs, qs))
    cx = float(_mn.interp(q_hold, [t[0] for t in ct], [t[1] for t in ct]))
    new_x = cx + float(GRASP_RULE["depth_off"])
    dx = new_x - float(PAD_IN_GRASP[0])
    PAD_IN_GRASP = _mn.array([new_x, 0.0, 0.0])
    AUTO["kin"]["PAD_X0"] = float(AUTO["kin"]["PAD_X0"] + dx)
    return dict(applied=True, q_hold=round(q_hold, 4), cup_x_mm=round(cx * 1000, 1), grasp_x_mm=round(new_x * 1000, 1), moved_mm=round(dx * 1000, 1))


async def measure_top(near_xy=None):
    """[official 2026-12-01] 위에서 본 손목 깊이로 물체를 잰다 (물품 이름 없음). 반환 (측정 또는 None, 진단)."""
    fr = await capture(("wrist",))
    f = fr["wrist"]
    P = segment_depth(f, near_xy, r_obj=GRASP_RULE["top_r_obj"], above=GRASP_RULE["top_seg_above"])
    me = measure_points(P, _mn.asarray(f["T_wc"], float)[:3, 3])
    if me is None:
        return None, dict(why="위에서 측정 못 함", n=int(len(P)))
    return me, dict(shape=me["shape"], width_mm=round(me["width"] * 1000, 1), height_mm=round(me["height"] * 1000, 1),
                    length_mm=round(me["length"] * 1000, 1), n=me["n"])
