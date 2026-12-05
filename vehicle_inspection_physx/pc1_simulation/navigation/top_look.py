"""[2026-12-03 사용자] 위에서 내려다보기 측정: 둘러보기에서 모양이 불확실하면(두 카메라가 다르거나 한쪽만 봄, 끝면 위주)
검출된 위치 위로 팔을 뻗고 손목을 90° 숙여 손목 카메라로 내려다보며 점군을 잰다.
  근거: 안 보이는 각도에서 추측하기보다 보이는 시점으로 가서 본다 (다음 시점 고르기: Breyer et al. IROS 2022 Closed-Loop NBV;
        Stretch 4 grasping demo 의 손목 카메라 시각 서보). 위에서 보면 누운 물체의 몸통 전체가 보이고, 받침면(시트·매트)과는 높이로 나뉜다.
  흐름: 자세 계획(베이스·리프트·팔, 우리 여유 검사) -> 진입 시작점 -> 리프트 -> 곧게 진입 -> 팔 뻗기 -> 손목 90° -> 찍기 -> 되돌아 나옴.
setup_auto.py 가 grasp_task.py 다음에 같은 전역 공간으로 exec 한다. 쓰는 전역: auto_mission (nav, straight, raise_safely, wait_base_still,
fold_arm, log, PRM), auto_core (approach_line, arm_clearance_pose, carriage_clear, wrist_rot, rot2, wrap), item_measure (labeled_points,
measure_fused), stretch (q_named, pose, pad_world, arm_targets, joints, ROOT), gripper (GRIPPER, GRIP_MAX).
"""
import math

import numpy as np

TOP_PRM = dict(
    standoff=0.30,        # [선정] 카메라 ~ 물품 윗면 높이 [m]. OAK-D SR 최소 거리 0.10 m, 세로 화각 55° -> 0.30 m 에서 약 0.31 m 가 한 장면 (20 cm 캔 + 여유)
    yaw_span_deg=35,      # [기존 grasp_search 값] 베이스 방향 탐색 범위
    yaw_step_deg=5,
    ext_step=0.02,
    item_pad=0.08,        # [선정 2026-12-03] 내려다볼 때 물품 점으로 보고 손 장애물에서 빼는 범위 (측정 원통 + 이 값). 불확실한 측정 오차(시험대 7.5 cm)까지
    m_arm=0.05,           # [선정] 내려다보는 자세의 팔·손 여유 [m] (정지 자세, 천천히 들어감. 잡기 m_arm 0.10 의 절반)
    seg_r=0.14,           # [선정] 깊이로 나눌 때 볼 반경 (검출 위치 둘레, 물품 반 길이 + 4 cm) [m]
    yolo_r=0.40,          # [사용자 2026-12-03 저녁] 판정은 YOLO + 카메라 상대좌표. 보러 간 자리(라이다 덩어리 등)는 '어디를 볼지' 분기일 뿐이라
                          #   YOLO 가 찾은 물품은 그 자리에서 이만큼 떨어져 있어도 YOLO 위치로 잰다 (≈ 0.70 m 에서 화면 반 폭).
                          #   [이전] seg_r 0.14 안만: 앞 매트 시험에서 라이다 자리가 15 cm 어긋나 YOLO 0.83 을 버리고 받침면 점으로 잼 (오차 151 mm)
    above=0.012,          # [선정] 받침면보다 이만큼 높으면 물품 점 [m] (손목 깊이 잡음 2~4 mm 의 3배)
    erode_px=2,           # [근거: 마스크 가장자리 번짐 -> 깎기 (ObjectCarver 2024)] YOLO 마스크 깎기 [px]
    lift_max=1.20,        # Stretch 리프트 범위 [m] (lift_joint 상한 1.2 확인 2026-12-03 사용자. [이전] 1.10)
    # [2026-12-03 사용자] 덜 다가가서 비스듬히 보기 + 될 수 있는 대로 멀리(높이)서 보기 + 그래도 못 찾으면 영상을 줄여 다시 검출
    #   근거 (12-03 저장 영상 실험): 0.30 m 바로 위 영상은 YOLO 검출 0, 같은 영상을 40% 로 줄이면 sunfuel 0.88 / 0.67 (60% 는 0) -> 화면 속 크기 문제
    # [사용자 2026-12-03 저녁] 거리 0.70 m 는 그대로 두고 자세가 안 나오면 보는 각을 낮춰(보정) 차에서 더 떨어져서 봄.
    #   근거 (차 앞문 계획 시험, 시트 위 캔): 60° 는 카메라 높이 1.25 m -> 손이 차 지붕 안쪽(1.355 m)에 닿음 (팔·손 여유 최대 0.014 m),
    #   0.80 m 는 더 높아져 0.000, 0.90 m 부터 리프트 범위 밖. 45° 는 0.5~1.0 m 모두 자세 있음 (팔 여유 0.11~0.20 m), 30° 도 있음.
    #   [직전] (60.0,) [그 전] (60, 45, 90)
    pitches_deg=(60.0, 45.0, 30.0),
    dists=(0.70,),                    # [사용자 2026-12-03] 카메라 ~ 물품 거리 [m]: 0.70 m ("0.50 은 너무 가까움"). [직전] (0.50,)
    rescales=(0.4, 0.6),              # 검출이 없을 때 영상을 이 비율로 줄여 다시 검출. [사용자 2026-12-03] 검출된 40% 를 먼저. [직전] (0.6, 0.4)
)
TOP_WRIST = (0.0, math.pi / 2, 0.0)
# [사용자 2026-12-03 저녁] 객체 검출 단계(위에서 보기)에서만 리프트·팔·손목을 최대 속도로. 잡기·들기·물품 든 채 접기는 기존 속도 그대로.
#   리프트 0.5 m/s, 팔 0.7 m/s = Stretch 4 데이터시트 (Rev5) 동작 속도. 팔은 4마디가 나눠 움직이므로 마디당 0.7/4.
#   손목: 데이터시트에 각속도 없음 -> Hello Robot 포럼의 시뮬레이션 값 171°/s (이전 기종 값일 수 있음) = 3.0 rad/s. URDF 값 12 rad/s 는 쓰지 않음.
#   move() 는 관절별 최고 속도를 이 값으로 맞춘다 (T = 1.5 * 거리 / 속도).
DETECT_SPEED = dict(lift=0.5, arm=0.7 / 4, wrist=3.0)

# [2026-12-04 사용자 "다시 측정한 값이 더 정확하다는 판정을 내야"] 위에서 다시 잰 값을 쓸지: 잰 폭·길이가 그 물품 크기에 맞을 때만.
#   근거 (12-04 까지 기록 15건, 첫 측정·다시 잰 값·실제 위치가 같이 있는 것): 폭 52~70 mm 이고 길이 210 mm 이하인 11건은 중심 오차 2.3~10.0 mm,
#   벗어난 4건 (폭 74·79 mm + 길이 247·248 mm / 폭 47 mm 2건) 은 13.0 / 26.6 / 64.7 / 65.5 mm. 길이가 짧은 쪽은 한쪽 끝이 가려진 것일 수 있어 제한 없음.
#   mask_r: 크기가 안 맞으면 솟은 점 덩어리를 YOLO 마스크 점 가까이(이 거리 안)로 줄여 한 번 더 잼 (시트 받침이 한 덩어리로 묶이는 경우).
#   표에 없는 물품은 판정 없이 통과 (이전과 같음).
TOP_SIZE = dict(sunfuel=dict(w=(0.052, 0.070), l_max=0.210), mask_r=0.015)


def top_size_ok(me, item_cls):
    """위에서 잰 값이 물품 크기에 맞나. 반환 (맞음, 이유)."""
    S = TOP_SIZE.get(item_cls)
    if me is None or not isinstance(S, dict):
        return True, None
    w, L = float(me["width"]), float(me.get("length_vis") or 0.0)
    if not (S["w"][0] <= w <= S["w"][1]):
        return False, "폭 %.0f mm (기준 %.0f~%.0f)" % (w * 1000, S["w"][0] * 1000, S["w"][1] * 1000)
    if L > S["l_max"]:
        return False, "길이 %.0f mm (기준 %.0f 이하)" % (L * 1000, S["l_max"] * 1000)
    return True, None


async def cam_in_hand():
    """손목 카메라 위치를 손 좌표(패드 기준)로 (한 번 재서 보관). 카메라는 손에 고정 -> 어떤 자세에서 재도 같다."""
    if AUTO.get("cam_in_hand") is not None:
        return AUTO["cam_in_hand"]
    fr = await capture(("wrist",))
    q = q_named()
    Rh = pose(ROOT + "/base_link")[:3, :3] @ wrist_rot((q["wrist_yaw_joint"], q["wrist_pitch_joint"], q["wrist_roll_joint"]))
    c = np.asarray(fr["wrist"]["T_wc"], float)[:3, 3]
    AUTO["cam_in_hand"] = Rh.T @ (c - pad_world()[0])
    log("손목 카메라 위치 (손 좌표)", cam=np.round(AUTO["cam_in_hand"], 3).tolist())
    return AUTO["cam_in_hand"]


def top_look_plan(item, grid, K, into_yaw, cih, discs=(), dists=None):
    """[2026-12-03 사용자] 보는 각(pitches_deg)·거리(dists) 를 앞에서부터: 자세가 나오는 첫 조합. 반환 (계획 또는 None, 시도 기록)."""
    tried_all = []
    for p_deg in TOP_PRM["pitches_deg"]:
        for d in (dists or TOP_PRM["dists"]):
            best, tried = top_look_plan_one(item, grid, K, into_yaw, cih, discs, math.radians(p_deg), d)
            tried_all += tried
            if best is not None:
                best.update(pitch_deg=p_deg, dist=d)
                return best, tried_all
    return None, tried_all


def top_look_plan_one(item, grid, K, into_yaw, cih, discs, pitch, dist):
    """손목을 pitch 만큼 숙였을 때 카메라가 물품 윗면 가운데에서 보는 방향 반대로 dist 떨어진 곳에 오는 베이스·리프트·팔 길이. 여유가 가장 큰 것.
    보는 방향 = 손가락 방향 (손목 회전의 x 축). pitch 90° 면 물품 바로 위 (이전 방식: standoff)."""
    T = TOP_PRM
    TOP_WRIST = (0.0, float(pitch), 0.0)
    c = np.asarray(item_c3(item), float)
    R_t = wrist_rot(TOP_WRIST)
    off = np.asarray(K["pad_off"](TOP_WRIST), float)
    cam_b = off + R_t @ np.asarray(cih, float)                     # 손목 0 패드 기준 카메라 (베이스 좌표)
    view_b = R_t[:, 0]                                             # 보는 방향 (베이스 좌표; 아래를 보면 z 가 음수)
    z_cam = float(item["z_top"]) - dist * float(view_b[2])
    back = dist * float(np.hypot(view_b[0], view_b[1]))            # 물품에서 수평으로 물러난 거리
    lift = z_cam - K["base_z"] - K["PAD_DZ"] - cam_b[2]
    tried, best = [], None
    if not (0.0 <= lift <= T["lift_max"]):
        return None, [("리프트 범위 밖 %.2f" % lift,)]
    pad_z = K["base_z"] + K["PAD_DZ"] + lift + off[2]
    P_loc = grid.pts3
    if len(P_loc):
        P_loc = P_loc[np.hypot(P_loc[:, 0] - c[0], P_loc[:, 1] - c[1]) < TILT_PRM["near_r"]]
    gh = GRIP_HALF_W                                               # 손가락 활짝 (내려다볼 때 시야 확보)
    for dyaw in np.arange(-T["yaw_span_deg"], T["yaw_span_deg"] + 1e-6, T["yaw_step_deg"]):
        yaw = wrap(into_yaw + math.radians(dyaw))
        Rm = rot2(yaw)
        for ext in np.arange(K["ext_min"], K["ext_max"] + 1e-6, T["ext_step"]):
            base = c[:2] - Rm @ np.array([K["PAD_X0"] + ext + cam_b[0] + back, K["PAD_Y"] + cam_b[1]])
            if not grid.inside(base):
                continue
            ok_w, why_w, _ = K["wrist_ok"](lift, ext, *TOP_WRIST)
            if not ok_w:
                tried.append((dyaw, round(ext, 3), "손목 한계: %s" % why_w)); continue
            # [2026-12-04 사용자 "필요없는 예외처리 다 빼", GRASP_CRITERIA.md] 통일: 베이스 여유를 집기 계획과 같은 함수 base_clear (실제 점 + 주행기 규칙) 로 (P1·P3).
            #   [이전] c_base = min(grid.clearance_with(base, discs) - K["r_base"], carriage_clear(grid, base, K, lift, yaw))
            c_base = min(base_clear(grid, base, K, discs, th=yaw), carriage_clear(grid, base, K, lift, yaw))
            if c_base < PRM["m_base"]:
                _w = base_why(grid, base, K, discs, th=yaw, lift=lift, yaw=yaw)   # [2026-12-05 로그] 막은 부분. [직전] "베이스 여유 %.3f" % c_base
                tried.append((dyaw, round(ext, 3), "베이스 여유 %.3f: %s" % (c_base, why_txt(_w)))); continue
            # 내려다보는 자세 + 손목 수평으로 뻗는 길 + 숙이는 중간 (30°, 60°): 손·팔 여유
            c_min = 99.0
            for w in ((0.0, 0.0, 0.0), (0.0, pitch / 3, 0.0), (0.0, 2 * pitch / 3, 0.0), TOP_WRIST):
                o_w = np.asarray(K["pad_off"](w), float)
                ca, cg = arm_clearance_pose(P_loc, base, yaw, (K["PAD_X0"] + ext + o_w[0], K["PAD_Y"] + o_w[1], K["base_z"] + K["PAD_DZ"] + lift + o_w[2]),
                                            wrist_rot(w), K["grip_len"], K["r_base"], K["PAD_Y"],
                                            dict(item, axis3=item.get("axis3", (0.0, 0.0, 1.0))), item_pad=T["item_pad"], grip_half=gh)
                # [수정 2026-12-03 사용자] 보려는 물품 자신의 점은 손 장애물에서 뺌 (측정이 불확실할 때 쓰므로 넉넉히 item_pad).
                #   [이전] item=None: 손이 물품 윗면 5.6 cm 위 (standoff 0.30 - 카메라~패드 0.244) 인데 여유 기준 5 cm -> 물품 점 퍼짐만으로 '볼 자세 없음'
                c_min = min(c_min, ca, cg)
            if c_min < T["m_arm"]:
                tried.append((dyaw, round(ext, 3), "팔·손 여유 %.3f" % c_min)); continue
            pre = approach_line(grid, base, yaw, K["base_z"] + K["PAD_DZ"] + lift, K, item, PRM["m_base"], T["m_arm"], discs,
                                travel_z=K.get("travel_pad_z"))
            if pre is None:
                tried.append((dyaw, round(ext, 3), "no_approach")); continue
            score = min(c_base - PRM["m_base"], c_min - T["m_arm"], 0.10) - 0.002 * abs(dyaw)
            if best is None or score > best["score"]:
                best = dict(base=(float(base[0]), float(base[1]), float(yaw)), pre_base=(float(pre[0]), float(pre[1]), float(yaw)),
                            lift=float(lift), ext=float(ext), score=float(score), clear=dict(base=round(c_base, 3), arm=round(c_min, 3)),
                            cam_target=np.r_[c[:2], z_cam].tolist())
    return best, tried


BLOB_PRM = dict(
    cell=0.01,            # [선정] 높이 지도 칸 [m]
    win=0.12,             # [선정] 둘레 받침 높이를 보는 반경 [m] (물품 반 길이 ~9 cm 보다 조금 크게 -> 물품이 창의 절반을 못 채움)
    rise=(0.02, 0.25),    # [선정] 받침보다 이만큼 솟은 칸이 물품 후보 [m] (2 cm: 머리 깊이 잡음의 여러 배 / 25 cm: 시험대·시트 가장자리 단차는 제외)
    size=(0.03, 0.25),    # [선정] 덩어리 가로·세로 범위 [m] (집을 수 있는 물품 크기)
    min_pts=40,
)


def head_blobs(frame, c_xy, r):
    """[2026-12-03 사용자 승인] 둘러보기에서 YOLO 가 물품을 못 찾았을 때: 머리 카메라 깊이에서 '둘레 받침면보다 솟은 덩어리' 를 찾는다.
    무엇인지는 모름 (위치만) -> 그 자리로 가서 60° 로 보고 YOLO 가 확인해야 집는다 (top_look).
    c_xy, r: 찾을 범위 (둘러보는 곳 가운데, 반경). 반환: 가까운 순 [계획용 물품 dict (center, radius, z_bot, z_top, axis3, theta, zc, length, n)]."""
    from scipy import ndimage as ndi
    B = BLOB_PRM
    d = np.asarray(frame["depth"])
    P, _ = PERC["_backproject"](np.isfinite(d) & (d > 0), d, frame["T_wc"], cam=frame.get("cam"))
    P = np.asarray(P, float).reshape(-1, 3)
    P = P[np.hypot(P[:, 0] - c_xy[0], P[:, 1] - c_xy[1]) < r + B["win"]]
    if len(P):
        P = P[~self_mask(P)]
    if len(P):
        P = P[~hand_mask(P)]
    if len(P) < 200:
        return []
    o = P[:, :2].min(axis=0)
    ij = np.floor((P[:, :2] - o) / B["cell"]).astype(int)
    shp = tuple(ij.max(axis=0) + 1)
    zmax = np.full(shp, -np.inf); np.maximum.at(zmax, (ij[:, 0], ij[:, 1]), P[:, 2])
    zmin = np.full(shp, np.inf); np.minimum.at(zmin, (ij[:, 0], ij[:, 1]), P[:, 2])
    has = np.isfinite(zmin)
    k = int(round(B["win"] / B["cell"]))
    base = ndi.generic_filter(np.where(has, zmin, np.nan), np.nanmedian, size=2 * k + 1, mode="constant", cval=np.nan)   # 둘레 받침 높이
    rise = zmax - base
    cand = has & np.isfinite(base) & (rise > B["rise"][0]) & (rise < B["rise"][1])
    lab, n_lab = ndi.label(cand, structure=np.ones((3, 3), int))
    pl = lab[ij[:, 0], ij[:, 1]]
    out = []
    for q in range(1, n_lab + 1):
        Q = P[pl == q]
        if len(Q) < B["min_pts"]:
            continue
        b0 = float(np.median(base[lab == q]))
        Q = Q[Q[:, 2] > b0 + 0.008]
        if len(Q) < B["min_pts"]:
            continue
        c = Q[:, :2].mean(axis=0)
        w_, V = np.linalg.eigh(np.cov((Q[:, :2] - c).T))
        e1 = (Q[:, :2] - c) @ V[:, 1]; e0 = (Q[:, :2] - c) @ V[:, 0]
        L, Wd = float(np.ptp(e1)), float(np.ptp(e0)); h = float(Q[:, 2].max() - b0)
        if not (B["size"][0] <= max(L, Wd) <= B["size"][1]) or min(L, Wd) < 0.015:
            continue
        if np.hypot(*(c - np.asarray(c_xy, float))) > r:
            continue
        c = c + V[:, 1] * 0.5 * float(e1.max() + e1.min()) + V[:, 0] * 0.5 * float(e0.max() + e0.min())   # 덩어리 가운데 (보인 범위의 중간)
        it = dict(center=np.asarray(c, float), z_bot=b0, z_top=b0 + h, n=int(len(Q)), blob=dict(L=round(L, 3), W=round(Wd, 3), h=round(h, 3)))
        if L > 1.3 * h:                                            # 누운 모양: 축 = 긴 방향 (수평)
            it.update(radius=0.5 * max(h, 0.03), axis3=np.array([V[0, 1], V[1, 1], 0.0]), theta=math.pi / 2, zc=b0 + 0.5 * h, length=L)
        else:
            it.update(radius=0.5 * max(L, Wd, 0.03))
        out.append(it)
    out.sort(key=lambda t: float(np.hypot(*(t["center"] - np.asarray(c_xy, float)))))
    return out


def detect_rescaled(frame, item_cls, sc, flip=False):
    """영상을 sc 배로 줄여 같은 크기 바탕(영상 중간색) 가운데에 놓고 YOLO -> 마스크를 원래 크기로 되돌림. 반환 [(신뢰도, 마스크)].
    flip: 영상을 180° 돌려서 검출 (카메라를 거꾸로 돌려 찍은 것과 같은 영상. 마스크는 다시 돌려 놓음)."""
    from PIL import Image
    rgb = np.asarray(frame["rgb"])[..., :3].astype(np.uint8)
    H, W = rgb.shape[:2]
    w, h = max(8, int(W * sc)), max(8, int(H * sc))
    x0, y0 = (W - w) // 2, (H - h) // 2
    canvas = np.empty_like(rgb); canvas[:] = np.median(rgb.reshape(-1, 3), axis=0).astype(np.uint8)
    canvas[y0:y0 + h, x0:x0 + w] = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))
    if flip:
        canvas = np.ascontiguousarray(canvas[::-1, ::-1])
    PERC["item_masks_yolo"](dict(frame, rgb=canvas))
    out = []
    for c, cf, m in PERC["S"].get("yolo_items_dets", []):
        if c != item_cls:
            continue
        mm = np.asarray(m).astype(np.uint8)
        if flip:
            mm = mm[::-1, ::-1]
        mm = mm[y0:y0 + h, x0:x0 + w] * 255
        out.append((cf, np.asarray(Image.fromarray(mm).resize((W, H), Image.NEAREST)) > 127))
    return out


def segment_from_above(frame, c_xy):
    """YOLO 가 위에서 본 물품을 못 찾을 때: 검출 위치 둘레에서 받침면(가장 큰 평면, RANSAC)보다 높은 점."""
    T = TOP_PRM
    d = np.asarray(frame["depth"])
    P, _ = PERC["_backproject"](np.isfinite(d) & (d > 0), d, frame["T_wc"], cam=frame.get("cam"))
    P = np.asarray(P, float).reshape(-1, 3)
    P = P[np.hypot(P[:, 0] - c_xy[0], P[:, 1] - c_xy[1]) < T["seg_r"] + 0.05]
    if len(P) < 50:
        return np.zeros((0, 3))
    rng = np.random.default_rng(0)
    best_n, best_pl = 0, None
    for _ in range(200):
        a, b, e = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, e - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < 0.5:                                             # 받침면은 위를 향함 (60° 이상 기운 면은 빼고)
            continue
        k = int((np.abs((P - a) @ n) < 0.006).sum())
        if k > best_n:
            best_n, best_pl = k, (a, n)
    if best_pl is None:
        return np.zeros((0, 3))
    a, n = best_pl
    TOP_PRM["_plane"] = (np.asarray(a, float), np.asarray(n, float))   # 받침면 (top_look 이 물품 바닥 높이로 씀)
    h = (P - a) @ n
    Q = P[(h > T["above"]) & (np.hypot(P[:, 0] - c_xy[0], P[:, 1] - c_xy[1]) < T["seg_r"])]
    # [버그 수정 2026-12-03 사용자] 내려다볼 때 벌린 자기 손가락이 화면 아래에 들어와 '받침면보다 높은 점' 으로 같이 잡힘
    #   (12-03 시험대: 캔 하나에 32,384 점 -> 원통 맞추기 실패. 영상에는 캔이 온전히 보임). 손 안의 점을 지우고, 남은 점은 가장 큰 덩어리 하나만.
    #   [이전] 위의 Q 를 그대로 돌려줌
    if len(Q):
        Q = Q[~hand_mask(Q)]
    if len(Q) >= 50:
        try:
            from scipy import ndimage as _ndi
            res = 0.01
            ij = np.floor((Q[:, :2] - Q[:, :2].min(axis=0)) / res).astype(int)
            occ = np.zeros(ij.max(axis=0) + 1, bool); occ[ij[:, 0], ij[:, 1]] = True
            lab, n_lab = _ndi.label(occ, structure=np.ones((3, 3), int))
            if n_lab > 1:
                pl = lab[ij[:, 0], ij[:, 1]]
                Q = Q[pl == np.bincount(pl).argmax()]
        except Exception as e:
            log("위에서 보기: 덩어리 나누기 실패", err=str(e)[:80])
    return Q


async def top_look(item, item_cls, into):
    """[2026-12-03 사용자] 거리(dists)를 앞에서부터: YOLO 가 물품을 확인하고 측정이 된 첫 거리. 끝까지 YOLO 확인이 없으면 측정이 된 마지막 것."""
    keep = (None, dict(why="위에서 볼 거리 없음"))
    for d in TOP_PRM["dists"]:
        me, info = await top_look_once(item, item_cls, into, d)
        if me is not None and info.get("yolo_top"):
            return me, info
        if me is not None or keep[0] is None:
            keep = (me, info) if (me is not None or keep[0] is None) else keep
    return keep


async def top_look_once(item, item_cls, into, dist):
    """내려다보고 잰다 (거리 한 가지). 반환 (측정 dict 또는 None, 진단).
    끝나면 팔을 접고: 측정이 됐으면 본 자리에 그대로 (info["stay"], 바로 집으러 감), 안 됐으면 진입 시작점으로 물러나 있음."""
    AUTO["top_look_pre"] = None
    K, g = AUTO["kin"], AUTO["grid"]
    cih = await cam_in_hand()
    plan, tried = top_look_plan(item, g, K, into, cih, lynx_discs(0.1), dists=(dist,))
    if plan is None:
        from collections import Counter
        why = Counter(str(t[-1]).split(" ")[0] for t in tried).most_common(3)
        log("위에서 보기: 자세 없음", why=why)
        return None, dict(why="위에서 볼 자세 없음 (%.2f m) %s" % (dist, why))
    log("위에서 보기 계획", base=np.round(plan["base"], 3).tolist(), lift=round(plan["lift"], 3), ext=round(plan["ext"], 3), clear=plan["clear"])
    n0 = _car_touch_count()
    px, py, yaw = plan["pre_base"]
    info = dict(plan=dict(base=np.round(plan["base"], 3).tolist(), lift=round(plan["lift"], 3), ext=round(plan["ext"], 3)),
                pitch_deg=plan.get("pitch_deg"), dist=plan.get("dist"))
    me = None
    try:
        await fold_arm()
        # [수정 2026-12-04 사용자 "그 높이에서 바로 출발하게, 내릴 필요 없잖아"] 한 번 보기(리프트 1.1 m) 뒤 이 이동이 리프트를 바닥까지 내렸다가
        #   도착해서 다시 올림 (로그: look lift 1.1 -> 위에서 보기 계획 lift 0.96 사이에 to_travel). 접근 이동(pre_grasp)처럼 리프트 유지.
        #   [이전] nav((px, py), yaw, tag="top_look_pre", face_path=False)
        #   접근 이동과 같은 조건: 가는 길에 코·팔 여유가 될 때만 유지 (lift_keep_ok), 모자라면 이전처럼 내림.
        if not await nav((px, py), yaw, tag="top_look_pre", face_path=False, keep_lift=lift_keep_ok((px, py), yaw)):
            return None, dict(info, why="위에서 보기: 진입 시작점 이동 실패")
        if not await raise_safely(plan["lift"], tag="top_look_lift", vlin=DETECT_SPEED["lift"]):
            return None, dict(info, why="위에서 보기: 리프트를 올릴 수 없음")
        if not await straight(plan["base"][:2], plan["base"][2], PRM["v_final"], nose=None, final=True, tag="top_look_in"):
            log("위에서 보기: 목표 전에 멈춤 -> 선 자리에서 봄", base=np.round(base_pose2d(), 3).tolist())
        AUTO["hold"] = None
        await wait_base_still(tag="top_look")
        await joints(vlin=DETECT_SPEED["arm"], vrot=DETECT_SPEED["wrist"], **arm_targets(ext=plan["ext"], yaw=0.0, pitch=0.0, roll=0.0))   # [이전] vlin=0.05
        GRIPPER.open(GRIP_MAX, v=1.0)                               # 손가락이 시야를 가리지 않게 활짝 (12-02 기록)
        await joints(vrot=DETECT_SPEED["wrist"], **arm_targets(pitch=math.radians(plan.get("pitch_deg", 90.0))))   # [이전] vrot=0.4
        await sim_sleep(0.6)
        if _car_touch_count() > n0:
            info["touch"] = _car_touch_count() - n0
        fr = await capture(("wrist", "head"))
        f = fr["wrist"]
        info["cam"] = np.round(np.asarray(f["T_wc"], float)[:3, 3], 3).tolist()
        PERC["item_masks_yolo"](f)
        dets = [(cf, m) for c, cf, m in PERC["S"].get("yolo_items_dets", []) if c == item_cls]
        if not dets:                                                # [2026-12-03 사용자 승인] 화면에 너무 크게 찍힌 물품: 줄여서 다시 검출
            for sc in TOP_PRM["rescales"]:
                dets = detect_rescaled(f, item_cls, sc)
                if dets:
                    info["rescale"] = sc
                    break
        if not dets:
            # [2026-12-03 사용자] 그래도 없으면 손목 roll 을 180° 돌려 상을 거꾸로 보고 다시 검출 (60° 로 보는 자세 그대로, roll 만).
            #   시험대: 뚜껑이 로봇 쪽인 누운 캔은 바로 본 영상에서 모든 크기에 검출 없음, 거꾸로 본 영상은 0.59~0.90.
            #   방향: roll 범위(ROLL_LIM) 안에 드는 쪽 (0 에서 -180°). 새로 찍은 영상·깊이·카메라 자세로 이후 측정을 함.
            r_now = float(q_named()["wrist_roll_joint"])
            r_new = next((r for r in (r_now - math.pi, r_now + math.pi) if ROLL_LIM[0] <= r <= ROLL_LIM[1]), None)
            if r_new is not None:
                await joints(vrot=DETECT_SPEED["wrist"], **arm_targets(roll=r_new))   # [이전] vrot=0.6
                await sim_sleep(0.6)
                fr = await capture(("wrist", "head"))
                f = fr["wrist"]
                info["roll_flip_deg"] = round(math.degrees(r_new), 1)
                info["cam"] = np.round(np.asarray(f["T_wc"], float)[:3, 3], 3).tolist()
                PERC["item_masks_yolo"](f)
                dets = [(cf, m) for c, cf, m in PERC["S"].get("yolo_items_dets", []) if c == item_cls]
                if not dets:
                    for sc in TOP_PRM["rescales"]:
                        dets = detect_rescaled(f, item_cls, sc)
                        if dets:
                            info["rescale"] = sc
                            break
        c_xy = np.asarray(item_c3(item), float)[:2]
        P, src = None, None
        P_yolo = None                                               # YOLO 마스크 점 (크기 판정이 안 맞을 때 덩어리를 줄이는 기준)
        for cf, m in sorted(dets, key=lambda t: -t[0]):
            Q = labeled_points(f, m, TOP_PRM["erode_px"])
            if len(Q) >= GRASP_RULE["min_pts"] and np.hypot(*(np.median(Q[:, :2], axis=0) - c_xy)) < TOP_PRM["yolo_r"]:   # [이전] seg_r
                P, src = Q, "yolo %.2f" % cf
                break
        TOP_PRM["_plane"] = None
        if P is None:
            Q = segment_from_above(f, c_xy)
            if len(Q) >= GRASP_RULE["min_pts"]:
                P, src = Q, "받침면 위 점"
        else:
            # [2026-12-03] YOLO 는 '이것이 그 물품' 확인과 자리, 범위는 받침면 위로 솟은 점 덩어리로: YOLO 마스크는 물품 일부만 덮거나 받침면으로 샘
            #   (시험대 12-03: ±135° 는 마스크가 캔 일부만 -> 길이 77 / 97 mm (실제 175), 가운데 30~38 mm 어긋남 -> 자세 없음.
            #    뚜껑이 로봇 쪽은 40% 로 줄인 마스크가 받침면으로 새서 폭 83 mm (실제 66), 가운데 높이 18 mm 낮음 -> 자세 없음)
            #   YOLO 점의 가운데에서 솟은 덩어리를 찾아, 그 덩어리가 YOLO 점의 가운데를 품고 있으면 (3 cm 안에 덩어리 점) 덩어리를 씀. [이전] YOLO 마스크 점 그대로
            c_y = np.median(P[:, :2], axis=0)
            Q = segment_from_above(f, c_y)
            if len(Q) >= GRASP_RULE["min_pts"] and float(np.min(np.hypot(Q[:, 0] - c_y[0], Q[:, 1] - c_y[1]))) < 0.03:
                info["n_yolo"] = int(len(P))
                P_yolo = P
                P, src = Q, src + " + 솟은 점"
            else:
                TOP_PRM["_plane"] = None
        info["src"] = src
        info["yolo_top"] = [round(float(cf), 2) for cf, _ in dets]
        if P is not None:
            me, why = measure_fused(P, [], n_core=len(P))
            info["n"] = int(len(P))
            # [2026-12-04 사용자] 다시 잰 값이 물품 크기에 맞을 때만 씀 (TOP_SIZE). 안 맞으면 마스크 근처 점으로 한 번 더, 그래도 안 맞으면 버림 (첫 측정 유지).
            #   [이전] 원통만 맞춰지면 그대로 씀 -> 앞문 시트 누운 캔: 첫 측정 오차 3.1 mm 를 64.7 mm (폭 79, 길이 247 mm) 로 덮어씀
            ok_sz, why_sz = top_size_ok(me, item_cls)
            if not ok_sz and P_yolo is not None:
                try:
                    from scipy.spatial import cKDTree
                    d_, _ = cKDTree(P_yolo[:, :2]).query(P[:, :2])
                    P2 = P[d_ < TOP_SIZE["mask_r"]]
                    info["size_retry"] = dict(first=why_sz, n=int(len(P2)))
                    if len(P2) >= GRASP_RULE["min_pts"]:
                        me2, why2 = measure_fused(P2, [], n_core=len(P2))
                        ok2, why_sz2 = top_size_ok(me2, item_cls)
                        if me2 is not None and ok2:
                            me, why, P, ok_sz = me2, why2, P2, True
                            info["n"] = int(len(P2)); src = src + " (마스크 근처)"; info["src"] = src
                        elif me2 is not None:
                            why_sz = why_sz2
                except Exception as e:
                    info["size_retry"] = dict(first=why_sz, err=str(e)[:80])
            if not ok_sz:
                info["rejected"] = dict(why=why_sz, width_mm=round(float(me["width"]) * 1000, 1), length_mm=round(float(me.get("length_vis") or 0.0) * 1000, 1))
                log("위에서 잰 값 버림 (물품 크기와 다름)", **info["rejected"])
                me, why = None, "물품 크기와 다름: %s" % why_sz
            if me is not None and info.get("roll_flip_deg") is not None and dets:
                me["look_flip"] = True
            if me is None:
                info["why"] = "위에서 본 점으로 원통 실패: %s" % why
            else:
                # [버그 수정 2026-12-03] 위에서는 물품 윗면 절반만 보여 '보인 점의 최저 높이' 가 물품 가운데 높이쯤 -> z_bot 이 가운데와 같아져
                #   계획이 모든 후보를 '손가락이 받침면 아래' 로 탈락시킴 (12-03 시험대 대각선 -45°: 460 건 전부).
                #   바닥 높이 = 받침면(평면 맞춤이 있으면 그 높이) 또는 원통 기하 (가운데 - (반지름 sin + 반길이 cos)). [이전] 보인 점 기준 그대로
                zb_pts = float(me["z_bot"])
                if me.get("shape") == "tilted":
                    th = float(me.get("theta", math.pi / 2))
                    zb = float(me["center3"][2]) - (0.5 * me["width"] * abs(math.sin(th)) + 0.5 * float(me.get("length_vis") or 0.0) * abs(math.cos(th)))
                else:
                    zb = zb_pts
                if TOP_PRM.get("_plane") is not None:
                    a_, n_ = TOP_PRM["_plane"]
                    c_ = np.asarray(me["center"], float)
                    zb = float(a_[2] - (n_[0] * (c_[0] - a_[0]) + n_[1] * (c_[1] - a_[1])) / n_[2])
                me["z_bot"] = min(zb_pts, zb)
                info["z"] = dict(bot_pts=round(zb_pts, 3), bot=round(me["z_bot"], 3), top=round(float(me["z_top"]), 3),
                                 zc=round(float(me["center3"][2]), 3) if me.get("center3") is not None else None)
        else:
            info["why"] = "위에서 물품 점을 못 찾음"
        save_image("top_look_%s" % AUTO.get("door_tag"), f["rgb"], [m for _, m in dets])
    finally:
        await joints(vrot=DETECT_SPEED["wrist"], **arm_targets(pitch=0.0, roll=0.0))  # roll: 거꾸로 보기를 했으면 되돌림. [이전] vrot=0.6
        if AUTO.get("held"):                                        # 보기 중에는 빈손이 정상. 들고 있으면 기존 느린 접기
            await fold_arm()
        else:
            await joints(vlin=DETECT_SPEED["arm"], **arm_targets(ext=0.0))   # [이전] fold_arm() (빈손 0.32 m/s)
        # [2026-12-04 사용자 "들어갔다 나갔다 하는 일 없게"] 측정이 됐으면 물러나지 않고 본 자리에 그대로 (팔 접고 손목 수평인 채) -> 바로 집으러 감
        #   (GraspTask.go_direct 가 선 자리 ~ 집는 자리 직선을 검사하고, 막혔으면 그때 이 진입 시작점으로 물러남).
        #   측정이 안 됐거나 버렸으면 이전처럼 물러남. [이전] 항상 straight((px, py), yaw, 0.10, ..., tag="top_look_out")
        if me is not None and info.get("yolo_top") and TOP_PRM.get("stay", True):
            info["stay"] = True
            AUTO["top_look_pre"] = (float(px), float(py), float(yaw))
        else:
            await straight((px, py), yaw, 0.10, nose=None, final=True, tag="top_look_out")
    if me is not None:
        info.update(shape=me["shape"], theta_deg=round(math.degrees(me.get("theta", 0.0)), 1), width_mm=round(me["width"] * 1000, 1),
                    length_mm=round(me.get("length_vis", 0.0) * 1000, 1))
    log("위에서 보기", **{k: v for k, v in info.items() if k != "plan"})
    return me, info


def item_from_measure(item, me):
    """측정 dict -> 계획용 물품 dict (serve_door·grasp_search 가 쓰는 키). 서 있으면 축 키를 뺀다."""
    it = dict(item, center=np.asarray(me["center"], float), radius=me["width"] / 2, z_bot=me["z_bot"], z_top=me["z_top"],
              look_flip=bool(me.get("look_flip")))                    # 손목 roll 을 180° 돌려 봐서 검출했나 (집기 계획의 roll 분기)
    if me.get("shape") == "tilted":
        it.update(axis3=np.asarray(me["axis3"], float), theta=float(me["theta"]), zc=float(me["center3"][2]), length=me.get("length_vis"),
                  P=me.get("P"))
    else:
        for k in ("axis3", "theta", "zc", "length"):
            it.pop(k, None)
        it["P"] = me.get("P")
    return it
