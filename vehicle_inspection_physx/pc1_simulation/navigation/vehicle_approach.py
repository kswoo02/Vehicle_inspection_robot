"""차량 YOLO + 깊이 + 라이다 -> 차 모델 -> 민코프스키 합 경로(차 기준 상대 좌표)로 문 앞 접근. (Isaac 런타임, setup_auto 가 exec)

쓰는 것 (같은 네임스페이스): AUTO, PRM, PERC, log, capture, base_pose2d, straight, nav_start, sim_wait, save_image,
        self_mask, footprint_clear, nose_now, lynx_discs
모듈: navigation/vehicle_perception.py (V), navigation/minkowski_path.py (M), sensors/yolo_client.py
흐름
  sense_vehicle(): (라이다로 찾은 후보 쪽으로 몸을 돌림) -> 머리 카메라 -> vehicle_det -> 'sedan'/'car_door' 박스 안 깊이 점
                   -> 라이다 영역 성장 -> VehicleModel (차 좌표계, 길이·폭, 열린 문 판)
  approach_door(): 목표 = look_goal (문 판 ⊕ 로봇 바깥) -> M.plan (차 몸체·문 판 ⊕ 로봇, 가시성 그래프)
                   -> 라이다 격자로 다른 장애물 확인 -> 주행 -> 구간마다 차를 다시 인식해 차 좌표를 갱신하고 다시 계획
"""
import math as _vm_math

import numpy as _vm_np

VA = __import__("builtins").__dict__.setdefault("VEH_APPROACH", {})


def _vm_mods():
    """매번 다시 불러온다 (Isaac 세션 중 파일을 고쳐도 옛 바이트코드를 쓰지 않게)."""
    import importlib
    from pc1_simulation.navigation import minkowski_path as M
    from pc1_simulation.navigation import vehicle_perception as V
    if not VA.get("_reloaded"):
        M = importlib.reload(M)
        V = importlib.reload(V)
        VA["_reloaded"] = True
    return M, V


def _box_mask(shape, box, shrink=0.15):
    """박스 -> 마스크 (가장자리 15% 를 깎아 배경 섞임을 줄임)."""
    h, w = shape
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    m = _vm_np.zeros((h, w), bool)
    m[int(max(0, y1 + dy)):int(min(h, y2 - dy)), int(max(0, x1 + dx)):int(min(w, x2 - dx))] = True
    return m


def _lidar_in_box(P, T_wc, box, shape, shrink=0.10):
    """라이다 점(월드) 중 머리 카메라 영상에서 박스 안에 투영되는 점 (실제 Stretch 4 머리 = RGB 만, 깊이 없음).
    카메라 규약은 perception._backproject 와 같음 (광학 좌표: z 앞, x 오른쪽, y 아래)."""
    if len(P) == 0:
        return _vm_np.zeros((0, 3))
    fx, fy, cx, cy = PERC["intrinsics"]()
    Ti = _vm_np.linalg.inv(T_wc)
    C = (Ti[:3, :3] @ P.T).T + Ti[:3, 3]
    ok = C[:, 2] > 0.3
    u = fx * C[:, 0] / _vm_np.where(ok, C[:, 2], 1) + cx
    v = fy * C[:, 1] / _vm_np.where(ok, C[:, 2], 1) + cy
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    m = ok & (u >= x1 + dx) & (u <= x2 - dx) & (v >= y1 + dy) & (v <= y2 - dy) & (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    return P[m]


def _upright_k(T_wc):
    """영상을 바로 세우는 90° 회전 횟수 (np.rot90 의 k, 반시계 +). 월드 위쪽이 영상에서 가리키는 방향으로 정한다.
    머리 카메라가 옆으로 누워 달려 있음 (16회차: 누운 영상에서 6 m 앞 차를 못 찾음, 돌리면 sedan 0.93)."""
    up = _vm_np.asarray(T_wc)[:3, :3].T @ _vm_np.array([0.0, 0.0, 1.0])   # 카메라(광학) 좌표의 월드 위쪽: x 오른쪽, y 아래
    a = _vm_math.degrees(_vm_math.atan2(up[0], -up[1]))                  # 0 = 영상 위, +90 = 영상 오른쪽
    return int(round(a / 90.0)) % 4                                     # 오른쪽이 위면 반시계 90 (k=1)


def _unrotate_box(box, k, H, W):
    """np.rot90(원본, k) 영상의 박스 -> 원본 영상 박스."""
    x1, y1, x2, y2 = box
    pts = []
    for u, v in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
        if k == 0:
            pts.append((u, v))
        elif k == 1:
            pts.append((W - 1 - v, u))
        elif k == 2:
            pts.append((W - 1 - u, H - 1 - v))
        else:
            pts.append((v, H - 1 - u))
    P = _vm_np.array(pts, float)
    return _vm_np.array([P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()])


@pause_lynx_for_scan()
async def sense_vehicle(face_xy=None, prev=None, conf=0.35, tag="vehicle"):
    """차 모델을 만든다. face_xy 가 있으면 먼저 그쪽으로 몸을 돌린다 (머리 카메라 고정). 반환 VehicleModel 또는 None."""
    from pc1_simulation.sensors.yolo_client import get_client
    M, V = _vm_mods()
    if face_xy is not None:                                           # [수정] 차 쪽으로 돌 때도 회전 안전 규칙
        x, y, _ = base_pose2d()
        yaw = _vm_math.atan2(face_xy[1] - y, face_xy[0] - x)
        if _turn_free(_vm_np.array([x, y]), yaw_to=yaw):
            await straight(_vm_np.array([x, y]), yaw, 0.05, tag="face_car")
        else:
            log("face_car: 돌 자리가 좁아 돌지 않음 (지금 방향으로 인식)")
    fr = (await capture(("head",)))["head"]
    k_up = _upright_k(fr["T_wc"])                                      # [수정] 바로 세운 영상으로 YOLO, 박스는 원본 좌표로 되돌림
    Hh, Wh = fr["rgb"].shape[:2]
    r = get_client().detect("vehicle", _vm_np.ascontiguousarray(_vm_np.rot90(fr["rgb"], k_up)), conf=conf, tag="vehicle")
    r["boxes"] = _vm_np.array([_unrotate_box(b, k_up, Hh, Wh) for b in r["boxes"]]) if len(r["boxes"]) else r["boxes"]
    VA["upright_k"] = k_up
    hook = AUTO.get("on_yolo")                                        # 녹화/표시용 (ros2_bridge/ros2_record.py)
    if hook:
        try:
            hook("vehicle", _vm_np.ascontiguousarray(_vm_np.rot90(fr["rgb"], k_up)), r, k_up)
        except Exception:
            pass
    shape = fr["rgb"].shape[:2]
    lid = AUTO["lidar_rig"].scan_world()
    if len(lid):
        lid = lid[~self_mask(lid)]
        refresh_lynx_observation()
        for (lx, ly), lr in lynx_discs(0.15):
            lid = lid[_vm_np.hypot(lid[:, 0] - lx, lid[:, 1] - ly) > lr]
    # [수정] 씨앗 점: 기본은 라이다를 머리 영상에 투영해 YOLO 박스 안의 점 (실제 머리는 RGB 만).
    #        PRM["head_depth"]=True 면 이전처럼 머리 깊이 영상 역투영 (시뮬레이터 전용)
    car_seed, door_seeds = [], []
    for c, s, b in zip(r["cls_names"], r["conf"], r["boxes"]):
        if PRM.get("head_depth", False):
            P, _ = PERC["_backproject"](_box_mask(shape, b), fr["depth"], fr["T_wc"])
        else:
            P = _lidar_in_box(lid, fr["T_wc"], b, shape)
        if c in ("sedan", "k511a1"):
            car_seed.append(P)
        elif c == "car_door":
            door_seeds.append(P)
    car_seed = _vm_np.vstack(car_seed) if car_seed else _vm_np.zeros((0, 3))
    try:
        save_image("%s_head" % tag, fr["rgb"], [_box_mask(shape, b, 0.0) for b in r["boxes"]])
    except Exception:
        pass
    bx, by, _ = base_pose2d()
    try:                                                              # 분석용 입력 저장 (output/vehicle_inputs_<tag>.npz)
        import os as _os
        _d = _os.path.join(V7_ROOT, "output")
        _os.makedirs(_d, exist_ok=True)
        _vm_np.savez_compressed(_os.path.join(_d, "vehicle_inputs_%s.npz" % tag), car_seed=car_seed,
                                lidar=lid, viewer=_vm_np.array([bx, by]), ground=AUTO.get("ground_z", 0.0),
                                **{"door_%d" % i: d for i, d in enumerate(door_seeds)})
    except Exception as _e:
        log("vehicle inputs 저장 실패", err=repr(_e))
    ax = None
    if prev is None:                                                   # 처음 인식: 도로 방향(연석 직선)으로 차 방향 후보 고르기
        ax = V.road_axis(lid, ground=AUTO.get("ground_z", 0.0), viewer_xy=(bx, by))
        VA["road_axis_deg"] = None if ax is None else round(_vm_math.degrees(ax), 1)
    model, why = V.build(car_seed, door_seeds, lid, ground=AUTO.get("ground_z", 0.0), prev=prev, viewer_xy=(bx, by), axis_prior=ax)
    VA["last_yolo"] = r["log"]
    if model is None:
        log("vehicle model 실패", why=why, yolo=r["log"], seed=len(car_seed), doors=len(door_seeds))
        return None
    VA["model"] = model
    log("vehicle model", yolo=r["log"], **model.summary())
    return model


def _match_door(model, door_world_hinge):
    """기존 문 정보(월드 경첩) 와 가장 가까운 차 모델 문."""
    best, bd = None, 0.6
    for d in model.doors:
        hw = model.frame.to_world([d["hinge"]])[0]
        dd = float(_vm_np.linalg.norm(hw - _vm_np.asarray(door_world_hinge, float)[:2]))
        if dd < bd:
            best, bd = d, dd
    return best


def _standoff(door):
    """손목 카메라가 열린 구멍 폭을 덮는 거리 (look_pose 와 같은 기준) -> 옆면에서 로봇 중심까지 여유 (반경 제외)."""
    K = AUTO["kin"]
    hfov = 2 * _vm_math.atan((PERC["H_APERTURE"] / 2) / PERC["FOCAL"])
    d_cam = max(door["length"] / 2 / _vm_math.tan(hfov / 2) + 0.1, 1.1)
    return d_cam + K["PAD_X0"] - K["r_base"]


def _save_plan_png(name, model, res, Pw, goal_c, res_m=0.02, half=3.5):
    """위에서 본 그림: 라이다(회색), 차 몸체·문 판(파랑), ⊕ 로봇(주황 선), 경로(초록), 목표(빨강), 로봇(검정)."""
    try:
        import os as _os
        from PIL import Image, ImageDraw
        c = _vm_np.asarray(model.frame.c, float)
        n = int(2 * half / res_m)
        img = Image.new("RGB", (n, n), "white")
        dr = ImageDraw.Draw(img)

        def px(P):
            P = _vm_np.atleast_2d(P)
            return [(float((p[0] - c[0] + half) / res_m), float(n - 1 - (p[1] - c[1] + half) / res_m)) for p in P]
        lid = AUTO["lidar_rig"].scan_world()
        if len(lid):
            for q in px(lid[(lid[:, 2] > 0.2) & (lid[:, 2] < 1.5)][::2, :2]):
                dr.point(q, fill=(170, 170, 170))
        for o in model.obstacles():
            dr.polygon(px(model.frame.to_world(o)), outline=(40, 60, 220))
        if "inflated" in res:
            for q in res["inflated"]:
                dr.polygon(px(model.frame.to_world(q)), outline=(240, 140, 20))
        if "cs" in res and res["cs"] is not None:                       # 격자 설정 공간 장애물 (주황 점)
            cs = res["cs"]
            ii, jj = _vm_np.nonzero(cs.cobs[::2, ::2])
            if len(ii):
                Qc = _vm_np.c_[cs.x0 + jj * 2 * cs.res, cs.y0 + ii * 2 * cs.res]
                for q in px(model.frame.to_world(Qc)):
                    dr.point(q, fill=(240, 160, 60))
        dr.line(px(Pw), fill=(20, 170, 40), width=3)
        g = px(model.frame.to_world([goal_c]))[0]
        dr.ellipse([g[0] - 5, g[1] - 5, g[0] + 5, g[1] + 5], outline=(220, 30, 30), width=2)
        x, y, _ = base_pose2d()
        b = px([[x, y]])[0]
        rr = AUTO["kin"]["r_base"] / res_m
        dr.ellipse([b[0] - rr, b[1] - rr, b[0] + rr, b[1] + rr], outline=(0, 0, 0), width=2)
        d = _os.path.join(V7_ROOT, "output")
        img.save(_os.path.join(d, "minkowski_%s.png" % name))
    except Exception as e:
        log("plan png 실패", err=repr(e))


def _robot_layers():
    """높이 층별 로봇 부분 (절대 높이): 몸체 띠(베이스·캐리지·마스트·머리 원) + 코(팔·그리퍼 원들, 지금 리프트 높이)."""
    g = AUTO.get("ground_z", 0.0)
    prof = getattr(AUTO["grid"], "profile", None) or [(0.0, 0.35, AUTO["kin"]["r_base"])]
    # [사용자 승인 2026-12-05 "고쳐서 6번부터 다시 돌려줘"] 마스트만 있는 띠는 원 대신 실제 마스트 단면 사각형 ⊕ 원(pad) (모서리 4개의 반지름 pad 원 -> part_shape
    #   볼록 껍질 = 둥근 사각형 = 정확한 민코프스키 합). 이 계획기는 방향 고정(옴니휠 평행 이동)이라 방향을 앎. 근거: auto_core MAST_PRM 주석 (뒷문 문 윗모서리).
    #   [직전] layers = [(z0 + g, z1 + g, [(0.0, 0.0, r)]) for z0, z1, r in prof]
    mb, rect = AUTO.get("mast_band"), (AUTO.get("geo") or {}).get("mast_rect")
    pad_m = float((globals().get("MAST_PRM") or {}).get("pad", 0.03))
    layers = []
    for z0, z1, r in prof:
        if rect and mb and abs(z0 - mb[0]) < 1e-6 and abs(z1 - mb[1]) < 1e-6 and (globals().get("MAST_PRM") or {}).get("use", True):
            x0, x1, y0, y1 = rect
            layers.append((z0 + g, z1 + g, [(x0, y0, pad_m), (x1, y0, pad_m), (x1, y1, pad_m), (x0, y1, pad_m)]))
        else:
            layers.append((z0 + g, z1 + g, [(0.0, 0.0, r)]))
    nose = nose_now()
    nose = [nose] if nose and isinstance(nose[0], (int, float)) else list(nose or [])
    bands = {}
    for x, y, r, zl, zh in nose:
        bands.setdefault((round(zl, 3), round(zh, 3)), []).append((x, y, r))
    layers += [(zl, zh, cs) for (zl, zh), cs in bands.items()]
    return layers


def _plan_rel(model, start_c, goal_c, yaw_c, fp=None):
    """차 좌표 계획. PRM["mk_mode"]: raster (지금 라이다 점 ⊕ 높이 층별 로봇 모양, 기본) | polygon (차 모델 다각형 ⊕ 발자국).
    반환 dict(path, length, reason, inflated|cs, start_c, goal_c)."""
    M, V = _vm_mods()
    if PRM.get("mk_mode", "raster") == "polygon":
        res = M.plan(start_c, goal_c, model.obstacles(), 0.0, robot=fp, margin=PRM["nav_margin"])
        res.update(start_c=start_c, goal_c=goal_c)
        return res
    from pc1_simulation.navigation import raster_minkowski as RM
    # [수정] 장애물 점 = 주행 안전 감시와 같은 데이터 (누적 격자의 3D 점: 여러 바퀴 라이다 + 둘러볼 때 찍은 깊이 점).
    #        지금 한 바퀴만 쓰면 계획은 비었다고 보고 감시기는 막혔다고 봐서 멈춘다 (11회차: 계획 여유 5 cm, 감시 1.1 cm)
    g3 = getattr(AUTO["grid"], "pts3", None)
    Pw = _vm_np.asarray(g3) if g3 is not None and len(g3) else lidar_scan()
    pts = _vm_np.zeros((0, 3))
    if len(Pw):
        Pw = Pw[Pw[:, 2] > AUTO.get("ground_z", 0.0) + 0.05]            # 지면 점 제외 (연석 14 cm 는 남음)
        xy = model.frame.to_car(Pw[:, :2])
        pts = _vm_np.c_[xy, Pw[:, 2]]
    res = RM.plan(pts, _robot_layers(), start_c, goal_c, yaw_c, margin=PRM.get("mk_margin", 0.05), res=0.03)
    cs = res["cs"]
    if res["path"] is None and res["reason"] and ("목표점" in res["reason"] or "출발점" in res["reason"]):
        s2 = start_c if cs.free(start_c) else cs.nearest_free(start_c, 0.15)
        g2 = goal_c if cs.free(goal_c) else cs.nearest_free(goal_c, 0.15)
        if s2 is not None and g2 is not None:
            path, info = cs.astar(s2, g2)
            if path is not None:
                if not cs.free(start_c):
                    path = _vm_np.vstack([start_c, path])               # 출발점이 막힘: 첫 칸은 빠져나오기 (주행기 3D 감시)
                res = dict(path=path, length=info, reason=None, cs=cs)
                log("격자 민코프스키: 끝점 보정", start_moved=round(float(_vm_np.linalg.norm(s2 - start_c)), 3),
                    goal_moved=round(float(_vm_np.linalg.norm(g2 - goal_c)), 3))
                goal_c = g2
    res.update(start_c=start_c, goal_c=goal_c)
    return res


def _turn_radius():
    """회전할 때 로봇이 쓸고 지나가는 반경: 베이스 원과 코 원들 중 가장 먼 끝."""
    K = AUTO["kin"]
    nose = nose_now()
    nose = [nose] if nose and isinstance(nose[0], (int, float)) else list(nose or [])
    return max([K["r_base"]] + [_vm_math.hypot(n[0], n[1]) + n[2] for n in nose])


def _turn_free(xy, r_turn=None, yaw_to=None, margin=0.03, step_deg=5.0):
    """xy 에서 지금 방향 -> yaw_to 로 도는 동안, 5° 마다 주행기와 같은 방식(베이스 + 코 발자국, 누적 격자)으로 여유 확인.
    yaw_to 가 없으면 한 바퀴 전체. (반경 원 전체를 막는 방식은 너무 보수적이었음: 12회차 '돌 자리 없음')"""
    K = AUTO["kin"]
    _, _, th = base_pose2d()
    if yaw_to is None:
        yaws = th + _vm_np.radians(_vm_np.arange(0.0, 360.0, step_deg))
    else:
        d = _vm_math.atan2(_vm_math.sin(yaw_to - th), _vm_math.cos(yaw_to - th))
        n = max(1, int(abs(_vm_math.degrees(d)) / step_deg))
        yaws = th + d * _vm_np.linspace(0.0, 1.0, n + 1)
    nose = nose_now()
    for a in yaws:
        c = footprint_clear(AUTO["grid"], (xy[0], xy[1], float(a)), K["r_base"], nose=nose)
        c = min(c, lynx_rect_clear(xy, K["r_base"]) - 0.03)
        if c < margin:
            return False
    return True


async def _safe_turn(model, goal_yaw_w, tag, step=0.05, max_out=0.8):
    """제자리 회전이 안전하면 돌고, 아니면 차에서 멀어지는 쪽으로 평행 이동한 첫 빈 자리에서 돈다. 반환 성공."""
    r_turn = _turn_radius()
    x, y, th = base_pose2d()
    here = _vm_np.array([x, y])
    if _turn_free(here, yaw_to=goal_yaw_w):
        return await straight(here, goal_yaw_w, 0.05, tag="%s_turn" % tag)
    away = here - model.frame.c
    away = away / max(float(_vm_np.linalg.norm(away)), 1e-6)
    for k in _vm_np.arange(step, max_out + 1e-6, step):
        q = here + away * k
        if _turn_free(q, yaw_to=goal_yaw_w):
            log("%s: 회전 전에 바깥으로 이동" % tag, d=round(float(k), 2), r_turn=round(r_turn, 2))
            if not await straight(q, th, 0.08, tag="%s_turn_out" % tag):
                return False
            return await straight(q, goal_yaw_w, 0.05, tag="%s_turn" % tag)
    return False


def _grid_ok(Pw, r_need):
    g = AUTO["grid"]
    return min(g.clearance(p) for p in Pw) >= r_need


async def approach_car_point(model, goal_c, yaw_c, tag, max_rounds=4, seg_len=1.2, tol=0.05, anchor=None, final=False):
    """차 좌표 목표(goal_c, yaw_c)까지 민코프스키 경로로. 구간마다 차를 다시 인식해 상대 좌표를 갱신한다.
    anchor: 재인식 뒤 같은 대상을 찾는 함수 (model -> 갱신된 goal_c, yaw_c) 또는 None (차 좌표 그대로).
    final: 마지막 구간을 정밀 주행(정지선 작게). 반환 (성공, 최종 모델, goal_c)."""
    M, V = _vm_mods()
    K = AUTO["kin"]
    for rnd in range(max_rounds):
        x, y, th = base_pose2d()
        start_c = model.frame.to_car([[x, y]])[0]
        if float(_vm_np.linalg.norm(start_c - goal_c)) < tol:
            log("%s: 이미 목표" % tag, err_car=round(float(_vm_np.linalg.norm(start_c - goal_c)), 3))
            return True, model, goal_c
        # 로봇 = 베이스 원 + 코(팔·그리퍼) 볼록 발자국, 목표 방향으로 고정 (옴니휠: 방향 유지한 채 평행 이동)
        goal_yaw_w = model.frame.yaw_to_world(yaw_c)
        if abs(_vm_math.atan2(_vm_math.sin(goal_yaw_w - th), _vm_math.cos(goal_yaw_w - th))) > _vm_math.radians(3):
            # [수정] 회전 안전 규칙: 앞으로 튀어나온 그리퍼까지 포함한 회전 원(반경 = 코 끝까지) 안이 비어 있을 때만 제자리 회전.
            #        아니면 차 바깥 방향으로 평행 이동해 빈 곳을 찾은 뒤 돈다 (9회차: 문 옆 제자리 회전에서 손가락이 창틀을 스침)
            if not await _safe_turn(model, goal_yaw_w, tag):
                log("%s: 안전하게 돌 자리 없음" % tag)
                return False, model, goal_c
            x, y, th = base_pose2d()
            start_c = model.frame.to_car([[x, y]])[0]
        nose = nose_now()
        nose = [nose] if nose and isinstance(nose[0], (int, float)) else list(nose or [])
        fp = M.robot_footprint(K["r_base"], nose=[(n[0], n[1], n[2]) for n in nose], yaw=yaw_c)
        await scan_update()                                            # 새 스캔을 지도에 (멀리서 다가갈 때 앞쪽이 보이게)
        # [수정] 출발점 여유가 정지선 + 2 cm 보다 작으면 먼저 빠져나오기 (격자 경로 nav() 와 같은 복구 동작)
        if footprint_clear(AUTO["grid"], (x, y, th), K["r_base"], nose=nose_now()) < PRM["stop_clear"] + 0.02 and escape_start():
            await sim_wait(lambda: AUTO.get("escape") is None, timeout=5.0)
            x, y, th = base_pose2d()
            start_c = model.frame.to_car([[x, y]])[0]
        res = _plan_rel(model, start_c, goal_c, yaw_c, fp)
        if PRM.get("mk_mode", "raster") == "raster":
            if res["path"] is None:
                log("%s: 격자 민코프스키 경로 없음" % tag, why=res["reason"])
                return False, model, goal_c
            goal_c = res["goal_c"]
            Pc = _vm_np.array(res["path"])
            Pw = model.frame.to_world(Pc)
            VA["path_car"], VA["path_world"] = Pc, Pw
            _save_plan_png("%s_r%d" % (tag, rnd), model, res, Pw, goal_c)
            log("민코프스키 경로", tag=tag, round=rnd, mode="raster", length=round(float(res["length"]), 2), n=len(Pc),
                goal_car=_vm_np.round(goal_c, 3).tolist())
            D = nav_start([p for p in Pw], goal_yaw_w, tag=tag, face_path=False, final=final)
            await sim_wait(lambda: D["status"] != "run", timeout=90)
            if D["status"] != "done":
                log("%s: 민코프스키 주행 멈춤" % tag, status=D["status"])
                continue
            m2 = await sense_vehicle(face_xy=None, prev=model, tag="%s_r%d" % (tag, rnd))
            if m2 is not None:
                log("차 상대 좌표 갱신", tag=tag, moved=round(float(_vm_np.linalg.norm(m2.frame.c - model.frame.c)), 3))
                if anchor is not None:
                    g2 = anchor(m2)
                    if g2 is not None:
                        goal_c, yaw_c = g2
                model = m2
            x, y, th = base_pose2d()
            err = float(_vm_np.linalg.norm(model.frame.to_car([[x, y]])[0] - goal_c))
            log("민코프스키 접근 완료", tag=tag, err_car=round(err, 3))
            if err < 0.10:
                return True, model, goal_c
            continue
        if res["path"] is None and res["reason"] and "출발점" in res["reason"]:
            # 차에 바짝 붙은 자리에서 출발 (집기 직후 등): 차 바깥 방향으로 빠져나오는 짧은 직선 뒤 다시 계획 (3D 라이다 감시)
            out = _vm_np.array([0.0, 1.0 if start_c[1] > 0 else -1.0])
            for k in _vm_np.arange(0.05, 0.81, 0.05):
                q = start_c + out * k
                if M.free(q, res["inflated"]):
                    qw = model.frame.to_world([q])[0]
                    log("%s: 출발점이 차에 붙어 있음 -> 바깥으로 직선" % tag, d=round(float(k), 2))
                    await straight(qw, th, 0.08, tag="%s_out" % tag)
                    x, y, th = base_pose2d()
                    start_c = model.frame.to_car([[x, y]])[0]
                    res = M.plan(start_c, goal_c, model.obstacles(), 0.0, robot=fp, margin=PRM["nav_margin"])
                    break
        stage_c = None
        if res["path"] is None and res["reason"] and "목표점" in res["reason"]:
            # 목표가 차에 바짝 붙은 자리 (집기 진입점 등, 3D 격자로 이미 확인된 곳): 2D 몸체 모델은 모든 높이에 같은 사각형이라
            # 낮은 코가 차 안이라고 본다 -> 차 바깥 방향으로 물러난 첫 빈 경유점까지 민코프스키, 나머지는 짧은 직선(3D 라이다 감시)
            out = _vm_np.array([0.0, 1.0 if goal_c[1] > 0 else -1.0])
            for k in _vm_np.arange(0.05, 0.81, 0.05):
                q = goal_c + out * k
                if M.free(q, res["inflated"]):
                    stage_c = q
                    break
            if stage_c is not None:
                res = M.plan(start_c, stage_c, model.obstacles(), 0.0, robot=fp, margin=PRM["nav_margin"])
        if res["path"] is None:
            log("%s: 민코프스키 경로 없음" % tag, why=res["reason"])
            return False, model, goal_c
        Pc = M.densify(res["path"], 0.10)
        Pw = model.frame.to_world(Pc)
        VA["path_car"], VA["path_world"] = Pc, Pw
        _save_plan_png("%s_r%d" % (tag, rnd), model, res, Pw, goal_c)
        if not _grid_ok(Pw, K["r_base"] + 0.03):                        # 차 이외 장애물 (연석, Lynx 자취 등) - 베이스 원 기준
            log("%s: 민코프스키 경로가 라이다 격자 장애물에 걸림" % tag)
            return False, model, goal_c
        d_acc, cut = 0.0, len(Pw) - 1
        for i in range(1, len(Pw)):
            d_acc += float(_vm_np.linalg.norm(Pw[i] - Pw[i - 1]))
            if d_acc >= seg_len:
                cut = i
                break
        last = cut == len(Pw) - 1
        goal_yaw = goal_yaw_w                                          # 방향 고정 (발자국 설정 공간과 같게)
        log("민코프스키 경로", tag=tag, round=rnd, length=round(float(res["length"]), 2), n=len(res["path"]),
            goal_car=_vm_np.round(goal_c, 3).tolist(), seg=round(d_acc, 2), last=last)
        D = nav_start([p for p in Pw[: cut + 1]], goal_yaw, tag=tag, face_path=False, final=(last and final))
        await sim_wait(lambda: D["status"] != "run", timeout=90)
        if D["status"] != "done":
            log("%s: 민코프스키 주행 멈춤" % tag, status=D["status"])
            continue                                                  # 다시 인식해서 다시 계획
        m2 = await sense_vehicle(face_xy=model.frame.c if not last else None, prev=model, tag="%s_r%d" % (tag, rnd))
        if m2 is not None:
            log("차 상대 좌표 갱신", tag=tag, moved=round(float(_vm_np.linalg.norm(m2.frame.c - model.frame.c)), 3))
            if anchor is not None:
                g2 = anchor(m2)
                if g2 is not None:
                    goal_c, yaw_c = g2
            model = m2
        if last and stage_c is not None:                               # 경유점 -> 목표: 방향 고정 짧은 직선 (주행기가 3D 라이다 여유 감시)
            gw = model.frame.to_world([goal_c])[0]
            log("%s: 경유점에서 직선 진입" % tag, d=round(float(_vm_np.linalg.norm(goal_c - stage_c)), 3))
            if not await straight(gw, goal_yaw_w, 0.08, final=final, tag="%s_last" % tag):
                log("%s: 직선 진입 멈춤" % tag)
        if last:
            x, y, th = base_pose2d()
            err = float(_vm_np.linalg.norm(model.frame.to_car([[x, y]])[0] - goal_c))
            log("민코프스키 접근 완료", tag=tag, err_car=round(err, 3))
            if err < 0.10:
                return True, model, goal_c
    return False, model, goal_c


async def yolo_approach_car(stop_dist=2.0, period=0.4, max_time=150.0, step_max=1.5, conf=0.35, tag="yolo_approach"):
    """1단계: 머리 카메라 차량 YOLO 박스를 계속 보면서 차 쪽으로 (시각 접근). 멈추지 않고 이동 중 목표를 갱신한다.
    방향 = 박스 안에 투영되는 라이다 점의 중앙 방향, 거리 = 그 점들 중 가까운 쪽(차 표면). 차 표면 stop_dist 에서 멈춤.
    박스를 놓치면 멈추고 회전 안전 규칙대로 돌며 다시 찾는다. 반환 성공."""
    import omni.kit.app
    from pc1_simulation.sensors.yolo_client import get_client
    app = omni.kit.app.get_app()
    head = AUTO["cams"]["head"]
    head["rp"].hydra_texture.set_updates_enabled(True)               # 이동 중 계속 렌더
    D, lost, ok = None, 0, False
    t_end = AUTO["t"] + max_time
    g = AUTO.get("ground_z", 0.0)
    try:
        while AUTO["t"] < t_end:
            for _ in range(2):
                await app.next_update_async()
            rgb = _vm_np.asarray(head["annot"]["rgb"].get_data())
            if rgb.size == 0:
                continue
            rgb = rgb[..., :3]
            T_wc = cam_pose("head")
            k = _upright_k(T_wc)
            Hh, Wh = rgb.shape[:2]
            up = _vm_np.ascontiguousarray(_vm_np.rot90(rgb, k))
            r = get_client().detect("vehicle", up, conf=conf, tag="vehicle")
            hook = AUTO.get("on_yolo")
            if hook:
                try:
                    hook("vehicle", up, dict(r, boxes=_vm_np.array([_unrotate_box(b, k, Hh, Wh) for b in r["boxes"]])
                                             if len(r["boxes"]) else r["boxes"]), k)
                except Exception:
                    pass
            cars = [(c, s, _unrotate_box(b, k, Hh, Wh)) for c, s, b in zip(r["cls_names"], r["conf"], r["boxes"])
                    if c in ("sedan", "k511a1")]
            x, y, th = base_pose2d()
            if not cars:
                lost += 1
                if D is not None and D["status"] == "run":
                    D["path"] = [_vm_np.array([x, y]), _vm_np.array([x, y])]   # 놓침: 그 자리에 멈춤
                if lost >= 3:
                    if D is not None:
                        D["status"] = "done"
                        D = None
                    nxt = th + _vm_math.radians(45.0)
                    if _turn_free(_vm_np.array([x, y]), yaw_to=nxt):
                        await straight(_vm_np.array([x, y]), nxt, 0.05, tag="%s_search" % tag)
                    lost = 0
                continue
            lost = 0
            c, sc, box = max(cars, key=lambda q: q[1])
            lid = lidar_scan()
            P = _lidar_in_box(lid, T_wc, box, (Hh, Wh)) if len(lid) else _vm_np.zeros((0, 3))
            P = P[(P[:, 2] > g + 0.2) & (P[:, 2] < g + 1.5)] if len(P) else P
            if len(P) < 10:
                continue
            d = _vm_np.hypot(P[:, 0] - x, P[:, 1] - y)
            dist = float(_vm_np.percentile(d, 5))                         # 차 표면까지
            cen = _vm_np.median(P[:, :2], axis=0)
            dirv = cen - _vm_np.array([x, y])
            dirv /= max(float(_vm_np.linalg.norm(dirv)), 1e-6)
            yaw = _vm_math.atan2(dirv[1], dirv[0])                        # 차를 바라봄 (카메라에 계속 보이게)
            VA["yolo_approach"] = dict(conf=round(float(sc), 2), dist=round(dist, 2), yaw_deg=round(_vm_math.degrees(yaw), 1))
            log("YOLO 접근", conf=round(float(sc), 2), dist=round(dist, 2), yaw_deg=round(_vm_math.degrees(yaw), 1))
            if dist <= stop_dist + 0.05:
                ok = True
                break
            tgt = _vm_np.array([x, y]) + dirv * min(step_max, dist - stop_dist)
            if D is None or D["status"] != "run":
                D = nav_start([_vm_np.array([x, y]), tgt], yaw, tag=tag, face_path=False)
            else:
                D["path"] = [_vm_np.array([x, y]), tgt]                  # 멈추지 않고 목표만 갱신
                D["yaw"] = yaw
            await sim_sleep(period)
            if D is not None and D["status"] in ("blocked", "tilt"):
                log("%s: 막힘 -> 여기서 2단계(민코프스키)로" % tag)
                ok = True
                break
    finally:
        if D is not None and D["status"] == "run":
            D["status"] = "done"
        if not AUTO.get("cam_stream"):
            head["rp"].hydra_texture.set_updates_enabled(False)
    return ok


async def approach_car_from_far(standoff=1.6, tag="approach_car", step_deg=45.0):
    """멀리서: 머리 카메라 차량 YOLO 로 차를 찾고(안 보이면 회전 안전 규칙대로 45° 씩 돌며), 차의 가까운 옆면에서 standoff 떨어진
    대기 자리(로봇이 오는 쪽 끝)까지 민코프스키 접근. 반환 VehicleModel 또는 None."""
    # [수정] 1단계: 차량 YOLO 박스를 보면서 차 표면 2 m 까지 (시각 접근). 2단계: 아래 민코프스키 오프셋 (사용자 설계)
    if PRM.get("yolo_approach", True):
        await yolo_approach_car(tag="%s_yolo" % tag)
    model = None
    for k in range(int(360 / step_deg) + 1):
        model = await sense_vehicle(face_xy=None, tag="%s_search%d" % (tag, k))
        if model is not None:
            break
        x, y, th = base_pose2d()
        nxt = th + _vm_math.radians(step_deg)
        if _turn_free(_vm_np.array([x, y]), yaw_to=nxt):
            await straight(_vm_np.array([x, y]), nxt, 0.05, tag="%s_search_turn" % tag)
        else:
            log("%s: 돌 자리가 없어 찾기 중단" % tag)
            break
    if model is None:
        log("%s: 차량 YOLO 로 차를 찾지 못함" % tag)
        return None
    x, y, th = base_pose2d()
    rc = model.frame.to_car([[x, y]])[0]
    s = 1.0 if rc[1] > 0 else -1.0
    gx = float(_vm_np.clip(rc[0], -model.length / 2 + 0.6, model.length / 2 - 0.6))
    goal_c = _vm_np.array([gx, s * (model.width / 2 + standoff)])
    yaw_c = _vm_math.atan2(-s, 0.0)                                   # 차 옆면을 바라봄
    log("%s: 차 찾음 -> 대기 자리로" % tag, dist=round(float(_vm_np.linalg.norm(rc - goal_c)), 2),
        goal_car=_vm_np.round(goal_c, 2).tolist())
    ok, model, _ = await approach_car_point(model, goal_c, yaw_c, tag, max_rounds=8, seg_len=2.0)
    log("%s: 대기 자리 도착" % tag if ok else "%s: 대기 자리 접근 실패" % tag)
    return model if ok else None


async def approach_door(model, door, tag, max_rounds=4, seg_len=1.2):
    """문 앞 둘러보기 자리까지 (차 좌표, 재인식 때마다 같은 문을 다시 찾아 목표 갱신). 반환 (성공, 최종 모델)."""
    M, V = _vm_mods()
    K = AUTO["kin"]
    goal_c, yaw_c = V.look_goal(model, door, standoff=_standoff(door), r_robot=K["r_base"], margin=PRM["nav_margin"])
    if goal_c is None:
        log("%s: 민코프스키 목표 없음" % tag)
        return False, model
    hinge_w = model.frame.to_world([door["hinge"]])[0]

    def anchor(m2):
        d2 = _match_door(m2, hinge_w)
        if d2 is None:
            return None
        return V.look_goal(m2, d2, standoff=_standoff(d2), r_robot=K["r_base"], margin=PRM["nav_margin"])
    ok, model, _ = await approach_car_point(model, goal_c, yaw_c, tag, max_rounds=max_rounds, seg_len=seg_len, anchor=anchor)
    return ok, model


def plan_to_car(model, plan, item):
    """집기 계획(월드)을 차 좌표로 저장 -> 재인식 뒤 다시 월드로 (상대 위치)."""
    F = model.frame
    return dict(pre_c=F.to_car([plan["pre_base"][:2]])[0], pre_yaw_c=F.yaw_to_car(plan["pre_base"][2]),
                base_c=F.to_car([plan["base"][:2]])[0], base_yaw_c=F.yaw_to_car(plan["base"][2]),
                item_c=F.to_car([item["center"]])[0])


async def approach_grasp(model, rel, tag="pre_grasp"):
    """집기 진입 앞 자리까지 민코프스키 경로 (차 좌표). 반환 (성공, 모델, 월드 pre(x,y,yaw), 월드 base(x,y,yaw))."""
    ok, model, pre_c = await approach_car_point(model, rel["pre_c"], rel["pre_yaw_c"], tag, final=True)
    F = model.frame
    pre_w = F.to_world([pre_c])[0]
    base_w = F.to_world([rel["base_c"]])[0]
    return ok, model, (float(pre_w[0]), float(pre_w[1]), F.yaw_to_world(rel["pre_yaw_c"])), \
        (float(base_w[0]), float(base_w[1]), F.yaw_to_world(rel["base_yaw_c"]))
