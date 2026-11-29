"""4단계 사전 확인 (시뮬레이션 스텝 없이, 1회)

1 바구니 배치 기준: 이번 자리 찾기 결과가 config BasketRobots.spots_ref 와 1 cm 안 (바구니가 그 자리 기준으로 세워져 있음)
2 그리퍼 중심 오프셋: Lula FK 가 config grasp_offset_arm0 와 1 mm 안
3 바구니 로봇 4대가 맵 물체와 겹치지 않음 (PhysX overlap, 바닥 제외)
3b 바구니 테두리: 물리 자세로 계산한 값 = config rim_z = 레이캐스트 (1 cm 안) [확정]
4 바구니 로봇 4대와 이동 경로(전 구간 이동 자세) 거리 >= 15 cm [확정]
5 놓기 동작 정적 검사 3 cm [확정]: 빠져나옴 직선 -> 회전 -> 리프트 -> 팔 연장 (차량 + 바구니 로봇 대상)
   집기 높이는 config 의 생수 위치에서 정한 계획값 (실행 때는 검출 위치로 다시 계산). 손에 든 물품은 상자에 넣지 않음.
5c 집기 접근 정적 검사 3 cm [확정 2026-11-29]: 벌린 손가락(물품 지름 + 양쪽 여유) 상태로 리프트 -> 손목 yaw -> 팔 접근 -> 팔 집기 (닫기 직전까지)
6 시점 가장자리 여유 [확정 2026-11-29]: 시점은 그대로, 그 자리 생수(바닥·꼭대기)가 영상 가장자리에서 40 px 안쪽인 시점이 하나 이상 (Lula FK + 핀홀)
"""
import math

import numpy as np

from stretch_safe.config import BASKETS, STATIC, TRAVEL, GRASP, NAMES, SCENE, finger_open_for
from . import frames as F
from .frames import Pose2, wrap
from .static_route import legs, path_samples, StaticChecker, TARGETS

N = 8     # 동작 하나 표본 수


def _item_for(spot, vf=None):
    """그 자리 시험 생수 (config Scene.item_spot). 반환 (이름, (x, y, 바닥 z)) 또는 None (집기 불가로 뺀 자리)"""
    for name, sp in SCENE.item_spot.items():
        if sp == spot:
            f, x, y, z, _ = SCENE.items[name]
            return name, (x, y, z)
    return None


def run(geo, ov, vf, lay, solver, link, log=print, z0=None):
    """반환 (통과, [실패 문장])"""
    fails = []
    # 0 [확정 2026-11-29] 바구니 로봇·문짝 높이 변화 (재생 전 USD 대비 1 cm 넘게 내려가면 [FAIL])
    if z0:
        from omni.physx import get_physx_interface
        from stretch_safe.config import GROUND
        px = get_physx_interface()
        drops = []
        for path, z in z0.items():
            try:
                zn = float(px.get_rigidbody_transformation(path)["position"][2])
            except Exception:                          # noqa: BLE001
                continue
            drops.append((round(z - zn, 4), path))
        drops.sort(reverse=True)
        log(f"[4단계 확인] 높이 변화 (재생 전 - 지금, + 가 내려감) 상위 5: {drops[:5]} / 강체 {len(drops)} 개")
        for d, path in drops:
            if d > GROUND.drop_fail:
                fails.append(f"0 높이 변화 / {path} 내려감 <= {GROUND.drop_fail * 100:.0f} cm / {d * 100:.1f} cm")
    # 1
    for spot, ref in BASKETS.spots_ref.items():
        d = math.hypot(F.SPOTS[spot].x - ref[0], F.SPOTS[spot].y - ref[1])
        if d > BASKETS.spot_tol:
            fails.append(f"1 바구니 기준 / {spot} 자리 찾기 결과 = config 기준 (1 cm) / {d * 100:.1f} cm")
    # 2
    t = np.asarray(geo.frame_world((0.0, 0.0), 0.0, geo.q(0.5, 0.0, 0.0, 0.0), NAMES.grasp_frame))[:2]
    d = float(np.linalg.norm(t - np.asarray(BASKETS.grasp_offset_arm0)))
    log(f"[4단계 확인] 그리퍼 중심 오프셋 FK {np.round(t, 4).tolist()} (config {BASKETS.grasp_offset_arm0}) 차 {d * 1000:.2f} mm")
    if d > 0.001:
        fails.append(f"2 그리퍼 오프셋 / FK = config (1 mm) / {d * 1000:.2f} mm")
    # 3
    import carb
    from omni.physx import get_physx_scene_query_interface
    sq = get_physx_scene_query_interface()
    hx, hy, hz = BASKETS.lynx_box_half
    for spot, L in lay.items():
        hits = set()

        def rep(h):
            p = h.rigid_body or h.collision
            if not p.startswith(BASKETS.root) and not p.startswith("/World/CollisionGround") and not p.startswith("/World/Road"):
                hits.add(p)
            return True
        hh = L["heading_world"]
        c = L["basket_world"]
        sq.overlap_box(carb.Float3(hx, hy, hz - 0.02), carb.Float3(c[0], c[1], hz + 0.03),
                       carb.Float4(0, 0, math.sin(hh / 2), math.cos(hh / 2)), rep, False)
        log(f"[4단계 확인] 바구니 로봇 {spot} 월드 {np.round(c, 3).tolist()} 방향 {math.degrees(hh):.0f}° 맵 겹침 {sorted(hits) or '없음'}")
        if hits:
            fails.append(f"3 바구니 자리 / {spot} 맵 물체와 겹치지 않을 것 / {sorted(hits)}")
    # 3b
    for spot in lay:
        rz, ray = link.rim_z(spot), link.rim_raycast(spot)
        c = link.basket_center(spot)
        dc = float(np.linalg.norm(np.asarray(c) - np.asarray(lay[spot]["basket_world"])))
        log(f"[4단계 확인] 바구니 {spot} 테두리: 물리 자세 {rz:.3f} / config {BASKETS.rim_z:.3f} / 레이캐스트 {ray if ray is None else round(ray, 3)}, "
            f"가운데 물리 {np.round(c, 3).tolist()} (계획과 {dc * 100:.1f} cm)")
        if ray is None or abs(ray - BASKETS.rim_z) > BASKETS.rim_check_tol or abs(rz - BASKETS.rim_z) > BASKETS.rim_check_tol:
            fails.append(f"3b 바구니 테두리 / {spot} 물리·config·레이캐스트 1 cm 안 / 물리 {rz:.3f}, config {BASKETS.rim_z:.3f}, 레이캐스트 {ray}")
        if ray is None or abs(rz - BASKETS.rim_ref_z) > BASKETS.rim_check_tol or abs(ray - BASKETS.rim_ref_z) > BASKETS.rim_check_tol:
            fails.append(f"3b 바구니 테두리 기준 / {spot} {BASKETS.rim_ref_z:.3f} +- {BASKETS.rim_check_tol * 100:.0f} cm / 물리 {rz:.3f}, 레이캐스트 {ray}")
        if dc > BASKETS.rim_check_tol:
            fails.append(f"3b 바구니 가운데 / {spot} 물리 = 계획 (1 cm) / {dc * 100:.1f} cm")
    # 4
    chk = StaticChecker(geo, ov, vf, log=log)
    worst = (BASKETS.path_clearance, None, None, None)
    for name, pair, wps, lift in legs(vf):
        for xy, yaw in path_samples(wps):
            boxes = geo.link_boxes_world(xy, yaw, geo.q(lift, 0.0, 0.0, 0.0))
            dd, lk, other = ov.clearance(boxes, (BASKETS.root,), BASKETS.path_clearance)
            if lk is not None and dd < worst[0]:
                worst = (dd, name, lk, other)
    log(f"[4단계 확인] 이동 경로 - 바구니 로봇 최소 거리: " + ("%.0f cm 이상" % (BASKETS.path_clearance * 100) if worst[1] is None
        else "%.1f cm (%s, %s <-> %s)" % (worst[0] * 100, worst[1], worst[2], worst[3])))
    if worst[1] is not None:
        fails.append("4 경로 거리 / 바구니 로봇과 >= %.0f cm / %.1f cm (%s, %s <-> %s)" % (BASKETS.path_clearance * 100, worst[0] * 100, worst[1], worst[2], worst[3]))
    # 5
    for spot, L in lay.items():
        if _item_for(spot) is None:
            log(f"[4단계 정적] {spot} 놓기: 시험 생수 없음 (집기 불가 기록) -> 건너뜀")
            continue
        name, (ix, iy, iz) = _item_for(spot, vf)
        sp = vf.to_world(F.SPOTS[spot])
        pick = solver.solve((sp.x, sp.y), sp.yaw, (ix, iy, iz + GRASP.item_half_height))
        lift_c = pick["lift"] + GRASP.lift_off
        out = L["out_world"]
        samples = []
        for k in range(N + 1):                                    # 빠져나옴 직선 (자리 방향 유지)
            a = k / N
            samples.append(("빠져나옴", (sp.x + (out.x - sp.x) * a, sp.y + (out.y - sp.y) * a), sp.yaw, (lift_c, 0.0, 0.0, 0.0)))
        dy = wrap(L["heading_world"] - sp.yaw)
        for k in range(N + 1):                                    # 제자리 회전 (짧은 쪽, 실행과 같음)
            samples.append(("회전", (out.x, out.y), sp.yaw + dy * k / N, (lift_c, 0.0, 0.0, 0.0)))
        bx, by = link.basket_center(spot)
        place = solver.solve((out.x, out.y), L["heading_world"], (bx, by, link.rim_measured(spot) + BASKETS.rim_margin + GRASP.item_half_height))
        for k in range(N + 1):                                    # 정지 뒤 리프트 (팔 0)
            samples.append(("리프트", (out.x, out.y), L["heading_world"], (lift_c + (place["lift"] - lift_c) * k / N, 0.0, 0.0, 0.0)))
        for k in range(N + 1):                                    # 손목 yaw (팔 0)
            samples.append(("손목 yaw", (out.x, out.y), L["heading_world"], (place["lift"], 0.0, place["wrist_yaw"] * k / N, 0.0)))
        for k in range(N + 1):                                    # 손목 yaw -> 팔 연장
            samples.append(("팔 연장", (out.x, out.y), L["heading_world"], (place["lift"], place["arm"] * k / N, place["wrist_yaw"], 0.0)))
        mind = (1.0, None, None, None)
        for what, xy, yaw, qa in samples:
            dd, lk, other = chk.clearance(xy, yaw, qa, STATIC.min_clearance)
            if lk is not None and dd < mind[0]:
                mind = (dd, what, lk, other)
        log(f"[4단계 정적] {spot} 놓기 (집기 리프트 계획 {pick['lift']:.3f}, 놓기 {place}): 표본 {len(samples)} -> "
            + ("통과 (3 cm 이상)" if mind[1] is None else "미만 %.1f cm (%s, %s <-> %s)" % (mind[0] * 100, mind[1], mind[2], str(mind[3]).split('/')[-1])))
        if not pick["ok"] or not place["ok"]:
            fails.append(f"5 놓기 계획 / {spot} 집기·놓기 도달 / 집기 {pick} 놓기 {place}")
        if mind[1] is not None:
            fails.append("5 놓기 정적 / %s %s 3 cm / %.1f cm %s <-> %s" % (spot, mind[1], mind[0] * 100, mind[2], mind[3]))
    # 5c
    fails += pick_approach(geo, ov, vf, solver, log)
    # 6
    fails += view_margin(geo, vf, log)
    return not fails, fails


def _body_offset_static(name):
    import omni.usd
    from pxr import UsdGeom
    from .hazard import item_collider
    from . import grasp_geom as GG
    _, src = item_collider(f"/World/Items/{name}", getattr(GG, "TARGET", ""))
    st = omni.usd.get_context().get_stage()
    r = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"]).ComputeRelativeBound(st.GetPrimAtPath(src), st.GetPrimAtPath(f"/World/Items/{name}")).ComputeAlignedRange()
    return float((r.GetMin()[2] + r.GetMax()[2]) / 2)


def pick_approach(geo, ov, vf, solver, log=print):
    """실행 handle() 의 집기 접근 순서 그대로: (팔 0, 손목 정면) 손가락 벌림 -> 리프트 집기 높이 -> 손목 yaw -> 팔 (집기 - approach_back) -> 팔 집기"""
    from stretch_safe.config import INSPECTION
    from .hazard import item_max_diameter
    out = []
    for spot in ("P1", "P2", "P4", "P5"):
        if _item_for(spot) is None:
            continue
        name, (ix, iy, iz) = _item_for(spot, vf)
        dia, _ = item_max_diameter(f"/World/Items/{name}")
        dref, _ = item_max_diameter(f"/World/Items/{GRASP.contact_item_ref}")
        theta = finger_open_for(dia, dref)
        sp = vf.to_world(F.SPOTS[spot])
        body = _body_offset_static(name) if GRASP.attach_mode == "physical" else GRASP.item_half_height
        sol = solver.solve((sp.x, sp.y), sp.yaw, (ix, iy, iz + body))
        if not sol["ok"]:
            out.append(f"5c 집기 접근 / {spot} 도달 / {sol}")
            continue
        if GRASP.attach_mode == "physical":                 # [확정 2026-11-29] 지름 방향 접촉 깊이 (접촉 기하 계산값)
            from . import grasp_geom as GG
            dep = GG.RESULT["depth"] if getattr(GG, "RESULT", None) else GRASP.grasp_depth
            if sol["arm"] + dep > 0.52:
                out.append(f"5c 집기 접근 / {spot} 접촉 깊이 도달 / 팔 {sol['arm']:.3f} + 깊이 {dep:.3f} > 0.52")
                continue
            sol = dict(sol, arm=sol["arm"] + dep)
        l0 = INSPECTION.work_lift[spot]
        a_back = max(0.0, sol["arm"] - GRASP.approach_back)
        seq = []
        for k in range(N + 1):
            seq.append(("리프트", (l0 + (sol["lift"] - l0) * k / N, 0.0, 0.0, 0.0)))
        for k in range(N + 1):
            seq.append(("손목 yaw", (sol["lift"], 0.0, sol["wrist_yaw"] * k / N, 0.0)))
        for k in range(N + 1):
            seq.append(("팔 접근", (sol["lift"], a_back * k / N, sol["wrist_yaw"], 0.0)))
        for k in range(N + 1):
            seq.append(("팔 집기", (sol["lift"], a_back + (sol["arm"] - a_back) * k / N, sol["wrist_yaw"], 0.0)))
        mind = (1.0, None, None, None)
        for what, qa in seq:
            boxes = geo.link_boxes_world((sp.x, sp.y), sp.yaw, geo.q(*qa), finger=theta)
            dd, lk, other = ov.clearance(boxes, TARGETS, STATIC.min_clearance)
            if lk is not None and dd < mind[0]:
                mind = (dd, what, lk, other)
        log(f"[4단계 정적] {spot} 집기 접근 (손가락 {theta:.3f} rad, 지름 {dia * 1000:.1f} mm + 양쪽 {GRASP.open_side_margin * 1000:.0f} mm, {sol}): 표본 {len(seq)} -> "
            + ("통과 (3 cm 이상)" if mind[1] is None else "미만 %.1f cm (%s, %s <-> %s)" % (mind[0] * 100, mind[1], mind[2], str(mind[3]).split('/')[-1])))
        if mind[1] is not None:
            out.append("5c 집기 접근 정적 / %s %s 3 cm / 링크 %s, 상대 %s, 최소 %.1f cm" % (spot, mind[1], mind[2], mind[3], mind[0] * 100))
    return out


def view_margin(geo, vf, log=print):
    from stretch_safe.config import VIEW_MARGIN, CAMERAS, INSPECTION
    from stretch_safe.geometry import _mat
    from .inspect_door import views_for
    W, H, m = CAMERAS.width, CAMERAS.height, VIEW_MARGIN.edge_px
    f = (W / 2) / math.tan(math.radians(CAMERAS.hfov_deg) / 2)
    out = []
    for spot in ("P1", "P2", "P4", "P5"):
        if _item_for(spot) is None:
            continue
        name, (x, y, z) = _item_for(spot, vf)
        pw = vf.to_world(F.SPOTS[spot])
        T_wb = geo.base_pose((pw.x, pw.y), pw.yaw)
        pts = [np.array([x, y, z, 1.0]), np.array([x, y, z + VIEW_MARGIN.bottle_height, 1.0])]
        rows, ok_views = [], []
        for i, v in enumerate(views_for(spot), start=1):
            lift = INSPECTION.work_lift[spot] if v.lift is None else v.lift
            p, R = geo.kin.compute_forward_kinematics(NAMES.wrist_camera_frames[0], geo.q(lift, v.arm, v.wrist_yaw, v.wrist_pitch))
            Ti = np.linalg.inv(T_wb @ _mat(np.asarray(p), np.asarray(R)))
            uv = []
            for q in pts:
                c = Ti @ q
                uv.append(None if c[2] <= 0 else (W / 2 + f * c[0] / c[2], H / 2 + f * c[1] / c[2]))
            if all(a is not None for a in uv):
                edge = min(min(u, W - u, vv, H - vv) for u, vv in uv)
                rows.append((i, v.name, [(round(u), round(vv)) for u, vv in uv], round(edge)))
                if edge >= m:
                    ok_views.append(i)
        log(f"[4단계 확인] 시점 여유 {spot} {name}: (시점, 이름, 바닥·꼭대기 px, 가장자리까지 px) {rows} -> {m} px 이상 시점 {ok_views}")
        if not ok_views:
            out.append(f"6 시점 여유 / {spot} {name} 이 가장자리 {m} px 안쪽인 시점 >= 1 / {rows}")
    return out
