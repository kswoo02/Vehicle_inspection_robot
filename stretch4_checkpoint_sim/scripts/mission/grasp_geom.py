"""[확정 2026-11-29] 손가락 접촉 기하 계산 (시뮬레이션 시험 없음)

PhysX 는 손가락 충돌체를 physics:approximation = convexHull 로 다룸 (메시 표면이 아니라 감싼 볼록 껍질).
그래서 충돌체마다 점들을 그리퍼 평면(quick_connect_interface_link 의 x-y, z 위)으로 투영해 2D 볼록 껍질(다각형)을 만들고,
  손가락 높이(약 3 cm)가 병 몸통(14.8 cm) 안이라 투영이 정확함.
왼손가락 충돌체(손가락·손끝·aruco 손끝 링크)는 관절(원점 (0.0378, 0.0221), z 축)을 중심으로 θ 회전, 오른쪽은 거울 대칭(-z).
병(반지름 r, 세로축 (cx, 0))에 대해 벌린 상태에서 닫아 갈 때 처음 닿는 θ 와 접촉점(다각형 위 가장 가까운 점)을 찾고,
두 접촉점을 잇는 선과 병 축 사이 거리(현 오프셋)가 0 에 가장 가까운 cx -> 팔을 넣는 깊이 = grasp_center x - cx
"""
import math

import numpy as np

PIVOT_L = np.array([0.0378, 0.022121])       # [URDF gripper_finger_left_joint origin]
PIVOT_R = np.array([0.0378, -0.0221214])     # [URDF gripper_finger_right_joint origin]
SIDE_LINKS = {"left": ("gripper_finger_left_link", "gripper_fingertip_left_link", "aruco_fingertip_left_link"),
              "right": ("gripper_finger_right_link", "gripper_fingertip_right_link", "aruco_fingertip_right_link")}
RESULT = None
TARGET = ""
ROWS, GX, HULLS = [], None, None


def open_angle(cx, r_clear):
    """[확정 2026-11-29] 그 자리(cx)에서 반지름 r_clear(병 반지름 + 한쪽 여유) 원에 손가락이 닿는 각도 = 벌림 각도 (양쪽 중 큰 값)"""
    HL, HR = HULLS
    a = _contact(HL, PIVOT_L, +1.0, cx, r_clear)
    b = _contact(HR, PIVOT_R, -1.0, cx, r_clear)
    if a is None or b is None:
        return None
    return max(a[0], b[0])


def clearance_along(theta, cx0, cx1, r, n=21):
    """벌림 각도 theta 에서 병 축이 cx0 -> cx1 로 들어올 때 손가락 다각형까지 최소 거리 - r (양쪽, 접근 중 여유)"""
    HL, HR = HULLS
    best = float("inf")
    for cx in np.linspace(cx0, cx1, n):
        c = np.array([cx, 0.0])
        best = min(best, _side_dist(HL, PIVOT_L, +1.0, theta, c)[0] - r, _side_dist(HR, PIVOT_R, -1.0, theta, c)[0] - r)
    return best


def at(cx, log=print):
    """[확정 2026-11-29] 정한 병 축 위치(cx)에서의 접촉 각도·링크·현 오프셋·간격 (계산 표본 중 가장 가까운 것)"""
    if not ROWS:
        return None
    t = min(ROWS, key=lambda r: abs(r["cx"] - cx))
    res = dict(stable=True, depth=GX - t["cx"], cx=t["cx"], grasp_center_x=GX, theta_contact=(t["th_l"] + t["th_r"]) / 2,
               theta_l=t["th_l"], theta_r=t["th_r"], gap_pred=t["gap"], offset_pred=t["offset"], link_l=t["link_l"], link_r=t["link_r"])
    log(f"[접촉 기하] 잡는 자리 병 축 x {t['cx']:.4f} m: 팔 더 넣는 깊이 {res['depth'] * 1000:.1f} mm, 접촉 각도 L {t['th_l']:.4f} / R {t['th_r']:.4f}, "
        f"예측 접촉 링크 L {t['link_l']} / R {t['link_r']}, 예측 현 오프셋 {t['offset'] * 1000:.1f} mm, 예측 간격 {t['gap'] * 1000:.1f} mm (기록만)")
    return res


def _hull(pts):
    """2D 볼록 껍질 (Andrew monotone chain), 반시계"""
    P = sorted(set(map(tuple, np.round(pts, 6))))
    if len(P) < 3:
        return np.array(P)
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def _colliders(stage, robot_root, links, qc_path):
    """링크 이름 -> [그리퍼 평면 투영 2D 볼록 껍질] (충돌체 프림마다 하나)"""
    from pxr import Usd, UsdGeom, UsdPhysics
    xc = UsdGeom.XformCache()
    Wq = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(qc_path)).GetInverse()
    out = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(robot_root), Usd.TraverseInstanceProxies()):
        if p.GetName() not in links:
            continue
        for col in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
            if not col.HasAPI(UsdPhysics.CollisionAPI):
                continue
            pts = []
            for m in Usd.PrimRange(col, Usd.TraverseInstanceProxies()):
                if m.IsA(UsdGeom.Mesh):
                    M = xc.GetLocalToWorldTransform(m) * Wq
                    pts += [(M.Transform(v)[0], M.Transform(v)[1]) for v in (UsdGeom.Mesh(m).GetPointsAttr().Get() or [])]
            if len(pts) >= 3:
                out.setdefault(p.GetName(), []).append(_hull(np.array(pts, float)))
    return out


def _colliders_cooked(stage, robot_root, links, qc_path, log=print):
    """PhysX 가 실제로 만든 볼록 조각들 (request_convex_collision_representation, 재생 후).
    링크 이름 -> [조각마다 그리퍼 평면 투영 2D 볼록 껍질]. 조각 꼭짓점은 충돌체 프림 좌표"""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysicsSchemaTools
    from omni.physx import get_physx_cooking_interface
    xc = UsdGeom.XformCache()
    Wq = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(qc_path)).GetInverse()
    sid = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    ck = get_physx_cooking_interface()
    out, info = {}, {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(robot_root)):
        if p.GetName() not in links:
            continue
        for col in Usd.PrimRange(p):
            if not col.HasAPI(UsdPhysics.CollisionAPI):
                continue
            got = {}

            def cb(result, convexes, got=got):
                got["r"], got["c"] = result, list(convexes)
            ck.request_convex_collision_representation(stage_id=sid, collision_prim_id=PhysicsSchemaTools.sdfPathToInt(col.GetPath()),
                                                       run_asynchronously=False, on_result=cb)
            if not got.get("c"):
                info[p.GetName()] = f"결과 없음 {got.get('r')}"
                continue
            M = xc.GetLocalToWorldTransform(col) * Wq
            hulls = []
            for cv in got["c"]:
                pts = [(M.Transform((v[0], v[1], v[2]))[0], M.Transform((v[0], v[1], v[2]))[1]) for v in cv.vertices]
                if len(pts) >= 3:
                    hulls.append(_hull(np.array(pts, float)))
            out.setdefault(p.GetName(), []).extend(hulls)
            info[p.GetName()] = f"조각 {len(hulls)}"
    log(f"[접촉 기하] PhysX 볼록 조각: {info}")
    return out


def _seg_closest(c, a, b):
    ab = b - a
    t = 0.0 if float(ab @ ab) < 1e-18 else min(1.0, max(0.0, float((c - a) @ ab) / float(ab @ ab)))
    return a + t * ab


def _poly_dist(c, poly):
    """점 c 에서 다각형까지 (안이면 음수), 가장 가까운 경계점"""
    best, bp = float("inf"), None
    for i in range(len(poly)):
        q = _seg_closest(c, poly[i], poly[(i + 1) % len(poly)])
        d = float(np.linalg.norm(c - q))
        if d < best:
            best, bp = d, q
    inside = all(((poly[(i + 1) % len(poly)][0] - poly[i][0]) * (c[1] - poly[i][1]) -
                  (poly[(i + 1) % len(poly)][1] - poly[i][1]) * (c[0] - poly[i][0])) >= 0 for i in range(len(poly)))
    return (-best if inside else best), bp


def _rot(pts, pivot, th):
    cth, sth = math.cos(th), math.sin(th)
    d = pts - pivot
    return pivot + np.column_stack([cth * d[:, 0] - sth * d[:, 1], sth * d[:, 0] + cth * d[:, 1]])


def _side_dist(hulls, pivot, sign, th, c):
    best = (float("inf"), None, None)
    for link, polys in hulls.items():
        for poly in polys:
            d, q = _poly_dist(c, _rot(poly, pivot, sign * th))
            if d < best[0]:
                best = (d, q, link)
    return best


def _contact(hulls, pivot, sign, cx, r, th_open=0.5):
    c = np.array([cx, 0.0])
    if _side_dist(hulls, pivot, sign, th_open, c)[0] - r <= 0 or _side_dist(hulls, pivot, sign, 0.0, c)[0] - r > 0:
        return None
    lo, hi = 0.0, th_open
    for _ in range(36):
        mid = (lo + hi) / 2
        if _side_dist(hulls, pivot, sign, mid, c)[0] - r <= 0:
            lo = mid
        else:
            hi = mid
    d, q, link = _side_dist(hulls, pivot, sign, hi, c)
    return hi, q, link


def compute(stage, robot_root, diameter, qc_name="quick_connect_interface_link", grasp_name="grasp_center_link",
            cx_range=(0.12, 0.32), step=0.001, approx="convexHull", cooked=False, chord_tol=0.003, stable_mm=2.0, log=print):
    from pxr import Usd, UsdGeom
    find = lambda n: next(str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(robot_root)) if p.GetName() == n)
    qc = find(qc_name)
    xc = UsdGeom.XformCache()
    gx = float((xc.GetLocalToWorldTransform(stage.GetPrimAtPath(find(grasp_name))) *
                xc.GetLocalToWorldTransform(stage.GetPrimAtPath(qc)).GetInverse()).ExtractTranslation()[0])
    get = (lambda links: _colliders_cooked(stage, robot_root, links, qc, log)) if cooked else (lambda links: _colliders(stage, robot_root, links, qc))
    HL = get(SIDE_LINKS["left"])
    HR = get(SIDE_LINKS["right"])
    r = diameter / 2
    rows = []
    for cx in np.arange(cx_range[0], cx_range[1] + 1e-9, step):
        a = _contact(HL, PIVOT_L, +1.0, cx, r)
        b = _contact(HR, PIVOT_R, -1.0, cx, r)
        if a is None or b is None:
            continue
        pl, pr = a[1], b[1]
        u = pr - pl
        nu = float(np.linalg.norm(u))
        off = abs(float(np.cross(u / nu, np.array([cx, 0.0]) - pl))) if nu > 1e-9 else float("inf")
        rows.append(dict(cx=float(cx), th_l=a[0], th_r=b[0], pl=pl, pr=pr, link_l=a[2], link_r=b[2], gap=nu, offset=off))
    if not rows:
        log("[접촉 기하] 닿는 깊이 없음")
        return None
    global ROWS, GX, HULLS
    ROWS, GX, HULLS = rows, gx, (HL, HR)
    # 안정 구간: 앞뒤 stable_mm 안의 표본도 모두 현 오프셋 <= chord_tol 인 cx 중 가장 긴 연속 구간의 가운데 (모서리 한 점 해 제외)
    k = int(round(stable_mm / 1000 / step))
    okv = [t["offset"] <= chord_tol for t in rows]
    stable = [i for i in range(len(rows)) if i - k >= 0 and i + k < len(rows) and all(okv[i - k:i + k + 1])
              and all(abs(rows[j + 1]["cx"] - rows[j]["cx"] - step) < 1e-6 for j in range(i - k, i + k))]
    runs, cur = [], []
    for i in stable:
        if cur and i != cur[-1] + 1:
            runs.append(cur); cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    if not runs:
        best = min(rows, key=lambda t: t["offset"])
        log(f"[접촉 기하] 안정 구간 없음 (앞뒤 {stable_mm:.0f} mm 안에서 현 오프셋 <= {chord_tol * 1000:.0f} mm 인 깊이 없음). 최소 오프셋 {best['offset'] * 1000:.2f} mm @ x {best['cx']:.4f}")
        res = dict(depth=None, offset_pred=best["offset"], cx=best["cx"], approx=approx, stable=False,
                   samples=[(round(t["cx"], 3), round(t["offset"] * 1000, 1), round(t["gap"] * 1000, 1), t["link_l"].replace("gripper_", "")) for t in rows[::5]])
        log(f"[접촉 기하] (병 축 x, 현 오프셋 mm, 간격 mm, 왼쪽 접촉 링크) 5 mm 간격: {res['samples']}")
        return res
    run = max(runs, key=len)
    best = rows[run[len(run) // 2]]
    res = dict(stable=True, stable_range=(rows[run[0]]["cx"], rows[run[-1]]["cx"]), depth=gx - best["cx"], cx=best["cx"], grasp_center_x=gx, theta_contact=(best["th_l"] + best["th_r"]) / 2,
               theta_l=best["th_l"], theta_r=best["th_r"], gap_pred=best["gap"], offset_pred=best["offset"],
               link_l=best["link_l"], link_r=best["link_r"], approx=approx,
               hulls={k: [len(p) for p in v] for k, v in {**HL, **HR}.items()},
               samples=[(round(t["cx"], 3), round(t["offset"] * 1000, 1), round(t["gap"] * 1000, 1), t["link_l"].replace("gripper_", "")) for t in rows[::10]])
    log(f"[접촉 기하] 근사 {approx}, 충돌체 껍질 꼭짓점 수 {res['hulls']}, grasp_center x {gx:.4f} m")
    log(f"[접촉 기하] 안정 구간 병 축 x {res['stable_range'][0]:.4f} ~ {res['stable_range'][1]:.4f} m (가운데 선택)")
    log(f"[접촉 기하] 병 축 x {best['cx']:.4f} m 에서 현 오프셋 {best['offset'] * 1000:.2f} mm, 예측 접촉점 간격 {best['gap'] * 1000:.1f} mm (지름 {diameter * 1000:.1f}), "
        f"예측 접촉 링크 L {best['link_l']} / R {best['link_r']}, 접촉 각도 L {best['th_l']:.4f} / R {best['th_r']:.4f} rad -> 팔 더 넣는 깊이 {res['depth'] * 1000:.1f} mm")
    log(f"[접촉 기하] (병 축 x, 현 오프셋 mm, 간격 mm, 왼쪽 접촉 링크) 10 mm 간격: {res['samples']}")
    return res
