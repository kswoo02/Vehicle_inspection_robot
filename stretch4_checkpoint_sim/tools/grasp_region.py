"""집기 가능 영역 계산 [확정 2026-11-29] (정적 계산 1회, 로봇 동작 없음)

문 4곳 각각, 고정 자리에서 지금 집기 방식(수평 접근)으로 아래를 모두 만족하는 생수 위치 (차량 x, y 격자 2.5 cm, z = 받침면):
  1 받침면: 위에서 아래로 레이캐스트 첫 차량 충돌체. 생수 바닥 원(반지름 = 충돌체 최대 지름/2)의 5 점이 높이 차 <= 1 cm, 법선 z >= cos 10°
    생수 부피(상자, 바닥 +5 mm ~ 꼭대기)가 차량 충돌체와 겹치지 않음
  2 팔 도달 (ToolSolver: 리프트·팔·손목 yaw 한계, 잔차 5 mm)
  3 집기 접근 정적 3 cm (벌린 손가락, hazard_static.pick_approach 와 같은 순서)
  4 스캔 시점 중 하나 이상에서 생수 바닥·꼭대기가 화면 가장자리 VIEW_MARGIN.edge_px 안쪽, 깊이 0.3~4 m, 카메라->생수 중심·꼭대기 시선이 차량에 안 막힘
  5 그 자리 스캔 동작(시점 이동 표본) 동안 로봇 링크 상자와 생수 상자 3 cm 이상 (검사 중 생수를 건드리지 않음)
여유 = 집기 접근 최소 거리 (8 cm 까지 측정). 가장 큰 곳을 고름 (같으면 화면 여유 큰 쪽)
실행: <Isaac Sim>/python.sh tools/grasp_region.py
"""
import json, math, os, sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import numpy as np
from scene.build_scene import build_scene
sc = build_scene()
import omni.timeline
omni.timeline.get_timeline_interface().play()
for _ in range(20):
    app.update()
from omni.physx import get_physx_scene_query_interface
from stretch_safe.robot import RobotHandle
from stretch_safe.geometry import RobotGeometry, OverlapChecker, _mat, obb_overlap
from stretch_safe.config import BASKETS, STATIC, GRASP, CAMERAS, NAMES, INSPECTION, VIEW_MARGIN, finger_open_for
from mission import frames as F
from mission.frames import get_vehicle_frame, Pose2
from mission.static_route import TARGETS
from mission.hazard import ToolSolver, item_max_diameter
from mission.inspect_door import views_for, view_moves, CAPTURE

robot = RobotHandle(sc["robot"])
geo = RobotGeometry(robot, margin=STATIC.box_margin)
ov = OverlapChecker(robot)
vf = get_vehicle_frame()
sq = get_physx_scene_query_interface()
F.apply_spots({k: Pose2(x, y, F.SPOTS[k].yaw) for k, (x, y) in BASKETS.spots_ref.items()}, slow={}, extra_via={})
solver = ToolSolver(geo)
DIA, _ = item_max_diameter("/World/Items/WaterBottle")
R_B, H_B = DIA / 2, VIEW_MARGIN.bottle_height
THETA = finger_open_for(DIA, DIA)
W, H = CAMERAS.width, CAMERAS.height
FPX = (W / 2) / math.tan(math.radians(CAMERAS.hfov_deg) / 2)
M = VIEW_MARGIN.edge_px
N = 8
SEAT_ONLY = "seat" in sys.argv[1:]              # [2026-11-29] 시트 위만 (받침면 충돌체 이름에 seat)
STEP = 0.01                                     # 팔이 뻗는 선 위 (손목 yaw <= 0.05) 는 좁은 띠라 1 cm 격자
MAXD = 0.08
VEH = "/World/Vehicles"


def ray_down(x, y):
    hits = []

    def cb(h):
        hits.append((float(h.distance), str(h.collision), np.array([h.normal[0], h.normal[1], h.normal[2]]), float(h.position[2])))
        return True
    # [버그 수정 2026-11-29] 1.6 m 에서 쏘면 차 지붕(약 1.35 m)에 먼저 맞아 실내 시트가 '받침면 아님'으로 빠짐 -> 지붕 아래 1.25 m 에서 쏨
    sq.raycast_all((float(x), float(y), 1.25), (0.0, 0.0, -1.0), 1.65, cb)
    hits = [h for h in hits if not h[1].startswith("/World/Items") and not h[1].startswith("/World/stretch")]
    return min(hits, key=lambda h: h[0]) if hits else None


def los_blocked(o, p):
    d = np.asarray(p) - o
    dist = float(np.linalg.norm(d))
    hits = []

    def cb(h):
        hits.append((float(h.distance), str(h.collision)))
        return True
    sq.raycast_all(tuple(o.tolist()), tuple((d / dist).tolist()), dist, cb)
    hits = [h for h in hits if h[1].startswith(VEH) and h[0] < dist - 0.03]
    return bool(hits)


def support(wx, wy):
    c = ray_down(wx, wy)
    if c is None or not c[1].startswith(VEH):
        return None, "받침면 없음/차량 밖"
    zs = [c[3]]
    for a in range(4):
        h = ray_down(wx + R_B * math.cos(a * math.pi / 2), wy + R_B * math.sin(a * math.pi / 2))
        if h is None or not h[1].startswith(VEH) or h[2][2] < math.cos(math.radians(10)):
            return None, "가장자리/기울어짐"
        zs.append(h[3])
    if c[2][2] < math.cos(math.radians(10)) or max(zs) - min(zs) > 0.01:
        return None, "평평하지 않음"
    z = max(zs)
    box = [("bottle", np.array([wx, wy, z + 0.005 + (H_B - 0.005) / 2]), np.array([R_B, R_B, (H_B - 0.005) / 2]), np.eye(3))]
    if ov._hits_one(box[0][1], box[0][2], box[0][3], (VEH,)):
        return None, "생수 부피가 차체와 겹침"
    return z, c[1].split("/")[-1]


def scan_poses(spot):
    lift = INSPECTION.work_lift[spot]
    cur = dict(lift=lift, arm=0.0, wrist_yaw=0.0, wrist_pitch=0.0)
    out = []
    for desc, tgt, i, v in view_moves(spot, lift, INSPECTION, 1, None):
        if tgt == CAPTURE:
            continue
        start = dict(cur)
        cur.update(tgt)
        for k in range(1, 5):
            out.append({j: start[j] + (cur[j] - start[j]) * k / 4 for j in cur})
    return out


def pick_clear(xy, yaw, sol, l0):
    a_back = max(0.0, sol["arm"] - GRASP.approach_back)
    seq = [(l0 + (sol["lift"] - l0) * k / N, 0.0, 0.0, 0.0) for k in range(N + 1)]
    seq += [(sol["lift"], 0.0, sol["wrist_yaw"] * k / N, 0.0) for k in range(N + 1)]
    seq += [(sol["lift"], a_back * k / N, sol["wrist_yaw"], 0.0) for k in range(N + 1)]
    seq += [(sol["lift"], a_back + (sol["arm"] - a_back) * k / N, sol["wrist_yaw"], 0.0) for k in range(N + 1)]
    best = (MAXD, None, None)
    for qa in seq:
        boxes = geo.link_boxes_world(xy, yaw, geo.q(*qa), finger=THETA)
        d, lk, other = ov.clearance(boxes, TARGETS, best[0])
        if lk is not None and d < best[0]:
            best = (d, lk, str(other).split("/")[-1])
            if d < STATIC.min_clearance:
                break
    return best


result = {}
ONLY = [a for a in sys.argv[1:] if a in ("P1", "P2", "P4", "P5")]
for spot in (ONLY or ("P1", "P2", "P4", "P5")):
    p0 = F.SPOTS[spot]
    sp = vf.to_world(p0)
    xy, yaw = (sp.x, sp.y), sp.yaw
    T_wb = geo.base_pose(xy, yaw)
    cams = []
    for i, v in enumerate(views_for(spot), start=1):
        lift = INSPECTION.work_lift[spot] if v.lift is None else v.lift
        p, R = geo.kin.compute_forward_kinematics(NAMES.wrist_camera_frames[0], geo.q(lift, v.arm, v.wrist_yaw, v.wrist_pitch))
        T = T_wb @ _mat(np.asarray(p), np.asarray(R))
        cams.append((i, v.name, T, np.linalg.inv(T)))
    scan_boxes = [geo.link_boxes_world(xy, yaw, geo.q(q["lift"], q["arm"], q["wrist_yaw"], q["wrist_pitch"])) for q in scan_poses(spot)]
    side = math.copysign(1.0, p0.y)
    why = {}
    ok = []
    seat_seen = {}
    for vx in np.arange(p0.x - 0.45, p0.x + 0.45 + 1e-9, STEP):
        for ay in np.arange(0.20, 0.90 + 1e-9, STEP):
            vy = side * ay
            w = vf.to_world(Pose2(float(vx), float(vy), 0.0))
            z, sup = support(w.x, w.y)
            if SEAT_ONLY:
                c0 = ray_down(w.x, w.y)
                nm = c0[1].split("/")[-1] if c0 else ""
                if "seat" not in nm.lower() and "cushion" not in nm.lower():   # 뒷좌석은 interior__rear_cushion
                    why["받침면이 시트 아님"] = why.get("받침면이 시트 아님", 0) + 1
                    continue
                seat_seen[nm] = seat_seen.get(nm, 0) + 1
            if z is None:
                why[sup] = why.get(sup, 0) + 1
                continue
            ctr = np.array([w.x, w.y, z + H_B / 2])
            sol = solver.solve(xy, yaw, ctr)
            if not sol["ok"]:
                why["도달 불가"] = why.get("도달 불가", 0) + 1
                continue
            if abs(sol["wrist_yaw"]) > GRASP.yaw_hold:              # [확정 2026-11-29] 손목 정면으로 팔이 뻗는 선 위만
                why["손목 yaw > %.2f" % GRASP.yaw_hold] = why.get("손목 yaw > %.2f" % GRASP.yaw_hold, 0) + 1
                continue
            vis = []
            for i, nm, T, Ti in cams:
                uv = []
                for q in (np.array([w.x, w.y, z, 1.0]), np.array([w.x, w.y, z + H_B, 1.0])):
                    c = Ti @ q
                    uv.append(None if not (0.3 <= c[2] <= 4.0) else (W / 2 + FPX * c[0] / c[2], H / 2 + FPX * c[1] / c[2]))
                if any(a is None for a in uv):
                    continue
                edge = min(min(u, W - u, vv, H - vv) for u, vv in uv)
                if edge < M:
                    continue
                o = T[:3, 3]
                if los_blocked(o, ctr) or los_blocked(o, ctr + np.array([0, 0, H_B / 2 - 0.01])):
                    continue
                vis.append((i, nm, round(edge)))
            if not vis:
                why["화면에 안 보임"] = why.get("화면에 안 보임", 0) + 1
                continue
            bb = (ctr, np.array([R_B, R_B, H_B / 2]) + STATIC.min_clearance, np.eye(3))
            if any(obb_overlap(bb, (c, h, Rr)) for boxes in scan_boxes for _, c, h, Rr in boxes):
                why["스캔 중 로봇과 3 cm 미만"] = why.get("스캔 중 로봇과 3 cm 미만", 0) + 1
                continue
            d, lk, other = pick_clear(xy, yaw, sol, INSPECTION.work_lift[spot])
            if d < STATIC.min_clearance:
                why["집기 접근 3 cm 미만"] = why.get("집기 접근 3 cm 미만", 0) + 1
                continue
            ok.append(dict(v=(round(float(vx), 3), round(float(vy), 3), round(z, 3)), world=(round(w.x, 4), round(w.y, 4), round(z, 4)),
                           support=sup, clear_cm=round(d * 100, 1), clear_vs=(lk, other), views=vis, sol=sol,
                           edge=max(e for _, _, e in vis)))
    best = max(ok, key=lambda r: (r["clear_cm"], r["edge"])) if ok else None
    rng = None
    if ok:
        a = np.array([r["v"] for r in ok])
        rng = dict(n=len(ok), x=(float(a[:, 0].min()), float(a[:, 0].max())), y=(float(a[:, 1].min()), float(a[:, 1].max())),
                   z=(float(a[:, 2].min()), float(a[:, 2].max())), supports=sorted({r["support"] for r in ok}))
    result[spot] = dict(range=rng, best=best, rejected=why, seat_hits=seat_seen)
    print(f"REGION {spot}: 가능 {len(ok)} / 범위 {rng} / 고름 {best} / 탈락 {why} / 시트 표본 {seat_seen}", flush=True)
print("RESULT_JSON " + json.dumps(result, ensure_ascii=False, default=str), flush=True)
os._exit(0)
