"""스캔 시점 설계 (계산만, 로봇 동작 없음) [확정 2026-11-28 사용자 스캔 순서]

자리마다 위 -> 아래 대상 순서. 대상마다 (리프트, 팔, 손목 yaw, 손목 pitch) 격자에서:
  1 대상 점이 손목 카메라 영상 안 (가장자리 여유), 손가락 가림 영역 밖, 깊이 0.3~4 m   [Lula FK + 핀홀]
  2 카메라 -> 대상 시선이 막히지 않음 (PhysX 레이캐스트, 대상 앞 6 cm 안에서 맞으면 보임)
  3 점수: 영상 가운데에서 먼 정도 + 팔·리프트 변화 (작을수록 좋음)
  4 점수 순으로 정적 검사 3 cm (그 시점 동작: 팔 -> 손목 yaw -> 손목 pitch, 그 리프트에서) 통과하는 첫 후보
손목 pitch 제한 0.6 rad 은 아래로 숙이는 쪽(+)에만 [확정]. 위(-)는 URDF 한계.
실행: <Isaac Sim>/python.sh tools/design_views.py [spots_json]
  spots_json 을 주면 그 자리(차량 x, y)에서 설계·확인 (자리 찾기 결과가 바뀐 경우 다시 확인용)
"""
import json, math, os, sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import numpy as np
from scene.build_scene import build_scene
sc = build_scene()
import omni.timeline
from omni.physx import get_physx_scene_query_interface
omni.timeline.get_timeline_interface().play()
for _ in range(20):
    app.update()
from stretch_safe.robot import RobotHandle
from stretch_safe.geometry import RobotGeometry, OverlapChecker, _mat
from stretch_safe.config import CAMERAS, BASKETS, STATIC, JOINTS, NAMES
from mission.frames import get_vehicle_frame, Pose2
from mission.static_route import StaticChecker

robot = RobotHandle(sc["robot"])
geo = RobotGeometry(robot, margin=0.0)
ov = OverlapChecker(robot)
vf = get_vehicle_frame()
sq = get_physx_scene_query_interface()
chk = StaticChecker(geo, ov, vf, log=lambda *a: None)
W, H = CAMERAS.width, CAMERAS.height
F = (W / 2) / math.tan(math.radians(CAMERAS.hfov_deg) / 2)
MARGIN = 30                                   # [선정] 영상 가장자리 여유 [px]
FINGER = (180, 470, 245)                      # [step4 영상 확인] 손가락 가림: x 180~470, y >= 245
CAM = NAMES.wrist_camera_frames[0]
PITCH_DOWN_MAX = 0.6                          # [확정] 아래로 숙이는 쪽만
LIFTS = np.round(np.arange(0.35, 1.0001, 0.05), 3)
ARMS = np.round(np.arange(0.05, 0.4501, 0.05), 3)   # [선정] 0.05 이상: 도착 보정이 팔을 ±2 cm 줄이고 늘릴 여유
YAWS = np.round(np.arange(-1.0, 1.0001, 0.125), 3)
PITCHES = np.round(np.arange(-1.1, PITCH_DOWN_MAX + 1e-9, 0.1), 3)

spots = dict(BASKETS.spots_ref)
if len(sys.argv) > 1:
    spots.update({k: tuple(v) for k, v in json.loads(sys.argv[1]).items()})
YAW_OF = {"P1": -math.pi / 2, "P2": -math.pi / 2, "P4": math.pi / 2, "P5": math.pi / 2}
WORK = {"P1": 0.70, "P5": 0.70, "P2": 0.60, "P4": 0.60}
BOTTLE = {"P1": (0.112, 0.715), "P2": (-0.823, 0.685), "P4": (-0.776, -0.690), "P5": (0.186, -0.720)}   # config Scene.items (차량)
# 대상: (이름, 점들 (차량 x, y, z))  위 -> 아래 순서 [확정 사용자 순서]
TARGETS = {
    "P1": [("ceiling", [(0.00, 0.35, 1.345)]), ("dashboard", [(0.72, 0.68, 0.82)]), ("pedals", [(0.868, 0.37, 0.41)]),
           ("console", [(-0.12, 0.0, 0.441)]), ("seat", [(0.04, 0.38, 0.581)]),
           ("mat", [(BOTTLE["P1"][0], BOTTLE["P1"][1], 0.398), (BOTTLE["P1"][0], BOTTLE["P1"][1], 0.49)])],
    "P5": [("ceiling", [(0.00, -0.35, 1.345)]), ("dashboard", [(0.72, -0.45, 0.80)]), ("glovebox", [(0.90, -0.41, 0.521)]),
           ("seat", [(0.04, -0.38, 0.581)]),
           ("mat", [(BOTTLE["P5"][0], BOTTLE["P5"][1], 0.398), (BOTTLE["P5"][0], BOTTLE["P5"][1], 0.49)])],
    "P2": [("ceiling", [(-0.75, 0.35, 1.345)]), ("seatback", [(-0.49, 0.38, 0.75)]), ("seat", [(-0.80, 0.37, 0.566)]),
           ("mat", [(BOTTLE["P2"][0], BOTTLE["P2"][1], 0.398), (BOTTLE["P2"][0], BOTTLE["P2"][1], 0.49)])],
    "P4": [("ceiling", [(-0.85, -0.35, 1.345)]), ("seatback", [(-0.49, -0.38, 0.75)]), ("seat", [(-0.80, -0.37, 0.566)]),
           ("mat", [(BOTTLE["P4"][0], BOTTLE["P4"][1], 0.398), (BOTTLE["P4"][0], BOTTLE["P4"][1], 0.49)])],
}


def cam_T(T_wb, lift, arm, yaw, pitch):
    p, R = geo.kin.compute_forward_kinematics(CAM, geo.q(lift, arm, yaw, pitch))
    return T_wb @ _mat(np.asarray(p), np.asarray(R))


def project(T_wc, pts_w):
    out = []
    Ti = np.linalg.inv(T_wc)
    for p in pts_w:
        c = Ti @ np.append(p, 1.0)
        if c[2] <= 0:
            return None
        out.append((W / 2 + F * c[0] / c[2], H / 2 + F * c[1] / c[2], c[2]))
    return out


def visible(uvz):
    for u, v, z in uvz:
        if not (MARGIN <= u <= W - MARGIN and MARGIN <= v <= H - MARGIN):
            return False
        if FINGER[0] <= u <= FINGER[1] and v >= FINGER[2]:
            return False
        if not (0.3 <= z <= 4.0):
            return False
    return True


def los(T_wc, pts_w):
    o = T_wc[:3, 3]
    for p in pts_w:
        d = np.asarray(p) - o
        dist = float(np.linalg.norm(d))
        h = sq.raycast_closest(tuple(o.tolist()), tuple((d / dist).tolist()), dist + 0.05)
        if h["hit"] and h["distance"] < dist - 0.06:
            return False, str(h.get("collision", "")).split("/")[-1]
    return True, None


def static_ok(xy, yaw, lift, arm, wy, wp, n=6):
    worst = (1.0, None, None)
    seq = [(lift, arm * k / n, 0.0, 0.0) for k in range(n + 1)] + [(lift, arm, wy * k / n, 0.0) for k in range(1, n + 1)] + \
          [(lift, arm, wy, wp * k / n) for k in range(1, n + 1)]
    for qa in seq:
        d, link, other = chk.clearance(xy, yaw, qa, STATIC.min_clearance)
        if link is not None and d < worst[0]:
            worst = (d, link, str(other).split("/")[-1])
    return worst[1] is None, worst


result, missing = {}, []
for spot, targets in TARGETS.items():
    sx, sy = spots[spot]
    bw = vf.to_world(Pose2(sx, sy, YAW_OF[spot]))
    xy, byaw = (bw.x, bw.y), bw.yaw
    T_wb = geo.base_pose(xy, byaw)
    views = []
    for name, pts in targets:
        pts_w = [np.array([vf.to_world(Pose2(p[0], p[1], 0)).x, vf.to_world(Pose2(p[0], p[1], 0)).y, p[2]]) for p in pts]
        cands, why = [], {"frame": 0, "los": 0}
        blockers = {}
        for lift in LIFTS:
            for arm in ARMS:
                for wy in YAWS:
                    for wp in PITCHES:
                        T = cam_T(T_wb, lift, arm, wy, wp)
                        uvz = project(T, pts_w)
                        if uvz is None or not visible(uvz):
                            why["frame"] += 1
                            continue
                        ok, blk = los(T, pts_w)
                        if not ok:
                            why["los"] += 1
                            blockers[blk] = blockers.get(blk, 0) + 1
                            continue
                        u = np.mean([a[0] for a in uvz]); v = np.mean([a[1] for a in uvz])
                        score = math.hypot(u - W / 2, v - H / 2) / math.hypot(W / 2, H / 2) + 0.3 * arm + 0.3 * abs(lift - WORK[spot]) + 0.05 * abs(wy)
                        cands.append((score, float(lift), float(arm), float(wy), float(wp), [(round(a[0]), round(a[1]), round(a[2], 2)) for a in uvz]))
        cands.sort(key=lambda c: c[0])
        chosen = None
        for c in cands[:60]:
            ok, worst = static_ok(xy, byaw, c[1], c[2], c[3], c[4])
            if ok:
                chosen = (c, worst)
                break
        if chosen is None:
            reason = ("화면 안 후보 없음" if not cands else "정적 3 cm 통과 후보 없음 (점수 상위 60)")
            missing.append((spot, name, reason, dict(visible_los=len(cands), out_of_frame=why["frame"], blocked=why["los"],
                                                       top_blockers=sorted(blockers.items(), key=lambda kv: -kv[1])[:3])))
            print(f"MISS {spot} {name}: {reason} (화면·시선 통과 {len(cands)}, 막힘 상위 {sorted(blockers.items(), key=lambda kv: -kv[1])[:3]})", flush=True)
            continue
        c, worst = chosen
        views.append(dict(name=name, lift=round(c[1], 3), arm=round(c[2], 3), wrist_yaw=round(c[3], 3), wrist_pitch=round(c[4], 3), px=c[5]))
        print(f"VIEW {spot} {len(views)} {name}: lift {c[1]:.2f} arm {c[2]:.2f} yaw {c[3]:+.3f} pitch {c[4]:+.2f} px {c[5]} (후보 {len(cands)})", flush=True)
    result[spot] = views
print("RESULT_JSON " + json.dumps(result), flush=True)
print("MISSING_JSON " + json.dumps(missing, ensure_ascii=False), flush=True)
os._exit(0)
