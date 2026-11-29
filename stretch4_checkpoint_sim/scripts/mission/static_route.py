"""정적 검사 (시뮬레이션 스텝 없이): 이동 자세·작업 동작의 실제 링크 상자 <-> 차량(열린 문·차체) 최소 거리 >= 3 cm
(자리 찾기에서 2 cm 로 정한 자리는 그 자리 작업·진입 구간을 2 cm 기준으로)

경로는 실행 때와 같은 SmoothPath 를 STATIC.step 간격으로 표본. 작업 동작은 view_moves() 와 같은 순서.
구간이 실패하면 열린 문 끝 바깥 경유점 1개를 계산해 넣고 그 구간만 다시 검사 (계산 1회, 반복 조정 없음).
"""
import math
import numpy as np

from stretch_safe.config import STATIC, INSPECTION, SCENE, TRAVEL, SPOT_SEARCH, BASKETS
from stretch_safe.path import SmoothPath
from . import frames as F
from .frames import Pose2
from .inspect_door import view_moves, CAPTURE

N_SUB = 6          # 관절 움직임 하나를 나누는 표본 수
VEHICLE_TARGETS = ("/World/Vehicles",)                 # 자리 찾기 대상 (차량만)
TARGETS = VEHICLE_TARGETS + (BASKETS.root,)            # 정적 검사 대상: 차량 + 바구니 로봇 (4단계에만 있음) [확정]


def start_pose():
    x, y, yaw = SCENE.robot_start
    return Pose2(x, y, math.radians(yaw))


def legs(vf):
    """[(이름, (a, b), 월드 경유점 [(x, y, yaw)], 이동 중 리프트)]  복귀는 같은 길을 거꾸로 가므로 같은 표본"""
    st = start_pose()
    out = [("시작->P1", ("S", "P1"),
            [st.as_tuple()] + [p.as_tuple() for p in F.start_to_p1(st, vf)] + [vf.to_world(F.SPOTS["P1"]).as_tuple()], 0.0)]
    for a, b in zip(F.INSPECT_ORDER[:-1], F.INSPECT_ORDER[1:]):
        out.append((f"{a}->{b}", (a, b), [p.as_tuple() for p in F.route_world(a, b, vf)], TRAVEL.lift_max))
    return out


def path_samples(waypoints, step=STATIC.step):
    path = SmoothPath(waypoints)
    n = max(2, int(math.ceil(path.length / step)) + 1)
    return [(path.at(s)[0], path.at(s)[1]) for s in np.linspace(0.0, path.length, n)]


def work_samples(spot, travel_lift):
    """view_moves() 순서대로 관절 움직임마다 N_SUB 개 표본 [(설명, (lift, arm, yaw, pitch))]. 끝에 이동 전 리프트 내림"""
    cur = dict(lift=travel_lift, arm=0.0, wrist_yaw=0.0, wrist_pitch=0.0)
    out = []
    for desc, tgt, i, v in view_moves(spot, INSPECTION.work_lift[spot]):
        if tgt == CAPTURE:
            continue
        (k, val), = tgt.items()
        a = cur[k]
        for j in range(1, N_SUB + 1):
            cur[k] = a + (val - a) * j / N_SUB
            out.append((desc, (cur["lift"], cur["arm"], cur["wrist_yaw"], cur["wrist_pitch"])))
    if cur["lift"] > TRAVEL.lift_max:
        a = cur["lift"]
        for j in range(1, N_SUB + 1):
            out.append(("이동 전 리프트 %.2f" % TRAVEL.lift_max, (a + (TRAVEL.lift_max - a) * j / N_SUB, 0.0, 0.0, 0.0)))
    return out


def need_for(spot):
    return SPOT_SEARCH.fallback_clearance if spot in F.SLOW_SPOTS else STATIC.min_clearance


class StaticChecker:
    def __init__(self, geo, ov, vf, log=print):
        self.geo, self.ov, self.vf, self.log = geo, ov, vf, log
        self.n = 0

    def clearance(self, xy, yaw, qargs, need):
        self.n += 1
        boxes = self.geo.link_boxes_world(xy, yaw, self.geo.q(*qargs))
        return self.ov.clearance(boxes, TARGETS, need)

    def _near_slow(self, xy):
        """2 cm 로 정한 자리의 진입·이탈 직선 (자리에서 문 끝 바깥 경유점까지) 위인지"""
        v = self.vf.to_vehicle_xy(xy)
        for spot in F.SLOW_SPOTS:
            p = F.SPOTS[spot]
            if abs(v[0] - p.x) < 0.02 and abs(p.y) - 0.01 <= abs(v[1]) <= F.OUTSIDE + 0.01 and v[1] * p.y > 0:
                return True
        return False

    def check_leg(self, name, wps, lift):
        fails = []
        for xy, yaw in path_samples(wps):
            need = SPOT_SEARCH.fallback_clearance if self._near_slow(xy) else STATIC.min_clearance
            d, link, other = self.clearance(xy, yaw, (lift, 0.0, 0.0, 0.0), need)
            if link is not None and d < need:
                fails.append((name, "이동 (팔 0, 리프트 %.2f, 손목 앞)" % lift, round(float(xy[0]), 3), round(float(xy[1]), 3),
                              link, other.split("/")[-1], round(d * 100, 1)))
        return fails

    def check_work(self, spot, travel_lift):
        p = self.vf.to_world(F.SPOTS[spot])
        need = need_for(spot)
        fails = []
        ws = work_samples(spot, travel_lift)
        for what, qa in ws:
            d, link, other = self.clearance((p.x, p.y), p.yaw, qa, need)
            if link is not None and d < need:
                fails.append((f"{spot} 작업(리프트 {INSPECTION.work_lift[spot]:.2f})", what, round(p.x, 3), round(p.y, 3),
                              link, other.split("/")[-1], round(d * 100, 1)))
        return fails, len(ws)

    # ---------- 구간 실패 시 문 끝 바깥 경유점 ----------
    def door_tips(self):
        """열린 문마다 (차 옆면에서 가장 먼) 끝점: 차량 좌표, 월드 좌표"""
        import omni.usd
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        tips = {}
        for d in ("door_fr", "door_rr", "door_fl", "door_rl"):
            b = cache.ComputeWorldBound(stage.GetPrimAtPath(f"{SCENE.car_path}/sonata/{d}"))
            rng, M = b.GetRange(), b.GetMatrix()
            corners = [np.array(M.Transform(rng.GetCorner(i)))[:2] for i in range(8)]
            cv = np.array([self.vf.to_vehicle_xy(c) for c in corners])
            k = int(np.argmax(np.abs(cv[:, 1])))
            tips[d] = (cv[k], corners[k])
        return tips

    def extra_waypoint(self, fails, lift):
        """실패 표본에서 가장 가까운 열린 문의 끝 + 로봇이 그 방향으로 튀어나온 거리 + 5 cm"""
        fx = np.array([[f[2], f[3]] for f in fails])
        door, (tip_v, tip_w) = min(self.door_tips().items(),
                                   key=lambda kv: float(np.min(np.linalg.norm(fx - kv[1][1], axis=1))))
        side = math.copysign(1.0, tip_v[1])
        yaw_v = -math.pi / 2 if side > 0 else math.pi / 2                # 그 쪽 자리와 같은 방향 (차를 봄)
        o = self.vf.to_world(Pose2(0.0, side, 0.0))
        outward_w = np.array([o.x - self.vf.x, o.y - self.vf.y])
        prot = self.protrusion(self.vf.to_world(Pose2(0.0, 0.0, yaw_v)).yaw, outward_w, lift)
        w = Pose2(float(tip_v[0]), float(tip_v[1] + side * (prot + SPOT_SEARCH.waypoint_margin)), yaw_v)
        return door, prot, w

    def protrusion(self, yaw_w, direction_w, lift):
        """이동 자세 링크 상자 꼭짓점을 방향으로 투영한 최대 거리 (로봇 중심 기준)"""
        boxes = self.geo.link_boxes_world((0.0, 0.0), yaw_w, self.geo.q(lift, 0.0, 0.0, 0.0))
        u = np.asarray(direction_w, float) / np.linalg.norm(direction_w)
        m = 0.0
        for _, c, h, R in boxes:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        p = c + R @ (h * np.array([sx, sy, sz]))
                        m = max(m, float(p[:2] @ u))
        return m

    # ---------- 전체 ----------
    def run(self):
        fails_all, new_via = [], {}
        for name, pair, wps, lift in legs(self.vf):
            f = self.check_leg(name, wps, lift)
            if f and pair[0] != "S":
                door, prot, w = self.extra_waypoint(f, lift)
                new_via[pair] = w
                F.EXTRA_VIA[pair] = w
                F.rebuild_routes()
                wps2 = [p.as_tuple() for p in F.route_world(pair[0], pair[1], self.vf)]
                self.log(f"[정적] {name}: {len(f)} 곳 미만 -> 경유점 추가 (차량 x {w.x:.3f}, y {w.y:.3f}; "
                         f"{door} 끝 + 로봇 돌출 {prot:.3f} + {SPOT_SEARCH.waypoint_margin:.2f})")
                name += " (경유점 추가)"
                f = self.check_leg(name, wps2, lift)
            self.log(f"[정적] {name}: " + ("통과" if not f else f"미만 {len(f)} 곳"))
            fails_all += f
        for spot in F.INSPECT_SPOTS:
            f, n = self.check_work(spot, 0.0 if spot == "P1" else TRAVEL.lift_max)
            self.log(f"[정적] {spot} 작업 동작 (리프트 {INSPECTION.work_lift[spot]:.2f}, 기준 {need_for(spot)*100:.0f} cm): "
                     f"표본 {n} -> " + ("통과" if not f else f"미만 {len(f)} 곳"))
            fails_all += f
        for f in fails_all:
            self.log("[정적 실패] %s | %s | (%.3f, %.3f) | %s <-> %s | %.1f cm" % f)
        return not fails_all, fails_all, new_via
