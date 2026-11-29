"""자리 찾기 (정적 계산, 시뮬레이션 스텝 없음) [확정 SpotSearch]

문마다 격자 후보 (차 길이 방향: 문 개구부 앞끝~뒤끝, 차폭 방향: 기준 거리 ±10 cm, 2 cm 간격, 좌우 대칭 가정 없음)
후보마다 자세 전부에서 로봇 링크 <-> 차량(열린 문짝 포함) 최소 거리:
  서 있는 자세(팔 0), 그 자리의 스캔 동작 전부(static_route.work_samples), 진입·이탈 직선(자리 <-> 문 끝 바깥 경유점)
조건: 모든 자세에서 >= 3 cm, 스캔 목표마다 시점 하나 이상에서 손목 카메라 화각·깊이 안.
고르기: 조건을 만족하는 후보 중 최소 거리가 가장 큰 곳. 3 cm 후보가 없을 때만 2 cm (그 자리 진입 0.1 m/s).
2 cm 도 없으면 확정하지 않고 가장 나은 후보와 닿는 링크·상대를 돌려줌.

계산을 줄이는 방법: 자세마다 링크 상자를 로봇 베이스 좌표로 한 번만 계산(Lula FK)해 두고 후보마다 옮김.
후보를 하나씩 볼 때 지금까지의 최선보다 작아지면 그 후보는 더 보지 않음 (결과는 같음).
"""
import math
import numpy as np

from stretch_safe.config import SPOT_SEARCH, INSPECTION, CAMERAS, NAMES, TRAVEL
from . import frames as F
from .frames import Pose2
from .inspect_door import views_for
from .static_route import work_samples, VEHICLE_TARGETS as TARGETS


def _mat(p, R):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T


class PoseLibrary:
    """관절 자세 하나 -> 링크 상자 [(이름, T_base_link, 중심, 반길이)] (베이스 좌표, 한 번만 계산)"""

    def __init__(self, geo):
        self.geo = geo
        self.cache = {}

    def local(self, qargs):
        key = tuple(round(float(v), 5) for v in qargs)
        if key not in self.cache:
            q = self.geo.q(*qargs)
            out = []
            for name, (c, h) in self.geo.boxes.items():
                p, R = self.geo.kin.compute_forward_kinematics(name, q)
                out.append((name, _mat(np.asarray(p), np.asarray(R)), c, h))
            self.cache[key] = out
        return self.cache[key]

    @staticmethod
    def world(local, T_wb):
        res = []
        for name, T_bl, c, h in local:
            T = T_wb @ T_bl
            res.append((name, (T @ np.append(c, 1.0))[:3], h, T[:3, :3]))
        return res


class SpotSearcher:
    def __init__(self, geo, ov, vf, log=print, cfg=SPOT_SEARCH):
        self.geo, self.ov, self.vf, self.log, self.cfg = geo, ov, vf, log, cfg
        self.lib = PoseLibrary(geo)
        self.ranges = F.door_ranges()
        self.points = F.interior_points()
        frames = set(geo.kin.get_all_frame_names())
        self.cam_frame = next((f for f in NAMES.wrist_camera_frames if f in frames), None)
        self.n_queries = 0

    # ---------- 자세 목록 ----------
    def poses(self, spot):
        """[(설명, (lift, arm, yaw, pitch), 직선 오프셋 또는 None)]  직선 오프셋: 자리에서 바깥쪽으로 옮긴 거리"""
        travel_in = 0.0 if spot == "P1" else TRAVEL.lift_max
        out = [("서 있는 자세 리프트 %.2f" % travel_in, (travel_in, 0.0, 0.0, 0.0), 0.0)]
        p = F.SPOTS[spot]
        dist = F.OUTSIDE - abs(p.y)
        for lift in sorted({travel_in, TRAVEL.lift_max}):
            for d in np.arange(self.cfg.line_step, dist + 1e-9, self.cfg.line_step):
                out.append(("진입·이탈 직선 %.2f m (리프트 %.2f)" % (d, lift), (lift, 0.0, 0.0, 0.0), float(d)))
        for what, qa in work_samples(spot, travel_in):
            out.append((what, qa, 0.0))
        return out

    # ---------- 카메라 ----------
    def camera_ok(self, spot, T_wb):
        """목표마다 시점 하나 이상에서 화각·깊이 안. 반환 (전부 보임, {목표: 보인 시점 번호 목록})"""
        if self.cam_frame is None:
            return False, {"camera_frame": "없음"}
        s = CAMERAS
        th = math.tan(math.radians(s.hfov_deg / 2))
        tv = th * s.height / s.width
        zmin, zmax = INSPECTION.camera_depth
        seen = {}
        for i, v in enumerate(views_for(spot), start=1):
            lift = INSPECTION.work_lift[spot] if v.lift is None else v.lift
            p, R = self.geo.kin.compute_forward_kinematics(self.cam_frame, self.geo.q(lift, v.arm, v.wrist_yaw, v.wrist_pitch))
            T = T_wb @ _mat(np.asarray(p), np.asarray(R))
            Tinv = np.linalg.inv(T)
            for name in INSPECTION.targets[spot]:
                tv_ = self.points[name]
                w = self.vf.to_world(Pose2(tv_[0], tv_[1], 0.0))
                c = Tinv @ np.array([w.x, w.y, tv_[2], 1.0])          # 광학 프레임: z 앞, x 오른쪽, y 아래
                if zmin <= c[2] <= zmax and abs(c[0]) <= th * c[2] and abs(c[1]) <= tv * c[2]:
                    seen.setdefault(name, []).append(i)
        return all(n in seen for n in INSPECTION.targets[spot]), seen

    # ---------- 후보 평가 ----------
    def evaluate(self, spot, cand, poses, bound):
        """cand: 차량 좌표 Pose2. 반환 (최소 거리, 링크, 상대, 자세 설명). bound 아래로 떨어지면 바로 멈춤"""
        side = math.copysign(1.0, cand.y)
        worst = (self.cfg.cap, None, None, None)
        for what, qa, off in poses:
            pw = self.vf.to_world(Pose2(cand.x, cand.y + side * off, cand.yaw))
            T_wb = self.geo.base_pose((pw.x, pw.y), pw.yaw)
            boxes = PoseLibrary.world(self.lib.local(qa), T_wb)
            self.n_queries += len(boxes)
            d, link, other = self.ov.clearance(boxes, TARGETS, self.cfg.cap)
            if link is not None and d < worst[0]:
                worst = (d, link, other.split("/")[-1], what)
                if d < bound:
                    break
        return worst

    def search(self, spot):
        p0 = F.SPOTS[spot]
        x0, x1 = self.ranges[spot]
        xs = np.arange(x0, x1 + 1e-9, self.cfg.step)
        ys = p0.y + np.arange(-self.cfg.side_span, self.cfg.side_span + 1e-9, self.cfg.step)
        poses = self.poses(spot)
        cands = [Pose2(float(x), float(y), p0.yaw) for x in xs for y in ys]
        # 카메라 조건부터 (물리 질의 없음)
        cam = {}
        for c in cands:
            pw = self.vf.to_world(c)
            cam[(c.x, c.y)] = self.camera_ok(spot, self.geo.base_pose((pw.x, pw.y), pw.yaw))
        ok_cam = [c for c in cands if cam[(c.x, c.y)][0]]
        self.log(f"[자리] {spot}: 후보 {len(cands)} (x {x0:.3f}~{x1:.3f}, y {ys[0]:.3f}~{ys[-1]:.3f}), 카메라 조건 통과 {len(ok_cam)}")
        # 서 있는 자세 거리로 먼저 줄 세워 유망한 후보부터 (끊기 효과)
        stand = poses[:1]
        pre = sorted(((self.evaluate(spot, c, stand, -1.0)[0], c) for c in ok_cam), key=lambda t: -t[0])
        best = None
        for d0, c in pre:
            bound = best[0][0] if best else self.cfg.fallback_clearance
            if d0 <= bound:
                break                                          # 서 있는 자세부터 최선보다 작음 -> 나머지도 안 됨
            w = self.evaluate(spot, c, poses, bound)
            if w[0] >= self.cfg.fallback_clearance and (best is None or w[0] > best[0][0]):
                best = (w, c)
        if best is None and pre:                               # 2 cm 후보도 없음: 가장 나은 후보 (끊지 않고 끝까지)
            w = max(((self.evaluate(spot, c, poses, -1.0), c) for _, c in pre[:20]), key=lambda t: t[0][0])
            best = w
            status = "없음"
        else:
            status = ("3cm" if best[0][0] >= self.cfg.clearance else "2cm") if best else "없음"
        (d, link, other, what), c = best if best else ((0.0, None, None, None), None)
        return dict(spot=spot, status=status, pose=c, clearance=d, link=link, other=other, at=what,
                    camera=cam[(c.x, c.y)][1] if c else None, n_candidates=len(cands), n_camera=len(ok_cam))

    def verify(self, spot):
        """[확정] 고정 자리 확인: 모든 자세 3 cm (없으면 2 cm) + 카메라 조건. 다른 후보는 보지 않음"""
        p0 = F.SPOTS[spot]
        x, y = self.cfg.fixed[spot]
        c = Pose2(float(x), float(y), p0.yaw)
        pw = self.vf.to_world(c)
        cam_ok, seen = self.camera_ok(spot, self.geo.base_pose((pw.x, pw.y), pw.yaw))
        d, link, other, what = self.evaluate(spot, c, self.poses(spot), -1.0)
        status = "없음" if not cam_ok or d < self.cfg.fallback_clearance else ("3cm" if d >= self.cfg.clearance else "2cm")
        self.log(f"[자리 확인] {spot}: 고정 (x {x:.3f}, y {y:.3f}) 최소 {d * 100:.1f} cm, 카메라 조건 {'통과' if cam_ok else '불통과'} {seen}")
        return dict(spot=spot, status=status, pose=c, clearance=d, link=link, other=other, at=what,
                    camera=seen, n_candidates=1, n_camera=int(cam_ok))

    def run(self):
        results = {}
        for spot in F.INSPECT_SPOTS:
            r = self.verify(spot) if spot in self.cfg.fixed else self.search(spot)
            results[spot] = r
            if r["pose"] is not None:
                self.log("[자리] %s: %s 위치 차량(x %.3f, y %.3f), 최소 %.1f cm, %s <-> %s (%s), 카메라 %s" % (
                    spot, r["status"], r["pose"].x, r["pose"].y, r["clearance"] * 100, r["link"], r["other"], r["at"], r["camera"]))
            else:
                self.log(f"[자리] {spot}: 카메라 조건을 만족하는 후보 없음")
        return results
