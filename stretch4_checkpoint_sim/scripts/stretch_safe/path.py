"""자리 사이 경로: 경유점 모서리를 원호로 이은 매끈한 경로 + 속도 프로파일 + 추종

속도 상한 (경로 위 각 점)
  - 최고 속도 0.3 m/s, 문 구간 0.15 m/s [확정]
  - 원호: 구심가속도 v²/r <= 0.25 m/s² [확정 가감속을 횡가속에도 적용]
  - 방향 변화: |dyaw/ds|·v <= 0.5 rad/s [확정]
  - 가감속 0.25 m/s² : 앞->뒤, 뒤->앞으로 훑어 속도를 깎음 (시작·끝 0)
추종: 목표 자세(경로 위 s(t)) 의 앞먹임 속도 + 작은 위치·방향 되먹임 (PathConfig)
"""
import math
import numpy as np

from .config import BASE, PATH, DOOR_ZONE, TRACK_GUARD


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class SmoothPath:
    def __init__(self, waypoints, cfg=PATH):
        """waypoints: [(x, y, yaw)] (월드). 연속 두 점이 같으면 하나로."""
        W = [np.array(w, float) for w in waypoints]
        W = [w for i, w in enumerate(W) if i == 0 or np.linalg.norm(w[:2] - W[i - 1][:2]) > 1e-6 or abs(_wrap(w[2] - W[i - 1][2])) > 1e-6]
        self.cfg = cfg
        self.corners = []                    # [(원호 시작 인덱스, 끝 인덱스, 꺾임각 rad, 경유점 xy)]
        self.pts, self.yaw, self.curv = self._sample(W)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.r_[0.0, np.cumsum(seg)]
        self.length = float(self.s[-1])

    def _sample(self, W):
        """모서리마다 반지름 r 원호(두 선분 중간을 넘지 않게)로 깎은 점열. yaw 는 경유점 사이 길이 비례 보간"""
        r0, ds = self.cfg.corner_radius, self.cfg.ds
        P = [w[:2] for w in W]
        pieces = []                          # (점 배열, 곡률)
        cur = P[0]
        for i in range(1, len(P)):
            a, b = cur, P[i]
            if i < len(P) - 1:
                c = P[i + 1]
                u1 = (b - a) / max(np.linalg.norm(b - a), 1e-9)
                u2 = (c - b) / max(np.linalg.norm(c - b), 1e-9)
                th = math.acos(float(np.clip(u1 @ u2, -1, 1)))
                if th > 1e-3 and np.linalg.norm(b - a) > 1e-6 and np.linalg.norm(c - b) > 1e-6:
                    t = min(r0 * math.tan(th / 2), 0.5 * np.linalg.norm(b - a), 0.5 * np.linalg.norm(c - b))
                    r = t / math.tan(th / 2)
                    p_in, p_out = b - u1 * t, b + u2 * t
                    pieces.append((self._line(a, p_in, ds), 0.0))
                    pieces.append((self._arc(p_in, p_out, u1, u2, r, ds), 1.0 / r, th, b))
                    cur = p_out
                    continue
            pieces.append((self._line(a, b, ds), 0.0))
            cur = b
        pts, curv = [pieces[0][0][0]], [0.0]
        for pc in pieces:
            arr, k = pc[0], pc[1]
            i0 = len(pts) - 1
            for p in arr[1:]:
                pts.append(p); curv.append(k)
            if len(pc) > 2:
                self.corners.append((i0, len(pts) - 1, pc[2], np.asarray(pc[3], float)))
        pts = np.array(pts)
        # yaw: 경유점에 가장 가까운 점의 누적 길이를 기준으로 선형 보간
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)]
        sw = [0.0] + [float(s[np.argmin(np.linalg.norm(pts - w[:2], axis=1))]) for w in W[1:-1]] + [float(s[-1])]
        yw = np.unwrap([w[2] for w in W])
        yaw = np.interp(s, sw, yw)
        return pts, yaw, np.array(curv)

    @staticmethod
    def _line(a, b, ds):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / ds)))
        return np.array([a + (b - a) * k / n for k in range(n + 1)])

    @staticmethod
    def _arc(p_in, p_out, u1, u2, r, ds):
        left = (u1[0] * u2[1] - u1[1] * u2[0]) > 0
        nrm = np.array([-u1[1], u1[0]]) * (1 if left else -1)
        c = p_in + nrm * r
        a0 = math.atan2(*(p_in - c)[::-1])
        a1 = math.atan2(*(p_out - c)[::-1])
        da = _wrap(a1 - a0)
        n = max(2, int(math.ceil(abs(da) * r / ds)))
        return np.array([c + r * np.array([math.cos(a0 + da * k / n), math.sin(a0 + da * k / n)]) for k in range(n + 1)])

    def at(self, s):
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.s) - 2))
        t = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        p = self.pts[i] + (self.pts[i + 1] - self.pts[i]) * t
        yaw = self.yaw[i] + (self.yaw[i + 1] - self.yaw[i]) * t
        tan = (self.pts[i + 1] - self.pts[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        dyaw = (self.yaw[i + 1] - self.yaw[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        return p, yaw, tan, dyaw


def corner_limits(path, vmax_at, rules=BASE, cfg=PATH):
    """[확정 2026-11-29] 모퉁이 감속: 꺾이는 방향과 수직인 속도 성분을 가속 제한으로 멈출 때 밀려 나가는 거리 <= 허용 옆 오차.
    v_max = sqrt(2 a d) / sin(꺾임각)  (90° 넘게 꺾이면 sin = 1 로 봄: 수직 성분 + 뒤로 가는 성분까지 멈춰야 하므로 보수적으로),
    d = 문 구간 안이거나 문 구간 진입 직전 모퉁이(이 모퉁이부터 다음 모퉁이 전까지 문 구간에 들어감) 3 cm, 그 밖 10 cm. 최고 속도를 넘지 않음.
    반환 [(원호 시작, 끝 인덱스, 제한 속도, 설명)]"""
    door = np.array([vmax_at(p) <= rules.door_vmax + 1e-9 for p in path.pts])
    out = []
    cs = path.corners
    for k, (i0, i1, th, b) in enumerate(cs):
        nxt = cs[k + 1][0] if k + 1 < len(cs) else len(path.pts) - 1
        near_door = bool(door[i0:nxt + 1].any())
        d = cfg.corner_tol_door if near_door else cfg.corner_tol_out
        sn = 1.0 if th >= math.pi / 2 else math.sin(th)
        vc = min(rules.lin_vmax, math.sqrt(2 * rules.lin_acc * d) / max(sn, 1e-6))
        out.append((i0, i1, vc, dict(at=np.round(b, 3).tolist(), turn_deg=round(math.degrees(th), 1), tol_cm=d * 100, door=near_door,
                                     v=round(vc, 3))))
    return out


class SpeedProfile:
    """경로 위 속도 v(s): 상한들을 적용한 뒤 가감속으로 앞뒤 훑기. 시간 매개화 s(t)"""

    def __init__(self, path: SmoothPath, vmax_at, rules=BASE, corners=True):
        n = len(path.s)
        v = np.array([vmax_at(p) for p in path.pts], float)
        v = np.minimum(v, np.sqrt(rules.lin_acc / np.maximum(path.curv, 1e-9)))
        dyaw = np.abs(np.gradient(path.yaw, path.s)) if n > 2 else np.zeros(n)
        v = np.minimum(v, rules.ang_vmax / np.maximum(dyaw, 1e-9))
        self.corner_limits = corner_limits(path, vmax_at, rules) if corners else []
        for i0, i1, vc, _ in self.corner_limits:
            v[i0:i1 + 1] = np.minimum(v[i0:i1 + 1], vc)
        v[0] = v[-1] = 0.0
        ds = np.diff(path.s)
        for i in range(1, n):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * rules.lin_acc * ds[i - 1]))
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * rules.lin_acc * ds[i]))
        # 출발 직후 정지 방지: 0 다음 점에 최소 속도 (가속 한도 안)
        self.path, self.v, self.vmax_at = path, v, vmax_at
        vm = np.maximum((v[:-1] + v[1:]) / 2, 1e-4)
        self.t = np.r_[0.0, np.cumsum(ds / vm)]
        self.duration = float(self.t[-1])

    def at_time(self, t):
        """(s, v)"""
        t = float(np.clip(t, 0.0, self.duration))
        return float(np.interp(t, self.t, self.path.s)), float(np.interp(t, self.t, self.v))


def door_zone_vmax(vehicle_frame, zone=DOOR_ZONE, rules=BASE):
    """문 구간(차 옆면 바깥 depth 이내, 차 길이 안)이면 0.15, 아니면 0.3"""
    def vmax_at(xy):
        v = vehicle_frame.to_vehicle_xy(xy)
        in_zone = abs(v[0]) <= zone.half_length and abs(v[1]) <= zone.side_half_width + zone.depth
        return rules.door_vmax if in_zone else rules.lin_vmax
    return vmax_at


class PathFollower:
    """매 스텝 (월드 vxy, wz) 명령. 목표 자세 = 경로 위 s(t), 앞먹임 + 되먹임"""

    def __init__(self, path, profile, cfg=PATH, guard=TRACK_GUARD):
        self.path, self.profile, self.cfg, self.guard = path, profile, cfg, guard
        self.t = 0.0
        self._i = 0                   # 경로 위 가장 가까운 점 번호 (앞으로만 찾음)
        self.track = dict(lat=0.0, lag=0.0, door=False)   # 옆 오차(경로에서 벗어남, +왼쪽) / 뒤처짐(경로 따라) [m] / 문 구간 여부
        self.fault = None             # 문 구간 옆 오차 초과 -> 호출 쪽 [FAIL]
        self.done = False
        self.timed_out = False        # 경로 시간 + arrive_timeout 안에 도착 판정을 못 맞춤 -> 호출 쪽 [FAIL]
        self.err = (0.0, 0.0)         # 마지막 명령 때 목표 자세 대비 (위치 m, 방향 rad)
        self.result = None            # 끝났을 때: 위치·방향 오차, 경로 끝 뒤 대기 시간

    def _finish(self, e, ey, timed_out):
        self.done, self.timed_out = True, timed_out
        self.result = dict(pos_err_m=round(float(np.linalg.norm(e)), 4), yaw_err_deg=round(math.degrees(ey), 3),
                           wait_after_profile_s=round(self.t - self.profile.duration, 2))
        return np.zeros(2), 0.0

    def _track(self, pose_xy, s_ref):
        """옆 오차 = 경로 점열까지 가장 가까운 거리 (부호: 진행 방향 왼쪽 +), 뒤처짐 = 목표 s - 가장 가까운 점 s.
        [확정] 옆 오차 FAIL 은 문 구간(위치별 최고 속도 <= 0.15 m/s)에서만, 뒤처짐은 기록만"""
        P = self.path.pts
        lo, hi = max(0, self._i - self.guard.search_back), min(len(P), self._i + self.guard.search_ahead)
        d = P[lo:hi] - np.asarray(pose_xy, float)
        i = lo + int(np.argmin(np.einsum("ij,ij->i", d, d)))
        self._i = i
        j = min(i + 1, len(P) - 1); k = j - 1 if j == i + 1 else max(i - 1, 0)
        tan = (P[j] - P[k]) / max(float(np.linalg.norm(P[j] - P[k])), 1e-9)
        r = np.asarray(pose_xy, float) - P[i]
        lat = float(tan[0] * r[1] - tan[1] * r[0])
        door = float(self.profile.vmax_at(P[i])) <= BASE.door_vmax + 1e-9
        self.track = dict(lat=lat, lag=float(s_ref - self.path.s[i]), door=door)
        if door and abs(lat) > self.guard.lat_fail and self.fault is None:
            self.fault = dict(lat_err_m=round(lat, 4), lag_m=round(self.track["lag"], 4), at=np.round(P[i], 3).tolist(),
                              t=round(self.t, 2))

    def command(self, pose_xy, pose_yaw, dt):
        if self.done:
            return np.zeros(2), 0.0
        self.t += dt
        s, v = self.profile.at_time(self.t)
        p, yaw, tan, dyaw = self.path.at(s)
        e = np.asarray(p) - np.asarray(pose_xy, float)
        corr = self.cfg.k_pos * e
        n = float(np.linalg.norm(corr))
        if n > self.cfg.max_correction:
            corr *= self.cfg.max_correction / n
        if self.t >= self.profile.duration:
            corr = arrival_correction(corr, e, self.cfg)
        vxy = tan * v + corr
        cap = float(self.profile.vmax_at(p))               # 되먹임을 더해도 그 위치 최고 속도(0.3 / 문 구간 0.15 / 2 cm 자리 0.1) 이하
        nv = float(np.linalg.norm(vxy))
        if nv > cap:
            vxy = vxy * (cap / nv)
        ey = _wrap(yaw - pose_yaw)
        self.err = (float(np.linalg.norm(e)), ey)          # 추종 오차 (기록용)
        self._track(pose_xy, s)
        if self.fault is not None:
            self.done = True
            return np.zeros(2), 0.0
        wz = dyaw * v + float(np.clip(self.cfg.k_yaw * ey, -0.2, 0.2))
        if self.t >= self.profile.duration:
            if float(np.linalg.norm(e)) < self.cfg.arrive_tol and abs(ey) < self.cfg.arrive_yaw_tol:
                return self._finish(e, ey, False)
            if self.t >= self.profile.duration + self.cfg.arrive_timeout:
                return self._finish(e, ey, True)
        return vxy, wz


def arrival_correction(corr, e, cfg=PATH):
    """[확정 2026-11-29] 도착 구간 위치 보정: |e| > arrive_min_err 이면 크기 >= arrive_min_speed (오차 방향, max_correction 이하), 아니면 0"""
    ne = float(np.linalg.norm(e))
    if ne <= cfg.arrive_min_err:
        return np.zeros(2)
    n = float(np.linalg.norm(corr))
    if n < cfg.arrive_min_speed:
        corr = np.asarray(e, float) / ne * cfg.arrive_min_speed
    return corr


class TurnFollower:
    """제자리 회전 (되먹임): 사다리꼴 각도 앞먹임 + 방향·위치 되먹임. 도착 판정·대기 상한은 PathFollower 와 같음 (PATH).
    PathFollower 와 같은 속성(done, timed_out, fault, result, err, track)을 가져 check_arrival·기록이 그대로 씀"""

    def __init__(self, xy0, yaw0, yaw_target, cfg=PATH, rules=BASE, yaw_tol=None):
        from .profile import TrapezoidProfile
        self.cfg = cfg
        self.yaw_tol = cfg.arrive_yaw_tol if yaw_tol is None else yaw_tol
        self.p0 = np.asarray(xy0, float)[:2].copy()
        self.yaw0 = float(yaw0)
        self.dyaw = _wrap(yaw_target - yaw0)                 # 짧은 쪽으로
        self.prof = TrapezoidProfile(0.0, self.dyaw, rules.ang_vmax, rules.ang_acc)
        self.duration = self.prof.duration
        self.t = 0.0
        self.done = self.timed_out = False
        self.fault, self.result = None, None
        self.err = (0.0, 0.0)
        self.track = dict(lat=0.0, lag=0.0, door=False)

    def command(self, pose_xy, pose_yaw, dt):
        if self.done:
            return np.zeros(2), 0.0
        self.t += dt
        yref = self.yaw0 + self.prof.position(self.t)
        e = self.p0 - np.asarray(pose_xy, float)[:2]
        ey = _wrap(yref - pose_yaw)
        self.err = (float(np.linalg.norm(e)), ey)
        self.track = dict(lat=float(np.linalg.norm(e)), lag=0.0, door=False)
        corr = self.cfg.k_pos * e
        n = float(np.linalg.norm(corr))
        if n > self.cfg.max_correction:
            corr *= self.cfg.max_correction / n
        wz = self.prof.velocity(self.t) + float(np.clip(self.cfg.k_yaw * ey, -0.2, 0.2))
        if self.t >= self.duration:
            corr = arrival_correction(corr, e, self.cfg)
            if float(np.linalg.norm(e)) < self.cfg.arrive_tol and abs(ey) < self.yaw_tol:
                return self._finish(e, ey, False)
            if self.t >= self.duration + self.cfg.arrive_timeout:
                return self._finish(e, ey, True)
        return corr, wz

    def _finish(self, e, ey, timed_out):
        self.done, self.timed_out = True, timed_out
        self.result = dict(pos_err_m=round(float(np.linalg.norm(e)), 4), yaw_err_deg=round(math.degrees(ey), 3),
                           wait_after_profile_s=round(self.t - self.duration, 2), turn_deg=round(math.degrees(self.dyaw), 1))
        return np.zeros(2), 0.0
