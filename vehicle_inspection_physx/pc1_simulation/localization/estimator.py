"""[sim2real 2026-12-03] Stretch 자기 위치 추정 (정답 좌표 대체). omni 없음, numpy (+ scipy 있으면 KD-tree).

구성
  WheelOdom   : 바퀴 3개 엔코더 각속도 -> 몸체 속도 (vx, vy, wz). 바퀴 위치·축은 USD 바퀴 관절(wheel_spec)에서.
  CarReference: 차 기준 점군 (차 박스 안 라이다 점, 2D) + 점마다 법선. 한 번 만들면 고정 (사전 지도 아님: 미션 중 처음 본 차).
  icp_p2l     : 스캔(로봇 기준 2D) -> 기준 점군 point-to-line ICP. 정보 행렬(J^T J)을 같이 돌려준다.
  PoseEKF     : 상태 (x, y, yaw). 예측 = 엔코더, 갱신 = 차 ICP (정보 행렬로 공분산 -> 차 길이 방향처럼 안 보이는 방향은 거의 안 고침).

좌표: '미션 좌표' = 출발 자세가 알려진 좌표계 (출발점 정의). 차 기준 점군도 이 좌표계에 쌓는다.
"""
import math

import numpy as np

try:
    from scipy.spatial import cKDTree as _KD
except Exception:                     # scipy 없으면 무차별 최근접 (시험용)
    _KD = None


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def to_world(Pb, pose):
    """로봇 기준 2D 점 -> 미션 좌표."""
    return np.asarray(Pb, float) @ rot2(pose[2]).T + [pose[0], pose[1]]


# ----------------------------------------------------------------------------------------------
# 바퀴 엔코더
# ----------------------------------------------------------------------------------------------
def _rotq(q, v):  # q = (w, x, y, z)
    w, a, b, c = q
    R = np.array([[1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w)],
                  [2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w)],
                  [2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)]])
    return R @ np.asarray(v, float)


class WheelOdom:
    """옴니휠 순기구학: 바퀴 i 접지 속도 r_i w_i = d_i . (v + wz x p_i),  d_i = z x 축_i (구르는 방향).
    sign/gain: 축 부호와 미끄럼 보정 (몸체 축별). 기본 1 -> calibrate() 로 정한 값을 상수로 넣는다."""

    def __init__(self, spec, sign=(1.0, 1.0, 1.0), gain=(1.0, 1.0, 1.0)):
        A = []
        for p, q, r in zip(spec["pos"], spec["quat"], spec["radius"]):
            ax = _rotq(q, spec["axis"])
            d = np.cross([0.0, 0.0, 1.0], ax)[:2]
            d /= np.linalg.norm(d)
            A.append(np.array([d[0], d[1], -p[1] * d[0] + p[0] * d[1]]) / r)
        self.A = np.array(A)
        self.Ainv = np.linalg.inv(self.A)
        self.k = np.asarray(sign, float) * np.asarray(gain, float)

    def body_vel(self, wheel_w):
        return (self.Ainv @ np.asarray(wheel_w, float)) * self.k


# ----------------------------------------------------------------------------------------------
# 차 기준 점군 + ICP
# ----------------------------------------------------------------------------------------------
class CarReference:
    def __init__(self, voxel=0.03, normal_r=0.12):
        self.voxel, self.normal_r = voxel, normal_r
        self.P = np.zeros((0, 2))
        self.N = np.zeros((0, 2))
        self.tree = None
        self.scans = 0
        self.done = False

    def add(self, Pw):
        """미션 좌표 2D 점 (차 박스 안) 을 쌓는다. 쌓은 뒤 finalize()."""
        Pw = np.asarray(Pw, float)
        if len(Pw):
            self.P = np.vstack([self.P, Pw])
            self.scans += 1

    def finalize(self):
        P = self.P
        k = np.unique(np.floor(P / self.voxel).astype(np.int64), axis=0, return_index=True)[1]
        P = P[np.sort(k)]
        tree = _KD(P) if _KD else None
        N = np.full((len(P), 2), np.nan)
        for i, p in enumerate(P):
            idx = tree.query_ball_point(p, self.normal_r) if tree is not None else np.where(np.linalg.norm(P - p, axis=1) < self.normal_r)[0]
            if len(idx) < 4:
                continue
            q = P[idx]
            w, v = np.linalg.eigh(np.cov((q - q.mean(0)).T))
            if w[0] > 0.25 * w[1]:              # 선이 아님 (모서리·흩어진 점) -> 법선 못 믿음
                continue
            N[i] = v[:, 0]
        ok = ~np.isnan(N[:, 0])
        self.P, self.N = P[ok], N[ok]
        self.tree = _KD(self.P) if _KD and len(self.P) else None
        self.done = True
        return len(self.P)

    def nearest(self, Q):
        if self.tree is not None:
            d, j = self.tree.query(Q)
            return np.asarray(j), np.asarray(d)
        d2 = ((Q[:, None, :] - self.P[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        return j, np.sqrt(d2[np.arange(len(Q)), j])

    @property
    def ready(self):
        return self.done and len(self.P) >= 100


def icp_p2l(ref, Pb, guess, select=None, max_iter=20, gate0=0.30, gate_min=0.06):
    """point-to-line ICP. Pb: 로봇 기준 2D 점, guess: (x, y, yaw) 미션 좌표.
    select(Pw)->bool 마스크: 차 근처 점만 (None 이면 전부).
    반환 dict(pose, info(3x3, 1/m^2·rad), rms, n) 또는 None."""
    x, y, th = map(float, guess)
    gate = gate0
    out = None
    for _ in range(max_iter):
        Pw = to_world(Pb, (x, y, th))
        Q = Pw[select(Pw)] if select is not None else Pw
        if len(Q) < 40:
            return None
        j, d = ref.nearest(Q)
        m = d < gate
        if m.sum() < 40:
            return None
        A, B, N = Q[m], ref.P[j[m]], ref.N[j[m]]
        Ar = A - [x, y]
        J = np.stack([N[:, 0] * (-Ar[:, 1]) + N[:, 1] * Ar[:, 0], N[:, 0], N[:, 1]], 1)   # d(잔차)/d(yaw, x, y)
        r = ((A - B) * N).sum(1)
        H = J.T @ J
        sol = -np.linalg.solve(H + 1e-9 * np.eye(3), J.T @ r)
        da, tx, ty = sol
        # 회전은 로봇 위치를 중심으로: 점 A' = R(da)(A - p) + p + t
        x, y, th = x + tx, y + ty, wrap(th + da)
        gate = max(gate_min, min(gate, 3.0 * float(np.sqrt(np.mean(r ** 2))) + 0.02))
        out = dict(pose=(x, y, th), H=H, rms=float(np.sqrt(np.mean(r ** 2))), n=int(m.sum()))
        if abs(da) < 2e-5 and math.hypot(tx, ty) < 2e-4:
            break
    if out is None:
        return None
    # H 는 (yaw, x, y) 순서 -> (x, y, yaw) 로
    P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    out["info"] = P @ out.pop("H") @ P.T
    return out


# ----------------------------------------------------------------------------------------------
# EKF
# ----------------------------------------------------------------------------------------------
class PoseEKF:
    """상태 (x, y, yaw), 미션 좌표.  예측: 몸체 속도 적분.  갱신: 자세 측정 (정보 행렬)."""

    def __init__(self, pose, q_lin=0.03, q_ang=0.05, q_floor=1e-7):
        self.x = np.array(pose, float)
        self.P = np.diag([1e-6, 1e-6, 1e-7])
        self.q_lin, self.q_ang, self.q_floor = q_lin, q_ang, q_floor   # 이동 1 m 당 표준편차 (m, rad)

    def predict(self, v_body, dt):
        vx, vy, wz = v_body
        th = self.x[2]
        c, s = math.cos(th), math.sin(th)
        dx, dy = (c * vx - s * vy) * dt, (s * vx + c * vy) * dt
        self.x = np.array([self.x[0] + dx, self.x[1] + dy, wrap(th + wz * dt)])
        F = np.array([[1, 0, -dy], [0, 1, dx], [0, 0, 1]])
        dist = math.hypot(vx, vy) * dt
        rot = abs(wz) * dt
        sl = (self.q_lin ** 2) * dist + self.q_floor * dt
        sa = (self.q_ang ** 2) * (rot + 0.3 * dist) + self.q_floor * dt
        Q = np.diag([sl, sl, sa])
        self.P = F @ self.P @ F.T + Q

    def update(self, z, info, sigma=0.02, chi2_gate=16.0):
        """z = 측정 자세, info = ICP 정보 행렬. 측정 공분산 R = sigma^2 info^-1 (안 보이는 방향은 큼).
        반환: (반영했나, 마할라노비스 거리^2)."""
        z = np.asarray(z, float)
        y = z - self.x
        y[2] = wrap(y[2])
        Ri = info / sigma ** 2                         # R^-1
        # 정보 형식으로 안전하게: R 이 특이(퇴화)여도 됨
        Pi = np.linalg.inv(self.P)
        Pn = np.linalg.inv(Pi + Ri)
        dx = Pn @ (Ri @ y)
        # 게이트: 측정 방향 성분만 (R^-1 가중) 기준
        S_inv_approx = Ri - Ri @ Pn @ Ri
        d2 = float(y @ S_inv_approx @ y)
        if d2 > chi2_gate:
            return False, d2
        self.x = self.x + dx
        self.x[2] = wrap(self.x[2])
        self.P = Pn
        return True, d2

    def update_line(self, phi_r, n_r, d_r, phi_b, d_b, sig_phi, sig_d, chi2_gate=13.8):
        """차 옆면 직선 측정 갱신.
        기준선(미션 좌표): 방향각 phi_r, 단위 법선 n_r, n_r.x = d_r.  측정선(로봇 기준): 방향각 phi_b, 법선 방향 거리 d_b.
        예측: phi_b = phi_r - yaw,  d_b = d_r - n_r.(x, y)   (로봇 기준 법선 = R(-yaw) n_r).
        보이는 것: 방향(yaw)과 옆면까지 거리(법선 방향 위치). 길이 방향은 안 고침."""
        x, y, th = self.x
        h = np.array([wrap(phi_r - th), d_r - (n_r[0] * x + n_r[1] * y)])
        z = np.array([phi_b, d_b])
        r = z - h
        r[0] = wrap(r[0])
        if abs(r[0]) > math.pi / 2:                     # 직선 방향은 180° 모호
            r[0] = wrap(r[0] + math.pi)
        H = np.array([[0.0, 0.0, -1.0], [-n_r[0], -n_r[1], 0.0]])
        R = np.diag([sig_phi ** 2, sig_d ** 2])
        S = H @ self.P @ H.T + R
        d2 = float(r @ np.linalg.solve(S, r))
        if d2 > chi2_gate:
            return False, d2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ r
        self.x[2] = wrap(self.x[2])
        self.P = (np.eye(3) - K @ H) @ self.P
        return True, d2

    @property
    def pose(self):
        return tuple(float(v) for v in self.x)


def fit_line(P, iters=3, w_tol=0.03):
    """2D 점 직선 맞춤 (반복 재가중). 반환 (phi, n, d, rms, n_inlier): n.x = d, phi = 직선 방향각."""
    P = np.asarray(P, float)
    m = np.ones(len(P), bool)
    for _ in range(iters):
        if m.sum() < 10:
            return None
        Q = P[m]
        c = Q.mean(0)
        w, v = np.linalg.eigh(np.cov((Q - c).T))
        n = v[:, 0]
        d = float(n @ c)
        res = P @ n - d
        rms = float(np.sqrt(np.mean(res[m] ** 2)))
        m = np.abs(res) < max(w_tol, 2.5 * rms)
    t = v[:, 1]
    return math.atan2(t[1], t[0]), n, d, rms, int(m.sum())
