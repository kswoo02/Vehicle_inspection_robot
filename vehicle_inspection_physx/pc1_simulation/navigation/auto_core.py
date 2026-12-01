"""자율 회수 핵심 계산 (Isaac Sim 없이 numpy/scipy 만 사용 -> 오프라인 단위 시험 가능).

- 점유 격자 + 거리 지도, A* 경로 계획, 경로 다듬기
- 라이다 점군에서 차 옆면/열린 문/문 개구부 추정
- 물품 집기 자세 탐색: 베이스-차/문 거리, 팔-실내 거리를 계산해 yaw/팔 길이를 고른다
- 바구니 테두리 추정, Lynx 추종(안전거리) 논리, 홀로노믹/차동 경로 추종, 3륜 전방향 역기구학

좌표: 월드 x, y (m), yaw (rad). 로봇 기준 x 앞, y 왼쪽.
"""
import heapq
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rot2(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


# ----------------------------------------------------------------------------------------------
# 점유 격자
# ----------------------------------------------------------------------------------------------
class Grid:
    """2D 점유 격자. 점은 누적만 하고(정적 지도), 움직이는 로봇은 계획할 때 원으로 따로 넣는다."""

    def __init__(self, center_xy, size=16.0, res=0.05, z_min=0.06, z_max=1.70, ground=0.0, profile=None):
        """profile: 로봇 높이별 반지름 [(z_lo, z_hi, r), ...] (지면 기준). 첫 항목이 기준 반지름(베이스).
        clearance() 는 '베이스 반지름 기준' 유효 거리 = min_b(D_b - r_b) + r_base 를 돌려준다.
        -> 문틀처럼 높은 곳 장애물은 그 높이의 로봇 부분(마스트 등) 반지름으로만 따진다."""
        self.res = float(res)
        self.n = int(round(size / res))
        self.origin = np.asarray(center_xy, float) - size / 2.0
        self.profile = list(profile) if profile else [(z_min, z_max, 0.0)]
        self.layers = [np.zeros((self.n, self.n), bool) for _ in self.profile]
        self.z_min, self.z_max = z_min, z_max
        self.ground = float(ground)          # 지면 높이 (라이다로 추정). z_min/z_max 는 지면 기준
        self.pts3 = np.zeros((0, 3))          # 3D 장애물 점 (팔/코 충돌 계산용)
        self._dist = None
        self._trees = {}

    # 좌표 변환
    def cell(self, xy):
        ij = np.floor((np.asarray(xy, float) - self.origin) / self.res).astype(int)
        return np.clip(ij, 0, self.n - 1)

    def center_of(self, ij):
        return self.origin + (np.asarray(ij, float) + 0.5) * self.res

    def inside(self, xy):
        ij = np.floor((np.asarray(xy, float) - self.origin) / self.res)
        return bool(np.all(ij >= 0) and np.all(ij < self.n))

    def add_points(self, P, keep3d=True, max3d=60000):
        """P (N,3) 월드 점. 지면(z<z_min)과 로봇 높이 위(z>z_max)는 장애물이 아니다."""
        P = np.asarray(P, float).reshape(-1, 3)
        if len(P) == 0:
            return 0
        zr = P[:, 2] - self.ground
        tot = 0
        for (zl, zh, _), L in zip(self.profile, self.layers):
            m = (zr > max(zl, self.z_min)) & (zr < min(zh, self.z_max))
            ij = np.floor((P[m][:, :2] - self.origin) / self.res).astype(int)
            ok = np.all((ij >= 0) & (ij < self.n), 1)
            ij = ij[ok]
            L[ij[:, 0], ij[:, 1]] = True
            tot += int(ok.sum())
        if keep3d:
            self.pts3 = np.vstack([self.pts3, P[zr > 0.03]])
            if len(self.pts3) > max3d:                        # 2 cm 복셀로 줄이기
                v = np.floor(self.pts3 / 0.02).astype(np.int64)
                _, idx = np.unique(v, axis=0, return_index=True)
                self.pts3 = self.pts3[np.sort(idx)]
        self._dist = None
        self._trees = {}
        return tot

    @property
    def occ(self):
        o = self.layers[0].copy()
        for L in self.layers[1:]:
            o |= L
        return o

    @occ.setter
    def occ(self, v):
        self.layers = [np.asarray(v, bool).copy() for _ in self.profile]
        self._dist = None

    @property
    def dist(self):
        """각 칸의 유효 장애물 거리 (m, 베이스 반지름 기준)."""
        if self._dist is None:
            r0 = self.profile[0][2]
            D = np.full((self.n, self.n), 99.0)
            for (_, _, r), L in zip(self.profile, self.layers):
                if L.any():
                    D = np.minimum(D, ndimage.distance_transform_edt(~L) * self.res - r + r0)
            self._dist = D
        return self._dist

    def clearance(self, xy):
        i, j = self.cell(xy)
        return float(self.dist[i, j])

    def clearance_with(self, xy, discs=()):
        """정적 지도 + 움직이는 원(중심, 반지름) 장애물까지 거리."""
        c = self.clearance(xy)
        for (cx, cy), r in discs:
            c = min(c, math.hypot(xy[0] - cx, xy[1] - cy) - r)
        return c

    def tree(self, z_lo, z_hi):
        """z 범위 안 3D 점의 xy KD 트리 (팔·코 같은 높이 띠 충돌 계산)."""
        key = (round(z_lo, 2), round(z_hi, 2))
        if key not in self._trees:
            P = self.pts3[(self.pts3[:, 2] >= z_lo) & (self.pts3[:, 2] <= z_hi)]
            self._trees[key] = (cKDTree(P[:, :2]) if len(P) else None, P)
        return self._trees[key]

    def band_clearance(self, xy, z_lo, z_hi, exclude=None):
        t, P = self.tree(z_lo, z_hi)
        if t is None:
            return 99.0
        if exclude is None:
            d, _ = t.query(xy)
            return float(d)
        ds, ii = t.query(xy, k=min(32, len(P)))
        for d, i in zip(np.atleast_1d(ds), np.atleast_1d(ii)):
            if not exclude(P[i]):
                return float(d)
        return 99.0


# ----------------------------------------------------------------------------------------------
# A* 경로 계획
# ----------------------------------------------------------------------------------------------
_NB = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
       (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]


def plan_path(grid, start_xy, goal_xy, r_robot, margin=0.05, soft=0.35, discs=(), relax_start=0.6):
    """반지름 r_robot 원형 로봇의 경로. 장애물까지 r_robot+margin 미만인 칸은 지날 수 없다(딱딱한 제약).
    soft 안쪽은 비용을 더해 벽에서 떨어져 다니게 한다. 시작점 주변(relax_start)만 r_robot 까지 허용:
    이미 문 가까이 서 있을 때 빠져나올 수 있게. 반환: 월드 xy 점 목록 또는 None."""
    D = grid.dist.copy()
    if discs:
        X, Y = np.meshgrid(np.arange(grid.n), np.arange(grid.n), indexing="ij")
        cx = grid.origin[0] + (X + 0.5) * grid.res
        cy = grid.origin[1] + (Y + 0.5) * grid.res
        for (dx, dy), r in discs:
            D = np.minimum(D, np.hypot(cx - dx, cy - dy) - r)
    hard = r_robot + margin
    s = tuple(grid.cell(start_xy))
    g = tuple(grid.cell(goal_xy))
    ok = D >= hard
    # 시작 주변 완화
    rr = int(math.ceil(relax_start / grid.res))
    i0, j0 = s
    sl = (slice(max(0, i0 - rr), i0 + rr + 1), slice(max(0, j0 - rr), j0 + rr + 1))
    ok[sl] |= D[sl] >= r_robot
    ok[s] = True
    if not ok[g]:
        return None
    cost_extra = np.clip((soft + r_robot - D) / max(soft, 1e-3), 0, 1) * 3.0
    n = grid.n
    INF = 1e18
    gs = np.full((n, n), INF)
    gs[s] = 0.0
    came = {}
    h = lambda a: math.hypot(a[0] - g[0], a[1] - g[1])
    pq = [(h(s), 0.0, s)]
    closed = np.zeros((n, n), bool)
    while pq:
        _, gc, cur = heapq.heappop(pq)
        if closed[cur]:
            continue
        if cur == g:
            break
        closed[cur] = True
        ci, cj = cur
        for di, dj, w in _NB:
            ni, nj = ci + di, cj + dj
            if ni < 0 or nj < 0 or ni >= n or nj >= n or closed[ni, nj] or not ok[ni, nj]:
                continue
            ng = gc + w * (1.0 + cost_extra[ni, nj])
            if ng < gs[ni, nj]:
                gs[ni, nj] = ng
                came[(ni, nj)] = cur
                heapq.heappush(pq, (ng + h((ni, nj)), ng, (ni, nj)))
    if g not in came and g != s:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    cells.reverse()
    pts = [np.asarray(start_xy, float)] + [grid.center_of(c) for c in cells[1:-1]] + [np.asarray(goal_xy, float)]
    return smooth_path(pts, lambda p: _D_at(grid, D, p) >= hard, grid.res)


def _D_at(grid, D, p):
    i, j = grid.cell(p)
    return D[i, j]


def smooth_path(pts, free_fn, step):
    """시야가 트인 점까지 건너뛰어 꺾임을 줄인다."""
    if len(pts) <= 2:
        return [np.asarray(p, float) for p in pts]
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1:
            a, b = np.asarray(pts[i]), np.asarray(pts[j])
            L = np.linalg.norm(b - a)
            k = max(2, int(L / step))
            if all(free_fn(a + (b - a) * t) for t in np.linspace(0, 1, k)[1:-1]):
                break
            j -= 1
        out.append(pts[j])
        i = j
    return [np.asarray(p, float) for p in out]


def path_length(pts):
    return float(sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(pts[:-1], pts[1:])))


def nearest_free(grid, xy, r_need, search=1.0, discs=(), prefer_dir=None):
    """xy 근처에서 거리 r_need 이상 확보되는 가장 가까운 점 (prefer_dir 방향 쪽 가산점)."""
    best, bd = None, 1e9
    for r in np.arange(0.0, search + 1e-9, grid.res):
        for a in np.linspace(0, 2 * math.pi, max(1, int(2 * math.pi * r / grid.res)), endpoint=False):
            p = np.asarray(xy, float) + r * np.array([math.cos(a), math.sin(a)])
            if not grid.inside(p) or grid.clearance_with(p, discs) < r_need:
                continue
            cost = r - (0.3 * r * math.cos(a - prefer_dir) if prefer_dir is not None else 0.0)
            if cost < bd:
                best, bd = p, cost
        if best is not None and r > bd + 0.2:
            break
    return best


# ----------------------------------------------------------------------------------------------
# 차 / 열린 문 인식 (라이다 점군)
# ----------------------------------------------------------------------------------------------
def _pca_axis(xy):
    c = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - c).T))
    return c, V[:, np.argmax(w)]


def fit_car_and_doors(P, robot_xy, exclude_discs=(), car_len=(3.0, 6.5), z_band=(0.20, 1.50),
                      door_min_excess=0.30, door_thresh=0.10, bin_w=0.10, axis=None):
    """axis: 이미 아는 차 길이 방향(반대편 옆면을 볼 때 앞서 구한 방향을 그대로 쓴다)."""
    """라이다 점군 -> 로봇 쪽 차 옆면 직선과 열린 문.
    차 크기 범위(car_len)는 '승용차' 라는 사전 지식이고, 차/문 위치는 모두 점군에서 계산한다.
    반환 dict: u(차 길이 방향 단위벡터), n(옆면 바깥 법선, 로봇 쪽), side_c(옆면 위 기준점), s_range,
               doors=[dict(hinge, tip, length, open_deg, sign, opening_center, opening_width)]"""
    P = np.asarray(P, float).reshape(-1, 3)
    m = (P[:, 2] > z_band[0]) & (P[:, 2] < z_band[1])
    for (cx, cy), r in exclude_discs:
        m &= np.hypot(P[:, 0] - cx, P[:, 1] - cy) > r
    Q = P[m][:, :2]
    if len(Q) < 50:
        return None
    # 1) 덩어리 나누기 (10 cm 격자, 8-이웃)
    res = 0.10
    o = Q.min(0) - res
    ij = np.floor((Q - o) / res).astype(int)
    occ = np.zeros(ij.max(0) + 2, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_dilation(occ, iterations=1)
    lab, nl = ndimage.label(occ, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    cands = []
    for k in range(1, nl + 1):
        C = Q[pl == k]
        if len(C) < 40:
            continue
        c, u = _pca_axis(C)
        s = (C - c) @ u
        L = np.percentile(s, 99) - np.percentile(s, 1)
        if car_len[0] <= L <= car_len[1]:
            d = float(np.min(np.linalg.norm(C - np.asarray(robot_xy), axis=1)))
            cands.append((d, C))
    if not cands:
        return None
    first = None
    for _, C in sorted(cands, key=lambda t: t[0]):            # 가까운 덩어리부터, 열린 문이 보이는 것을 차로 본다
        r = _fit_side_doors(C, robot_xy, door_min_excess, door_thresh, bin_w, axis=axis)
        if r is not None and r["doors"]:
            return r
        first = first or r
    return first


def _fit_side_doors(C, robot_xy, door_min_excess, door_thresh, bin_w, frame=None, axis=None):
    if axis is not None:
        u = np.asarray(axis, float) / np.linalg.norm(axis)
        return _fit_side_doors_once(C, robot_xy, door_min_excess, door_thresh, bin_w, (C.mean(0), u), side_from_data=True)
    r = _fit_side_doors_once(C, robot_xy, door_min_excess, door_thresh, bin_w, frame)
    if frame is None and r is not None and len(r["doors"]) >= 2:
        # 같은 쪽 경첩들은 옆면 위에 있다 -> 경첩을 잇는 직선으로 차 방향을 다시 잡는다
        # (옆면은 뒤쪽이 좁아지는 곡면이라 옆면 점 직선 맞춤은 몇 도 기운다 - 실제 쏘나타 메시로 확인)
        H = np.array([d["hinge"] for d in r["doors"]])
        c0, u0 = _pca_axis(H) if len(H) > 2 else (H.mean(0), (H[1] - H[0]) / np.linalg.norm(H[1] - H[0]))
        if u0 @ r["u"] < 0:
            u0 = -u0
        r2 = _fit_side_doors_once(C, robot_xy, door_min_excess, door_thresh, bin_w, (c0, u0))
        if r2 is not None and len(r2["doors"]) >= len(r["doors"]):
            r2["frame_from"] = "hinges"
            return r2
    return r


def _fit_side_doors_once(C, robot_xy, door_min_excess, door_thresh, bin_w, frame=None, side_from_data=False):
    c, u = _pca_axis(C) if frame is None else (np.asarray(frame[0], float), np.asarray(frame[1], float))
    n = np.array([-u[1], u[0]])
    if (np.asarray(robot_xy) - c) @ n < 0:
        n = -n
    # 2) 옆면 직선: 칸별 가장 바깥 점의 중앙값 -> 문 칸을 빼고 직선 맞춤으로 각도 보정 (2회)
    for _ in range(0 if frame is not None else 2):
        s = (C - c) @ u
        v = (C - c) @ n
        bins = np.floor((s - s.min()) / bin_w).astype(int)
        vmax = np.full(bins.max() + 1, -np.inf)
        np.maximum.at(vmax, bins, v)
        good = np.isfinite(vmax)
        nb = good.sum()
        mid = np.zeros_like(good)
        idx = np.nonzero(good)[0]
        mid[idx[int(nb * 0.1):max(int(nb * 0.9), int(nb * 0.1) + 1)]] = True   # 앞뒤 둥근 모서리 제외
        side_v = float(np.median(vmax[mid]))
        near = (np.abs(v - side_v) < 0.06) & mid[bins]
        if near.sum() > 20:
            a, b = np.polyfit(s[near], v[near], 1)
            c = c + n * b                                    # c 를 옆면 위로 옮긴다
            u = u + a * n                                    # 옆면 직선 방향 (1, a) 로 보정
            u = u / np.linalg.norm(u)
            n = np.array([-u[1], u[0]])
            if (np.asarray(robot_xy) - c) @ n < 0:
                n = -n
    s = (C - c) @ u
    v = (C - c) @ n
    bins = np.floor((s - s.min()) / bin_w).astype(int)
    vmax = np.full(bins.max() + 1, -np.inf)
    np.maximum.at(vmax, bins, v)
    good = np.isfinite(vmax)
    side_v = float(np.median(vmax[good][int(good.sum() * 0.1):max(int(good.sum() * 0.9), 1)])) \
        if (frame is None or side_from_data) else 0.0
    c = c + n * side_v
    v = v - side_v
    # 3) 열린 문: 옆면보다 door_thresh 이상 튀어나온 점, s 방향 간격 0.2 m 로 나눔
    dm = v > door_thresh
    doors = []
    if dm.sum() > 10:
        order = np.argsort(s[dm])
        sd, vd = s[dm][order], v[dm][order]
        cuts = np.nonzero(np.diff(sd) > 0.20)[0]
        for grp in np.split(np.arange(len(sd)), cuts + 1):
            if len(grp) < 8 or vd[grp].max() < door_min_excess:
                continue
            S2 = np.stack([sd[grp], vd[grp]], 1)
            cc, d = _pca_axis(S2)
            if d[1] < 0:
                d = -d                                         # 안쪽(경첩) -> 바깥(끝) 방향
            if abs(d[1]) < 0.2:
                continue                                       # 옆면과 나란한 것은 문이 아님
            t = (S2 - cc) @ d
            tip = cc + d * np.percentile(t, 98)
            inner = S2[S2[:, 1] <= np.percentile(S2[:, 1], 5)]  # 문에서 옆면에 가장 가까운 끝 (경첩 쪽)
            hinge = np.array([float(np.median(inner[:, 0])), 0.0])  # 옆면 위로 내린 점 (선 외삽보다 덜 치우침)
            L = float(np.linalg.norm(tip - hinge))
            ds = tip[0] - hinge[0]
            if abs(ds) > 0.10 * L:
                sign = 1.0 if ds > 0 else -1.0
            else:                                              # 거의 90도: 개구부로 실내가 보이는 쪽
                inside = v < -0.15
                f = np.sum(inside & (s > hinge[0]) & (s < hinge[0] + L))
                b_ = np.sum(inside & (s < hinge[0]) & (s > hinge[0] - L))
                sign = 1.0 if f >= b_ else -1.0
            s_c = hinge[0] + sign * L / 2
            w2 = lambda sv: c + u * sv[0] + n * sv[1]
            doors.append(dict(hinge=w2(hinge), tip=w2(tip), length=L, sign=sign,
                              open_deg=float(np.degrees(math.atan2(tip[1], abs(ds)))),
                              opening_center=w2((s_c, 0.0)), opening_width=L,
                              s_hinge=float(hinge[0]), s_center=float(s_c)))
    return dict(u=u, n=n, side_c=c, s_range=(float(s.min()), float(s.max())), doors=doors, n_pts=len(C))


# ----------------------------------------------------------------------------------------------
# 집기 자세 탐색 (거리 조절)
# ----------------------------------------------------------------------------------------------
# 로봇 형상 (URDF 수치: 팔 굵기 9.4x8 -> 5.6x4.2 cm, 그리퍼 벌림 142 mm). 위치가 아니라 로봇 사양이다.
ARM_HALF_W = 0.05
ARM_Z = (0.04, 0.14)       # 패드 기준 팔 몸통 높이 띠
GRIP_HALF_W = 0.09         # 벌린 손가락 바깥 반폭
GRIP_Z = (-0.04, 0.06)     # 패드 기준 손가락 높이 띠
GRIP_LEN = (0.10, 0.04)    # 패드 뒤/앞 손가락 길이
# 접은 팔의 '코' (베이스 원 밖으로 나온 손목·그리퍼): 베이스 기준 x 위치와 반지름, 패드 기준 높이 띠.
# 리프트 0 에서 코 윗면 0.26 m < 열린 문 아랫면 0.30 m -> 리프트를 내리면 문 밑으로 돌 수 있다 (stretch4.usd 실측)
NOSE_PTS = ((0.25, 0.06), (0.35, 0.07), (0.44, 0.09))
NOSE_Z = (-0.05, 0.085)
LINE_MARGIN = 0.025        # 진입 직선 위 몸체 최소 여유 (주행 감시는 최종 진입에서 1.5 cm 에 정지)


def nose_circles(kin, pad_z, extra=0.0):
    """현재 패드 높이에서 코 원들 [(x, y, r, z_lo, z_hi)] (베이스 좌표)."""
    return [(x, kin["PAD_Y"], r + extra, pad_z + NOSE_Z[0], pad_z + NOSE_Z[1]) for x, r in NOSE_PTS]


def _seg_box_clear(P2, x0, x1, y_c, half_w):
    """로봇 팔 좌표계의 점(P2: x 팔 방향, y 옆)에서 직사각형 [x0,x1] x [y_c-hw, y_c+hw] 까지 거리."""
    if len(P2) == 0:
        return 99.0
    dx = np.maximum(np.maximum(x0 - P2[:, 0], P2[:, 0] - x1), 0.0)
    dy = np.maximum(np.abs(P2[:, 1] - y_c) - half_w, 0.0)
    return float(np.min(np.hypot(dx, dy)))


# [수정] 물품 자신의 점을 빼는 여유 = 3 cm + 센서 불확실성 (setup_auto.py 가 JT128 거리 오차 + voxel/2 로 설정).
#        JT128 3회차: 생수 표면 점이 오차/voxel 로 중심에서 4~10 cm 까지 퍼져 손가락 여유 0 -> 집기 자세 없음.
ITEM_PAD = 0.03


def arm_clearance(pts3, base_xy, yaw, pad_z, x_root, x_pad, pad_y, item=None, item_pad=None, grip_half=GRIP_HALF_W):
    """팔(뿌리~손목)과 벌린 손가락이 지나는 공간에서 가장 가까운 장애물까지 거리.
    물품 자신(원통 + item_pad)은 장애물에서 뺀다."""
    if item_pad is None:
        item_pad = ITEM_PAD
    if len(pts3) == 0:
        return 99.0, 99.0
# [원본] def arm_clearance(pts3, base_xy, yaw, pad_z, x_root, x_pad, pad_y, item=None, item_pad=0.03, grip_half=GRIP_HALF_W):
    P = pts3
    if item is not None:
        dxy = np.hypot(P[:, 0] - item["center"][0], P[:, 1] - item["center"][1])
        keep = ~((dxy < item["radius"] + item_pad) & (P[:, 2] > item["z_bot"] - 0.02) & (P[:, 2] < item["z_top"] + 0.03))
        P = P[keep]
    R = rot2(-yaw)
    L = (P[:, :2] - np.asarray(base_xy)) @ R.T
    z = P[:, 2] - pad_z
    a = (z > ARM_Z[0]) & (z < ARM_Z[1])
    g = (z > GRIP_Z[0]) & (z < GRIP_Z[1])
    c_arm = _seg_box_clear(L[a], x_root, x_pad - GRIP_LEN[0], pad_y, ARM_HALF_W)
    c_grip = _seg_box_clear(L[g], x_root, x_pad + GRIP_LEN[1], pad_y, grip_half)
    return c_arm, c_grip


def grasp_search(item, grid, kin, into_yaw, yaw_span_deg=35, yaw_step_deg=5, ext_step=0.02,
                 m_base=0.08, m_arm=0.03, grasp_frac=0.6, pre_gap=0.07, finger_half_h=0.03, discs=(),
                 grip_half=GRIP_HALF_W, avoid=()):
    """grip_half: 손가락을 벌린 바깥 반폭. 물품에 맞춰 덜 벌리면 좁은 문틀도 지나간다.
    avoid: 이전 시도에서 가지 못한 베이스 위치들 (그 근처 자세는 고르지 않음)."""
    """물품을 옆에서 집을 베이스 자세(x, y, yaw)와 팔 길이를 고른다.
    kin: PAD_X0, PAD_Y, PAD_DZ, base_z, r_base, ext_min, ext_max (모두 실행 중 측정값)
    into_yaw: 차 안쪽을 보는 방향(옆면 법선 반대). 이 방향 기준 ±yaw_span 을 살펴본다.
    조건: 베이스-장애물 >= r_base + m_base, 팔/손가락-장애물 >= m_arm. 여유가 가장 큰 자세를 고른다."""
    cx, cy = item["center"]
    h = item["z_top"] - item["z_bot"]
    z = item["z_bot"] + float(np.clip(grasp_frac * h, finger_half_h + 0.01, h - finger_half_h - 0.01))
    if item.get("com_h") is not None:                  # [복사본] 무게중심 높이에서 잡기 (시험대: 기울기 줄임)
        z = item["z_bot"] + float(item["com_h"])
    lift = z - kin["base_z"] - kin["PAD_DZ"]
    r = max(item["radius"], 0.02)
    best, tried = None, []
    for dyaw in np.arange(-yaw_span_deg, yaw_span_deg + 1e-6, yaw_step_deg):
        yaw = wrap(into_yaw + math.radians(dyaw))
        Rm = rot2(yaw)
        for ext in np.arange(kin["ext_min"], kin["ext_max"] + 1e-6, ext_step):
            x_pad = kin["PAD_X0"] + ext
            base = np.array([cx, cy]) - Rm @ np.array([x_pad, kin["PAD_Y"]])
            if not grid.inside(base):
                continue
            c_base = min(grid.clearance_with(base, discs) - kin["r_base"], carriage_clear(grid, base, kin, lift, yaw))
            if c_base < m_base:
                continue
            c_arm, c_grip = arm_clearance(grid.pts3, base, yaw, z, kin["r_base"], x_pad, kin["PAD_Y"], item,
                                          grip_half=grip_half)
            c = min(c_base - m_base, c_arm - m_arm, c_grip - m_arm)
            tried.append((dyaw, round(ext, 3), round(c_base, 3), round(c_arm, 3), round(c_grip, 3)))
            if c < 0:
                continue
            pre = approach_line(grid, base, yaw, z, kin, item, m_base, m_arm, discs,
                                travel_z=kin.get("travel_pad_z"), grip_half=grip_half)
            if pre is None:
                tried[-1] = tried[-1] + ("no_approach",)
                continue
            if any(math.hypot(base[0] - bx_, base[1] - by_) < 0.10 for bx_, by_ in avoid):
                continue                                                   # 앞에서 가지 못한 자세 근처는 제외
            score = min(c, 0.10) - 0.002 * abs(dyaw) - 0.10 * abs(ext - 0.47)   # 팔을 길게 = 베이스가 차에서 멀리 (진입 여유)
            if best is None or score > best["score"]:
                ext_pre = max(kin["ext_min"], ext - r - pre_gap)
                best = dict(base=(float(base[0]), float(base[1]), float(yaw)), pre_base=(float(pre[0]), float(pre[1]), float(yaw)),
                            lift=float(lift), ext=float(ext),
                            ext_pre=float(ext_pre), z=float(z), score=float(score),
                            clear=dict(base=round(c_base, 3), arm=round(c_arm, 3), grip=round(c_grip, 3)),
                            yaw_off_deg=float(dyaw))
    return best, tried


def approach_line(grid, base, yaw, pad_z, kin, item, m_base, m_arm, discs=(), step=0.02, d_max=1.6,
                  free_extra=0.06, travel_z=None, turn_deg=100, grip_half=GRIP_HALF_W):
    """집기 자세에서 yaw 반대 방향으로 곧게 물러난 진입 시작점. 팔을 접은 채 이 직선으로 들어간다.
    직선 위 모든 점: 베이스 여유 >= m_base/2, 접은 그리퍼(코)는 집기 높이 띠에서 m_arm 이상.
    시작점: 베이스 여유 >= free_extra, 그리고 이동 높이(travel_z, 리프트 최저)에서 코가 yaw ±turn_deg 로 돌 수 있는 곳
    (여기서 차 쪽으로 돌고 리프트를 올린 뒤 들어간다)."""
    for phi in (0, -20, 20, -40, 40, -60, 60):                       # 홀로노믹: 방향(yaw)은 그대로, 비스듬히 들어올 수 있다
        r = _approach_line_dir(grid, base, yaw, math.radians(phi), pad_z, kin, item, m_base, m_arm, discs, step, d_max,
                               free_extra, travel_z, turn_deg, grip_half)
        if r is not None:
            return r
    return None


def _approach_line_dir(grid, base, yaw, phi, pad_z, kin, item, m_base, m_arm, discs, step, d_max, free_extra,
                       travel_z, turn_deg, grip_half):
    Rm = rot2(yaw)
    fwd = rot2(yaw + phi) @ np.array([1.0, 0.0])
    nose_off = Rm @ np.array([kin["PAD_X0"], kin["PAD_Y"]])
    ex = lambda p: (math.hypot(p[0] - item["center"][0], p[1] - item["center"][1]) < item["radius"] + 0.03)
    tz = pad_z if travel_z is None else travel_z
    best = None
    for d in np.arange(0.0, d_max + 1e-9, step):
        b = np.asarray(base) - fwd * d
        if not grid.inside(b):
            break
        cb = min(grid.clearance_with(b, discs) - kin["r_base"],
                 carriage_clear(grid, b, kin, pad_z - kin["base_z"] - kin["PAD_DZ"], yaw))
        if cb < LINE_MARGIN:
            break
        cn = grid.band_clearance(b + nose_off, pad_z + GRIP_Z[0], pad_z + ARM_Z[1], exclude=ex) - grip_half
        if cn < m_arm:
            break
        if d > 0.25 and cb >= free_extra and turn_clear(grid, b, yaw, kin, tz, turn_deg) >= 0.02 \
                and sweep_clear(grid, b, yaw, kin, tz, pad_z) >= 0.03:     # 여기서 리프트를 올려도 코가 안 닿음
            best = b                                                       # 이어진 직선 안에서 가장 바깥 점 (넓은 곳)
            if cb >= 0.20:
                break                                                      # 충분히 넓으면 더 나가지 않음
    return best


def carriage_clear(grid, xy, kin, lift, yaw=None):
    """리프트 캐리지(마스트를 따라 오르내리는 몸체)의 여유. 높이는 리프트에 따라 달라진다.
    yaw 를 주면 실제 위치(베이스 뒤·왼쪽에 치우친 작은 원)로, 없으면 베이스 중심 원(반지름 약 0.24)으로 보수적으로."""
    c = kin.get("carriage")
    if not c:
        return 99.0
    zl, zh, r = c[:3]
    z0 = kin["base_z"] + lift
    if yaw is not None and len(c) >= 6:
        cx, cy, rl = c[3:6]
        p = np.asarray(xy, float) + rot2(yaw) @ np.array([cx, cy])
        return grid.band_clearance(p, z0 + zl - 0.02, z0 + zh + 0.02) - rl
    return grid.band_clearance(xy, z0 + zl - 0.02, z0 + zh + 0.02) - r


def sweep_clear(grid, xy, yaw, kin, z_from, z_to):
    """리프트를 z_from -> z_to 로 올리거나 내릴 때 코가 지나는 높이 전체의 여유 (패드 높이 기준)."""
    R_ = rot2(yaw)
    lo, hi = min(z_from, z_to), max(z_from, z_to)
    c = 99.0
    for x, y, r, _, _ in nose_circles(kin, lo):
        p = np.asarray(xy) + R_ @ np.array([x, y])
        c = min(c, grid.band_clearance(p, lo + NOSE_Z[0], hi + ARM_Z[1]) - r)
    return c


def turn_clear(grid, xy, yaw, kin, pad_z, turn_deg=100, step_deg=10):
    """xy 에서 yaw ±turn_deg 범위로 돌 때 코 원들의 최소 여유 (높이 띠 안 장애물만)."""
    c = 99.0
    for a in np.radians(np.arange(-turn_deg, turn_deg + 1e-6, step_deg)):
        R_ = rot2(yaw + a)
        for x, y, r, zl, zh in nose_circles(kin, pad_z):
            p = np.asarray(xy) + R_ @ np.array([x, y])
            c = min(c, grid.band_clearance(p, zl, zh) - r)
    return c


def retract_lift(item, plan, grid, kin, margin=0.02, max_up=0.15):
    """잡은 뒤 꺼낼 때 올릴 높이: 팔이 지나갈 띠 안에서 물품 바닥보다 높은 장애물(시트 볼스터, 문턱)을 넘고,
    팔 윗면은 지붕/문틀 아래에 머물게 한다. 반환 (올림 m, 가능 여부, 진단)."""
    P = grid.pts3
    if len(P) == 0:
        return 0.05, True, {}
    bx, by, yaw = plan["base"]
    x_pad = kin["PAD_X0"] + plan["ext"]
    R = rot2(-yaw)
    dxy = np.hypot(P[:, 0] - item["center"][0], P[:, 1] - item["center"][1])
    P = P[~((dxy < item["radius"] + 0.03) & (P[:, 2] > item["z_bot"] - 0.02) & (P[:, 2] < item["z_top"] + 0.03))]
    L = (P[:, :2] - np.array([bx, by])) @ R.T
    corr = (L[:, 0] > kin["r_base"]) & (L[:, 0] < x_pad) & (np.abs(L[:, 1] - kin["PAD_Y"]) < item["radius"] + 0.04)
    bottom = item["z_bot"] + 0.005                       # 잡은 물품 바닥 (들기 전)
    arm_top = plan["z"] + ARM_Z[1]
    Z = P[corr, 2]
    low = Z[(Z > bottom - 0.10) & (Z < arm_top)]          # 물품/팔이 걸릴 수 있는 것
    need = max(0.0, (float(low.max()) + margin - bottom) if len(low) else 0.0)
    high = Z[Z >= arm_top]
    head = (float(high.min()) - margin - arm_top) if len(high) else max_up
    up = float(np.clip(max(need, 0.02), 0.0, min(max_up, head)))
    return up, need <= head + 1e-6, dict(need=round(need, 3), headroom=round(head, 3))


# ----------------------------------------------------------------------------------------------
# 바구니 (머리 카메라 깊이 점)
# ----------------------------------------------------------------------------------------------
def fit_basket(P, prior_xy, search_r=0.7, z_min=0.30, exclude=None):
    """Lynx 가 알려 준 대략 위치(prior_xy) 근처 점에서 테두리 높이/중심/안쪽 크기를 구한다."""
    P = np.asarray(P, float).reshape(-1, 3)
    m = (np.hypot(P[:, 0] - prior_xy[0], P[:, 1] - prior_xy[1]) < search_r) & (P[:, 2] > z_min)
    if exclude is not None:
        m &= ~exclude(P)
    Q = P[m]
    if len(Q) < 30:
        return None
    z_rim = float(np.percentile(Q[:, 2], 99.5))
    rim = Q[Q[:, 2] > z_rim - 0.03]
    if len(rim) < 10:
        return None
    c, u = _pca_axis(rim[:, :2])
    v = np.array([-u[1], u[0]])
    su, sv = (rim[:, :2] - c) @ u, (rim[:, :2] - c) @ v
    mid = c + u * (su.max() + su.min()) / 2 + v * (sv.max() + sv.min()) / 2
    half = np.array([(su.max() - su.min()) / 2, (sv.max() - sv.min()) / 2])
    return dict(center=mid, rim_z=z_rim, half=half, axis=u, n_rim=len(rim), n=len(Q))


# ----------------------------------------------------------------------------------------------
# Lynx 추종 (안전거리)
# ----------------------------------------------------------------------------------------------
class TrailFollower:
    """Stretch 가 지나간 자취를 d_follow 뒤에서 따라간다.
    - Stretch 와 거리 < d_min: 정지 (가까워지지 않음)
    - Stretch 가 멈춰 있고 거리 <= d_follow + tol: 정지 (같이 멈춤)
    - Stretch 작업 중(work=True): 작업 반경 r_work 안으로 들어가지 않음"""

    def __init__(self, d_follow=1.5, d_min=1.0, tol=0.15, crumb=0.05):
        self.d_follow, self.d_min, self.tol, self.crumb = d_follow, d_min, tol, crumb
        self.trail = []

    def push(self, xy):
        xy = np.asarray(xy, float)
        if not self.trail or np.linalg.norm(xy - self.trail[-1]) >= self.crumb:
            self.trail.append(xy)
            if len(self.trail) > 2000:
                self.trail = self.trail[-1500:]

    def target(self, back):
        """자취 끝에서 거리 back 만큼 뒤 점."""
        if not self.trail:
            return None
        acc = 0.0
        for a, b in zip(reversed(self.trail[:-1]), reversed(self.trail[1:])):
            seg = float(np.linalg.norm(b - a))
            if acc + seg >= back:
                return b + (a - b) * ((back - acc) / max(seg, 1e-9))
            acc += seg
        return self.trail[0]

    def command(self, lynx_xy, stretch_xy, stretch_speed, work=False, r_work=1.3):
        """반환 (목표 xy 또는 None=정지, 속도 상한 비율 0~1, 이유)."""
        d = float(np.linalg.norm(np.asarray(lynx_xy) - np.asarray(stretch_xy)))
        keep = max(self.d_follow, r_work if work else 0.0)
        if d < max(self.d_min, r_work if work else 0.0):
            return None, 0.0, "too_close"
        if stretch_speed < 0.02 and d <= keep + self.tol:
            return None, 0.0, "leader_stopped"
        tgt = self.target(keep)
        if tgt is None or np.linalg.norm(tgt - np.asarray(lynx_xy)) < 0.05:
            return None, 0.0, "at_target"
        scale = float(np.clip((d - keep) / 0.6 + 0.3, 0.0, 1.0))
        return tgt, scale, "follow"


# ----------------------------------------------------------------------------------------------
# 경로 추종
# ----------------------------------------------------------------------------------------------
def lookahead_point(path, xy, look=0.35):
    """경로 위 가장 가까운 점에서 look 만큼 앞 점과 남은 거리."""
    P = np.asarray(path, float)
    if len(P) == 1:
        return P[0], float(np.linalg.norm(P[0] - xy)), 0
    best, bi, bt = 1e9, 0, 0.0
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        ab = b - a
        t = float(np.clip((xy - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
        d = float(np.linalg.norm(a + ab * t - xy))
        if d < best:
            best, bi, bt = d, i, t
    pts = [P[bi] + (P[bi + 1] - P[bi]) * bt] + list(P[bi + 1:])
    remain = path_length(pts)
    acc, tgt = 0.0, pts[-1]
    for a, b in zip(pts[:-1], pts[1:]):
        seg = float(np.linalg.norm(b - a))
        if acc + seg >= look:
            tgt = a + (b - a) * ((look - acc) / max(seg, 1e-9))
            break
        acc += seg
    return np.asarray(tgt), remain, bi


def holo_cmd(pose, path, goal_yaw, v_prev, dt, vmax=0.25, amax=0.3, wmax=0.5, look=0.35,
             face_path_dist=0.6):
    """홀로노믹 베이스: 월드 속도 (vx, vy), 회전 w. 멀 때는 진행 방향을 보고(머리 센서가 앞을 봄),
    가까워지면 목표 yaw 로 돌린다. 감속은 sqrt(2 a d) 로 제한."""
    x, y, th = pose
    xy = np.array([x, y])
    tgt, remain, _ = lookahead_point(path, xy, look)
    d = tgt - xy
    dn = float(np.linalg.norm(d))
    v_des = min(vmax, math.sqrt(max(0.0, 2 * amax * remain)), 1.5 * remain + 0.02)
    v = min(v_des, v_prev + amax * dt) if v_des > v_prev else max(v_des, v_prev - 2 * amax * dt)
    vel = d / dn * v if dn > 1e-6 else np.zeros(2)
    if remain > face_path_dist and dn > 0.05:
        yaw_t = math.atan2(d[1], d[0])
    else:
        yaw_t = goal_yaw
    w = float(np.clip(1.5 * wrap(yaw_t - th), -wmax, wmax))
    return vel, w, v, remain, wrap(goal_yaw - th)


def diff_cmd(pose, tgt, vmax=0.4, wmax=0.8, turn_in_place_deg=25, k_w=2.0):
    """차동 구동(Lynx): 목표점으로 (v, w). 방향 오차가 크면 제자리 회전."""
    x, y, th = pose
    dx, dy = tgt[0] - x, tgt[1] - y
    dist = math.hypot(dx, dy)
    err = wrap(math.atan2(dy, dx) - th)
    if abs(err) > math.radians(turn_in_place_deg):
        return 0.0, float(np.clip(k_w * err, -wmax, wmax)), dist
    return float(min(vmax, 0.8 * dist) * max(0.0, math.cos(err))), float(np.clip(k_w * err, -wmax, wmax)), dist


def kiwi_wheel_speeds(v_body, w, wheel_pos, wheel_dir, r_wheel):
    """3륜 전방향 역기구학: 바퀴 i 굴림 속도 = d_i . (v + w z x p_i) / R."""
    out = []
    for p, d in zip(wheel_pos, wheel_dir):
        vp = np.asarray(v_body, float) + w * np.array([-p[1], p[0]])
        out.append(float(np.dot(d, vp) / r_wheel))
    return np.array(out)


def footprint_clear(grid, pose, r_base, nose=None, discs=()):
    """베이스(높이별 반지름 격자) + 코 원들(높이 띠 3D 점)의 장애물 여유.
    nose = [(x_local, y_local, r, z_lo, z_hi), ...] 또는 한 개 튜플."""
    x, y, th = pose
    c = grid.clearance_with((x, y), discs) - r_base
    if nose:
        if isinstance(nose[0], (int, float)):
            nose = [nose]
        R_ = rot2(th)
        for nx, ny, nr, zl, zh in nose:
            p = np.array([x, y]) + R_ @ np.array([nx, ny])
            c = min(c, grid.band_clearance(p, zl, zh) - nr)
            for (cx, cy), r in discs:
                c = min(c, math.hypot(p[0] - cx, p[1] - cy) - r - nr)
    return c
