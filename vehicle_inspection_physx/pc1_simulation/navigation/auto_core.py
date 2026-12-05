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
        self.pts_err = 0.0                    # [2026-12-04] 점을 복셀로 솎았을 때 거리 오차 상한 [m] (body_clear_pts 가 뺌)
        self._dist = None
        self._dist_x = {}                     # [2026-12-05] 띠 하나를 뺀 유효 거리 (clearance_excl)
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

    def clear_item(self, item):
        """[2026-12-03 사용자] 집을 물품을 잴 때마다 그 물품 자리의 3D 점을 지도에서 비운다 (물품은 장애물이 아니라 집을 대상).
        이전에 잰 자리(직전 1개)와 새 자리 둘 다 비우고, 그 뒤 들어오는 점도 이 자리에는 넣지 않는다 (add_points).
        범위 = 측정한 원통 + ITEM_PAD (손 여유 검사가 물품으로 보는 범위와 같은 규칙 item_mask).
        12-03 시험대: 접근하며 쌓인 라이다 캔 점이 1~3 cm 퍼져 일부가 범위 밖 -> 장애물로 남아 손 여유 0.03 m (기준 0.10) 로 정렬 실패.
        옮겨진 캔의 옛 자리 점이 남아 계획을 막던 것도 같은 원인. 2D 점유(베이스 주행용)는 그대로 둔다. 반환: 지운 점 수."""
        it_ = {k: (np.array(v, float) if isinstance(v, np.ndarray) else v) for k, v in item.items() if k in ("center", "radius", "z_bot", "z_top", "axis3", "zc", "length", "P")}
        self.clear_items = (list(getattr(self, "clear_items", ())) + [it_])[-2:]
        n0 = len(self.pts3)
        for c_ in self.clear_items:
            if len(self.pts3):
                self.pts3 = self.pts3[~item_mask(self.pts3, c_)]
        self._trees = {}
        return n0 - len(self.pts3)

    def add_points(self, P, keep3d=True, max3d=200000):
        # [2026-12-04 사용자 "코드만 바꿔"] max3d 60000 -> 200000: 주행기 7 cm 판정을 실제 점 거리로 재므로 솎기(2 cm 복셀, 거리 오차 최대 2.8 cm)를
        #   되도록 안 하게. 통합 시험 중 지도 점 56,369 개 (12-04). 솎으면 pts_err 에 오차 상한을 남겨 판정에서 뺀다. [이전] max3d=60000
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
            P3 = P[zr > 0.03]
            for it_ in getattr(self, "clear_items", ()):             # [2026-12-03 사용자] 집을 물품 자리에 새로 찍힌 점은 넣지 않음 (clear_item)
                if len(P3):
                    P3 = P3[~item_mask(P3, it_)]
            self.pts3 = np.vstack([self.pts3, P3])
            if len(self.pts3) > max3d:                        # 2 cm 복셀로 줄이기
                v = np.floor(self.pts3 / 0.02).astype(np.int64)
                _, idx = np.unique(v, axis=0, return_index=True)
                self.pts3 = self.pts3[np.sort(idx)]
                self.pts_err = 0.02 * math.sqrt(2.0)          # [2026-12-04] 같은 복셀 안 버린 점까지 xy 거리 상한
        self._dist = None
        self._dist_x = {}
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
        self._dist_x = {}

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

    def clearance_excl(self, xy, skip):
        """[2026-12-05] 높이 띠 skip(번호)을 뺀 유효 거리 (clearance 와 같은 식, 베이스 반지름 기준). 마스트 띠를 실제 단면으로 따로 잴 때."""
        cache = getattr(self, "_dist_x", None)
        if cache is None:
            cache = self._dist_x = {}
        if skip not in cache:
            r0 = self.profile[0][2]
            D = np.full((self.n, self.n), 99.0)
            for k, ((_, _, r), L) in enumerate(zip(self.profile, self.layers)):
                if k != skip and L.any():
                    D = np.minimum(D, ndimage.distance_transform_edt(~L) * self.res - r + r0)
            cache[skip] = D
        i, j = self.cell(xy)
        return float(cache[skip][i, j])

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


_ITEM_TREE = {}


def item_pts_mask(P, item, pad):
    """[2026-12-03] 물품으로 잰 점(item["P"]) 에서 pad 안의 점. 측정 점이 없으면 전부 False.
    근거 (12-03 시험대 대각선 -45°): 맞춘 원통이 실제보다 1~2 cm 어긋나거나 짧으면 (보인 길이 154 mm / 실제 175 mm, 축에 수직 22 mm)
      물품 자신의 지도 점 1~9 개가 원통 + pad 밖으로 새서 장애물이 됨 -> 손 여유 0 -> '자세 없음'. 정답 원통을 넣으면 같은 지도에서 자세가 나옴.
      -> 물품은 '맞춘 원통' 과 '물품이라고 잰 점들 둘레' 둘 다로 뺀다. 원통이 조금 틀려도 실제 표면 둘레의 점은 물품."""
    Pi = item.get("P") if item is not None else None
    P = np.asarray(P, float)
    if Pi is None or len(Pi) < 10 or len(P) == 0:
        return np.zeros(len(P), bool)
    key = (id(Pi), len(Pi))
    tr = _ITEM_TREE.get(key)
    if tr is None:
        from scipy.spatial import cKDTree
        if len(_ITEM_TREE) > 8:
            _ITEM_TREE.clear()
        Q = np.asarray(Pi, float).reshape(-1, 3)
        tr = _ITEM_TREE[key] = (cKDTree(Q), Q.min(axis=0) - 0.1, Q.max(axis=0) + 0.1, Pi)   # Pi 를 붙잡아 id 재사용 방지
    out = np.zeros(len(P), bool)
    box = np.all((P > tr[1]) & (P < tr[2]), axis=1)
    if box.any():
        d, _ = tr[0].query(P[box], distance_upper_bound=float(pad))
        out[box] = np.isfinite(d)
    return out


def item_mask(P, item, pad=None, z_lo=0.02, z_hi=0.03):
    """[2026-12-03 사용자] 물품 자신의 점 (장애물에서 뺄 점) 하나의 규칙: 측정한 축(axis3, 없으면 세로)을 따라 놓인 원통 + pad.
    서 있는 물품은 이전과 같은 영역 (세로 원통, 바닥 -2 cm ~ 윗면 +3 cm). 기운·누운 물품은 기운 원통 그대로.
    [이전] 진입 직선·꺼낼 높이·베이스 보정 경로가 각자 세로 원통으로 빼서 누운 캔 몸통이 장애물로 남음 (result_lying_2)."""
    P = np.asarray(P, float)
    if item is None or len(P) == 0:
        return np.zeros(len(P), bool)
    pad = ITEM_PAD if pad is None else pad
    near = item_pts_mask(P, item, pad)                              # [2026-12-03] 물품으로 잰 점 둘레도 물품 (item_pts_mask)
    a = item.get("axis3")
    if a is None:
        dxy = np.hypot(P[:, 0] - item["center"][0], P[:, 1] - item["center"][1])
        return ((dxy < item["radius"] + pad) & (P[:, 2] > item["z_bot"] - z_lo) & (P[:, 2] < item["z_top"] + z_hi)) | near
    a = np.asarray(a, float)
    c3 = np.r_[np.asarray(item["center"], float)[:2], item.get("zc", 0.5 * (item["z_bot"] + item["z_top"]))]
    half = 0.5 * max(float(item.get("length", item["z_top"] - item["z_bot"])), 0.05) + z_hi
    d = P - c3
    u = d @ a
    rad = np.linalg.norm(d - np.outer(u, a), axis=1)
    return ((rad < item["radius"] + pad) & (np.abs(u) < half)) | near


# ==============================================================================================
# [2026-12-04 사용자 승인 "통합"] 집기 여유 판정을 한 곳으로.
#   배경 (12-04 측정·시험): 여유 판정이 계획기·집기 실행·미션 12 곳에 따로 있었고 (베이스는 5 cm 주행 격자의 칸 거리, 팔·손은 모든 점을 구분 없이),
#     계획기만 새 기준으로 바꾸자 집기 직전 재확인(옛 기준)이 계획한 자세를 '여유 부족'으로 버림 (시트 위 8 회 중 쥐기까지 간 것 0).
#   1) 베이스 여유 = 높이 층마다 실제 점까지의 거리 - 그 층 반지름 (base_clear). [사용자 "격자는 빼"] 격자는 주행(A*)만.
#        12-04 측정: 격자가 실제 거리보다 중앙 0.4~1.1 cm, 상위 10 % 2.2~3.4 cm 작게 봄 (멀쩡한 자리를 버림).
#   2) 손 여유는 점을 문틀·바깥 / 안쪽(문 구멍을 통해 보이는 시트·실내)으로 나눠서: 문틀 m_hand, 안쪽 m_in.
#        arm_clearance / arm_clearance_pose 가 안쪽 점까지의 손 거리에 m_hand/m_in 을 곱해 돌려줌 -> 부르는 쪽은 지금처럼 한 기준과 비교
#        (거리 0 은 0 그대로: 닿는 자세는 어떤 기준으로도 통과 못 함). 팔 몸통은 모든 점에 같은 기준.
#        12-04 측정: 시트 앞끝 턱이 벌린 손가락 옆 2~4.5 cm -> 한 기준(5 cm)이면 시트 위는 거의 탈락. 나누면 앞문 24 -> 46 칸.
#   3) 문틀/안쪽 구분(door_split)은 문 앞에서 한 번 재고 고정 (CAR_CTX["split"]).
#   4) 후보는 곧은 자세만 (straight_ok): 베이스 비틀기·손목 roll 한도, 위에서 수직 또는 옆에서 수평. [사용자 "이상한 각도" 금지]
#   끄기: CLEAR_PRM["use"] = False -> 이전 방식 (격자 베이스, 구분 없음, 곧은 자세 제한 없음).
CLEAR_PRM = dict(
    use=True,
    m_hand=0.05,        # [사용자 승인 2026-12-04] 손 ~ 문틀·바깥 점 여유 [m] (= PRM["m_arm"] 과 같은 값으로 둠)
    m_in=0.015,         # [사용자 승인 2026-12-04] 손 ~ 안쪽 점(시트 등) 여유 [m]. 받침면 예외(15 mm 위까지 내려감)와 같은 크기
    straight=True,      # 곧은 자세만
    yaw_max=10.0,       # [측정] 베이스 비틀기 한도 [deg]: 12-04 통과 자세가 실제로 쓴 값 5~10°
    roll_max=5.0,       # 손목 roll 한도 [deg]
    pitch_tol=5.0,      # 위에서 수직(90°) / 옆에서 수평(0°) 허용 [deg]
    # [사용자 승인 2026-12-04 "곧은 자세 필터 개선, 코드 고쳐줘"] '이상한 각도' = 손목 roll 이 큼 / 손가락이 위나 뒤를 향함 (pitch 0° 미만·90° 초과).
    #   그 사이 경사(0~90°)는 허용하되 곧은 자세(0°·90°)보다 항상 뒤 순위 (tilt_tier) + 벗어난 만큼 감점 (tilt_w).
    #   근거 (12-04 계획만 돌린 진단 gn_data/diag_nopose.json, 누운 캔 4 경우): 비스듬한 후보(pitch 56.3~66.4°, roll 0.1~0.3°)가 '곧은 자세 아님' 으로만
    #   탈락, 이 필터만 끄면 3 경우에 계획 (베이스 10.9~15.1 cm, 팔 8.4~25.3 cm 여유). 수직(90°) 후보는 베이스가 문 안으로 더 들어가야 해 베이스 여유 탈락.
    #   12-04 넘어짐은 수직(90°) 자세에서 남 -> 각도만으로는 안전이 보장되지 않음. 나오는 길은 tilt_path_check (실행과 같은 들기 높이) 로 검사.
    #   주의 (12-03 시험대): 비스듬한 자세는 손목을 되돌릴 때 미끄러진 기록 2 번 -> SHAPE_GRASP_PRM["up_pen"] 감점은 그대로.
    #   [직전 (같은 날)] tilt_lying=True, tilt_pitch=(55, 67): 곧은 자세가 없을 때만 두 번째 탐색에서 55~67° 허용 (진단 한 번 값에 맞춘 범위라 바꿈)
    tilt_ok=True,               # False 면 곧은 자세만 (12-04 오전 규칙)
    tilt_tier=1.0,              # 경사 자세 점수에서 뺄 값: 점수 차(여유 0.10 m 상한 등)보다 커서 곧은 자세가 하나라도 되면 항상 그쪽
    tilt_w=0.10,                # 경사 자세끼리: 0°·90° 에서 45° 벗어날 때 이만큼 감점 (수직·수평에 가까운 쪽 우선)
    # [사용자 승인 2026-12-05 "넣어"] 세운 물품을 위에서 잡기(top)는 경사 감점보다 더 뒤 순위 (P4: 버리지 않고 순위만, 다른 방식이 없으면 씀).
    #   근거 (P6, 반복): 세운 캔 위에서 잡기 실행 4 번 0 성공 - 앞문 2번 넘어짐(12-04 기준선), 뒷문 6번 손이 캔을 침(진입점 수정 전 강제),
    #   앞문 3번·뒷문 6번 쥐었다 들다 놓침(12-05, 손가락 닿은 벌림 11.5 cm vs 지름 5.9 cm). 손가락 약 9 cm 로 20 cm 캔 가운데를 위에서 잡기 어려움.
    #   순위: 옆(0°) > 비스듬히 위(경사, tilt_tier) > 위(top_upright_tier). 누운 물품(축이 수직에서 top_upright_deg 넘게 기욺)은 감점 없음.
    #   [이전] 감점 없음 -> top(90°)이 '곧은 자세'라 비스듬히 위(28.6°)보다 앞 순위 (뒷문 6·7번, 앞문 3번에서 1등)
    top_upright_tier=2.0,
    top_upright_deg=15.0,
    # [2026-12-05 사용자 "1번이랑 2번 둘 다 넣어줘"] 세운 물품 위에서 잡기는 후보에서 뺌. 근거: 이 세션 집기 18 회 중 위에서 잡기 0/5
    #   (손이 캔 윗면에 얹혀 닿은 각 0.50 > 벌림 0.30, 손 높이 +10~22 mm, 들기 3~5 s 안에 놓침 4 회). 감점(top_upright_tier)만으로는
    #   다른 후보가 막히면 결국 쓰여 캔을 떨어뜨리고 다음 시도까지 망침 (뒷문 7번). False 면 감점만 (이전 동작).
    top_upright_exclude=True,
    side_yaw_max=15.0,  # 옆에서 수평으로 잡을 때 손이 팔 방향에서 벗어나도 되는 각 [deg] (12-04 모듈 측정: 손목을 90° 꺾어 옆으로 잡는 후보가 1 칸 통과 -> 막음)
)
SPLIT_PRM = dict(
    cell=0.04,          # 나누는 데만 쓰는 (옆, 높이) 칸 [m]. 판정 거리는 실제 점에서
    z0=0.06, z1=1.80,   # 보는 높이 범위 [m]
    half=0.80,          # 서는 자리 정면에서 좌우 범위 [m]
    d_min=0.30, d_max=2.40,   # 보는 깊이 범위 (베이스에서 차 쪽으로) [m]
    low_z=0.35,         # 문턱 높이대: 이 아래의 가장 가까운 면이 차 아래쪽 겉면
    out_band=0.15,      # 겉면보다 이만큼 이상 가까운 점 = 바깥(열린 문짝): 구멍 찾기에서 뺌
    ref=(0.90, 1.10),   # 기준 높이: 여기에 가까운 면이 있는 세로줄은 기둥 (구멍 아님)
    sill_band=0.10,     # 겉면 + 이 안 = 문턱 층. 이보다 깊으면 안쪽 (12-04 실측: 문턱-시트 앞끝 깊이 차 앞문 0.15~0.20, 뒷문 0.30 m)
    near=0.40,          # 겉면 + 이 안에 면이 있으면 위쪽 테두리·기둥 (12-04 실측: 지붕 쪽 틀이 문턱보다 0.24~0.32 m 깊음)
    min_h=0.30,         # 세로줄 구멍 최소 높이 [m]
)


def door_split(P, base_xy, yaw, prm=None):
    """문 앞(팔 접음)에서 한 번: 3D 점(라이다 + 깊이)에서 문 구멍을 세로줄마다 구해 '안쪽' 점을 가르는 기준을 만든다.
    베이스에서 차 쪽(yaw)으로 본 깊이 d, 옆 s. (s, z) 칸마다 가장 가까운 면. 문턱 높이대에서 가장 넓게 깔린 깊이 = 차 아래쪽 겉면 x_low.
    세로줄마다 아래 끝(문턱 층 위) ~ 위 끝(위쪽 테두리 아래). 서는 자리 정면과 이어진 세로줄만 (기둥 너머 가려진 곳은 버림).
    12-04 확인 (차체 참값 대비): 문턱 0.34 / 위 1.34 m 일치(칸 4 cm 안), 문턱·위쪽 테두리 점 100 % 문틀, 시트 앞끝 점 81~88 % 안쪽 (나머지는 문틀 = 안전 쪽)."""
    S = dict(SPLIT_PRM, **(prm or {}))
    P = np.asarray(P, float).reshape(-1, 3)
    b = np.asarray(base_xy, float)[:2]; h = np.array([math.cos(yaw), math.sin(yaw)]); hp = np.array([-h[1], h[0]])
    out = dict(o=b, h=h, hp=hp, cell=S["cell"], z0=S["z0"], half=S["half"], sill_band=S["sill_band"], ok=False, cols=0)
    if len(P) < 50:
        return out
    d = (P[:, :2] - b) @ h; s = (P[:, :2] - b) @ hp; z = P[:, 2]
    c = S["cell"]; ny = int(round(2 * S["half"] / c)); nz = int(round((S["z1"] - S["z0"]) / c))
    m = (d > S["d_min"]) & (d < S["d_max"]) & (np.abs(s) < S["half"]) & (z > S["z0"]) & (z < S["z1"])
    d, s, z = d[m], s[m], z[m]
    iy = np.clip(np.floor((s + S["half"]) / c).astype(int), 0, ny - 1); iz = np.clip(np.floor((z - S["z0"]) / c).astype(int), 0, nz - 1)
    lowm = z < S["low_z"]
    if lowm.sum() < 20:
        return out
    Xl = np.full(ny, np.inf); np.minimum.at(Xl, iy[lowm], d[lowm])
    v = Xl[np.isfinite(Xl)]
    hist, edges = np.histogram(v, bins=np.arange(S["d_min"], S["d_max"] + 0.04, 0.04))
    k = int(np.argmax(hist)); sel = v[(v >= edges[k] - 0.04) & (v <= edges[k + 1] + 0.04)]
    x_low = float(np.percentile(sel, 10))
    keep = d > x_low - S["out_band"]
    X = np.full((ny, nz), np.inf); np.minimum.at(X, (iy[keep], iz[keep]), d[keep])
    k0, k1 = int((S["ref"][0] - S["z0"]) / c), int((S["ref"][1] - S["z0"]) / c)
    bot = np.full(ny, np.nan); top = np.full(ny, np.nan)
    for j in range(ny):
        if np.any(X[j, k0:k1 + 1] < x_low + S["near"]):
            continue
        lo = k0
        while lo - 1 >= 0 and not X[j, lo - 1] < x_low + S["sill_band"]:
            lo -= 1
        hi = k1
        while hi + 1 < nz and not X[j, hi + 1] < x_low + S["near"]:
            hi += 1
        if (hi - lo + 1) * c >= S["min_h"]:
            bot[j] = S["z0"] + lo * c; top[j] = S["z0"] + (hi + 1) * c
    f = np.where(np.isfinite(bot))[0]
    if not len(f):
        return dict(out, x_low=x_low)
    js = int(f[np.argmin(np.abs(f - ny // 2))])
    lo = hi = js
    while lo - 1 >= 0 and np.isfinite(bot[lo - 1]):
        lo -= 1
    while hi + 1 < ny and np.isfinite(bot[hi + 1]):
        hi += 1
    bot[:lo] = np.nan; bot[hi + 1:] = np.nan; top[:lo] = np.nan; top[hi + 1:] = np.nan
    return dict(out, ok=True, x_low=x_low, bot=bot, top=top, ny=ny, cols=int(hi - lo + 1), s_lo=float(-S["half"] + lo * c), s_hi=float(-S["half"] + (hi + 1) * c),
                sill=float(np.nanmedian(bot)), top_z=float(np.nanmedian(top)), _cache=None)


def split_inside(sp, P):
    """점 P 가 '안쪽'(문 구멍을 통해 보이는, 문턱 층보다 깊은 점)인가."""
    if not sp or not sp.get("ok") or len(P) == 0:
        return np.zeros(len(P), bool)
    d = (P[:, :2] - sp["o"]) @ sp["h"]; s = (P[:, :2] - sp["o"]) @ sp["hp"]
    j = np.floor((s + sp["half"]) / sp["cell"]).astype(int); ok = (j >= 0) & (j < sp["ny"]); jj = np.clip(j, 0, sp["ny"] - 1)
    b, t = sp["bot"][jj], sp["top"][jj]
    return ok & np.isfinite(b) & (P[:, 2] > b) & (P[:, 2] < t) & (d > sp["x_low"] + sp["sill_band"])


def _split_mask(P):
    """지금 문의 구분(CAR_CTX["split"])으로 P 의 안쪽 점 표시. 구분이 없거나 꺼져 있으면 None. 같은 점 배열은 한 번만 계산."""
    sp = CAR_CTX.get("split") if CLEAR_PRM.get("use") else None
    if not sp or not sp.get("ok") or len(P) == 0:
        return None
    key = (id(P), len(P), float(P[0, 0]), float(P[-1, 2]))
    ca = sp.get("_cache")
    if ca is None or ca[0] != key:
        ca = (key, split_inside(sp, P)); sp["_cache"] = ca
    return ca[1]


def _in_scale():
    return float(CLEAR_PRM["m_hand"]) / float(CLEAR_PRM["m_in"])


# [사용자 승인 2026-12-05 "그 방향으로 고쳐줘"] 마스트 높이 띠는 원(반지름 r_m) 대신 실제 마스트 단면(사각형 + pad)으로 (P1 실제 형상).
#   근거 (C안 측정, tests/gripper_tests_20261203/mast_chk.py): 마스트는 base_link 좌표 x -0.131~-0.055, y -0.120~-0.079 (8 x 4 cm 기둥, 뒤 오른편).
#   원 모델은 경계 상자의 가장 먼 모서리 17.8 cm 를 반지름으로 로봇 둘레 전체에 씀 -> 뒷문 열린 문 윗모서리(높이 1.39 m, 로봇 왼쪽 뒤)가
#   원 판정 여유 3.6~5.7 cm 로 탈락, 실제 마스트까지는 25~31 cm. 방향(th)을 아는 호출만 사각형, 모르면(th=None) 원 그대로 (보수적).
#   정지선·베이스 바닥 반지름은 그대로 (P5). 계획기 base_clear 와 주행기 최소 속도 판정(footprint_clear pts=True)이 같은 body_clear_pts (P3).
MAST_PRM = dict(use=True, pad=0.03)   # pad: 사각형 바깥 여유 [m] (사용자 승인 '기둥 사각형 + 3 cm')


def _mast_band(zl, zh):
    """이 높이 띠가 마스트만 있는 띠인가 (body_profile 이 AUTO['mast_band'] 로 남김)."""
    mb = (globals().get("AUTO") or {}).get("mast_band")
    return bool(mb) and abs(zl - mb[0]) < 1e-6 and abs(zh - mb[1]) < 1e-6


def _mast_rect_clear(grid, xy, th, z_lo, z_hi):
    """[2026-12-05] 마스트 띠 점까지 실제 마스트 단면(사각형 + pad)에서 거리 [m]. 사각형 정보가 없으면 None (호출이 원으로)."""
    rect = ((globals().get("AUTO") or {}).get("geo") or {}).get("mast_rect")
    if not (MAST_PRM.get("use") and rect):
        return None
    x0, x1, y0, y1 = rect
    t, P = grid.tree(z_lo, z_hi)
    if t is None:
        return 99.0
    reach = math.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))
    idx = t.query_ball_point(np.asarray(xy, float), reach + 1.0)
    if len(idx) == 0:
        return 99.0
    D = np.asarray(P, float)[np.asarray(idx)][:, :2] - np.asarray(xy, float)
    c, s = math.cos(th), math.sin(th)
    lx, ly = c * D[:, 0] + s * D[:, 1], -s * D[:, 0] + c * D[:, 1]
    dx = np.maximum(np.maximum(x0 - lx, lx - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - ly, ly - y1), 0.0)
    return float(np.hypot(dx, dy).min()) - float(MAST_PRM.get("pad", 0.03))


def _mast_rect_point(grid, xy, th, z_lo, z_hi):
    """[2026-12-05 로그] _mast_rect_clear 의 가장 가까운 점 (월드 xyz) 또는 None. 값은 _mast_rect_clear 와 같은 식."""
    rect = ((globals().get("AUTO") or {}).get("geo") or {}).get("mast_rect")
    t, P = grid.tree(z_lo, z_hi)
    if not rect or t is None:
        return None
    x0, x1, y0, y1 = rect
    reach = math.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))
    idx = t.query_ball_point(np.asarray(xy, float), reach + 1.0)
    if len(idx) == 0:
        return None
    Q = np.asarray(P, float)[np.asarray(idx)]
    D = Q[:, :2] - np.asarray(xy, float)
    c, s = math.cos(th), math.sin(th)
    lx, ly = c * D[:, 0] + s * D[:, 1], -s * D[:, 0] + c * D[:, 1]
    d = np.hypot(np.maximum(np.maximum(x0 - lx, lx - x1), 0.0), np.maximum(np.maximum(y0 - ly, ly - y1), 0.0))
    return Q[int(np.argmin(d))]


def band_name(grid, k):
    """[2026-12-05 로그] 높이 띠 이름: 0 바닥, 마스트 띠 마스트, 마지막 머리, 나머지 캐리지."""
    zl, zh, _ = grid.profile[k]
    if k == 0:
        return "바닥"
    if _mast_band(zl, zh):
        return "마스트"
    return "머리" if k == len(grid.profile) - 1 else "캐리지"


def _band_clear(grid, xy, zl, zh, r, th):
    """높이 띠 하나의 여유: 마스트 띠이고 방향을 알면 실제 단면, 아니면 원 (점 거리 - 반지름)."""
    z_lo, z_hi = grid.ground + max(zl, grid.z_min), grid.ground + min(zh, grid.z_max)
    if th is not None and _mast_band(zl, zh):
        m = _mast_rect_clear(grid, xy, th, z_lo, z_hi)
        if m is not None:
            return m
    return grid.band_clearance(xy, z_lo, z_hi) - r


def base_why(grid, xy, kin, discs=(), th=None, lift=None, yaw=None):
    """[사용자 승인 2026-12-05 "응 넣어줘"] 베이스 여유 로그용: min(base_clear, carriage_clear) 를 만든 부분과 점.
    판정은 바꾸지 않음 (값은 base_clear / carriage_clear 그대로). 반환 dict(value, part, pt (x, y, z) | None).
    근거: '베이스 여유' 한 줄이 높이 띠 4개 + Lynx + 주행기 띠 규칙 + 캐리지를 뭉쳐 뒷문 원인(마스트 원 vs 문 윗모서리)을 못 봄."""
    xy = np.asarray(xy, float)
    v = base_clear(grid, xy, kin, discs, th=th)
    cand = []
    if CLEAR_PRM.get("use") and len(grid.pts3):
        for k, (zl, zh, r) in enumerate(grid.profile):
            z_lo, z_hi = grid.ground + max(zl, grid.z_min), grid.ground + min(zh, grid.z_max)
            c = _band_clear(grid, xy, zl, zh, r, th)
            if th is not None and _mast_band(zl, zh) and _mast_rect_clear(grid, xy, th, z_lo, z_hi) is not None:
                q = _mast_rect_point(grid, xy, th, z_lo, z_hi)
            else:
                t, P = grid.tree(z_lo, z_hi)
                q = None if t is None else P[t.query(xy)[1]]
            cand.append((c, band_name(grid, k), q))
        for (cx, cy), r in discs:
            cand.append((math.hypot(xy[0] - cx, xy[1] - cy) - r - kin["r_base"], "Lynx", None))
        part = min(cand, key=lambda t_: t_[0]) if cand else (v, "격자", None)
        if v < part[0] - 1e-9:                                      # base_clear 의 주행기 띠 규칙이 더 작게 만든 경우
            part = (v, "주행기 띠(%s)" % part[1], part[2])
    else:
        part = (v, "격자", None)
    out = dict(value=float(v), part=part[1], pt=None if part[2] is None else [round(float(a), 3) for a in part[2]])
    if lift is not None:
        cc = carriage_clear(grid, xy, kin, lift, yaw)
        if cc < v:
            out.update(value=float(cc), part="리프트 캐리지", pt=None)
    return out


def why_txt(w):
    """base_why 결과 -> 짧은 글 '마스트 z1.39 (0.11,-8.53)'."""
    if w.get("pt") is None:
        return w["part"]
    return "%s z%.2f (%.2f,%.2f)" % (w["part"], w["pt"][2], w["pt"][0], w["pt"][1])


def body_clear_pts(grid, xy, r_base, discs=(), th=None):
    """[2026-12-04 사용자 승인] 베이스(높이별 반지름) 여유를 격자 칸 대신 실제 3D 점 거리로 [m]. 점을 솎았으면 그 오차 상한(pts_err)만큼 뺌.
    주행기 최소 속도 판정(stop_clear + v_min_clear)과 계획의 같은 규칙(base_clear)이 함께 쓴다. 점이 없거나 CLEAR_PRM use 가 꺼지면 격자 값.
    근거: 5 cm 격자 거리는 실제 점 거리보다 보통 0.4~1.1 cm, 심하면 2.2~3.4 cm 짧음 (12-04 아침 측정). 뒷문 세운 캔 5 곳이 모두 이 규칙에서
    1~6 cm 모자라 '자세 없음' (같은 자리 격자 7.7 cm / 실제 8.6 cm). 7 cm 기준 값은 그대로, 재는 방법만 실제 거리."""
    if not CLEAR_PRM.get("use") or len(grid.pts3) == 0:
        return grid.clearance_with(xy, discs) - r_base
    c = 99.0
    for zl, zh, r in grid.profile:
        c = min(c, _band_clear(grid, xy, zl, zh, r, th))         # [2026-12-05] 마스트 띠는 방향(th)을 알면 실제 단면. [직전] grid.band_clearance(...) - r
    c -= float(getattr(grid, "pts_err", 0.0))
    for (cx, cy), r in discs:
        c = min(c, math.hypot(xy[0] - cx, xy[1] - cy) - r - r_base)
    return float(c)


def base_clear(grid, xy, kin, discs=(), th=None):
    """베이스 여유 [m]. CLEAR_PRM use: 높이 층마다 실제 점까지 거리 - 그 층 반지름. 아니면 이전 방식 (격자 칸 거리)."""
    if not CLEAR_PRM.get("use") or len(grid.pts3) == 0:
        return grid.clearance_with(xy, discs) - kin["r_base"]
    c = 99.0
    for zl, zh, r in grid.profile:
        c = min(c, _band_clear(grid, xy, zl, zh, r, th))         # [2026-12-05] 마스트 띠는 방향(th)을 알면 실제 단면. [직전] grid.band_clearance(...) - r
    for (cx, cy), r in discs:
        c = min(c, math.hypot(xy[0] - cx, xy[1] - cy) - r - kin["r_base"])
    # [2026-12-04 사용자 "우리도 격자 기준 여유를 쓰자 / 이미 쓰는 값이 있으면 그쪽 판단 기준·값을 쓰는 게 맞다"]
    #   주행기(auto_sim._drive_step)는 격자 여유(grid.clearance - r_base)가 정지선 + v_min_clear (PRM stop_clear 0.02 + v_min_clear 0.05) 이하이면
    #   최소 속도를 못 내고 'nav blocked (deadband near obstacle)' 로 멈춘다. 12-04 시트 시험: 계획은 실제 거리 6 cm 로 통과,
    #   주행은 격자 여유 0.046 에서 막힘 -> '진입 시작점 이동 실패' 4회. 그래서 주행기가 못 가는 자리는 계획에서도 못 가는 자리로 본다
    #   (주행기와 같은 양, 같은 값. 모자란 만큼 음수 -> 어느 여유 기준에서도 탈락).
    #   [직전] return float(c)
    _P = globals().get("PRM") or {}
    need = float(_P.get("stop_clear", 0.02)) + float(_P.get("v_min_clear", 0.05))
    # [2026-12-04 사용자 승인 "코드만 바꿔"] 주행기도 이 판정을 실제 점 거리(body_clear_pts)로 하므로 같은 양을 씀. 기준 need 는 그대로.
    #   [직전] c_grid = grid.clearance_with(xy, discs) - kin["r_base"]
    c_grid = body_clear_pts(grid, xy, kin["r_base"], discs, th=th)
    if c_grid <= need:
        return float(min(c, c_grid - need))
    return float(c)


def tilt_dev_deg(wrist):
    """[2026-12-04] 손가락 방향이 곧은 자세(수직 아래 90° / 수평 0°)에서 벗어난 각 [deg]. pitch_tol 안이면 0."""
    p = math.degrees(wrist[1])
    d = min(abs(p), abs(p - 90.0))
    return 0.0 if d <= CLEAR_PRM["pitch_tol"] else float(d)


def straight_ok(wrist, dyaw_deg):
    """허용 자세인가 ('이상한 각도' 금지): 베이스 비틀기·손목 roll 한도 안이고, 손가락이 수평(0°) ~ 수직 아래(90°) 사이.
    수평(0°) 은 손이 팔 방향에서 side_yaw_max 안. 사이 경사는 tilt_ok 일 때만 (점수는 grasp_search_shape 가 tilt_tier·tilt_w 로 뒤 순위).
    뒤를 향한 손(로봇 쪽)은 grasp_search_shape 의 x_back_min 검사가 뺌."""
    if not (CLEAR_PRM.get("use") and CLEAR_PRM.get("straight")):
        return True
    p, r = math.degrees(wrist[1]), math.degrees(wrist[2])
    if abs(dyaw_deg) > CLEAR_PRM["yaw_max"] or abs(((r + 180) % 360) - 180) > CLEAR_PRM["roll_max"]:
        return False
    tol = CLEAR_PRM["pitch_tol"]
    if abs(p - 90) <= tol:
        return True
    if abs(p) <= tol:
        return abs(((math.degrees(wrist[0]) + 180) % 360) - 180) <= CLEAR_PRM["side_yaw_max"]
    return bool(CLEAR_PRM.get("tilt_ok")) and tol < p < 90 - tol
# [직전 2026-12-04 오전] 곧은 자세만: ... if abs(p - 90) <= pitch_tol: True / 아니면 abs(p) <= pitch_tol and 손 방향 side_yaw_max 안
#   (경사 0~90° 는 전부 탈락 -> 누운 캔 '자세 없음'. 같은 날 오후 '곧은 자세가 없을 때만 55~67°' 두 번째 탐색을 넣었다가 이 판정으로 바꿈)


def arm_clearance(pts3, base_xy, yaw, pad_z, x_root, x_pad, pad_y, item=None, item_pad=None, grip_half=GRIP_HALF_W):
    """팔(뿌리~손목)과 벌린 손가락이 지나는 공간에서 가장 가까운 장애물까지 거리.
    물품 자신(원통 + item_pad)은 장애물에서 뺀다."""
    if item_pad is None:
        item_pad = ITEM_PAD
    if len(pts3) == 0:
        return 99.0, 99.0
# [원본] def arm_clearance(pts3, base_xy, yaw, pad_z, x_root, x_pad, pad_y, item=None, item_pad=0.03, grip_half=GRIP_HALF_W):
    P = pts3
    ins = _split_mask(P)                                             # [통합 2026-12-04] 안쪽 점(시트 등) 표시 (없으면 None)
    if item is not None:
        _im = item_mask(P, item, item_pad)                           # [2026-12-03] 하나의 규칙 (서 있으면 이전과 같음)
        P = P[~_im]
        ins = None if ins is None else ins[~_im]
    R = rot2(-yaw)
    L = (P[:, :2] - np.asarray(base_xy)) @ R.T
    z = P[:, 2] - pad_z
    a = (z > ARM_Z[0]) & (z < ARM_Z[1])
    g = (z > GRIP_Z[0]) & (z < GRIP_Z[1])
    c_arm = _seg_box_clear(L[a], x_root, x_pad - GRIP_LEN[0], pad_y, ARM_HALF_W)
    if ins is None:
        c_grip = _seg_box_clear(L[g], x_root, x_pad + GRIP_LEN[1], pad_y, grip_half)
    else:                                                            # [통합] 손: 문틀·바깥 점은 그대로, 안쪽 점은 거리 x (m_hand / m_in)
        c_grip = min(_seg_box_clear(L[g & ~ins], x_root, x_pad + GRIP_LEN[1], pad_y, grip_half),
                     _seg_box_clear(L[g & ins], x_root, x_pad + GRIP_LEN[1], pad_y, grip_half) * _in_scale())
    # [이전] c_grip = _seg_box_clear(L[g], x_root, x_pad + GRIP_LEN[1], pad_y, grip_half)
    return c_arm, c_grip


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def wrist_rot(wrist):
    """손목 (yaw, pitch, roll) -> 베이스 좌표 손 자세 (x: 손가락이 향하는 쪽, y: 닫는 방향). FK 로 확인 (2026-12-03):
    pitch 90° 에서 x = (0, 0, -1), roll 90° 더하면 y = (1, 0, 0) -> Rz(yaw) Ry(pitch) Rx(roll)."""
    y, p, r = wrist
    return _rz(y) @ _ry(p) @ _rx(r)


ROLL_LIM = (-4.276, 1.135)      # URDF wrist_roll_joint


def wrist_for_axis(axis3, base_yaw, tilt_min=math.radians(15.0), phi=0.0):
    """[2026-12-03 사용자] 물체 긴 축(월드, 위쪽 +) -> 손목 (yaw, pitch, roll). 상태 이름표 없이 한 규칙:
    닫는 방향 c = 축에 수직이고 수평 (손가락이 받침면에 걸리지 않게), 손이 향하는 방향 x = c x 축 (아래쪽 해)
      = 축이 기운 쪽 수평 방향 x cosθ - 수직 x sinθ  -> 손목 pitch = θ. 서 있으면(θ < tilt_min) (0, 0, 0) = 지금 옆 잡기.
    근거: 평행 그리퍼로 원통을 잡는 두 접촉점은 지름 양끝(축에 수직)에서 마주 본다 (antipodal grasp).
    [2026-12-03 사용자, B 방식] phi: 손이 들어오는 방향을 물체 축 둘레로 돌린 각 (0 = 위 규칙). 원통은 축 둘레 어느 방향에서 잡아도
    지름 양끝을 잡으므로 접근 방향만 여러 개 놓고, 실제 점 검사·손목 한계·IK 가 고르게 한다 (GPD: ten Pas et al. 2017 후보 생성)."""
    a = np.asarray(axis3, float)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    if a[2] < 0:
        a = -a
    th = math.acos(min(1.0, abs(float(a[2]))))
    if th < tilt_min:
        return (0.0, 0.0, 0.0)
    ah = np.array([a[0], a[1], 0.0])
    ah = ah / max(float(np.linalg.norm(ah)), 1e-9)
    c_w = np.cross([0.0, 0.0, 1.0], ah)                            # 수평, 축에 수직
    x_w = ah * math.cos(th) - np.array([0.0, 0.0, 1.0]) * math.sin(th)
    if abs(phi) > 1e-9:                                            # 축 a 둘레로 phi 만큼 (로드리게스): x, c 모두 축에 수직 유지
        cp, sp = math.cos(phi), math.sin(phi)
        x_w, c_w = x_w * cp + np.cross(a, x_w) * sp, c_w * cp + np.cross(a, c_w) * sp
    Rb = _rz(-base_yaw)
    x_b, c_b = Rb @ x_w, Rb @ c_w
    p = math.asin(float(np.clip(-x_b[2], -1.0, 1.0)))
    y = 0.0 if math.cos(p) < 1e-3 else math.atan2(float(x_b[1]), float(x_b[0]))   # 수직으로 내려 잡기: yaw 0, 닫는 방향은 roll 로
    M = _rz(y) @ _ry(p)
    cp = M.T @ c_b
    r0 = math.atan2(float(cp[2]), float(cp[1]))                    # Rx(r) e_y = (0, cos r, sin r)
    cands = [wrap(r0), wrap(r0 + math.pi)]
    cands = [r if ROLL_LIM[0] <= r <= ROLL_LIM[1] else (r - 2 * math.pi if ROLL_LIM[0] <= r - 2 * math.pi <= ROLL_LIM[1] else None)
             for r in cands]
    cands = [r for r in cands if r is not None]
    r = min(cands, key=abs) if cands else wrap(r0)
    return (float(y), float(p), float(r))


def arm_clearance_pose(pts3, base_xy, yaw, pad_b, R_t, grip_len, x_root, pad_y0, item=None, item_pad=None,
                       grip_half=GRIP_HALF_W, support_z=None, w_band=None):
    """[2026-12-03 사용자] 손목을 돌린 손의 여유 (arm_clearance 의 일반형: 손목 0 이면 arm_clearance 를 그대로 쓴다).
    pad_b: 베이스 좌표 패드 점 (x, y, z_월드), R_t: 베이스 좌표 손 자세 (wrist_rot), grip_len: 손목 pitch 축 ~ 패드 거리.
    팔: 베이스 ~ 손목 pitch 축까지 수평 상자 (손목 높이 기준 ARM_Z 띠). 손: 손 좌표 상자 (손가락 방향 -grip_len ~ +GRIP_LEN[1],
    닫는 방향 ±grip_half, 두께 GRIP_Z). 물품(기운 원통 + item_pad)과, 물품을 받친 면(support_z + 5 mm 아래)은 손 상자에서 뺀다
    (위에서 잡으면 손끝이 받침면 15 mm 위까지 내려가는 것이 정상)."""
    if item_pad is None:
        item_pad = ITEM_PAD
    if len(pts3) == 0:
        return 99.0, 99.0
    P = np.asarray(pts3, float)
    ins = _split_mask(P)                                             # [통합 2026-12-04] 안쪽 점(시트 등) 표시 (없으면 None)
    if item is not None:
        _im = item_mask(P, dict(item, axis3=item.get("axis3", (0.0, 0.0, 1.0))), item_pad)
        P = P[~_im]
        ins = None if ins is None else ins[~_im]
    Rm = rot2(-yaw)
    L = (P[:, :2] - np.asarray(base_xy)) @ Rm.T
    Q = np.c_[L, P[:, 2]]                                          # 베이스 좌표 (x, y, z_월드)
    pad = np.asarray(pad_b, float)
    W = pad - grip_len * R_t[:, 0]                                 # 손목 pitch 축
    a_m = (Q[:, 2] > W[2] + ARM_Z[0]) & (Q[:, 2] < W[2] + ARM_Z[1])
    c_arm = _seg_box_clear(Q[a_m][:, :2], x_root, W[0], pad_y0, ARM_HALF_W)
    _keep = np.ones(len(Q), bool) if support_z is None else (Q[:, 2] > support_z + 0.005)
    G = Q[_keep]
    # [이전] G = Q if support_z is None else Q[Q[:, 2] > support_z + 0.005]
    T = (G - pad) @ R_t                                            # 손 좌표 (u 손가락 방향, v 닫는 방향, w 두께)
    du = np.maximum(np.maximum(-grip_len - T[:, 0], T[:, 0] - GRIP_LEN[1]), 0.0)
    dv = np.maximum(np.abs(T[:, 1]) - grip_half, 0.0)
    wb = GRIP_Z if w_band is None else w_band                      # [2026-12-03] 쥔 물품이 손 두께 방향(축)으로 튀어나온 만큼 넓혀 검사
    dw = np.maximum(np.maximum(wb[0] - T[:, 2], T[:, 2] - wb[1]), 0.0)
    _dg = np.sqrt(du ** 2 + dv ** 2 + dw ** 2)
    if ins is None or not len(T):
        c_grip = float(np.min(_dg)) if len(T) else 99.0
    else:                                                            # [통합] 손: 문틀·바깥 점은 그대로, 안쪽 점은 거리 x (m_hand / m_in)
        _gi = ins[_keep]
        c_grip = min(float(np.min(_dg[~_gi])) if (~_gi).any() else 99.0, (float(np.min(_dg[_gi])) * _in_scale()) if _gi.any() else 99.0)
    # [이전] c_grip = float(np.min(np.sqrt(du ** 2 + dv ** 2 + dw ** 2))) if len(T) else 99.0
    return c_arm, c_grip


# ==============================================================================================
# [2026-12-03 사용자] 잡기 후보 생성 = Fetch simple_grasping ShapeGraspPlanner 로직을 그대로 옮김 (BSD, M. Ferguson / Fetch Robotics).
#   원본: github.com/mikeferguson/simple_grasping src/shape_grasp_planner.cpp (ros2 브랜치) plan() / createGraspSeries() / createGrasp().
#   물체 좌표(z = 원통 축, x = 차 안쪽 방향의 축에 수직 성분)에서 위(축 방향)·비스듬히·옆·옆 위로·모서리 잡기를 축 둘레 90° 씩 4방향 만들고,
#   가능한지는 우리 검사(손목 한계, 베이스·팔·손 여유, 진입 직선, 손가락 사이 점)가 거른다 (Fetch 는 MoveIt 이 거름).
#   값만 우리 그리퍼에 맞춤 (아래 SHAPE_GRASP_PRM). 원본 값은 주석.
#   [바꾼 점 1개] 원본은 물체가 책상 위에 서 있다고 보고 z 위쪽 끝에서만 '위 잡기'. 누운 원통은 위쪽 끝이 없으므로 (축 기울기 >= tilt_min)
#   z 를 뒤집은 물체 좌표로 한 번 더 만든다 (양 끝 모두).
SHAPE_GRASP_PRM = dict(
    max_opening=0.167,      # [보정] 우리 손가락 최대 벌림 [m] (FUSE_RULE cyl_r 주석: 167 mm). 원본 gripper/max_opening 0.110
    finger_depth=0.033,     # [보정 시작값] 손끝(패드)이 물체 가까운 면에서 들어가는 깊이 [m] = 캔 반지름 (패드가 지름 양끝에 닿게). 원본 0.02
    roll_w=0.04,            # [사용자 2026-12-03, 값은 선정] 손목 roll 이 0 에서 벗어난 만큼 감점 [점수/rad] (90° 에 0.063). 12-03 시험대: roll -79° / -115° 로 잡은 경우가 나옴
    roll_w_flip=0.04,       # [사용자 2026-12-03, 값은 선정] 돌려 봐서(-180°) 검출한 물품용 따로: 집을 때 roll 이 0 (= -180° + 180°) 에서 벗어난 만큼 감점 [점수/rad]
    up_pen=0.10,            # [사용자 2026-12-03 "보정치 추가"] 비스듬히 들어가는 몸통 잡기(side_up: 손가락이 60° 쯤 기움) 감점 [점수 = 여유 m 단위].
                            #   곧게 들어가는 side 가 되면 항상 그쪽 (side_up 은 side 가 안 될 때만). 12-03 시험대 밑면 경우: side (pitch 90°, roll 0°) 는
                            #   손가락 각 0.287 -> 0.276 으로 유지, side_up (pitch 60°, roll 33°) 은 두 번 다 0.28 -> 0.245 / 0.237 -> 0.221 로 미끄러짐
    depth_extra=0.015,      # [사용자 2026-12-03 "더 깊게 잡아"] 패드 가운데가 물체 가운데를 지나 더 들어가는 깊이 [m] (몸통 가로질러 잡기). [직전] 0 (패드 가운데 = 물체 가운데)
    gripper_tolerance=0.02, # [원본 값] 벌림 여유 [m]
    step=0.1,               # [원본 값] 잡는 위치를 옮겨 보는 간격 [m]
    q_weight=0.05,          # [보정] 원본 점수(0.25~1.0)를 우리 점수(여유 m 단위)에 더할 때 곱 (1.0 이면 5 cm 여유와 같은 무게)
    q_end=0.20,             # [사용자 2026-12-03] 끝 잡기(top) 점수: 후보 중 가장 낮게 (모서리 0.25 보다 아래). 원본 1.0
    ext_margin=0.04,        # [사용자 승인 2026-12-03] 계획 팔 길이 상한 = ext_max - 이 값 (정렬이 목표로 삼는 범위 ext_max - 0.04 와 같게)
    use_end="down",         # [사용자 2026-12-03] 끝 지점 잡기 후보: False = 아예 안 씀 / "down" = 손이 위에서 아래로 내려오는 top 만 / True = 전부
    end_frac=0.40,          # [사용자 2026-12-03] 끝 잡기(위에서 내려 잡기)의 패드 자리 = 끝에서 길이의 40% ("10 을 40 으로"). [직전] 0.10
    end_down_deg=20.0,      # [선정] "down": 손가락 방향이 수직 아래에서 이 각도 안일 때만 (물품이 잡은 점 아래로 매달려 돌지 않음). 중력 기준이라 물품 자세와 무관
    q_end_angled=0.15,      # [사용자 2026-12-03] 비스듬한 끝 잡기(top_angled) 점수. 원본 0.7
    use=True,               # False 면 이전 탐색 (옆 잡기 + 기운 물체 phi)
    lift_max=1.10,          # [Stretch 리프트 범위] 이보다 높은 잡기는 뺌 [m]
    roll_tol=0.95,          # 손목 roll 한계로 닫는 방향이 후보와 이만큼(cos) 안 맞으면 뺌
    side_frac=None,         # [사용자 2026-12-03 최종] 몸통 가로질러 잡기의 길이 방향 자리 = 가운데(50%) 고정 (None = 원본: 가운데). 깊게만 잡음 (depth_extra).
                            #   [시험한 값] 0.10 / 0.25 (끝부분: 불안정), 0.40 (+ 점 분포로 40% / 60% 가름: 분포가 55~59 % 로 애매)
                            #   [직전] 0.25 / 0.10 (끝부분: 너무 불안정 - 사용자). None = 원본 (가운데)
    side_mid=True,          # [사용자 2026-12-03] 가운데(50%) 후보도 둠. 점이 한쪽 절반에 pts_band 넘게 쏠릴 때만 그쪽(40% / 60%) 이 가운데를 이김
    pts_band=0.10,          # [선정] 애매함의 폭: 한쪽 절반의 점 비율이 0.5 + 이 값(= 60 %) 을 넘어야 쏠렸다고 봄.
                            #   12-03 +45° 같은 자리 두 번: 0.445 / 그 다음은 반대쪽이 뽑힘 -> 5 % 안팎은 실행마다 뒤집힘
    use_cap=False,          # 뚜껑 쪽 끝만 쓰기 (cap_sign). 12-03 시험대 +45°: 반지름 차 4 mm 로 판정했으나 반대로 나옴 (r 27 / 31 mm, 실제 뚜껑은 반대쪽) -> 끔
    pts_w=0.0,              # [사용자 2026-12-03 최종] 점 분포 가중치 끔 (가운데 고정). [시험한 값] ±0.03, 0.5: 잡는 자리 쪽 절반에 잰 점이 찍힌 비율 x 2 에 곱해 점수에 더함
                            #   0.5: 다른 항(여유·yaw, 합쳐 수 cm) 보다 크게 -> 어느 쪽 절반인지는 점 분포가 정하고, 그 안에서 나머지 항이 가름.
                            #   12-03 +45° 계획만: 점 55.5 % 가 60% 지점 쪽. ±0.03 일 때는 차이 0.007 이라 다른 항(0.02)에 묻혀 부호와 무관하게 40% 지점이 뽑힘
    vert_tol_deg=8.0,       # [사용자 승인 2026-12-03] wrist_from_frame: 두 풀이가 다 관절 범위 밖일 때 손가락이 수직에서 이 각 안이면 수직으로 보고 yaw 를 자유롭게 (손가락 방향 오차 = 이 각 이하)
)


def _rot_y(a):
    return _ry(a)


def shape_grasps(item, into_yaw):
    """물체 -> 잡기 후보 [(잡는 점 월드 (3,), 손 자세 월드 3x3 (x: 손가락이 향함, y: 닫는 방향), 원본 점수, 이름)].
    item: center(xy), radius, z_bot, z_top, (axis3, zc, length) - 측정값."""
    R = SHAPE_GRASP_PRM
    r = float(item["radius"])
    a = np.asarray(item.get("axis3", (0.0, 0.0, 1.0)), float)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    if a[2] < 0:
        a = -a
    if item.get("axis3") is not None:
        L = float(item.get("length") or (item["z_top"] - item["z_bot"]))
        c = np.r_[np.asarray(item["center"], float)[:2], float(item.get("zc", (item["z_bot"] + item["z_top"]) / 2))]
    else:
        L = float(item["z_top"] - item["z_bot"])
        c = np.r_[np.asarray(item["center"], float)[:2], (item["z_bot"] + item["z_top"]) / 2]
    tilted = math.acos(min(1.0, abs(float(a[2])))) >= math.radians(15.0)
    d_in = np.array([math.cos(into_yaw), math.sin(into_yaw), 0.0])
    out = []
    for zsgn in ((1.0, -1.0) if tilted else (1.0,)):
        z_o = a * zsgn
        x_o = d_in - (d_in @ z_o) * z_o
        # [버그 수정 2026-12-03] 축이 진입 방향과 거의 나란하면 (20° 안) 남는 성분이 측정 잡음이라 후보 틀의 방향이 실행마다 달라짐
        #   (시험대 밑면·뚜껑이 로봇 쪽: 같은 놓임인데 손목이 [0, 90, 0] / [30, 60, 33] / [102, 106, -79] 로 나옴) -> 수평 보조축으로 고정
        #   (i0·i2 = 옆에서 수평으로, i1·i3 = 위·아래에서 수직으로). [이전] 1e-3 (정확히 나란할 때만)
        if np.linalg.norm(x_o) < math.sin(math.radians(20.0)):       # 축이 차 안쪽 방향과 나란함 -> 수평 보조축
            x_o = np.cross(z_o, [0.0, 0.0, 1.0]) if abs(z_o[2]) < 0.9 else np.array([1.0, 0, 0])
        x_o = x_o / np.linalg.norm(x_o)
        y_o = np.cross(z_o, x_o)
        Ro = np.c_[x_o, y_o, z_o]                                    # 물체 좌표 -> 월드
        X, Y, Z = 2 * r, 2 * r, L                                    # 원본: CYLINDER x = y = 2*RADIUS, z = HEIGHT
        Rq = Ro.copy()
        for i in range(4):                                           # 원본 plan(): i < 2 만 수직(위) 잡기
            for g in _grasp_series(X, Y, Z, use_vertical=(i < 2)):
                pitch, xo, zo, q, name = g
                p_w = c + Rq @ np.array([xo, 0.0, zo])
                R_w = Rq @ _rot_y(pitch)
                out.append((p_w, R_w, q, "%s z%+d i%d" % (name, int(zsgn), i)))
            Rq = Rq @ _rz(-1.57)                                     # 원본: q * quaternionFromEuler(-1.57, 0, 0) -> 물체 z 둘레
            X, Y = Y, X
    return out


def _grasp_series(depth, width, height, use_vertical=True):
    """원본 createGraspSeries: (pitch, x_offset, z_offset, quality, 이름) 들. 폭이 최대 벌림의 90% 이상이면 없음."""
    R = SHAPE_GRASP_PRM
    if width >= R["max_opening"] * 0.9:
        return []
    fd = R["finger_depth"]
    x, z = depth / 2.0, height / 2.0
    if x > fd:
        x = fd - x                                                   # 원본 그대로 (음수 = 가까운 면에서 fd 만큼 들어간 곳)
    if z > fd:
        z = fd - z
    # [수정 2026-12-03 사용자 승인] 원본의 x·z 는 '손끝'이 가는 곳 (얇은 물체는 손끝이 먼 쪽 면까지). 우리 잡는 점은 '패드 가운데' 라서
    #   그대로 쓰면 패드가 물체 가운데를 지나 먼 쪽 면에 놓임. 게다가 반지름 측정값이 finger_depth(0.033) 보다 조금 작으면 +반지름(먼 쪽 면),
    #   조금 크면 약 0(가운데) 으로 잡는 점이 뒤집힘 (12-03 시험대: 폭 62.5 mm 로 재져 잡는 점이 가운데보다 33 mm 뒤. 위에서 잡으면 받침면 높이).
    #   -> 패드 가운데는 물체 가운데를 넘지 않게 한다 (모든 후보·모든 자세에 같은 변환). [이전] 이 줄 없음
    x, z = min(x, 0.0), min(z, 0.0)
    g = []
    xd = x + R.get("depth_extra", 0.0)                               # [사용자 2026-12-03] 몸통 가로질러 잡기는 더 깊게 (패드 가운데가 물체 가운데를 지나서)
    step = 0.0
    z_end = z if R.get("end_frac") is None else -(0.5 - R["end_frac"]) * height   # 끝 잡기의 패드 자리 (끝에서 end_frac x 길이)
    while step < depth / 2.0:                                        # 위(축 방향) 잡기
        # [2026-12-03 사용자] 끝 잡기(축 방향으로 들어가 끝을 잡음)는 후보 중 가장 낮은 점수. 원본 1.0 / 0.7 (가장 높음) -> q_end / q_end_angled
        #   (12-03 시험대: 누운 캔의 끝만 잡고 손목을 되돌리다 놓침). 물체 자세와 무관하게 같은 값.
        if use_vertical:
            g.append((1.57, step, -z_end, R["q_end"] - 0.1 * step, "top"))
        g.append((1.07, step, -z + 0.01, R["q_end_angled"] - 0.1 * step, "top_angled"))
        if step > 0.05:
            if use_vertical:
                g.append((1.57, -step, -z_end, R["q_end"] - 0.1 * step, "top"))
            g.append((1.07, -step, -z + 0.01, R["q_end_angled"] - 0.1 * step, "top_angled"))
        step += R["step"]
    if R.get("side_frac") is not None:
        # [2026-12-03 사용자] 몸통 가로질러 잡기의 길이 방향 자리 = 끝에서 길이의 side_frac 들어간 곳 (끝부분). 가운데(원본 step 0) 는 없앰.
        #   점수는 가운데 잡기가 갖던 값 그대로 (0.8 / 0.6). 물체 +z 쪽 끝 하나 (누운 물체는 shape_grasps 가 z 를 뒤집어 반대쪽 끝도 만듦).
        #   어느 끝을 고르는지는 grasp_search_shape 가 '잰 점이 그 자리에 얼마나 찍혔나' (pts_w) 로 가름.
        z_side = (0.5 - R["side_frac"]) * height
        g.append((0.0, xd, z_side, 0.8, "side"))
        g.append((0.5, xd - 0.01, z_side, 0.6, "side_up"))
        if R.get("side_mid", False):                                 # [사용자 2026-12-03] 점 분포가 애매하면 가운데(50%) 를 잡게: 가운데 후보도 같은 점수로
            g.append((0.0, xd, 0.0, 0.8, "side_mid"))
            g.append((0.5, xd - 0.01, 0.0, 0.6, "side_up_mid"))
    else:
        step = 0.0
        while step < height / 2.0:                                   # 옆 잡기 (원본)
            g.append((0.0, xd, step, 0.8 - 0.1 * step, "side"))
            g.append((0.5, xd - 0.01, step, 0.6 - 0.1 * step, "side_up"))
            if step > 0.05:
                g.append((0.0, xd, -step, 0.8 - 0.1 * step, "side"))
                g.append((0.5, xd - 0.01, -step, 0.6 - 0.1 * step, "side_up"))
            step += R["step"]
    g.append((1.57 / 2.0, x - 0.005, -z + 0.005, 0.25, "corner"))
    if R.get("use_end", False) == "down":
        # [2026-12-03 사용자] 끝 잡기는 축 방향으로 곧게 들어가는 top 만 남김 (위에서 내려오는지는 grasp_search_shape 가 손가락 방향으로 거름)
        g = [t for t in g if t[4] in ("side", "side_up", "side_mid", "side_up_mid", "top")]
    elif not R.get("use_end", False):
        # [2026-12-03 사용자] 끝 지점 잡기는 아예 고르지 않음: 축 방향으로 들어가 끝을 잡는 top / top_angled, 끝 모서리를 잡는 corner 를 후보에서 뺌.
        #   남는 후보 = 축에 직각으로 들어가 몸통을 가로질러 잡는 side / side_up. 이것이 안 되면 '집기 불가'.
        #   (12-03 시험대: 끝만 잡으면 손목을 되돌릴 때 빠짐. [직전] 점수만 낮춤 q_end 0.20 / q_end_angled 0.15 -> 다른 후보가 실패하면 3순위로 다시 뽑힘)
        g = [t for t in g if t[4] in ("side", "side_up", "side_mid", "side_up_mid")]
    return g


def wrist_from_frame(x_b, c_b, near=None):
    """베이스 좌표 손가락 방향 x_b, 닫는 방향 c_b -> 손목 (yaw, pitch, roll) (wrist_rot = Rz Ry Rx). wrist_for_axis 와 같은 풀이.
    [사용자 승인 2026-12-03] 같은 손 자세를 만드는 풀이는 두 가지: (yaw, pitch) 와 (yaw + 180°, 180° - pitch) (각각 roll 다시 풂).
      손가락이 거의 수직이면 yaw 가 손가락 방향의 작은 수평 성분으로 정해져, 축이 몇 도만 달라도 yaw 가 한계 밖(-65° 아래)으로 뒤집힘
      (12-03 시험대 대각선 -45°: 위에서 잡는 후보 yaw -94°~-164° 로 전부 탈락. +45° 에서는 같은 후보가 yaw 94° 로 성공).
      -> 두 풀이 중 관절 범위(WRIST_LIMITS yaw·pitch, ROLL_LIM) 안인 것. 둘 다 되면 원래 풀이(pitch <= 90°). 모든 자세에 같은 규칙.
      [이전] 첫 풀이 하나만 (yaw 는 -180~180°)."""
    p0 = math.asin(float(np.clip(-x_b[2], -1.0, 1.0)))
    y0 = 0.0 if math.cos(p0) < 1e-3 else math.atan2(float(x_b[1]), float(x_b[0]))
    W = globals().get("WRIST_LIMITS") or {}
    y_lo, y_hi = W.get("yaw_lo", -math.pi), W.get("yaw_hi", math.pi)
    p_lo, p_hi = W.get("pitch_up", -math.pi / 2), W.get("pitch_dn_hi_lift", math.pi / 2)
    # [2026-12-03] 손가락이 수직에서 vert_tol 안이면 먼저: yaw 는 자유 -> roll 이 0 에 가장 가까운 조합 (범위 안).
    #   근거 (12-03 시험대 +45°): 아래 두 풀이 중 첫째가 roll -115° 로 뽑혀, 들고 나서 손목을 수평으로 되돌릴 때 두 손가락이 위아래로 놓여 캔이 빠짐.
    #   -45° 성공 때는 roll -3° (손가락이 좌우로 나란히 -> 캔이 그 사이에 매달림). 손가락 방향 오차 = 수직과의 각 (vert_tol 이하).
    vt = math.radians(SHAPE_GRASP_PRM.get("vert_tol_deg", 8.0)) if "SHAPE_GRASP_PRM" in globals() else math.radians(8.0)
    if math.cos(p0) < math.sin(vt) and x_b[2] < 0:
        ch = np.array([float(c_b[0]), float(c_b[1])])
        if np.linalg.norm(ch) > 1e-6:
            phi = math.atan2(ch[1], ch[0])
            # pitch 90° 에서 닫는 방향의 수평 각 = yaw + 90° - roll (평행 집게라 180° 차이는 같음) -> roll 0 이 되는 yaw = phi ± 90°
            best = None
            for y in (phi - math.pi / 2, phi + math.pi / 2):
                y = wrap(y)
                for yy in (y, y + 2 * math.pi, y - 2 * math.pi):
                    if y_lo <= yy <= y_hi:
                        # near (계획 때의 손목 yaw) 가 있으면 그쪽에 가까운 풀이, 없으면 범위 가운데(90°) 에 가까운 쪽.
                        #   [버그 수정 2026-12-03] 닫는 선이 좌우(phi = ±90°) 이면 yaw 0° 와 180° 가 90° 에서 같은 거리라 잡음으로 갈림
                        #   (시험대 뚜껑이 로봇 쪽: 계획 yaw 0.8° 인데 맞추기 때 179.6° 로 풀려 손이 반대로 돌고 패드가 0.18 m 어긋남)
                        key = abs(yy - (math.pi / 2 if near is None else float(near)))
                        if best is None or key < best[0]:
                            best = (key, (float(yy), math.pi / 2, 0.0))
            if best is not None:
                return best[1]
    sols = []
    for y, p in ((y0, p0), (y0 + math.pi, math.pi - p0)):
        y = wrap(y)
        if y < y_lo:
            y += 2 * math.pi
        elif y > y_hi:
            y -= 2 * math.pi
        M = _rz(y) @ _ry(p)
        cp = M.T @ c_b
        r0 = math.atan2(float(cp[2]), float(cp[1]))
        cands = [wrap(r0), wrap(r0 + math.pi)]                       # 평행 집게: 닫는 방향 +/- 같음
        cands = [r if ROLL_LIM[0] <= r <= ROLL_LIM[1] else (r - 2 * math.pi if ROLL_LIM[0] <= r - 2 * math.pi <= ROLL_LIM[1] else None)
                 for r in cands]
        cands = [r for r in cands if r is not None]
        r = min(cands, key=abs) if cands else wrap(r0)
        ok = bool(cands) and y_lo <= y <= y_hi and p_lo <= p <= p_hi
        sols.append((ok, (float(y), float(p), float(r))))
    for ok, w in sols:
        if ok:
            return w
    # 둘 다 범위 밖이고 손가락이 수직에서 vert_tol 안: 수직으로 본다 (손가락이 곧게 아래면 yaw 는 아무 값, roll 이 닫는 방향을 맞춤).
    #   닫는 방향의 수평 각 phi = yaw + 90° - roll -> roll 0 이 되는 yaw (180° 차이 둘) 중 범위 안, 90° 에 가까운 것. 손가락 방향 오차 = 수직과의 각 (vert_tol 이하).
    #   12-03: 두 풀이가 yaw -94~-164° / 196~266° 로 둘 다 범위(-65~190°) 밖 (대각선 -45° 캔, 손가락 수직에서 약 2.5°).
    return sols[0][1]


# ----------------------------------------------------------------------------------------------
# [사용자 2026-12-04 B안] 차 문틀 창 + 민코프스키 차 윤곽 이중 확인 (집기 계획 점수·거르기)
#   격자 여유(라이다 점 칸)는 무엇이 문틀인지 모름 + 위에서 본 2D 라 팔이 문턱 위·지붕 틀 아래로 지나는지 모름.
#   1) 문틀 창: 차 옆면 띠의 3D 점을 옆에서 본 (along s, 높이 z) 평면에 투영 -> 문턱·지붕 틀·양쪽 기둥 = 창 사각형.
#      팔·손 사슬이 옆면을 지나는 점에서 창 네 변까지 거리 - 그 부분 반경 (= 옆 평면에서 창을 반경만큼 줄인 민코프스키 차).
#   2) 민코프스키: 차 모델(몸체 사각형 + 열린 문 판, vehicle_perception) 원래 다각형까지 거리 - 베이스 반경 (= 원판으로 부풀린 다각형 밖).
#   둘 다 기준 미달이면 버림, 넘으면 여유(cap 까지)를 점수에 더함 -> 문 가운데로 곧게 지나는 후보가 이김.
#   값은 [선정] (시험으로 확인 후 조정).
# ----------------------------------------------------------------------------------------------
WIN_PRM = dict(
    use=False,
    band_in=0.10,      # [선정] 옆면 기준 차 안쪽으로 이 깊이까지의 점만 문틀로 봄 [m] (시트 앞끝(옆면 안 15 cm) 은 빼려고)
    band_out=0.05,     # [선정] 옆면 바깥쪽 띠 [m]
    z_seed=0.90,       # [선정] 창 안쪽으로 보는 높이 [m] (시트 0.58 과 지붕 틀 1.36 사이)
    s_half=0.15,       # [선정] 문턱·지붕 틀 높이를 잴 때 창 가운데 ± 이 폭의 점만 [m]
    edge_pad=0.30,     # [선정] 기둥을 찾는 범위 = 열린 폭/2 + 이 값 [m]
    arm_r=0.05,        # 팔 몸통 반경 [m] (ARM_Z 띠 0.04~0.14 의 절반)
    m_win=0.02,        # [선정] 창 여유 최소 [m]
    w_win=0.5,         # [선정] 창 여유 점수 무게 (격자 여유 항의 절반)
    w_poly=0.5,        # [선정] 민코프스키 베이스 여유 점수 무게
    cap=0.10,          # 점수에 넣는 여유 상한 [m] (격자 여유 항과 같게)
)
CAR_CTX = dict(window=None, polys=None)   # 문 앞에서 set_car_ctx 로 채움. None 이면 이 확인 없이 이전과 같음


def door_window(P, o, n_out, width, prm=None):
    """차 옆면 띠의 3D 점 -> 문틀 창. o: 열린 곳 가운데 (월드 xy, 옆면 위), n_out: 옆면 바깥 법선 (xy), width: 열린 폭.
    반환 dict(o, n, s, sill, top, s_lo, s_hi, n_pts) (s 는 o 기준 옆면 방향 좌표)."""
    W = prm or WIN_PRM
    o = np.asarray(o, float)[:2]
    n = np.asarray(n_out, float)[:2]; n = n / max(float(np.linalg.norm(n)), 1e-9)
    s_ax = np.array([-n[1], n[0]])
    P = np.asarray(P, float).reshape(-1, 3)
    d = (P[:, :2] - o) @ n
    s = (P[:, :2] - o) @ s_ax
    k = (d > -W["band_in"]) & (d < W["band_out"]) & (np.abs(s) < width / 2 + W["edge_pad"])
    s, z = s[k], P[k, 2]
    mid = np.abs(s) < W["s_half"]
    lo = z[mid & (z < W["z_seed"])]
    hi = z[mid & (z > W["z_seed"])]
    sill = float(lo.max()) if len(lo) else 0.0
    top = float(hi.min()) if len(hi) else 3.0
    side = (z > sill + 0.05) & (z < top - 0.05)
    sl = s[side & (s < -W["s_half"])]
    sh = s[side & (s > W["s_half"])]
    s_lo = float(sl.max()) if len(sl) else -width / 2
    s_hi = float(sh.min()) if len(sh) else width / 2
    return dict(o=o, n=n, s=s_ax, sill=sill, top=top, s_lo=s_lo, s_hi=s_hi, n_pts=int(k.sum()))


def window_margin(win, chain):
    """팔·손 사슬 [(점3, 반경), ...] 이 옆면(창 평면)을 지나는 곳마다 창 네 변까지 거리 - 반경 의 최소. 안 지나면 99."""
    best = 99.0
    for (a, ra), (b, rb) in zip(chain[:-1], chain[1:]):
        da = float((a[:2] - win["o"]) @ win["n"]); db = float((b[:2] - win["o"]) @ win["n"])
        if (da > 0) == (db > 0):
            continue
        t = da / (da - db)
        p = a + t * (b - a)
        r = ra + t * (rb - ra)
        sp = float((p[:2] - win["o"]) @ win["s"])
        m = min(sp - win["s_lo"], win["s_hi"] - sp, float(p[2]) - win["sill"], win["top"] - float(p[2])) - r
        best = min(best, m)
    return best


def poly_clear(polys, p):
    """원래 다각형들(월드 xy, 볼록)까지 최소 거리 (안이면 음수: 가장 가까운 변까지 거리의 -). 다각형은 미리 만든 것을 씀."""
    best = 99.0
    p = np.asarray(p, float)[:2]
    for q in polys:
        e = np.roll(q, -1, axis=0) - q
        t = np.clip(((p - q) * e).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0.0, 1.0)
        dist = float(np.min(np.linalg.norm(q + t[:, None] * e - p, axis=1)))
        cr = e[:, 0] * (p[1] - q[:, 1]) - e[:, 1] * (p[0] - q[:, 0])
        inside = bool(np.all(cr >= 0) or np.all(cr <= 0))
        best = min(best, -dist if inside else dist)
    return best


def set_car_ctx(window=None, polys=None, frame=None, split=None):
    """문 앞에서: 창(door_window), 차 윤곽 다각형(월드 xy 목록), 차체 문틀 윤곽(door_outline), 문틀/안쪽 구분(door_split). 문을 떠나면 set_car_ctx() 로 비움."""
    CAR_CTX["split"] = split                                         # [통합 2026-12-04]
    CAR_CTX["window"] = window
    CAR_CTX["polys"] = [np.asarray(q, float) for q in polys] if polys else None
    CAR_CTX["frame"] = frame


# [사용자 2026-12-04] 차체 문틀 윤곽: 문이 닫히면 들어가 앉는 차체 쪽 구멍의 테두리 (문턱·지붕 쪽 틀·앞뒤 기둥) 만 3D 점에서 따서
#   장애물처럼 8 cm 부풀림 (팔 몸통·손목 캡슐 ~ 윤곽 점 거리 >= 반경 + 8 cm). 걸리는 후보는 가장 앞에서 빼서 뒤의 계산을 안 함.
#   12-04 뒷문 라이다 실측: 문턱 z 0.30 (x 0.7~0.8), 지붕 쪽 틀 z 1.35~1.40 (x 1.0), 기둥 - 한 평면이 아니라서 사각 창(door_window)으로는 못 잼
#   -> 옆에서 본 (s, z) 칸에서 열린 곳 가운데부터 빈 칸을 채워 나가고(구멍), 구멍에 맞닿은 칸의 점(3D 그대로)을 윤곽으로.
FRAME_PRM = dict(
    use=False,
    cell=0.05,         # [선정] (s, z) 칸 크기 [m]
    out=0.45,          # [선정] 옆면 바깥으로 이 거리까지의 점 (열린 문 판의 경첩 쪽 포함) [m]
    depth=0.55,        # [선정] 옆면 안쪽으로 이 깊이까지의 점 (지붕 쪽 틀은 문턱보다 약 0.25 m 안쪽) [m]
    edge_pad=0.45,     # [선정] 열린 폭/2 + 이 값까지 [m]
    z_lo=0.06,         # 바닥 점 제외 [m]
    z_hi=1.90,
    z_seed=0.90,       # [선정] 구멍을 채우기 시작하는 높이 [m]
    inflate=0.08,      # [사용자 2026-12-04] 부풀림 [m] (베이스 여유 m_base 와 같게)
    w=0.5,             # [선정] 윤곽 여유 점수 무게
    cap=0.10,
)


def door_outline(P, o, n_out, width, prm=None):
    """3D 점 -> 차체 문틀 윤곽 점. o: 열린 곳 가운데 (월드 xy), n_out: 옆면 바깥 법선, width: 열린 폭.
    반환 dict(F (N,3) 윤곽 점, n_pts, hole 칸 수, sill / top / s_lo / s_hi (가운데 줄·씨앗 높이 줄에서 구멍의 끝: 기록용))."""
    W = prm or FRAME_PRM
    o = np.asarray(o, float)[:2]
    n = np.asarray(n_out, float)[:2]; n = n / max(float(np.linalg.norm(n)), 1e-9)
    s_ax = np.array([-n[1], n[0]])
    P = np.asarray(P, float).reshape(-1, 3)
    d = (P[:, :2] - o) @ n
    s = (P[:, :2] - o) @ s_ax
    half = width / 2 + W["edge_pad"]
    k = (d > -W["depth"]) & (d < W["out"]) & (np.abs(s) < half) & (P[:, 2] > W["z_lo"]) & (P[:, 2] < W["z_hi"])
    Q, s = P[k], s[k]
    c = W["cell"]
    ns_, nz_ = int(math.ceil(2 * half / c)), int(math.ceil((W["z_hi"] - W["z_lo"]) / c))
    out = dict(F=np.zeros((0, 3)), n_pts=int(len(Q)), hole=0, sill=None, top=None, s_lo=None, s_hi=None)
    if len(Q) < 20:
        return out
    js = np.clip(((s + half) / c).astype(int), 0, ns_ - 1)
    jz = np.clip(((Q[:, 2] - W["z_lo"]) / c).astype(int), 0, nz_ - 1)
    occ = np.zeros((nz_, ns_), bool)
    occ[jz, js] = True
    z0, s0 = int((W["z_seed"] - W["z_lo"]) / c), ns_ // 2
    if occ[z0, s0]:                                                 # 씨앗 칸이 차 있으면 가까운 빈 칸
        free = np.argwhere(~occ)
        if not len(free):
            return out
        z0, s0 = free[np.argmin(np.abs(free[:, 0] - z0) + np.abs(free[:, 1] - s0))]
    hole = np.zeros_like(occ)
    stack = [(int(z0), int(s0))]
    hole[z0, s0] = True
    while stack:
        a, b = stack.pop()
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a2, b2 = a + da, b + db
            if 0 <= a2 < nz_ and 0 <= b2 < ns_ and not occ[a2, b2] and not hole[a2, b2]:
                hole[a2, b2] = True
                stack.append((a2, b2))
    near = np.zeros_like(occ)                                        # 구멍에 맞닿은 (8방향) 칸
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            sh = np.zeros_like(hole)
            sh[max(0, da):nz_ + min(0, da), max(0, db):ns_ + min(0, db)] = hole[max(0, -da):nz_ + min(0, -da), max(0, -db):ns_ + min(0, -db)]
            near |= sh
    ring = occ & near
    col, row = hole[:, int(s0)], hole[int(z0), :]
    zc, sc = np.where(col)[0], np.where(row)[0]
    out.update(F=Q[ring[jz, js]], hole=int(hole.sum()),
               sill=float(W["z_lo"] + zc.min() * c), top=float(W["z_lo"] + (zc.max() + 1) * c),
               s_lo=float(sc.min() * c - half), s_hi=float((sc.max() + 1) * c - half))
    return out


def frame_clear(F, chain):
    """윤곽 점 F (N,3) 와 팔 사슬 캡슐 [(점, 반경), ...] 사이 최소 거리 (반경 뺀 값). 점이 없으면 99."""
    if F is None or len(F) == 0:
        return 99.0
    best = 99.0
    for (a, ra), (b, rb) in zip(chain[:-1], chain[1:]):
        ab = b - a
        t = np.clip(((F - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        dd = np.linalg.norm(F - (a + t[:, None] * ab), axis=1) - (ra + t * (rb - ra))
        best = min(best, float(dd.min()))
    return best


def arm_chain(base, yaw, kin, x_pad, pad_y, z, off, p_w, R_w, grip_half):
    """집기 자세의 팔·손 사슬 (월드 3D 점, 반경): 기둥 -> 손목 축 (팔 높이) -> 손목 축 -> 패드 -> 손끝."""
    Rm = rot2(yaw)
    b = np.asarray(base, float)[:2]
    z0 = z - off[2]                                                  # 손목 0 일 때 패드 높이
    za = z0 + 0.5 * (ARM_Z[0] + ARM_Z[1])                            # 팔 몸통 가운데 높이
    xw = x_pad - off[0] - kin["grip_len"]                            # 손목 pitch 축 (베이스 x)
    w2 = b + Rm @ np.array([xw, kin["PAD_Y"]])
    m2 = b + Rm @ np.array([kin["r_base"], kin["PAD_Y"]])
    p = np.asarray(p_w, float)
    f = np.asarray(R_w, float)[:, 0]
    hr = max(grip_half, WIN_PRM["arm_r"])
    return [(np.r_[m2, za], WIN_PRM["arm_r"]), (np.r_[w2, za], WIN_PRM["arm_r"]), (np.r_[w2, z0], hr),
            (p, hr), (p + GRIP_LEN[1] * f, hr)]

def grasp_search(item, grid, kin, into_yaw, yaw_span_deg=35, yaw_step_deg=5, ext_step=0.02,
                 m_base=0.08, m_arm=0.03, grasp_frac=0.6, pre_gap=0.07, finger_half_h=0.03, discs=(),
                 grip_half=GRIP_HALF_W, avoid=(), avoid_names=()):
    """grip_half: 손가락을 벌린 바깥 반폭. 물품에 맞춰 덜 벌리면 좁은 문틀도 지나간다.
    avoid: 이전 시도에서 가지 못한 베이스 위치들 (그 근처 자세는 고르지 않음).
    avoid_names: [2026-12-03 사용자] 이 물품에서 이미 실패한 잡는 방식 이름들 (Fetch 후보판에서만; 다시 고르지 않음)."""
    """물품을 옆에서 집을 베이스 자세(x, y, yaw)와 팔 길이를 고른다.
    kin: PAD_X0, PAD_Y, PAD_DZ, base_z, r_base, ext_min, ext_max (모두 실행 중 측정값)
    into_yaw: 차 안쪽을 보는 방향(옆면 법선 반대). 이 방향 기준 ±yaw_span 을 살펴본다.
    조건: 베이스-장애물 >= r_base + m_base, 팔/손가락-장애물 >= m_arm. 여유가 가장 큰 자세를 고른다."""
    if SHAPE_GRASP_PRM.get("use", True) and "pad_off" in kin:       # [2026-12-03 사용자] Fetch ShapeGraspPlanner 후보 (아래 [이전] 은 SHAPE_GRASP_PRM["use"]=False)
        # [2026-12-04] 경사 자세는 straight_ok + 점수(tilt_tier)로 한 번에 다룸. [직전 같은 날] 곧은 자세가 없을 때만 두 번째 탐색 (55~67°)
        return grasp_search_shape(item, grid, kin, into_yaw, yaw_span_deg, yaw_step_deg, ext_step, m_base, m_arm, pre_gap, discs, grip_half, avoid, avoid_names)
    cx, cy = item["center"]
    h = item["z_top"] - item["z_bot"]
    z = item["z_bot"] + float(np.clip(grasp_frac * h, finger_half_h + 0.01, h - finger_half_h - 0.01))
    if item.get("com_h") is not None:                  # [복사본] 무게중심 높이에서 잡기 (시험대: 기울기 줄임)
        z = item["z_bot"] + float(item["com_h"])
    # [2026-12-03 사용자] 기운·누운 물체: 같은 탐색에서 손목 자세만 축에서 정한다 (서 있으면 (0, 0, 0) -> 아래 계산이 이전과 같음).
    #   잡는 점 = 축 가운데 (item["zc"]), 패드 위치 = 손목 0 패드 + kin["pad_off"](손목) (실행 중 FK), 손목 허용 범위 kin["wrist_ok"].
    tilted = item.get("axis3") is not None and "pad_off" in kin and \
        math.acos(min(1.0, abs(float(np.asarray(item["axis3"], float)[2])))) >= math.radians(kin.get("tilt_min_deg", 15.0))
    if tilted:
        z = float(item["zc"])
    lift = z - kin["base_z"] - kin["PAD_DZ"]
    r = max(item["radius"], 0.02)
    best, tried = None, []
    region = []                                        # [수정 2026-12-03 사용자] 통과한 자세 전부 (잡을 수 있는 영역). [이전] 1등만 남기고 버림
    # [2026-12-03 사용자, B 방식] 기운 물품: 물품 둘레 점만 써서 검사 (빠르게), 손 접근각 phi 를 여러 개 놓고 실제 점으로 고름
    P_loc = grid.pts3
    if tilted and len(P_loc):
        P_loc = P_loc[np.hypot(P_loc[:, 0] - cx, P_loc[:, 1] - cy) < TILT_PRM["near_r"]]
    phis = [math.radians(d) for d in TILT_PRM["phis_deg"]] if tilted else [0.0]
    for dyaw, phi in [(dy, ph) for dy in np.arange(-yaw_span_deg, yaw_span_deg + 1e-6, yaw_step_deg) for ph in phis]:
        yaw = wrap(into_yaw + math.radians(dyaw))
        Rm = rot2(yaw)
        wrist, off, R_t = (0.0, 0.0, 0.0), np.zeros(3), None
        if tilted:
            wrist = wrist_for_axis(item["axis3"], yaw, phi=phi)
            off = np.asarray(kin["pad_off"](wrist), float)            # 베이스 좌표 (dx, dy, dz)
            R_t = wrist_rot(wrist)
            if R_t[0, 0] < TILT_PRM["x_back_min"]:                    # 손가락이 로봇 쪽을 향함 (손목 yaw 180°): 팔이 물품 위를 넘어가 되돌아 잡는 자세
                tried.append((dyaw, 0.0, 0.0, 0.0, 0.0, "손이 로봇 쪽을 향함 (phi %.0f°)" % math.degrees(phi)))
                continue
        lift = z - kin["base_z"] - kin["PAD_DZ"] - off[2]
        for ext in np.arange(kin["ext_min"], kin["ext_max"] + 1e-6, ext_step):
            x_pad = kin["PAD_X0"] + ext + off[0]
            pad_y = kin["PAD_Y"] + off[1]
            base = np.array([cx, cy]) - Rm @ np.array([x_pad, pad_y])
            if not grid.inside(base):
                continue
            if tilted and "wrist_ok" in kin:
                ok_w, why_w, _ = kin["wrist_ok"](lift, ext, *wrist)
                if not ok_w:
                    tried.append((dyaw, round(ext, 3), 0.0, 0.0, 0.0, "손목 한계: %s" % why_w))
                    continue
            c_base = min(base_clear(grid, base, kin, discs, th=yaw), carriage_clear(grid, base, kin, lift, yaw))   # [통합] 실제 점 거리 ([이전] grid.clearance_with(base, discs) - kin["r_base"])
            if c_base < m_base:
                if tilted:                                             # [2026-12-03] 기운 물품: 왜 빠졌는지 남김 (서 있는 물품은 이전과 같게 기록 안 함)
                    tried.append((dyaw, round(ext, 3), round(c_base, 3), 0.0, 0.0, "베이스 여유 (phi %.0f°)" % math.degrees(phi)))
                continue
            if tilted:
                c_arm, c_grip = arm_clearance_pose(P_loc, base, yaw, (x_pad, pad_y, z), R_t, kin["grip_len"], kin["r_base"],
                                                   kin["PAD_Y"], item, grip_half=grip_half, support_z=item["z_bot"])
            else:
                c_arm, c_grip = arm_clearance(grid.pts3, base, yaw, z, kin["r_base"], x_pad, kin["PAD_Y"], item,
                                              grip_half=grip_half)
            c = min(c_base - m_base, c_arm - m_arm, c_grip - m_arm)
            tried.append((dyaw, round(ext, 3), round(c_base, 3), round(c_arm, 3), round(c_grip, 3)))
            if c < 0:
                continue
            if tilted:
                why_t = tilt_path_check(P_loc, item, base, yaw, (x_pad, pad_y, z), R_t, kin, grip_half)
                if why_t:
                    tried[-1] = tried[-1] + (why_t,)
                    continue
            # 진입 직선: 손은 접고 손목 0 으로 들어온다 -> 그 리프트에서 손목 0 패드 높이 (z - dz) 로 검사
            pre = approach_line(grid, base, yaw, z - off[2], kin, item, m_base, m_arm, discs,
                                travel_z=kin.get("travel_pad_z"), grip_half=grip_half)
            if pre is None:
                tried[-1] = tried[-1] + ("no_approach",)
                continue
            if any(math.hypot(base[0] - bx_, base[1] - by_) < 0.10 for bx_, by_ in avoid):
                continue                                                   # 앞에서 가지 못한 자세 근처는 제외
            score = min(c, 0.10) - 0.002 * abs(dyaw) - 0.10 * abs(ext - 0.47) - 0.0005 * abs(math.degrees(phi))   # 팔을 길게 = 베이스가 차에서 멀리 (진입 여유). phi: 기본 방향 조금 우선
            region.append((float(base[0]), float(base[1]), float(yaw), float(ext), float(score)))
            if best is None or score > best["score"]:
                ext_pre = max(kin["ext_min"], ext - r - pre_gap)
                best = dict(base=(float(base[0]), float(base[1]), float(yaw)), pre_base=(float(pre[0]), float(pre[1]), float(yaw)),
                            lift=float(lift), ext=float(ext),
                            ext_pre=float(ext_pre), z=float(z), score=float(score),
                            clear=dict(base=round(c_base, 3), arm=round(c_arm, 3), grip=round(c_grip, 3)),
                            yaw_off_deg=float(dyaw), wrist=tuple(float(v) for v in wrist), phi=float(phi))   # [2026-12-03] 손목 (yaw, pitch, roll), 축 둘레 접근각
    if best is not None:                               # 영역: (bx, by, yaw, 팔 길이, 점수) 점수 높은 순 + 격자 간격 (팔 길이 m, yaw rad)
        best["region"] = sorted(region, key=lambda t: -t[4])
        best["region_step"] = (float(ext_step), math.radians(yaw_step_deg))
        best["item0"] = (float(cx), float(cy))
    return best, tried


def item_c3(item):
    """물품 가운데 (월드 3D): 기운 물품은 축 가운데, 서 있으면 높이 가운데."""
    c = np.asarray(item["center"], float)[:2]
    if item.get("zc") is not None:
        return np.r_[c, float(item["zc"])]
    return np.r_[c, 0.5 * (float(item["z_bot"]) + float(item["z_top"]))]


SUPPORT_RULE = dict(min_pts=20,        # [선정] 물품 아래 받침면으로 볼 최소 점 수
                    finger_gap=0.005)  # [선정] 손가락 끝(바깥 반폭 기준)이 물품 바닥면보다 이만큼은 위에 있어야 함 [m]


def cap_sign(item):
    """[2026-12-03 사용자: 바닥에서 75~80% = 뚜껑 쪽] 누운·기운 물품의 어느 끝이 뚜껑(좁아지는 쪽)인가: 잰 점의 축 둘레 반지름을 양 끝 2 cm 구간에서 비교.
    반환 +1 (축 axis3 을 위쪽으로 맞춘 방향의 끝) / -1 / None (점이 없거나 차이 4 mm 미만 -> 모름)."""
    Pi = item.get("P")
    if Pi is None or len(Pi) < 100 or item.get("axis3") is None:
        return None
    a = np.asarray(item["axis3"], float); a = a / max(float(np.linalg.norm(a)), 1e-9)
    if a[2] < 0:
        a = -a
    c3 = item_c3(item)
    d = np.asarray(Pi, float).reshape(-1, 3) - c3
    t = d @ a; r = np.linalg.norm(d - np.outer(t, a), axis=1)
    lo, hi = np.percentile(t, [1, 99])
    m_hi, m_lo = t > hi - 0.02, t < lo + 0.02
    if m_hi.sum() < 15 or m_lo.sum() < 15:
        return None
    r_hi, r_lo = float(np.median(r[m_hi])), float(np.median(r[m_lo]))
    item["_cap"] = dict(r_hi=round(r_hi, 4), r_lo=round(r_lo, 4), t=(round(float(lo), 3), round(float(hi), 3)))
    if abs(r_hi - r_lo) < 0.004:
        return None
    return 1 if r_hi < r_lo else -1


def grasp_search_shape(item, grid, kin, into_yaw, yaw_span_deg, yaw_step_deg, ext_step, m_base, m_arm, pre_gap, discs, grip_half, avoid, avoid_names=()):
    """[2026-12-03 사용자] grasp_search 의 Fetch 후보판. 후보(shape_grasps)마다 베이스 방향·팔 길이를 훑어 우리 검사로 거르고,
    점수 = 이전 점수 + 원본 점수 x q_weight. 반환·기록 모양은 grasp_search 와 같음 + grasp (후보 이름, 물품 가운데 기준 잡는 점, 손 자세 월드)."""
    G = SHAPE_GRASP_PRM
    cands = shape_grasps(item, into_yaw)
    c3 = item_c3(item)
    cx, cy = float(c3[0]), float(c3[1])
    P_loc = grid.pts3
    if len(P_loc):
        P_loc = P_loc[np.hypot(P_loc[:, 0] - cx, P_loc[:, 1] - cy) < TILT_PRM["near_r"]]
    it = dict(item)                                                 # 검사용: 축·가운데 높이 채움 (서 있으면 수직 축)
    it.setdefault("axis3", np.array([0.0, 0.0, 1.0]))
    it.setdefault("zc", float(c3[2]))
    it.setdefault("length", float(item["z_top"] - item["z_bot"]))
    r = max(item["radius"], 0.02)
    best, tried, region = None, [], []
    # [2026-12-04 사용자 승인 "A방향 / 시작해", GRASP_COLLISION_DESIGN.md] 새 충돌 판정 (구 모델 + 점 거리, collision_model.py). COLL_PRM["use"] 가 켜지면 값싼 검사(각도·관절·손목 한계)만 여기서 하고,
    #   통과 후보를 모아 아래 _coll_pick 이 점수 순서로 S1~S8 동작을 검사 (3 개 통과하면 멈춤). 꺼져 있으면 이전과 같음.
    _CM = _coll_mod()
    _CU = bool(_CM is not None and _CM.COLL_PRM.get("use"))
    _cc = []
    by_name = {}                                                    # 잡는 방식(후보 이름)마다 가장 좋은 점수 -> plan["alts"] (다음 순위 기록)
    # [2026-12-03 사용자] 후보마다 '잡는 자리에 잰 점이 찍힌 정도': 물품 점 중 축 방향으로 잡는 자리 ±3 cm 안의 비율 / 고르게 찍혔을 때의 비율 (1 에서 자름)
    _cap = cap_sign(it) if (G.get("use_cap") and G.get("side_frac") is not None and item.get("axis3") is not None) else None   # 뚜껑 쪽 끝 (모르면 None -> 양 끝 다 후보, 점 찍힌 정도로 가름)
    cov = {}
    _Pi = item.get("P")
    if _Pi is not None and len(_Pi) >= 30 and G.get("pts_w", 0.0) != 0:
        _ax = np.asarray(it["axis3"], float); _ax = _ax / max(float(np.linalg.norm(_ax)), 1e-9)
        _t = (np.asarray(_Pi, float).reshape(-1, 3) - c3) @ _ax
        # 잡는 자리가 놓인 쪽 절반(물품 가운데 기준)에 찍힌 점의 비율 x 2 (고르게 찍혔으면 1, 그쪽에 다 찍혔으면 2 -> 1 에서 자르지 않고 0~2)
        #   [직전] 잡는 자리 ±3 cm 안의 비율: 40% / 60% 지점은 3.5 cm 떨어져 창이 겹쳐 두 값이 같게 나옴 (12-03 +45°: 부호를 뒤집어도 같은 쪽이 뽑힘)
        _fp = float(np.mean(_t > 0))
        for p_w, R_w, q, name in cands:
            _tc = float((np.asarray(p_w, float) - c3) @ _ax)
            cov[name] = 1.0 if abs(_tc) < 0.005 else 1.0 + 2.0 * ((_fp if _tc > 0 else 1.0 - _fp) - 0.5 - G.get("pts_band", 0.0))
        item["_cov_plus"] = round(_fp, 3)
    # [사용자 승인 2026-12-03] 점 분포가 애매하면 (한쪽 절반 비율이 0.5 ± pts_band 안) 가운데(50%) 만: 40% / 60% 지점 후보를 뺌.
    #   [직전] 점수로만 가름 -> +45° 에서 비율 59 % (애매) 인데 다른 항(팔 길이·여유 0.02) 때문에 한쪽 지점이 뽑힘
    _amb = bool(cov) and bool(G.get("side_mid")) and abs(_fp - 0.5) <= G.get("pts_band", 0.0)
    # [2026-12-03 사용자 승인] 계획의 팔 길이 상한을 정렬(align / align_tilt)이 목표로 삼는 범위와 같게: ext_max - ext_margin.
    #   [이전] ext_max 까지 -> 계획은 통과했는데 다시 잰 값으로 정렬할 때 팔이 한계를 넘는 후보가 1등 (12-03 시험대: 계획 0.51, 정렬 필요 0.53 -> 실패)
    ext_hi = kin["ext_max"] - G.get("ext_margin", 0.04)
    # [2026-12-03 사용자] 물품 아래에 받침면이 있는가 (지도 점으로 확인): 물품 둘레(길이/2 + 반지름 + 3 cm) 안, 바닥면 높이 -3 cm ~ +5 mm 띠의 점 수.
    #   있으면 손가락 끝이 바닥면 아래로 내려가는 후보는 뺀다 (누운 캔을 옆에서 수평으로 들어가 위아래로 닫는 자세: 아래 손가락이 받침면 속).
    #   12-03 시험대: 이 자세(side i0)가 1등으로 뽑혀 손이 시험대 모서리에 막힘 (손끝 오차 210 mm). 손 여유 검사는 받침면 점을 빼고 보므로 못 거름.
    #   Fetch 원본은 후보를 만든 뒤 테이블과의 충돌을 계획 장면에서 거름 - 그에 해당하는 검사.
    #   지도에 그 높이 점이 하나도 없으면 (라이다만 본 경우) 받침면이 있다고 본다 (놓여 있는 물품은 무엇인가 위에 있음).
    _rr = 0.5 * float(it["length"]) + r + 0.03
    _near = grid.pts3[np.hypot(grid.pts3[:, 0] - cx, grid.pts3[:, 1] - cy) < _rr] if len(grid.pts3) else np.zeros((0, 3))
    _band = _near[(_near[:, 2] > item["z_bot"] - 0.03) & (_near[:, 2] < item["z_bot"] + 0.005)] if len(_near) else _near
    _seen = len(_near[_near[:, 2] < item["z_bot"] + 0.005]) if len(_near) else 0
    has_support = len(_band) >= SUPPORT_RULE["min_pts"] or _seen == 0
    _win = CAR_CTX.get("window") if WIN_PRM.get("use") else None     # [사용자 2026-12-04 B안] 문틀 창 / 차 윤곽 (없으면 이전과 같음)
    _polys = CAR_CTX.get("polys") if WIN_PRM.get("use") else None
    _fr = CAR_CTX.get("frame") if FRAME_PRM.get("use") else None    # [사용자 2026-12-04] 차체 문틀 윤곽 점
    _F = _fr["F"] if (_fr and len(_fr.get("F", ()))) else None
    if _F is not None:                                               # 잡는 물품 둘레 점은 윤곽에서 뺌 (물품이 구멍 테두리에 걸쳐 찍힌 경우)
        _F = _F[np.linalg.norm(_F - c3, axis=1) > 0.5 * float(it["length"]) + r + 0.05]
    for dyaw in np.arange(-yaw_span_deg, yaw_span_deg + 1e-6, yaw_step_deg):
        yaw = wrap(into_yaw + math.radians(dyaw))
        Rm = rot2(yaw)
        Rzb = _rz(-yaw)
        for p_w, R_w, q, name in cands:
            if name in avoid_names:                                 # 이 물품에서 이미 실패한 잡는 방식
                continue
            if CLEAR_PRM.get("top_upright_exclude", False) and _is_top_upright(name, item):   # [2026-12-05 사용자] 세운 물품 위에서 잡기 제외
                tried.append((dyaw, 0.0, 0.0, 0.0, 0.0, "세운 물품 위에서 잡기 제외 (%s)" % name)); continue
            # [2026-12-04 사용자 "필요없는 예외처리 다 빼", GRASP_CRITERIA.md] 삭제: 꺼져 있던 한 건 예외 2 개 (P6). 실행되지 않던 코드.
            # [이전] if _amb and name.split()[0] in ("side", "side_up"): tried.append(... "점 분포 애매 -> 가운데만" ...); continue
            # [이전] if _cap is not None and ... != _cap: tried.append(... "뚜껑 반대쪽 끝" ...); continue
            # [2026-12-04 사용자 승인 "A방향 / 시작해", GRASP_COLLISION_DESIGN.md] 새 판정에서는 받침면 점이 있으면(_seen) 손가락 구가 받침면 점과 닿는 것으로 판정 -> 이 규칙은 받침면을 못 봤을 때만.
            #   [이전] if has_support and ... (아래 줄 그대로, _CU 조건만 추가)
            if has_support and not (_CU and _seen > 0) and float(p_w[2]) - abs(float(R_w[2, 1])) * grip_half < item["z_bot"] + SUPPORT_RULE["finger_gap"]:
                tried.append((dyaw, 0.0, 0.0, 0.0, 0.0, "손가락이 받침면 아래 (%s)" % name)); continue
            if G.get("use_end") == "down" and name.split()[0] == "top" and float(R_w[2, 0]) > -math.cos(math.radians(G.get("end_down_deg", 20.0))):
                tried.append((dyaw, 0.0, 0.0, 0.0, 0.0, "끝 잡기는 위에서 내려올 때만 (%s)" % name)); continue
            x_b, c_b = Rzb @ R_w[:, 0], Rzb @ R_w[:, 1]
            wrist = wrist_from_frame(x_b, c_b)
            if not straight_ok(wrist, dyaw):                         # [통합 2026-12-04] 곧은 자세만
                tried.append((dyaw, 0.0, 0.0, 0.0, 0.0, "곧은 자세 아님 (%s)" % name)); continue
            # [사용자 2026-12-03] 손목 roll 을 -180° 돌려 봐서 검출한 물품(look_flip): 집을 때는 +180° 를 더한 roll (= 원래 roll, 0 쪽) 로 잡음.
            #   가중치는 따로 (roll_w_flip). [직전] 집을 때도 roll 을 180° 돌린 자세
            R_t = wrist_rot(wrist)
            if abs(float(R_t[:, 1] @ c_b)) < G["roll_tol"]:
                tried.append((dyaw, 0.0, 0.0, 0.0, 0.0, "손목 roll 한계 (%s)" % name)); continue
            if R_t[0, 0] < TILT_PRM["x_back_min"]:
                tried.append((dyaw, 0.0, 0.0, 0.0, 0.0, "손이 로봇 쪽을 향함 (%s)" % name)); continue
            off = np.asarray(kin["pad_off"](wrist), float)
            z = float(p_w[2])
            lift = z - kin["base_z"] - kin["PAD_DZ"] - off[2]
            if not (0.0 <= lift <= G["lift_max"]):
                tried.append((dyaw, 0.0, 0.0, 0.0, 0.0, "리프트 범위 밖 %.2f (%s)" % (lift, name))); continue
            for ext in np.arange(kin["ext_min"], ext_hi + 1e-6, ext_step):
                x_pad = kin["PAD_X0"] + ext + off[0]
                pad_y = kin["PAD_Y"] + off[1]
                base = np.asarray(p_w[:2], float) - Rm @ np.array([x_pad, pad_y])
                if not grid.inside(base):
                    continue
                # [사용자 2026-12-04] 차체 문틀 윤곽을 8 cm 부풀린 것에 팔 몸통·손목이 걸리면 여기서 뺌 (뒤의 계산 안 함). 손(손가락)은 아래 3D 팔·손 검사로.
                c_frame = frame_clear(_F, arm_chain(base, yaw, kin, x_pad, pad_y, z, off, p_w, R_w, grip_half)[:3]) if _F is not None else 99.0
                if c_frame < FRAME_PRM["inflate"]:
                    tried.append((dyaw, round(ext, 3), round(c_frame, 3), 0.0, 0.0, "문틀 윤곽 (%s)" % name)); continue
                if "wrist_ok" in kin:
                    ok_w, why_w, _ = kin["wrist_ok"](lift, ext, *wrist)
                    if not ok_w:
                        tried.append((dyaw, round(ext, 3), 0.0, 0.0, 0.0, "손목 한계: %s (%s)" % (why_w, name))); continue
                c_base = min(base_clear(grid, base, kin, discs, th=yaw), carriage_clear(grid, base, kin, lift, yaw))   # [통합] 실제 점 거리 ([이전] grid.clearance_with(base, discs) - kin["r_base"])
                if c_base < m_base:
                    # [2026-12-05 로그] 어느 부분이 막았는지 (판정은 그대로). [직전] "베이스 여유 (%s)" % name
                    _w = base_why(grid, base, kin, discs, th=yaw, lift=lift, yaw=yaw)
                    tried.append((dyaw, round(ext, 3), round(c_base, 3), 0.0, 0.0, "베이스 여유: %s (%s, %s)" % (_w["part"], name, why_txt(_w)))); continue
                if _CU:                                              # 새 판정: 값싼 검사 + 베이스(주행기와 같은 base_clear) 통과 후보만 모음 (여유 항 0.10 = 점수 상한)
                    # [2026-12-04 P1·P3] 베이스 검사를 이 앞으로 옮김. [이전] 새 판정이면 베이스 검사 전에 모아 구 모델로만 베이스 판정
                    _cc.append(dict(dyaw=float(dyaw), ext=float(ext), base=np.asarray(base, float), yaw=float(yaw), lift=float(lift), wrist=tuple(float(v) for v in wrist),
                                    z=z, name=name, q=float(q), p_w=p_w, R_w=R_w, sc0=_grasp_score(min(0.10, c_base), dyaw, ext, q, name, wrist, item, cov), c_base=float(c_base)))
                    continue
                # [2026-12-04 사용자 "필요없는 예외처리 다 빼", GRASP_CRITERIA.md] 삭제: B안 차 윤곽 여유 (꺼져 있던 대안, 문틀 윤곽 FRAME 으로 대체).
                # [이전] c_poly = (poly_clear(_polys, base) - kin["r_base"]) if _polys else 99.0; if c_poly < m_base: tried.append(... "차 윤곽 여유" ...)
                c_poly = 99.0
                c_arm, c_grip = arm_clearance_pose(P_loc, base, yaw, (x_pad, pad_y, z), R_t, kin["grip_len"], kin["r_base"],
                                                   kin["PAD_Y"], it, grip_half=grip_half, support_z=item["z_bot"])
                c = min(c_base - m_base, c_arm - m_arm, c_grip - m_arm)
                tried.append((dyaw, round(ext, 3), round(c_base, 3), round(c_arm, 3), round(c_grip, 3)))
                if c < 0:
                    tried[-1] = tried[-1] + ("팔·손 여유 (%s)" % name,); continue
                # [2026-12-04 사용자 "필요없는 예외처리 다 빼", GRASP_CRITERIA.md] 삭제: B안 문틀 창 여유 (꺼져 있던 대안).
                # [이전] c_win = window_margin(_win, arm_chain(...)) if _win else 99.0; if c_win < WIN_PRM["m_win"]: ... "문틀 창 여유" ...
                c_win = 99.0
                why_t = tilt_path_check(P_loc, it, base, yaw, (x_pad, pad_y, z), R_t, kin, grip_half)
                if why_t:
                    tried[-1] = tried[-1] + ("%s (%s)" % (why_t, name),); continue
                pre = approach_line(grid, base, yaw, z - off[2], kin, it, m_base, m_arm, discs,
                                    travel_z=kin.get("travel_pad_z"), grip_half=grip_half)
                if pre is None:
                    tried[-1] = tried[-1] + ("no_approach (%s)" % name,); continue
                if not lift_raise_ok(grid, pre[:2], yaw, kin, lift):
                    tried[-1] = tried[-1] + ("진입점 리프트 불가 (%s)" % name,); continue
                if any(math.hypot(base[0] - bx_, base[1] - by_) < 0.10 for bx_, by_ in avoid):
                    continue
                # [2026-12-03 사용자] 점수는 원래 식 그대로 (상황별 가산·감점 항은 넣지 않음: 다른 방향·각도에서 다시 튜닝해야 하므로).
                #   불가능한 자세는 위의 기하 조건(받침면 아래 손가락)으로, 잡는 점은 _grasp_series 의 좌표 변환으로 다룸
                score = min(c, 0.10) - 0.002 * abs(dyaw) - 0.10 * abs(ext - 0.47) + G["q_weight"] * q + G.get("pts_w", 0.0) * cov.get(name, 0.0) - (G.get("up_pen", 0.0) if name.startswith("side_up") else 0.0)
                # [사용자 2026-12-03] 손목 roll 보정치: 바로 봐서 검출한 물품은 roll 0 에서, 돌려 봐서 검출한 물품(look_flip)은 roll ±180° 에서 벗어난 만큼 감점
                score -= (G.get("roll_w_flip", 0.0) if item.get("look_flip") else G.get("roll_w", 0.0)) * abs(wrap(wrist[2]))
                # [사용자 승인 2026-12-04] 경사 자세(0°·90° 에서 벗어남)는 곧은 자세보다 항상 뒤 + 벗어난 각만큼 감점
                _tdev = tilt_dev_deg(wrist) if CLEAR_PRM.get("use") else 0.0
                if _tdev > 0.0:
                    score -= CLEAR_PRM.get("tilt_tier", 0.0) + CLEAR_PRM.get("tilt_w", 0.0) * _tdev / 45.0
                score -= _top_upright_pen(name, item)                # [2026-12-05] 세운 물품 위에서 잡기는 뒤 순위 (_grasp_score 와 같게)
                # [사용자 2026-12-04 B안] 문틀 창 여유·차 윤곽 여유를 가중치로 (창·윤곽이 없으면 0)
                # [이전, B안 삭제] if _win: score += WIN_PRM["w_win"] * ...; if _polys: score += WIN_PRM["w_poly"] * ...
                if _F is not None:                                   # [사용자 2026-12-04] 문틀 윤곽에서 먼 (구멍 가운데로 지나는) 후보가 이김
                    score += FRAME_PRM["w"] * min(c_frame - FRAME_PRM["inflate"], FRAME_PRM["cap"])
                region.append((float(base[0]), float(base[1]), float(yaw), float(ext), float(score)))
                if score > by_name.get(name, -1e9):
                    by_name[name] = float(score)
                if best is None or score > best["score"]:
                    best = dict(base=(float(base[0]), float(base[1]), float(yaw)), pre_base=(float(pre[0]), float(pre[1]), float(yaw)),
                                lift=float(lift), ext=float(ext), ext_pre=float(max(kin["ext_min"], ext - r - pre_gap)), z=z, score=float(score),
                                clear=dict(base=round(c_base, 3), arm=round(c_arm, 3), grip=round(c_grip, 3),
                                           win=round(c_win, 3), poly=round(c_poly, 3), frame=round(c_frame, 3)),
                                yaw_off_deg=float(dyaw), wrist=tuple(float(v) for v in wrist), phi=0.0, tilt_dev_deg=round(_tdev, 1),
                                grasp=dict(name=name, q=float(q), p_rel=(np.asarray(p_w, float) - c3).tolist(), R_w=np.asarray(R_w, float).tolist()))
    if _CU:                                                          # [2026-12-04 사용자 승인 "A방향 / 시작해", GRASP_COLLISION_DESIGN.md]
        best = _coll_pick(_cc, item, it, c3, r, grid, kin, tried, region, by_name, pre_gap, avoid, _CM, cov, discs, m_base)
    if best is not None:
        best["region"] = sorted(region, key=lambda t: -t[4])
        best["region_step"] = (float(ext_step), math.radians(yaw_step_deg))
        best["item0"] = (cx, cy)
        best["alts"] = [(n_, round(s_, 4)) for n_, s_ in sorted(by_name.items(), key=lambda t: -t[1])][:6]   # 잡는 방식별 순위 (1등 포함)
    return best, tried


def _coll_mod():
    """[2026-12-04] collision_model.py 를 한 번 불러 둠 (모듈 폴더 = SIM/navigation). 없으면 None (이전 판정)."""
    m = globals().get("_COLL_MOD")
    if m is None:
        try:
            import importlib.util, os
            path = os.path.join(globals().get("SIM", ""), "navigation", "collision_model.py")
            spec = importlib.util.spec_from_file_location("collision_model_auto", path)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            globals()["_COLL_MOD"] = m
        except Exception as e:
            globals()["_COLL_ERR"] = str(e)[:200]
            return None
    return m


def _is_top_upright(name, item):
    """[2026-12-05] 세운 물품(축이 수직에서 top_upright_deg 안)을 위에서 잡는 후보인가. 감점과 제외가 같이 씀."""
    if not str(name).startswith("top"):
        return False
    ax = np.asarray(item.get("axis3", (0.0, 0.0, 1.0)), float); n_ = float(np.linalg.norm(ax))   # 축이 없으면 세로 (item_mask 와 같은 약속)
    return not (n_ < 1e-9 or abs(float(ax[2])) / n_ < math.cos(math.radians(CLEAR_PRM.get("top_upright_deg", 15.0))))


def _top_upright_pen(name, item):
    """[2026-12-05] 세운 물품의 위에서 잡기 감점 (CLEAR_PRM top_upright_tier). 두 점수 식이 같이 씀."""
    # [2026-12-05] 판정 부분을 _is_top_upright 로 옮김 (제외와 같이 씀). 결과 같음. [이전] 같은 식을 여기서 직접 계산
    return float(CLEAR_PRM.get("top_upright_tier", 0.0)) if _is_top_upright(name, item) else 0.0


def _grasp_score(c, dyaw, ext, q, name, wrist, item, cov):
    """grasp_search_shape 점수와 같은 식 (여유 항 c 만 바깥에서). [2026-12-04] 새 판정이 같은 식을 쓰도록 떼어 냄."""
    G = SHAPE_GRASP_PRM
    s = min(c, 0.10) - 0.002 * abs(dyaw) - 0.10 * abs(ext - 0.47) + G["q_weight"] * q + G.get("pts_w", 0.0) * cov.get(name, 0.0) - (G.get("up_pen", 0.0) if name.startswith("side_up") else 0.0)
    s -= (G.get("roll_w_flip", 0.0) if item.get("look_flip") else G.get("roll_w", 0.0)) * abs(wrap(wrist[2]))
    _td = tilt_dev_deg(wrist) if CLEAR_PRM.get("use") else 0.0
    if _td > 0.0:
        s -= CLEAR_PRM.get("tilt_tier", 0.0) + CLEAR_PRM.get("tilt_w", 0.0) * _td / 45.0
    s -= _top_upright_pen(name, item)                                # [2026-12-05] 세운 물품 위에서 잡기는 뒤 순위
    return float(s)


def _q_hold(dia):
    """쥐었을 때 손가락 각: 컵 간격 = 지름 (GRIPPER 표). 표가 없으면 0.15."""
    Gp = globals().get("GRIPPER")
    try:
        tab = [t for t in Gp.tab["gap"] if t[0] >= 0.15 - 1e-9]
        qs, gs = np.array([t[0] for t in tab]), np.array([t[1] for t in tab]); o = np.argsort(gs)
        return float(np.interp(float(dia), gs[o], qs[o]))
    except Exception:
        return 0.15


def _coll_pick(cc, item, it, c3, r, grid, kin, tried, region, by_name, pre_gap, avoid, CM, cov, discs=(), m_base=0.06):
    """[2026-12-04 사용자 승인 "A방향"] 값싼 검사를 통과한 후보를 점수 상한 순서로 S1~S8 동작 검사 (collision_model).
    진입 시작점은 방향 pre_phi x 거리 pre_d 중 S1(그 자리에 팔 접고 섬)이 통과하는 가장 가까운 곳. 통과 n_pick 개 + 남은 후보의 점수 상한이
    지금 1 등보다 낮으면 멈춤 (상한이라 더 볼 필요 없음). 반환 best (grasp_search_shape 와 같은 모양) 또는 None."""
    P_ = CM.COLL_PRM
    A_ = globals().get("AUTO") or {}
    cloud = A_.get("door_cloud")
    if cloud is None:                                                # 문 앞 점 모음이 없으면 지도 점으로 (간격 오차가 듬성함을 반영)
        cloud = CM.DoorCloud(np.asarray(c3[:2], float)); cloud.add(grid.pts3)
    # [2026-12-04] 잰 길이 끝에 붙은 점(뚜껑·노즐)까지 물품으로: 빼기와 쥔 캔 판정 모두 늘린 원통. [이전] 잰 원통(c3, length) 그대로
    c3_meas = np.asarray(c3, float)                                 # 잡는 위치 p_rel 은 잰 중심 기준 (실행기와 같게)
    _L_meas = float(it["length"])
    # [2026-12-04] 쥐기 전: 잰 몸통만 뺌 (노즐 = 장애물). 쥔 뒤: 늘린 원통 (held_view). [직전] 모든 단계에서 늘린 원통 -> 손이 노즐을 침
    cloud.set_items([(c3_meas, np.asarray(it["axis3"], float), _L_meas, float(r), float(P_["item_err"]))])
    c3, _L_it = cloud.grow_item(c3_meas, np.asarray(it["axis3"], float), _L_meas, float(r), float(P_["item_err"]))
    it = dict(it, length=_L_it)
    cloud.held_view = cloud.view([(np.asarray(c3, float), np.asarray(it["axis3"], float), float(it["length"]), float(r), float(P_["item_err"]))])
    cloud.full_view = cloud.view([])                                 # [2026-12-04] 진입점까지는 물품 전체가 장애물
    _rob = CM.model()[0]
    _pad = np.asarray(globals().get("PAD_IN_GRASP", np.array([0.010, 0.0, 0.0])), float)

    def _approach(c, bg):                                            # 실행 reach_tilt 와 같은 tilt_approach, FK 만 계획용(collision_model)
        Rw = np.asarray(c["R_w"], float)
        bh = np.array([math.cos(bg[2]), math.sin(bg[2]), 0.0])

        def tool(l_, a_):
            T = _rob.fk(CM.q_of(l_, a_, c["wrist"]), bg, z0)["grasp_center_link"]
            return T[:3, 3] + T[:3, :3] @ _pad
        # [2026-12-05] 진입점 거리: 늘린 원통(뚜껑·노즐 포함) 끝까지 + 7 cm. 정한 값(d0)은 계획에 넣어 실행기가 그대로 씀. [이전] 반지름 + 7 cm
        return tilt_approach(tool, bh, np.asarray(c["p_w"], float), Rw[:, 0], float(r), item=(np.asarray(c3, float), np.asarray(it["axis3"], float), float(it["length"]), float(r)))
    Gp = globals().get("GRIPPER")
    q_open = float(Gp.open_for(2 * r)) if Gp is not None else 0.5
    q_hold = _q_hold(2 * r)
    up = float((globals().get("ARM_PRM") or {}).get("lift_out_min", 0.07))
    try:
        lift_tr = float(globals()["travel_lift"]())
    except Exception:
        lift_tr = 0.09
    z0 = float(A_.get("ground_z", 0.0))
    cc = sorted(cc, key=lambda c: -c["sc0"])
    best, n_ok = None, 0
    import time as _time
    _t0 = _time.time()
    # [2026-12-04 속도 2] 1 단계: 모든 후보에 자세 2 개(S5 쥐는 자세, S6 쥐고 든 자세)만 검사. 이 두 자세는 경로에 들어 있어
    #   경로 여유 <= min(두 자세 여유) -> 그 값으로 낸 점수는 경로 점수의 정확한 상한. 상한 순서로 다시 줄 세우면 판정·1 등은 같고 일찍 멈춤.
    #   [이전] 상한 = 여유 0.10 (점수 상한값) -> 실제 여유 약 1.6 cm 라 상한이 1 등 아래로 안 내려가 21 개 경로를 다 보고 60 s 상한에 걸림 (앞문 세운 캔).
    _cc2 = []
    for c in cc:
        if _time.time() - _t0 > float(P_.get("t_max", 60.0)):
            tried.append((0.0, 0.0, 0.0, 0.0, 0.0, "충돌 검사 시간 초과 %.0f s (후보 %d 중 일부만 봄)" % (_time.time() - _t0, len(cc))))
            break
        base = c["base"]
        if any(math.hypot(base[0] - bx_, base[1] - by_) < 0.10 for bx_, by_ in avoid):
            continue
        bg = (float(base[0]), float(base[1]), c["yaw"])
        q5 = CM.q_of(c["lift"], c["ext"], c["wrist"], q_open)
        held = CM.held_local(q5, bg, c3, it["axis3"], it["length"], r, P_["item_err"], z0)
        _k5 = CM.pose_clearance(cloud, q5, bg, None, z0)
        if _k5["ok"]:
            _k6 = CM.pose_clearance(cloud, CM.q_of(c["lift"] + up, c["ext"], c["wrist"], q_hold), bg, held, z0)
            _k6["stage"] = "S6 들린 자세"
        else:
            _k6 = dict(_k5, stage="S5 팔 뻗기")
        if not _k6["ok"]:
            tried.append((c["dyaw"], round(c["ext"], 3), round(float(_k6["worst"]), 3), 0.0, 0.0, "충돌 %s %s (%s)" % (_k6["stage"], _k6["link"], c["name"])))
            continue
        _cc2.append(dict(c, bg=bg, q5=q5, held=held, sc1=_grasp_score(min(_k5["worst"], _k6["worst"], c["c_base"], 0.10), c["dyaw"], c["ext"], c["q"], c["name"], c["wrist"], item, cov)))
    _cc2.sort(key=lambda c: -c["sc1"])
    for c in _cc2:                                                   # 2 단계: 상한 순서로 경로 전체
        if _time.time() - _t0 > float(P_.get("t_max", 60.0)):            # [2026-12-04] 계획이 멈추지 않게 시간 상한 (첫 시험: 1 시간 넘게 Isaac 이 멈춤)
            tried.append((0.0, 0.0, 0.0, 0.0, 0.0, "충돌 검사 시간 초과 %.0f s (후보 %d 중 일부만 봄)" % (_time.time() - _t0, len(_cc2))))
            break
        if n_ok >= P_["n_pick"] and best is not None and c["sc1"] <= best["score"]:
            break
        base, bg, q5, held = c["base"], c["bg"], c["q5"], c["held"]
        res, pre, why = None, None, None
        _ap = None
        for phi in P_["pre_phi"]:
            u = np.array([math.cos(c["yaw"] + math.radians(phi)), math.sin(c["yaw"] + math.radians(phi))])
            for d in P_["pre_d"]:
                bp = (float(base[0] - u[0] * d), float(base[1] - u[1] * d), c["yaw"])
                # [2026-12-04 P3] 진입점과 직선 진입(S3) 베이스는 주행기와 같은 base_clear 로 (2 cm 간격)
                _nb = max(2, int(math.ceil(d / 0.02)) + 1)
                if min(base_clear(grid, (bp[0] + (base[0] - bp[0]) * t_, bp[1] + (base[1] - bp[1]) * t_), kin, discs, th=c["yaw"]) for t_ in np.linspace(0.0, 1.0, _nb)) < m_base:
                    continue
                s1 = CM.pose_clearance(cloud, CM.q_of(lift_tr, 0.0, (0, 0, 0), q_open), bp, "full", z0)   # [2026-12-04] 진입점까지 물품 전체
                if not s1["ok"]:
                    continue
                if _ap is None:
                    _ap = _approach(c, bg)
                wps = CM.grasp_waypoints_exec(bg, bp, c["lift"], c["wrist"], up, lift_tr, q_open, q_hold, held, _ap)   # [2026-12-04] 실행 순서 그대로
                # [이전] wps = CM.grasp_waypoints(bg, bp, c["lift"], c["ext"], c["wrist"], up, lift_tr, q_open, q_hold, held)
                res = CM.path_check(cloud, wps, z0)
                if res["ok"]:
                    pre = bp
                else:
                    why = res
                break                                                # 이 방향에서 가장 가까운 진입점만 (멀리 가도 S4 뒤 실패는 같음)
            if pre is not None:
                break
            if why is not None and why.get("at", (0,))[0] >= 3:      # 팔·손 단계(S4~) 실패는 진입점과 무관 -> 다른 방향 볼 필요 없음
                break
        if pre is None:
            w = why or dict(worst=-9.9, stage="S1 진입 시작점 (설 곳 없음)", link="-")
            tried.append((c["dyaw"], round(c["ext"], 3), round(float(w.get("worst", -9.9)), 3), 0.0, 0.0, "충돌 %s %s (%s)" % (w.get("stage"), w.get("link"), c["name"])))
            continue
        n_ok += 1
        score = _grasp_score(min(res["worst"], c["c_base"], 0.10), c["dyaw"], c["ext"], c["q"], c["name"], c["wrist"], item, cov)   # [2026-12-04] 베이스 여유도 점수에 (base_clear 값)
        region.append((float(base[0]), float(base[1]), c["yaw"], c["ext"], float(score)))
        tried.append((c["dyaw"], round(c["ext"], 3), round(float(res["worst"]), 3), 0.0, 0.0))
        if score > by_name.get(c["name"], -1e9):
            by_name[c["name"]] = float(score)
        if best is None or score > best["score"]:
            best = dict(base=bg, pre_base=pre, lift=c["lift"], ext=c["ext"], ext_pre=float(max(kin["ext_min"], c["ext"] - r - pre_gap)), z=c["z"], score=float(score),
                        clear=dict(base=round(float(c["c_base"]), 3), arm=round(float(res["by_group"].get("arm", 9.9)), 3),
                                   grip=round(float(res["by_group"].get("hand", 9.9)), 3), win=99.0, poly=99.0, frame=99.0, coll=round(float(res["worst"]), 4)),
                        yaw_off_deg=c["dyaw"], wrist=c["wrist"], phi=0.0, tilt_dev_deg=round(tilt_dev_deg(c["wrist"]), 1), coll=True,
                        grasp=dict(name=c["name"], q=c["q"], p_rel=(np.asarray(c["p_w"], float) - c3_meas).tolist(), R_w=np.asarray(c["R_w"], float).tolist(),
                                   d0=float(_ap["d0"]) if _ap is not None else None))   # [2026-12-05] 진입점 거리 (실행기가 따름)
    return best


def lift_raise_ok(grid, pre_xy, yaw, kin, lift, margin=0.05):
    """[2026-12-03 사용자] 계획 때 미리: 진입 시작점(또는 뒤 0.6 m·옆 0.3 m 안)에서 리프트를 잡는 높이까지 올릴 수 있는가.
    실행 때 raise_safely 와 같은 검사 (sweep_clear: 올리는 동안 코가 지나는 높이 전체, 베이스 여유 0.05 m).
    12-03 앞문 시험: 위에서 잡는 계획(리프트 0.887)이 뽑혔는데 진입점에서 올릴 자리가 없어 '진입점에서 리프트를 올릴 수 없음'."""
    z_from = kin.get("travel_pad_z", kin["base_z"] + kin["PAD_DZ"])
    z_to = kin["base_z"] + kin["PAD_DZ"] + lift
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-fwd[1], fwd[0]])
    p0 = np.asarray(pre_xy, float)
    for bk, lt in sorted(((b, l) for b in np.arange(0.0, 0.61, 0.05) for l in (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3)), key=lambda t: math.hypot(*t)):
        p = p0 - fwd * bk + left * lt
        if sweep_clear(grid, p, yaw, kin, z_from, z_to) >= margin and base_clear(grid, p, kin, th=yaw) >= margin:   # [통합] ([이전] grid.clearance(p) - kin["r_base"])
            return True
    return False


def item_xy_excl(item, pad=0.03):
    """band_clearance 의 exclude (xy 하나) 용: 물품을 위에서 본 그림자 (세로면 원, 기운 물품은 축을 따라 늘인 긴 원) + pad."""
    c = np.asarray(item["center"], float)[:2]
    a = item.get("axis3")
    if a is None:
        return lambda p: math.hypot(p[0] - c[0], p[1] - c[1]) < item["radius"] + pad
    a = np.asarray(a, float)
    ah = a[:2]
    half = 0.5 * max(float(item.get("length", 0.1)), 0.05) * float(np.linalg.norm(ah))
    ah = ah / max(float(np.linalg.norm(ah)), 1e-9)

    def ex(p):
        d = np.asarray(p[:2], float) - c
        u = float(np.clip(d @ ah, -half, half))
        return float(np.linalg.norm(d - u * ah)) < item["radius"] + pad
    return ex


TILT_PRM = dict(
    phis_deg=(0, -20, 20, -40, 40),   # [선정] 기운 물품: 손이 들어오는 방향을 축 둘레로 돌려 볼 각 [deg] (0 = 축이 기운 쪽 위에서)
    near_r=1.5,           # [선정] 검사에 쓸 점: 물품에서 수평 이 거리 안 [m] (팔 뿌리까지 약 1.0 m)
    pre_gap=0.07,         # [기존 값] 진입점 = 잡는 점 - (반지름 + 이 값) x 손가락 방향 (옆 잡기의 손끝 7 cm 앞과 같은 값)
    lift_up=0.03,         # [선정] 잡은 뒤 먼저 들 높이 [m] (받침면에서 떼고 끌지 않게). MoveIt 예제는 잡은 뒤 위로 0.1~0.25 m 후퇴
    path_margin=0.02,     # [선정] 손 진입 직선·쥔 물품 나오는 길의 최소 여유 [m] (잡는 자세 자체는 m_arm 그대로)
    fingers_min=15,       # [선정] 잡는 자세에서 손가락 사이에 있어야 할 물품 점 수 (GPD 후보 조건: 손가락 사이에 물체 면)
    x_back_min=-0.05,     # [선정] 손가락 방향의 '팔 방향 성분' 하한: 이보다 작으면 손이 로봇 쪽으로 되돌아 잡는 자세라 뺌 (오프라인 확인: phi +20° 가 yaw 180° 로 뽑힘)
)


def tilt_path_check(P, item, base, yaw, pad_b, R_t, kin, grip_half):
    """[2026-12-03 사용자, B 방식] 기운 물품 잡는 자세 하나의 길 검사. 이유 문자열 (통과면 None).
    1) 손가락 사이에 물품 점이 있는가 (측정 점 item["P"] 가 있을 때만): 손 좌표로 |닫는 방향| < 벌린 간격/2, 손가락 길이 안.
    2) 손 진입 직선 (진입점 -> 잡는 점): 손 상자 여유 >= path_margin.
    3) 나오는 길 (들기 lift_up -> 손가락 방향 거꾸로 진입점까지): 손 + 쥔 물품 (두께 방향으로 물품 길이/2 만큼 넓힘) 여유 >= path_margin.
    근거: 잡기 뒤 후퇴를 정해 두고 쥔 물체를 로봇에 붙여 충돌 검사 (MoveIt pick: post_grasp_retreat, attached object; Delft APC 2016)."""
    R = TILT_PRM
    Rm = rot2(yaw)
    pad_b = np.asarray(pad_b, float)
    if item.get("P") is not None and len(item["P"]):
        Rw = np.eye(3)
        Rw[:2, :2] = Rm
        Rw = Rw @ R_t
        pw = np.r_[np.asarray(base, float) + Rm @ pad_b[:2], pad_b[2]]
        T = (np.asarray(item["P"], float) - pw) @ Rw
        n_in = int(((np.abs(T[:, 1]) < grip_half) & (T[:, 0] > -GRIP_LEN[0]) & (T[:, 0] < GRIP_LEN[1]) & (np.abs(T[:, 2]) < 0.03)).sum())
        if n_in < R["fingers_min"]:
            return "손가락 사이 물품 점 %d" % n_in
    d0 = float(item["radius"]) + R["pre_gap"]
    half = 0.5 * float(item.get("length", 0.1)) + 0.01
    for t in np.linspace(0.0, d0, 4):
        p_in = pad_b - t * R_t[:, 0]
        _, cg = arm_clearance_pose(P, base, yaw, p_in, R_t, kin["grip_len"], kin["r_base"], kin["PAD_Y"], item,
                                   grip_half=grip_half, support_z=item["z_bot"])
        if cg < R["path_margin"]:
            return "손 진입 직선 여유 %.3f" % cg
        # [수정 2026-12-04] 실행(_exit_tilt)은 최소 lift_out_min(7 cm, 위쪽 여유 안)을 들고 빼므로 그 높이도 검사. [이전] lift_up(3 cm) 만
        _lo = float((globals().get("ARM_PRM") or {}).get("lift_out_min", R["lift_up"]))
        for _up in sorted({float(R["lift_up"]), max(float(R["lift_up"]), _lo)}):
            p_out = p_in + np.array([0.0, 0.0, _up])
            _, cg = arm_clearance_pose(P, base, yaw, p_out, R_t, kin["grip_len"], kin["r_base"], kin["PAD_Y"], item,
                                       grip_half=grip_half, support_z=item["z_bot"] + _up, w_band=(-half, half))
            if cg < R["path_margin"]:
                return "쥔 채 나오는 길 여유 %.3f (들기 %.0f mm)" % (cg, _up * 1000)
    return None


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
    ex = item_xy_excl(item)
    tz = pad_z if travel_z is None else travel_z
    best = None
    for d in np.arange(0.0, d_max + 1e-9, step):
        b = np.asarray(base) - fwd * d
        if not grid.inside(b):
            break
        cb = min(base_clear(grid, b, kin, discs, th=yaw),                    # [통합] ([이전] grid.clearance_with(b, discs) - kin["r_base"])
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
    P = P[~item_mask(P, item)]                           # [2026-12-03] 하나의 규칙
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


def grid_why(grid, xy, r_base, discs=(), th=None):
    """[2026-12-05 로그] 주행기 격자 판정(grid_clear_mast) 값을 만든 띠·점. 반환 dict(value, part, pt)."""
    v = grid_clear_mast(grid, xy, r_base, discs, th=th)
    best = (99.0, "?", None)
    from scipy import ndimage as _nd
    for k, (zl, zh, r) in enumerate(grid.profile):
        z_lo, z_hi = grid.ground + max(zl, grid.z_min), grid.ground + min(zh, grid.z_max)
        if th is not None and _mast_band(zl, zh) and _mast_rect_clear(grid, xy, th, z_lo, z_hi) is not None:
            c, q = _mast_rect_clear(grid, xy, th, z_lo, z_hi), _mast_rect_point(grid, xy, th, z_lo, z_hi)
        else:
            L = grid.layers[k]
            if not L.any():
                continue
            i, j = grid.cell(xy)
            c = float(_nd.distance_transform_edt(~L)[i, j]) * grid.res - r
            t, P = grid.tree(z_lo, z_hi)
            q = None if t is None else P[t.query(np.asarray(xy, float))[1]]
        if c < best[0]:
            best = (c, band_name(grid, k), q)
    for (cx, cy), rr in discs:
        c = math.hypot(xy[0] - cx, xy[1] - cy) - rr - r_base
        if c < best[0]:
            best = (c, "Lynx", None)
    return dict(value=round(float(v), 3), part=best[1], pt=None if best[2] is None else [round(float(a), 3) for a in best[2]])


def grid_clear_mast(grid, xy, r_base, discs=(), th=None):
    """[사용자 승인 2026-12-05 "고쳐줘"] 주행기 정지선·감속용 격자 여유. 바닥·캐리지·머리 띠는 격자 그대로(점 사이 빈틈을 메움, 보수적),
    마스트만 있는 띠는 방향(th)을 알면 실제 점 거리 - 마스트 실제 단면(_mast_rect_clear). 정지선 값(stop_clear 2 cm)은 그대로.
    근거: 뒷문 6번 (12-05) 정지선 격자 판정이 높이 1.39 m 열린 문 윗모서리를 마스트 원(17.8 cm)으로 재서 여유 -2.8 cm -> 베이스가 계획 자리보다
    7~11 cm 앞에서 멈춤 -> '손끝을 물체에 맞추지 못함'. 실제 마스트까지는 25~31 cm. th 나 사각형 정보가 없으면 이전과 같음."""
    if th is not None:
        for k, (zl, zh, r) in enumerate(grid.profile):
            if _mast_band(zl, zh):
                m = _mast_rect_clear(grid, xy, th, grid.ground + max(zl, grid.z_min), grid.ground + min(zh, grid.z_max))
                if m is None:
                    break
                c = min(grid.clearance_excl(xy, k) - r_base, m)
                for (cx, cy), rr in discs:
                    c = min(c, math.hypot(xy[0] - cx, xy[1] - cy) - rr - r_base)
                return float(c)
    return grid.clearance_with(xy, discs) - r_base


def footprint_clear(grid, pose, r_base, nose=None, discs=(), pts=False):
    """베이스(높이별 반지름 격자) + 코 원들(높이 띠 3D 점)의 장애물 여유.
    nose = [(x_local, y_local, r, z_lo, z_hi), ...] 또는 한 개 튜플.
    pts=True [2026-12-04]: 베이스도 실제 점 거리 (body_clear_pts). 주행기 최소 속도 판정에만 씀 (정지선·감속은 격자 그대로)."""
    x, y, th = pose
    # [2026-12-05] 격자 쪽(정지선·감속)도 마스트 띠는 실제 단면 (grid_clear_mast). [직전] ... else grid.clearance_with((x, y), discs) - r_base
    c = body_clear_pts(grid, (x, y), r_base, discs, th=th) if pts else grid_clear_mast(grid, (x, y), r_base, discs, th=th)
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
