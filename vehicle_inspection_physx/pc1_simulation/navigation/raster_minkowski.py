"""라이다 점 + 로봇 발자국 -> 격자 위 정확한 민코프스키 합(설정 공간) -> A* 경로. omni 없음 (numpy + scipy.ndimage).

차 모델 다각형(근사)이 실제 문 판·창틀과 어긋나면 모델 기준 경로가 실제 장애물에 붙는다 (9회차).
그래서 '지금 보이는 라이다 점' 자체에 민코프스키 합을 적용한다:
  높이 층마다:  C_obs(층) = (그 높이 띠의 장애물 점) ⊕ (-그 높이의 로봇 부분 모양)   (방향 고정: 옴니휠 평행 이동)
  C_obs = ∪ 층 C_obs ⊕ 원(margin)
층을 나누므로 낮은 코가 차체 문턱 아래 공간에 들어가는 것처럼 높이가 다른 경우도 정확하다.
좌표는 호출자가 정한다 (차 좌표 권장 -> 상대 이동). 누적 지도 없이 지금 스캔(또는 짧은 최근 스캔)만 쓴다.
"""
import heapq
import math

import numpy as np


def _poly_mask(poly, res):
    """로봇 좌표 다각형 -> 커널 마스크 (원점 = 중심 칸). 반환 (mask, cy, cx)."""
    P = np.asarray(poly, float)
    R = float(np.max(np.abs(P))) + res
    n = int(math.ceil(R / res))
    ys, xs = np.mgrid[-n:n + 1, -n:n + 1]
    pts = np.c_[xs.ravel() * res, ys.ravel() * res]
    inside = np.ones(len(pts), bool)
    m = len(P)
    for i in range(m):                                                 # 볼록 다각형(반시계) 안쪽
        a, b = P[i], P[(i + 1) % m]
        inside &= (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0]) >= -1e-9
    return inside.reshape(ys.shape), n, n


def _hull(P):
    P = np.unique(np.round(np.asarray(P, float), 9), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in P[::-1]:
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def part_shape(circles, yaw, seg=16):
    """로봇 부분(원들 (x, y, r) 로봇 좌표)의 볼록 모양을 방향 yaw 로 돌린 다각형."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for x, y, r in circles:
        cx, cy = c * x - s * y, s * x + c * y
        ro = r / math.cos(math.pi / seg)
        a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
        pts.append(np.c_[cx + ro * np.cos(a), cy + ro * np.sin(a)])
    return _hull(np.vstack(pts))


class RasterCSpace:
    """영역 [x0, x1] x [y0, y1] 격자 (해상도 res)."""

    def __init__(self, x0, x1, y0, y1, res=0.03):
        self.res = res
        self.x0, self.y0 = x0, y0
        self.nx = int(math.ceil((x1 - x0) / res)) + 1
        self.ny = int(math.ceil((y1 - y0) / res)) + 1
        self.cobs = np.zeros((self.ny, self.nx), bool)

    def cell(self, p):
        return int(round((p[1] - self.y0) / self.res)), int(round((p[0] - self.x0) / self.res))

    def xy(self, ij):
        return np.array([self.x0 + ij[1] * self.res, self.y0 + ij[0] * self.res])

    def inside(self, ij):
        return 0 <= ij[0] < self.ny and 0 <= ij[1] < self.nx

    def add_layer(self, pts_xy, shape):
        """장애물 점 (이 높이 띠) ⊕ (-shape). shape = 로봇 기준점(베이스 중심)에서 본 그 부분의 다각형."""
        from scipy.ndimage import binary_dilation
        occ = np.zeros_like(self.cobs)
        if len(pts_xy):
            ij = np.round((np.asarray(pts_xy)[:, ::-1] - [self.y0, self.x0]) / self.res).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.ny) & (ij[:, 1] >= 0) & (ij[:, 1] < self.nx)
            occ[ij[ok, 0], ij[ok, 1]] = True
        if not occ.any():
            return
        k, _, _ = _poly_mask(-np.asarray(shape, float), self.res)      # 반사된 모양 (기준점 위치 = 점 - 모양)
        self.cobs |= binary_dilation(occ, structure=k)

    def add_margin(self, margin):
        from scipy.ndimage import binary_dilation
        if margin <= 0:
            return
        n = int(math.ceil(margin / self.res))
        ys, xs = np.mgrid[-n:n + 1, -n:n + 1]
        self.cobs = binary_dilation(self.cobs, structure=(xs ** 2 + ys ** 2) <= n * n)

    def free(self, p):
        ij = self.cell(p)
        return self.inside(ij) and not self.cobs[ij]

    def nearest_free(self, p, r=0.4):
        ij0 = self.cell(p)
        n = int(r / self.res)
        best, bd = None, 1e9
        for di in range(-n, n + 1):
            for dj in range(-n, n + 1):
                ij = (ij0[0] + di, ij0[1] + dj)
                if self.inside(ij) and not self.cobs[ij] and di * di + dj * dj < bd:
                    best, bd = ij, di * di + dj * dj
        return None if best is None else self.xy(best)

    def _los(self, a, b):
        ia, ib = self.cell(a), self.cell(b)
        k = max(abs(ib[0] - ia[0]), abs(ib[1] - ia[1]), 1)
        for t in np.linspace(0, 1, k + 1):
            ij = (int(round(ia[0] + (ib[0] - ia[0]) * t)), int(round(ia[1] + (ib[1] - ia[1]) * t)))
            if not self.inside(ij) or self.cobs[ij]:
                return False
        return True

    def astar(self, start, goal):
        """8방향 A* + 시야 직선화. 반환 (경로 (K,2), 길이) 또는 (None, 이유)."""
        s, g = self.cell(start), self.cell(goal)
        if not self.inside(s) or self.cobs[s]:
            return None, "출발점이 설정 공간 장애물 안"
        if not self.inside(g) or self.cobs[g]:
            return None, "목표점이 설정 공간 장애물 안"
        D = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
        dist = {s: 0.0}
        prev = {}
        pq = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s)]
        while pq:
            _, d, u = heapq.heappop(pq)
            if u == g:
                break
            if d > dist.get(u, 1e18):
                continue
            for di, dj, w in D:
                v = (u[0] + di, u[1] + dj)
                if not self.inside(v) or self.cobs[v]:
                    continue
                nd = d + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd + math.hypot(g[0] - v[0], g[1] - v[1]), nd, v))
        if g not in dist:
            return None, "이어지는 길 없음"
        cells = [g]
        while cells[-1] != s:
            cells.append(prev[cells[-1]])
        P = [self.xy(c) for c in cells[::-1]]
        P[0], P[-1] = np.asarray(start, float), np.asarray(goal, float)
        out = [P[0]]                                                   # 시야 직선화
        i = 0
        while i < len(P) - 1:
            j = len(P) - 1
            while j > i + 1 and not self._los(P[i], P[j]):
                j -= 1
            out.append(P[j])
            i = j
        out = np.array(out)
        return out, float(np.sum(np.linalg.norm(np.diff(out, axis=0), axis=1)))


def plan(points, layers, start, goal, yaw, margin=0.05, res=0.03, pad=1.5, ground=None):
    """points (N,3): 장애물 점 (xy 는 계획 좌표, z 는 지면 기준 높이).
    layers [(z_lo, z_hi, circles [(x, y, r) 로봇 좌표])]: 높이 띠별 로봇 부분.
    start/goal (계획 좌표), yaw (계획 좌표 방향, 고정). 반환 dict(path, length, reason, cs)."""
    P = np.asarray(points, float)
    if ground is not None and len(P):                                  # 지면 점은 장애물이 아님
        P = P[P[:, 2] > ground + 0.05]
    lo = np.minimum(start, goal) - pad
    hi = np.maximum(start, goal) + pad
    cs = RasterCSpace(lo[0], hi[0], lo[1], hi[1], res)
    if len(P):
        P = P[(P[:, 0] > lo[0] - 1) & (P[:, 0] < hi[0] + 1) & (P[:, 1] > lo[1] - 1) & (P[:, 1] < hi[1] + 1)]
    for z0, z1, circles in layers:
        sel = P[(P[:, 2] >= z0) & (P[:, 2] < z1)] if len(P) else P
        cs.add_layer(sel[:, :2] if len(sel) else np.zeros((0, 2)), part_shape(circles, yaw))
    cs.add_margin(margin)
    path, info = cs.astar(start, goal)
    if path is None:
        return dict(path=None, length=None, reason=info, cs=cs)
    return dict(path=path, length=info, reason=None, cs=cs)
