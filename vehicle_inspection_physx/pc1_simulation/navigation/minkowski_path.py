"""민코프스키 합(Minkowski sum) 경로 - 차 기준 상대 좌표. omni 없음 (numpy 만).

차 좌표계: 원점 = 차 중심(위에서 본 외곽 중심), x = 차 앞 방향, y = 차 왼쪽. (vehicle_frame 으로 월드 <-> 차)
1) 장애물은 볼록 다각형들: 차 몸체(회전 사각형), 열린 문 판(경첩에서 뻗은 얇은 사각형).
2) 로봇 = 반경 r 원 -> 각 장애물 ⊕ 원 = "변을 r 만큼 바깥으로 민 것 + 꼭짓점의 원호" (정확한 민코프스키 합).
   원호는 seg 개로 나눠 다각형으로 근사 (바깥쪽으로 근사 -> 항상 보수적).
3) 부풀린 다각형의 꼭짓점들로 가시성 그래프 -> 최단 경로 (Dijkstra). 로봇 중심이 이 경로를 따르면 장애물에 닿지 않는다.
"""
import heapq
import math

import numpy as np


# ----------------------------------------------------------------------------------------------
# 좌표계
# ----------------------------------------------------------------------------------------------
class VehicleFrame:
    """차 좌표계. center (월드 xy), yaw (차 앞 방향, 월드 rad)."""

    def __init__(self, center, yaw):
        self.c = np.asarray(center, float)
        self.yaw = float(yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        self.R = np.array([[c, -s], [s, c]])

    def to_world(self, P):
        P = np.asarray(P, float)
        return P @ self.R.T + self.c

    def to_car(self, P):
        P = np.asarray(P, float)
        return (P - self.c) @ self.R

    def yaw_to_world(self, a):
        return a + self.yaw

    def yaw_to_car(self, a):
        return a - self.yaw


# ----------------------------------------------------------------------------------------------
# 다각형
# ----------------------------------------------------------------------------------------------
def convex_hull(P):
    """2D 볼록 껍질 (반시계). Andrew monotone chain."""
    P = np.unique(np.round(np.asarray(P, float), 9), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in P[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def rect(center, length, width, yaw):
    """회전 사각형 꼭짓점 (반시계)."""
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = np.array([c, s]), np.array([-s, c])
    h, w = length / 2, width / 2
    C = np.asarray(center, float)
    return np.array([C - h * u - w * v, C + h * u - w * v, C + h * u + w * v, C - h * u + w * v])


def door_panel(hinge, direction, length, thickness=0.08):
    """경첩에서 direction(단위벡터) 으로 length 만큼 뻗은 문 판 (얇은 사각형)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    H = np.asarray(hinge, float)
    t = thickness / 2
    return np.array([H - t * n, H + d * length - t * n, H + d * length + t * n, H + t * n])


def minkowski_disc(poly, r, seg=8):
    """볼록 다각형 ⊕ 반경 r 원. 꼭짓점마다 바깥 원호를 seg 개로 (원호 바깥에 외접하도록 반지름 보정)."""
    poly = convex_hull(poly)
    n = len(poly)
    out = []
    r_out = r / math.cos(math.pi / (2 * seg)) if seg > 0 else r      # 다각형 근사가 원 안쪽으로 들어가지 않게
    for i in range(n):
        p_prev, p, p_next = poly[i - 1], poly[i], poly[(i + 1) % n]
        e1, e2 = p - p_prev, p_next - p
        n1 = np.array([e1[1], -e1[0]]) / np.linalg.norm(e1)            # 반시계 다각형의 바깥 법선
        n2 = np.array([e2[1], -e2[0]]) / np.linalg.norm(e2)
        a1, a2 = math.atan2(n1[1], n1[0]), math.atan2(n2[1], n2[0])
        da = (a2 - a1) % (2 * math.pi)
        k = max(1, int(math.ceil(seg * da / (math.pi / 2))))
        for j in range(k + 1):
            a = a1 + da * j / k
            out.append(p + r_out * np.array([math.cos(a), math.sin(a)]))
    return convex_hull(np.array(out))


def convex_sum(A, B):
    """볼록 다각형 A ⊕ B (정확): 모든 꼭짓점 쌍의 합의 볼록 껍질."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    return convex_hull((A[:, None, :] + B[None, :, :]).reshape(-1, 2))


def disc_poly(c, r, seg=16):
    """원을 바깥으로 외접하는 다각형."""
    r_out = r / math.cos(math.pi / seg)
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    return np.asarray(c, float) + r_out * np.c_[np.cos(a), np.sin(a)]


def robot_footprint(r_base, nose=(), yaw=0.0, seg=16):
    """로봇 발자국 (기준점 = 베이스 중심, 방향 yaw): 베이스 원 + 코 원들(로봇 좌표 (x, y, r)) 의 볼록 껍질.
    옴니휠은 방향을 고정한 채 평행 이동하므로, 이 모양으로 설정 공간을 만든다."""
    c, s_ = math.cos(yaw), math.sin(yaw)
    Rm = np.array([[c, -s_], [s_, c]])
    pts = [disc_poly((0.0, 0.0), r_base, seg)]
    for n in nose:
        pts.append(disc_poly(Rm @ np.array([n[0], n[1]]), n[2], seg))
    return convex_hull(np.vstack(pts))


def inside(poly, p, eps=1e-9):
    """점이 볼록 다각형(반시계) 안쪽(경계 제외)인가."""
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) <= eps:
            return False
    return True


def _seg_cross_poly(a, b, poly, eps=1e-9):
    """선분 ab 가 볼록 다각형 내부를 지나가는가 (경계를 따라가는 것은 허용)."""
    # 선분을 잘게 나눠 중간점이 내부인지 + 분리축 검사
    for t in (0.25, 0.5, 0.75):
        if inside(poly, a + (b - a) * t, eps=1e-7):
            return True
    d = b - a
    L = np.linalg.norm(d)
    if L < 1e-12:
        return inside(poly, a, eps)
    # 다각형 변과 진짜 교차 (끝점 접촉 제외)
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        r_, s_ = d, q - p
        den = r_[0] * s_[1] - r_[1] * s_[0]
        if abs(den) < 1e-12:
            continue
        w = p - a
        t = (w[0] * s_[1] - w[1] * s_[0]) / den
        u = (w[0] * r_[1] - w[1] * r_[0]) / den
        if 1e-6 < t < 1 - 1e-6 and 1e-6 < u < 1 - 1e-6:
            mid = a + d * min(1.0, t + 1e-4)
            if inside(poly, mid, eps=1e-7):
                return True
    return False


def free(p, polys):
    return not any(inside(q, p, eps=1e-7) for q in polys)


def visible(a, b, polys):
    return not any(_seg_cross_poly(a, b, q) for q in polys)


# ----------------------------------------------------------------------------------------------
# 경로
# ----------------------------------------------------------------------------------------------
def plan(start, goal, obstacles, r, seg=8, extra_nodes=(), robot=None, margin=0.0):
    """start/goal (차 좌표 xy), obstacles [볼록 다각형].
    robot=None: 로봇 = 반경 r 원 (장애물 ⊕ 원).
    robot=볼록 다각형 (기준점 = 베이스 중심, 고정 방향): 설정 공간 = 장애물 ⊕ (-robot) ⊕ 원(margin). (정확한 민코프스키 합)
    반환 dict(path (K,2), length, inflated [다각형], reason)."""
    if robot is None:
        infl = [minkowski_disc(o, r, seg) for o in obstacles]
    else:
        neg = -np.asarray(robot, float)
        infl = [convex_sum(convex_hull(o), neg) for o in obstacles]
        if margin > 0:
            infl = [minkowski_disc(q, margin, seg) for q in infl]
    s, g = np.asarray(start, float), np.asarray(goal, float)
    if not free(s, infl):
        return dict(path=None, reason="출발점이 장애물 ⊕ 로봇 안", inflated=infl)
    if not free(g, infl):
        return dict(path=None, reason="목표점이 장애물 ⊕ 로봇 안", inflated=infl)
    nodes = [s, g] + [np.asarray(e, float) for e in extra_nodes]
    for q in infl:
        c = q.mean(0)
        for v in q:                                                   # 꼭짓점을 아주 조금 바깥으로 (경계 수치오차)
            w = v + (v - c) / max(np.linalg.norm(v - c), 1e-9) * 1e-4
            if free(w, infl):
                nodes.append(w)
    N = len(nodes)
    dist = [math.inf] * N
    prev = [-1] * N
    dist[0] = 0.0
    pq = [(0.0, 0)]
    adj_cache = {}
    while pq:
        d, i = heapq.heappop(pq)
        if d > dist[i]:
            continue
        if i == 1:
            break
        for j in range(N):
            if j == i:
                continue
            key = (min(i, j), max(i, j))
            if key not in adj_cache:
                adj_cache[key] = visible(nodes[i], nodes[j], infl)
            if not adj_cache[key]:
                continue
            nd = d + float(np.linalg.norm(nodes[i] - nodes[j]))
            if nd < dist[j] - 1e-12:
                dist[j] = nd
                prev[j] = i
                heapq.heappush(pq, (nd, j))
    if not math.isfinite(dist[1]):
        return dict(path=None, reason="이어지는 길 없음", inflated=infl)
    path, k = [], 1
    while k != -1:
        path.append(nodes[k])
        k = prev[k]
    return dict(path=np.array(path[::-1]), length=dist[1], inflated=infl, reason=None)


def clearance(p, obstacles):
    """점에서 장애물(원래 다각형)까지 최소 거리."""
    best = math.inf
    for q in obstacles:
        q = convex_hull(q)
        if inside(q, p):
            return 0.0
        n = len(q)
        for i in range(n):
            a, b = q[i], q[(i + 1) % n]
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
            best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def densify(path, step=0.10):
    """경로를 step 간격 점으로."""
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        L = float(np.linalg.norm(b - a))
        k = max(1, int(math.ceil(L / step)))
        for j in range(1, k + 1):
            out.append(a + (b - a) * j / k)
    return np.array(out)
