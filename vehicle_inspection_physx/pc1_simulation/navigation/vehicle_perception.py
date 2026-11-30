"""차량 인식: YOLO(vehicle_det) 박스 + 깊이 씨앗 점 + 라이다 영역 성장 -> 차 좌표계·외곽·열린 문. omni 없음.

입력 (월드 좌표, 지면 높이 기준으로 이미 정리된 3D 점):
  car_seed   : 'sedan' 박스 안 깊이 점 (N,3)
  door_seeds : 'car_door' 박스마다 깊이 점 [(M,3), ...]
  lidar      : 라이다 점 (K,3)
출력 VehicleModel: frame (minkowski_path.VehicleFrame), length, width, body (차 좌표 사각형), doors [dict(hinge, dir, length, angle_deg, panel, opening_center)]
"""
import math

import numpy as np

try:                                          # 패키지 안 (Isaac: pc1_simulation.navigation.vehicle_perception)
    from . import minkowski_path as M
except ImportError:                           # 시험 (sys.path 에 pc1_simulation)
    from navigation import minkowski_path as M

Z_BAND = (0.20, 1.50)          # 차체 높이 띠 (지면 기준): 연석·바닥 제외
GROW_R = 0.25                  # 영역 성장 반경 (m)
CAR_LEN = (3.0, 6.5)           # 승용차 길이 범위 (검증용)
CAR_WID = (1.4, 2.3)


def _xy_band(P, ground=0.0):
    P = np.asarray(P, float)
    if len(P) == 0:
        return np.zeros((0, 2))
    z = P[:, 2] - ground
    return P[(z > Z_BAND[0]) & (z < Z_BAND[1]), :2]


def grow(seed_xy, pts_xy, r=GROW_R, max_iter=200):
    """씨앗 점에서 r 안의 라이다 점을 반복해서 붙인다 (2D). 반환: 붙은 라이다 점 (L,2)."""
    if len(seed_xy) == 0 or len(pts_xy) == 0:
        return np.zeros((0, 2))
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(pts_xy)
        taken = np.zeros(len(pts_xy), bool)
        front = np.unique(np.concatenate([np.array(tree.query_ball_point(s, r), int) for s in seed_xy[::max(1, len(seed_xy) // 400)]] or [np.zeros(0, int)]))
        for _ in range(max_iter):
            front = front[~taken[front]]
            if len(front) == 0:
                break
            taken[front] = True
            nxt = tree.query_ball_point(pts_xy[front], r)
            front = np.unique(np.concatenate([np.array(n, int) for n in nxt])) if len(nxt) else np.zeros(0, int)
        return pts_xy[taken]
    except ImportError:                                               # scipy 없음: 격자 기반 성장
        cell = r
        keys = np.floor(pts_xy / cell).astype(int)
        from collections import defaultdict
        buckets = defaultdict(list)
        for i, k in enumerate(map(tuple, keys)):
            buckets[k].append(i)
        taken = np.zeros(len(pts_xy), bool)
        stack = []
        for s in seed_xy[::max(1, len(seed_xy) // 400)]:
            k = tuple(np.floor(s / cell).astype(int))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    stack.extend(buckets.get((k[0] + dx, k[1] + dy), []))
        while stack:
            i = stack.pop()
            if taken[i] or np.min(np.linalg.norm(seed_xy[:1] - pts_xy[i]) if False else [0]) > r:
                continue
            taken[i] = True
            k = tuple(keys[i])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in buckets.get((k[0] + dx, k[1] + dy), []):
                        if not taken[j] and np.linalg.norm(pts_xy[j] - pts_xy[i]) < r:
                            stack.append(j)
        return pts_xy[taken]


def fit_rect(xy, exclude=None):
    """점들 -> 회전 사각형 (중심, 길이, 폭, yaw). 긴 축 = 차 길이 방향. 끝 1% 는 잡음으로 보고 버린다."""
    if exclude is not None and len(exclude):
        xy = xy[~exclude]
    c0 = xy.mean(0)
    U, S, Vt = np.linalg.svd(xy - c0, full_matrices=False)
    u = Vt[0]
    yaw = math.atan2(u[1], u[0])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    L = (xy - c0) @ R
    lo, hi = np.percentile(L, 1, axis=0), np.percentile(L, 99, axis=0)
    mid = (lo + hi) / 2
    return c0 + R @ mid, float(hi[0] - lo[0]), float(hi[1] - lo[1]), yaw


class VehicleModel:
    def __init__(self, frame, length, width, doors, n_pts):
        self.frame, self.length, self.width, self.doors, self.n_pts = frame, length, width, doors, n_pts
        self.body = M.rect((0.0, 0.0), length, width, 0.0)            # 차 좌표
        self.partial = False                                          # True: 반대편 옆면이 안 보여 폭을 지붕·보닛 점으로 추정

    def obstacles(self):
        """차 좌표계 장애물 다각형 (몸체 + 열린 문 판)."""
        return [self.body] + [d["panel"] for d in self.doors]

    def summary(self):
        return dict(partial=self.partial, anchor=getattr(self, "anchor", None), center=np.round(self.frame.c, 3).tolist(), yaw_deg=round(math.degrees(self.frame.yaw), 1),
                    length=round(self.length, 2), width=round(self.width, 2), n=self.n_pts,
                    doors=[dict(side=d["side"], yolo=d.get("yolo"), hinge=np.round(d["hinge"], 2).tolist(), angle_deg=round(d["angle_deg"]),
                                length=round(d["length"], 2)) for d in self.doors])


def fit_door(door_xy, frame, length, width):
    """문 점 (월드 xy) -> 차 좌표 문 판. 경첩 = 차 옆면에 가까운 끝."""
    Q = frame.to_car(door_xy)
    side = 1.0 if np.median(Q[:, 1]) > 0 else -1.0                    # 차 왼쪽(+y) / 오른쪽(-y)
    out = Q[side * Q[:, 1] > width / 2 - 0.05]                         # 옆면 바깥으로 나온 부분만
    if len(out) < 8:
        return None
    c = out.mean(0)
    U, S, Vt = np.linalg.svd(out - c, full_matrices=False)
    d = Vt[0]
    t = (out - c) @ d
    a, b = c + d * np.percentile(t, 2), c + d * np.percentile(t, 98)
    near, tip = (a, b) if abs(a[1]) < abs(b[1]) else (b, a)
    v = tip - near
    v /= max(np.linalg.norm(v), 1e-9)
    if abs(v[1]) < 0.2:                                                # 거의 옆면과 나란함 = 거의 닫힘
        return None
    t_h = (side * width / 2 - near[1]) / v[1]                          # 문 판 직선과 옆면 선의 교점 = 경첩
    hinge = near + v * t_h
    v = tip - hinge
    Ld = float(np.linalg.norm(v))
    if Ld < 0.4:
        return None
    v /= Ld
    ang = math.degrees(math.acos(np.clip(abs(v[1]), 0, 1)))            # 옆면 법선과 각: 0 = 수직(90° 열림)
    open_deg = 90.0 - ang
    # 문 안쪽(열린 구멍)은 판이 닫힐 때 누울 쪽: 판의 길이방향 성분 부호
    along = 1.0 if v[0] >= 0 else -1.0
    opening_center = np.array([hinge[0] + along * Ld / 2, side * width / 2])
    return dict(side="L" if side > 0 else "R", hinge=hinge, dir=v, length=Ld, angle_deg=open_deg,
                panel=M.door_panel(hinge, v, Ld), opening_center=opening_center, out=side)


def _side_peaks(y, wid=CAR_WID, bin_w=0.02):
    """차 좌표 y 값들 -> 옆면 두 줄 (점 밀도 봉우리). 폭이 승용차 범위인 가장 강한 쌍."""
    lo, hi = np.percentile(y, 0.5), np.percentile(y, 99.5)
    edges = np.arange(lo - bin_w, hi + 2 * bin_w, bin_w)
    h, e = np.histogram(y, edges)
    c = (e[:-1] + e[1:]) / 2
    h = np.convolve(h, [1, 2, 1], "same")
    order = [i for i in np.argsort(h)[::-1][:40] if h[i] >= 0.4 * h.max()]   # 옆면 = 강한 줄만 (지붕처럼 고르게 퍼진 점 제외)
    best, bs = None, -1
    for i in order:
        for j in order:
            if c[j] - c[i] >= wid[0] and c[j] - c[i] <= wid[1]:
                sc = min(h[i], h[j])
                if sc > bs:
                    best, bs = (c[i], c[j]), sc
    return best


def _side_yaw(xy, bin_w=0.02, prior=None, window_deg=15.0):
    """옆면 직선 방향: 후보 각도마다 법선 방향 점 분포의 최대 봉우리 높이 -> 가장 높은 각도 (0.5° 후 0.1° 로 다듬음).
    prior (직전 차 방향, rad) 가 있으면 그 ±window_deg 안에서만 찾는다 (문 판·차 끝 같은 직각 직선에 끌려가지 않게)."""
    def sharp(a):
        n = np.array([-math.sin(a), math.cos(a)])
        y = xy @ n
        h, _ = np.histogram(y, np.arange(y.min() - bin_w, y.max() + 2 * bin_w, bin_w))
        return np.convolve(h, [1, 2, 1], "same").max()
    if prior is None:
        coarse = np.radians(np.arange(0.0, 180.0, 0.5))
    else:
        coarse = prior + np.radians(np.arange(-window_deg, window_deg + 1e-6, 0.5))
    a0 = coarse[int(np.argmax([sharp(a) for a in coarse]))]
    fine = a0 + np.radians(np.arange(-0.5, 0.51, 0.1))
    return float(fine[int(np.argmax([sharp(a) for a in fine]))])


def _near_side(y, s_view, bin_w=0.02):
    """옆면이 하나만 보일 때: 보는 쪽(s_view: +1/-1)에서 가장 바깥의 강한 밀도 줄 = 가까운 옆면."""
    lo, hi = np.percentile(y, 0.5), np.percentile(y, 99.5)
    edges = np.arange(lo - bin_w, hi + 2 * bin_w, bin_w)
    h, e = np.histogram(y, edges)
    c = (e[:-1] + e[1:]) / 2
    h = np.convolve(h, [1, 2, 1], "same")
    strong = c[h >= 0.5 * h.max()]
    return float(strong.max() if s_view > 0 else strong.min())


def road_axis(lidar, ground=0.0, viewer_xy=None, r_max=12.0, z_band=(0.05, 0.30)):
    """연석·도로 가장자리(낮은 긴 직선)로 도로 방향(rad, 0~π)을 잰다. 점이 부족하면 None.
    검문소에 서는 차는 차선을 따라 서므로, 처음 인식(직전 모델 없음)에서 차 방향 후보를 고르는 데 쓴다."""
    P = np.asarray(lidar, float)
    if len(P) == 0:
        return None
    z = P[:, 2] - ground
    m = (z > z_band[0]) & (z < z_band[1])
    if viewer_xy is not None:
        m &= np.hypot(P[:, 0] - viewer_xy[0], P[:, 1] - viewer_xy[1]) < r_max
    Q = P[m, :2]
    if len(Q) < 200:
        return None
    return _side_yaw(Q, bin_w=0.05) % math.pi


def build(car_seed, door_seeds, lidar, ground=0.0, prev=None, viewer_xy=None, axis_prior=None):
    """YOLO 씨앗 + 라이다 -> (VehicleModel, None) 또는 (None, 이유). prev 가 있으면 씨앗 없이 그 근처 라이다로 추적."""
    lid = _xy_band(lidar, ground)
    seed = _xy_band(car_seed, ground)
    if len(seed) == 0 and prev is not None:                           # 추적: 직전 차(문 포함) 근처 라이다를 씨앗으로
        Q = prev.frame.to_car(lid)
        m = (np.abs(Q[:, 0]) < prev.length / 2 + 0.3) & (np.abs(Q[:, 1]) < prev.width / 2 + 0.3)
        seed = lid[m]
    if len(seed) < 20:
        return None, "차 씨앗 점 부족 (%d)" % len(seed)
    car_xy = grow(seed, lid) if len(lid) else seed
    if len(car_xy) < 100:
        return None, "차 점 부족 (%d)" % len(car_xy)
    # 1) 방향 = 옆면 직선이 가장 날카롭게 보이는 각도 (PCA 는 반대편 문·지붕 점이 섞이면 긴 축을 잘못 고름)
    yaw = _side_yaw(car_xy, prior=None if prev is None else prev.frame.yaw)
    if prev is None and axis_prior is not None:                       # 처음: 직선 방향과 그 직각 중 도로 방향에 가까운 쪽 (뒤에서 보면 뒷면이 더 강함: 17회차)
        def _ang(a, b):
            d = (a - b) % math.pi
            return min(d, math.pi - d)
        if _ang(yaw + math.pi / 2, axis_prior) < _ang(yaw, axis_prior):
            yaw = _side_yaw(car_xy, prior=yaw + math.pi / 2)
    if prev is not None and math.cos(yaw - prev.frame.yaw) < 0:        # 앞뒤 방향(180°)도 직전 모델과 같게 (차 좌표가 뒤집히지 않게)
        yaw += math.pi
    F = M.VehicleFrame(car_xy.mean(0), yaw)
    Q = F.to_car(car_xy)
    # 2) 옆면: 두 줄이 보이면 그대로, 하나만 보이면 보는 쪽 줄 + 반대편 미확인(partial)
    pk = _side_peaks(Q[:, 1])
    partial = False
    if pk is None:
        if viewer_xy is None:
            return None, "차 옆면 두 줄을 찾지 못함"
        s_view = 1.0 if F.to_car([viewer_xy])[0][1] > 0 else -1.0
        y_near = _near_side(Q[:, 1], s_view)
        y_far = float(np.percentile(Q[:, 1], 0.5 if s_view > 0 else 99.5))
        if abs(y_near - y_far) > CAR_WID[1]:
            y_far = y_near - s_view * CAR_WID[1]                       # 반대편 문 판 등이 섞여도 폭 상한 안으로
        pk = (min(y_near, y_far), max(y_near, y_far))
        partial = True
        y_line = y_near
    else:
        y_line = pk[1] if (viewer_xy is not None and F.to_car([viewer_xy])[0][1] > 0) else pk[0]
    y0, y1 = pk
    W = float(y1 - y0)
    # 3) 길이: 옆면 사이 몸체 띠 안의 차 점 범위 (열린 문이 옆면 줄을 끊어도 줄지 않게. 문 판은 옆면 밖이라 빠짐)
    on = Q[(Q[:, 1] >= y0 - 0.05) & (Q[:, 1] <= y1 + 0.05)]
    x0, x1 = np.percentile(on[:, 0], 0.5), np.percentile(on[:, 0], 99.5)
    L = float(x1 - x0)
    F = M.VehicleFrame(F.to_world([[(x0 + x1) / 2, (y0 + y1) / 2]])[0], yaw)
    if viewer_xy is not None:                                          # 차 앞·뒤 끝 바깥(길이 방향)에서 보면 길이는 다 안 보임
        vx = F.to_car([viewer_xy])[0]
        if abs(vx[0]) > L / 2 and abs(vx[1]) < W / 2 + 1.0:
            partial = True
    if not ((CAR_LEN[0] if not partial else 1.0) <= L <= CAR_LEN[1] and (CAR_WID[0] if not partial else 1.0) <= W <= CAR_WID[1]):
        return None, "차 크기 이상 (길이 %.2f, 폭 %.2f)" % (L, W)
    # 4) 문: 옆면 바깥으로 0.08 m 넘게 튀어나온 점 덩어리 중 YOLO car_door 씨앗 근처
    Q = F.to_car(car_xy)
    outq = Q[(np.abs(Q[:, 1]) > W / 2 + 0.08) & (np.abs(Q[:, 0]) < L / 2 + 0.3)]
    doors = []
    if len(outq) >= 8:
        rest = outq.copy()
        seeds = [F.to_car(_xy_band(d, ground)) for d in door_seeds if len(d)]
        while len(rest) >= 8:
            cl = grow(rest[:1], rest, r=0.15)
            keep = np.ones(len(rest), bool)
            from scipy.spatial import cKDTree
            keep[np.unique(cKDTree(rest).query(cl, k=1)[1])] = False
            rest = rest[keep]
            if len(cl) < 8:
                continue
            # YOLO 는 '열린 문이 있다' 확인 (박스 깊이 점은 차창 너머로 찍혀 문 판과 안 겹칠 때가 많음), 위치·개수는 라이다 형태
            d = fit_door(F.to_world(cl), F, L, W)
            if d is not None:
                d["yolo"] = bool(door_seeds) and (any(len(sd) and np.min(cKDTree(cl).query(sd, k=1)[0]) < 0.3 for sd in seeds)
                                                  or len(door_seeds) > 0)
                doors.append(d)
    doors.sort(key=lambda d: (d["side"], d["hinge"][0]))
    vm = VehicleModel(F, L, W, doors, len(car_xy))
    vm.partial = partial
    if prev is not None:
        vm = anchor_to_prev(vm, prev, viewer_xy)
    return vm, None


def anchor_to_prev(vm, prev, viewer_xy=None, tol=0.40, max_dangle=15.0, max_dlen=0.20, min_pairs=2,
                   max_side=0.05, max_move=0.10):
    """차 좌표계를 고정 특징에 묶는다 (보이는 범위의 사각형 중심은 보는 위치에 따라 수십 cm 흔들림: 13회차 0.84 m).
    방향 = 새 옆면 직선. 위치 = 같은 문 경첩끼리 맞춘 이동량 (경첩은 차에 고정된 점).
    맞는 경첩이 없으면: 가로(옆면 법선) 방향만 가까운 옆면으로 맞추고 길이 방향은 직전 값 유지.
    길이·폭은 직전과 새것 중 큰 쪽 (부분 관측으로 줄지 않게). 문은 새 관측을 새 좌표계로 다시 표현."""
    newF = vm.frame
    pairs = []
    for d in vm.doors:
        hw = newF.to_world([d["hinge"]])[0]
        best, bd = None, tol
        for q in prev.doors:
            qw = prev.frame.to_world([q["hinge"]])[0]
            dd = float(np.linalg.norm(hw - qw))
            # 믿을 만한 짝만: 같은 문이면 열림 각도·길이가 비슷해야 함 (가까이서 비스듬히 본 문 판은 32°/4° 처럼 엉망: 14회차)
            if dd < bd and abs(d["angle_deg"] - q["angle_deg"]) < max_dangle and abs(d["length"] - q["length"]) < max_dlen:
                best, bd = qw, dd
        if best is not None:
            pairs.append((hw, best))
    yaw = newF.yaw
    if len(pairs) >= min_pairs:
        # 직전 경첩(차 좌표)을 새 방향으로 돌렸을 때 새 경첩(월드)에 오도록 원점을 정한다
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        cs = []
        for hw, qw in pairs:
            q_car = prev.frame.to_car([qw])[0]
            cs.append(hw - R @ q_car)
        c = np.mean(cs, axis=0)
        how = "hinge x%d" % len(pairs)
    else:
        # 가로 방향만: 새 모델의 가까운 옆면과 직전 모델의 같은 옆면이 겹치도록
        s_view = 1.0
        if viewer_xy is not None:
            s_view = 1.0 if prev.frame.to_car([viewer_xy])[0][1] > 0 else -1.0
        s_new = (1.0 if newF.to_car([viewer_xy])[0][1] > 0 else -1.0) if viewer_xy is not None else s_view
        near_new = newF.to_world([[0.0, s_new * vm.width / 2]])[0]
        n = np.array([-math.sin(yaw), math.cos(yaw)])
        near_prev_c = np.array([0.0, s_view * prev.width / 2])
        off = float((near_new - prev.frame.to_world([near_prev_c])[0]) @ n)
        off = float(np.clip(off, -max_side, max_side))                 # 옆면 쪽만, 작게
        c = prev.frame.c + n * off
        yaw = prev.frame.yaw if abs(math.atan2(math.sin(yaw - prev.frame.yaw), math.cos(yaw - prev.frame.yaw))) > math.radians(3) else yaw
        how = "side only"
    if float(np.linalg.norm(c - prev.frame.c)) > max_move:            # 서 있는 차가 한 번에 10 cm 넘게 움직였을 리 없음 -> 관측이 틀림
        c, yaw, how = prev.frame.c.copy(), prev.frame.yaw, "rejected (move %.2f m)" % float(np.linalg.norm(c - prev.frame.c))
    F = M.VehicleFrame(c, yaw)

    def _reexpress(d, src):                                            # 문 하나를 src 좌표계에서 새 좌표계 F 로
        hw = src.to_world([d["hinge"]])[0]
        dw = src.R @ np.asarray(d["dir"], float)
        dd = dict(d)
        dd["hinge"] = F.to_car([hw])[0]
        dd["dir"] = F.R.T @ dw
        dd["panel"] = M.door_panel(dd["hinge"], dd["dir"], dd["length"])
        dd["opening_center"] = F.to_car([src.to_world([d["opening_center"]])[0]])[0]
        return dd
    # [수정] 문도 믿을 만할 때만 갱신 (차는 서 있음): 직전 문 유지, 같은 문의 믿을 만한 새 관측만 교체,
    #        새로 보인 문은 경첩 정합이 성공했을 때만 추가 (20회차: 바짝 붙어 본 엉터리 문이 모델을 덮어써 다음 문을 못 찾음)
    trusted = how.startswith("hinge")
    new_by_prev = {}
    used_new = set()
    for i, d in enumerate(vm.doors):
        hw = newF.to_world([d["hinge"]])[0]
        for j, q in enumerate(prev.doors):
            qw = prev.frame.to_world([q["hinge"]])[0]
            if float(np.linalg.norm(hw - qw)) < tol and abs(d["angle_deg"] - q["angle_deg"]) < max_dangle \
                    and abs(d["length"] - q["length"]) < max_dlen:
                new_by_prev[j] = i
                used_new.add(i)
                break
    doors = []
    for j, q in enumerate(prev.doors):
        if trusted and j in new_by_prev:
            doors.append(_reexpress(vm.doors[new_by_prev[j]], newF))
        else:
            doors.append(_reexpress(q, prev.frame))
    for i, d in enumerate(vm.doors):
        if i in used_new:
            continue
        hw = newF.to_world([d["hinge"]])[0]
        clash = any(float(np.linalg.norm(hw - F.to_world([q["hinge"]])[0])) < tol for q in doors)
        good = (40.0 <= d["angle_deg"] <= 89.0 and 0.7 <= d["length"] <= 1.3 and d.get("yolo")
                and (viewer_xy is None or float(np.linalg.norm(np.asarray(viewer_xy) - hw)) > 1.0))
        if not clash and (trusted or good):                            # 정합 실패여도 떨어져서 본 그럴듯한 새 문은 추가
            doors.append(_reexpress(d, newF))
    out = VehicleModel(F, max(vm.length, prev.length), max(vm.width, prev.width) if vm.partial else vm.width, doors, vm.n_pts)
    out.partial = vm.partial and prev.partial
    out.anchor = how
    return out


def look_goal(model, door, standoff, r_robot, margin=0.10, seg=8):
    """문 앞 접근 목표 (차 좌표). 열린 구멍 구간(경첩 ~ 경첩 + 문 길이, 판이 눕는 쪽)을 따라 옆면에서 standoff 이상 떨어진
    후보 중 '모든 장애물 ⊕ 로봇(반경 + margin)' 바깥이면서 구멍 중심·옆면에 가장 가까운 자리. 바라보는 방향 = 차 안쪽.
    반환 (goal (2,), yaw) 또는 (None, None)."""
    s = 1.0 if door["side"] == "L" else -1.0
    along = 1.0 if door["dir"][0] >= 0 else -1.0
    hx, Ld = door["hinge"][0], door["length"]
    infl = [M.minkowski_disc(o, r_robot + margin, seg) for o in model.obstacles()]
    oc = hx + along * Ld / 2
    best, bs = None, -1e9
    for f in np.linspace(0.15, 1.0, 18):                              # 구멍 구간을 따라
        x = hx + along * f * Ld
        for k in np.arange(0.0, 0.9, 0.05):                            # 옆면에서 바깥으로
            y = s * (model.width / 2 + standoff + r_robot + k)
            g = np.array([x, y])
            if not M.free(g, infl):
                continue
            sc = -abs(x - oc) - 0.8 * k
            if sc > bs:
                best, bs = g, sc
            break                                                      # 이 x 에서 가장 안쪽 자리만
    if best is None:
        return None, None
    return best, math.atan2(-s, 0.0)
