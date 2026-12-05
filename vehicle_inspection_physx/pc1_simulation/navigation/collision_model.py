# -*- coding: utf-8 -*-
"""[2026-12-04 사용자 승인 "A방향으로 만들어 / 진행해줘"] 그리퍼 충돌 판정: 구(sphere) 모델 + 정확한 최근접 거리.
설계: /home/rokey/robot/GRASP_COLLISION_DESIGN.md, 기준: /home/rokey/robot/GRASP_CRITERIA.md (P1 거리 한 방법, P2 부위마다 한 여유, P3 계획 = 실행).

비유: 로봇에 빈틈없는 '구슬 옷'(메시를 모두 덮는 구)을 입히고, 관절값으로 구슬 위치를 계산(URDF 순기구학)한 뒤,
구슬마다 가장 가까운 장애물 점까지 줄자(KD 트리)로 잰다. 여유 = 거리 - 구 반지름 - 거리 오차 상한.

시뮬레이터 정답값은 쓰지 않는다: 입력은 URDF, 관절값, 센서 점(라이다·깊이)뿐 -> 실제 로봇에서도 같은 방법 (오차 상한만 다름).
근거: CHOMP (Ratliff et al. 2009), cuRobo (Sundaralingam et al. 2023) 의 구 모델 + 거리 판정, MoveIt 의 URDF 충돌 모델.
"""
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ""
URDF_PATH = os.path.normpath(os.path.join(_HERE, "..", "..", "external", "Downloads", "stretch4_urdf_v6", "urdf", "stretch4_sg4_omni.urdf")) if _HERE else ""

COLL_PRM = dict(
    use=False,          # 계획에 연결하기 전까지 False (지금 판정과 나란히 비교)
    voxel=0.003,        # 문 주변 점 중복 제거 칸 [m]. 같은 칸 안 버린 점까지 거리 <= 칸 대각선
    err=0.003 * math.sqrt(3.0),   # 거리 오차 상한 [m] = 칸 대각선 (시뮬). 실제 로봇은 센서 잡음·보정 오차를 더함
    m_base=0.07,        # [사용자 결정 2026-12-04 "제안대로"] 베이스·마스트 여유 7 cm (주행기와 같음)
    m_arm=0.05,         # 팔·리프트·손목 여유 (PRM m_arm 과 같음)
    m_hand=0.015,       # [사용자 결정 2026-12-04 "제안대로"] 손가락·쥔 캔 여유
    box=(1.2, 1.2, 1.9),          # 문 주변 점 상자 반폭 x, y [m], 높이 상한 [m]
    step=0.01,          # 동작 보간: 구 하나가 한 번에 움직이는 최대 거리 [m]
    sample=0.003,       # 메시 표면 샘플 간격 [m] (구가 샘플 사이 면까지 덮도록 반지름에 더함)
    k_max=400,          # 링크당 구 최대 개수
    item_err=0.015,     # 집을 물품을 장애물에서 뺄 때 측정 오차 [m] (12-04 측정 오차 3~11 mm)
    pre_phi=(0.0, 20.0, -20.0, 40.0, -40.0),   # 진입 방향 후보 [deg] (approach_line 과 같은 생각)
    pre_d=(0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80),   # 진입 시작점 거리 후보 [m]
    n_pick=3,           # 통과 후보 이만큼 모이면 멈춤 (1~3순위)
    groups=("arm", "hand"),  # [2026-12-04 P1·P3] 구로 판정할 부위. 베이스·마스트·머리(base)는 주행기와 같은 base_clear(실제 점, 7 cm 규칙)로 판정
                        #   [이전] 베이스도 구로 판정 -> 베이스 구가 메시보다 최대 5 cm 부풀어 실제 요구 여유가 7 -> 12 cm (뒷문 세운 캔: base_link 충돌 235/400)
    t_max=60.0,         # 충돌 검사 시간 상한 [s] (넘으면 그때까지 찾은 후보로)
    # [2026-12-04 시험 7-③] 점 간격 오차: 실제 면은 가장 가까운 점보다 '점 사이 간격' 만큼 더 가까울 수 있음.
    #   라이다만 쓴 시험에서 바퀴에 닿은 순간 예측 여유 +7.2 mm (불합격). 점마다 이웃 점까지 거리(간격 s)를 재서 s/sqrt(2) 를 그 점의 오차로 더함.
    #   점이 듬성한 곳(어두운 면, 먼 면)은 자동으로 더 조심. 규칙이 아니라 측정 오차 (GRASP_CRITERIA P6).
    spacing=True,
    workers=8,          # [2026-12-04 속도] 거리 나무(cKDTree) 질의 병렬 수. 판정 값은 같음 (같은 점·같은 거리). 24 코어 중 일부만 (시뮬과 나눠 씀)
    sp_k=3,             # 이웃 점 수 (간격 = 이웃 sp_k 개 거리의 중앙값)
    sp_cap=0.03,        # 간격 오차 상한 [m] (외딴 점 하나 때문에 과하게 막히지 않게)
)

# 링크 -> 부위 (여유 값을 고르는 기준). 여기에 없는 링크(바퀴 롤러, 센서 프레임)는 모델에 넣지 않음.
GROUP = {
    "base_link": "base", "mast_link": "base", "head_link": "base",
    "lift_link": "arm", "arm_l0_link": "arm", "arm_l1_link": "arm", "arm_l2_link": "arm", "arm_l3_link": "arm", "arm_l4_link": "arm",
    "wrist_link": "arm", "wrist_yaw_link": "arm", "wrist_pitch_link": "arm", "wrist_roll_link": "arm",
    "gripper_camera_link": "arm", "wrist_aruco_link": "arm", "wrist_reflector_link": "arm",
    "tool_attachment_site_link": "arm", "quick_connect_interface_link": "arm",
    "gripper_finger_right_link": "hand", "gripper_fingertip_right_link": "hand", "aruco_fingertip_right_link": "hand",
    "gripper_finger_left_link": "hand", "gripper_fingertip_left_link": "hand", "aruco_fingertip_left_link": "hand",
}
R_TARGET = dict(base=0.05, arm=0.015, hand=0.006)   # 부위별 구 반지름 상한 [m]. [처음] base 0.10, arm 0.035, hand 0.012 -> 메시 밖으로 팔 최대 3 cm, 손가락 1.4 cm 부풂
# 링크마다 실제 목표 = min(부위 상한, 링크 가장 얇은 폭/2 x 1.4) (0.006 이상): 얇은 손가락(14 mm)·마스트(41 mm) 에 큰 구가 씌워져
#   실제보다 수 cm 부푸는 것을 막음 (처음 만든 모델: 손가락 구 18 mm, 마스트 96 mm).
THIN_K = 1.4


# ---------------------------------------------------------------------------------------------- 변환
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    T = np.eye(4); T[:3, :3] = _rpy(*rpy); T[:3, 3] = xyz
    return T


def _axis_angle(ax, a):
    ax = np.asarray(ax, float); ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _origin(el):
    o = el.find("origin")
    if o is None:
        return _tf()
    return _tf([float(v) for v in o.get("xyz", "0 0 0").split()], [float(v) for v in o.get("rpy", "0 0 0").split()])


# ---------------------------------------------------------------------------------------------- URDF
class Robot:
    """URDF 의 관절 사슬과 충돌 메시. fk() 는 base_footprint 를 지면 (x, y, yaw) 에 두고 링크별 4x4 월드 변환을 돌려준다."""

    def __init__(self, path=None):
        self.path = path or URDF_PATH
        root = ET.parse(self.path).getroot()
        self.joints = {}                 # child link -> dict
        for j in root.findall("joint"):
            c = j.find("child").get("link")
            if "wheel" in c or "roller" in c:
                continue
            ax = j.find("axis")
            lim = j.find("limit")
            self.joints[c] = dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), T=_origin(j),
                                  axis=np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([1.0, 0, 0]),
                                  lo=float(lim.get("lower", 0)) if lim is not None else 0.0, hi=float(lim.get("upper", 0)) if lim is not None else 0.0)
        self.meshes = {}                 # link -> (abs path, T_link_mesh, scale)
        base = os.path.dirname(self.path)
        for l in root.findall("link"):
            n = l.get("name")
            if n not in GROUP:
                continue
            for c in l.findall("collision"):
                m = c.find("geometry").find("mesh")
                if m is None:
                    continue
                sc = [float(v) for v in m.get("scale", "1 1 1").split()]
                self.meshes[n] = (os.path.normpath(os.path.join(base, m.get("filename"))), _origin(c), np.array(sc))
        self.order = self._topo()

    def _topo(self):
        out, seen = [], {"base_footprint"}
        todo = list(self.joints)
        while todo:
            nxt = []
            for c in todo:
                if self.joints[c]["parent"] in seen:
                    out.append(c); seen.add(c)
                else:
                    nxt.append(c)
            if len(nxt) == len(todo):
                break
            todo = nxt
        return out

    def fk(self, q, base=(0.0, 0.0, 0.0), z0=0.0):
        """q: {관절 이름: 값} (없는 관절 0). base: base_footprint 의 지면 (x, y, yaw). 반환 {link: 4x4 월드}."""
        T0 = np.eye(4); T0[:3, :3] = _rpy(0, 0, base[2]); T0[:3, 3] = (base[0], base[1], z0)
        W = {"base_footprint": T0}
        for c in self.order:
            j = self.joints[c]
            T = W[j["parent"]] @ j["T"]
            v = float(q.get(j["name"], 0.0))
            if j["type"] == "prismatic":
                M = np.eye(4); M[:3, 3] = j["axis"] * v; T = T @ M
            elif j["type"] in ("revolute", "continuous"):
                M = np.eye(4); M[:3, :3] = _axis_angle(j["axis"], v); T = T @ M
            W[c] = T
        return W


# ---------------------------------------------------------------------------------------------- 구 모델
def fit_spheres(points, r_target, pad, k_max=24, seed=0):
    """표면 샘플 points (링크 좌표) 를 모두 포함하는 구들. 각 구 반지름 = 맡은 점까지 최대 거리 + pad (샘플 사이 면까지).
    k 를 1 부터 늘려 최대 반지름이 r_target 이하가 되면 멈춤 (k_max 까지)."""
    from scipy.cluster.vq import kmeans2
    P = np.asarray(points, float)
    best = None
    for k in range(1, k_max + 1):
        if k == 1:
            C = P.mean(0, keepdims=True); lab = np.zeros(len(P), int)
        else:
            C, lab = kmeans2(P, k, minit="++", seed=seed, iter=30)
        C2, R = [], []
        for i in range(len(C)):
            m = lab == i
            if not m.any():
                continue
            c = P[m].mean(0)
            C2.append(c); R.append(float(np.linalg.norm(P[m] - c, axis=1).max()) + pad)
        C2, R = np.array(C2), np.array(R)
        best = (C2, R)
        if R.max() <= r_target:
            break
    # 덮기 확인: 모든 점이 어떤 구 안 (pad 빼고) -> 아니면 예외 (메시가 빠지면 안 됨)
    d = np.linalg.norm(P[:, None, :] - best[0][None], axis=2) - (best[1][None] - pad)
    assert (d.min(1) <= 1e-9).all(), "sphere cover failed"
    return best


def bulge(mesh, C, R, n=200):
    """구가 메시 밖으로 부푼 정도 [m]: 구 표면 점 중 다른 구 안에 묻히지 않은 점에서 메시 표면까지 거리 (max, mean). 클수록 실제보다 일찍 '닿음'."""
    import trimesh
    rng = np.random.default_rng(0)
    U = rng.normal(size=(n, 3)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    S = (C[:, None, :] + R[:, None, None] * U[None]).reshape(-1, 3)
    inside = (np.linalg.norm(S[:, None, :] - C[None], axis=2) < R[None] - 1e-6).any(1)
    S = S[~inside]
    if len(S) == 0:
        return (0.0, 0.0)
    d = trimesh.proximity.closest_point(mesh, S[:4000])[1]
    return (round(float(d.max()), 4), round(float(d.mean()), 4))


class SphereModel:
    """링크별 구 (링크 좌표 중심, 반지름, 부위). build() 는 처음 한 번 메시에서 만들고 .npz 로 저장."""

    def __init__(self, robot, cache=None):
        self.robot = robot
        self.cache = cache or os.path.join(os.path.dirname(robot.path), "spheres_v1.npz")
        self.links = {}                  # link -> (C (k,3), R (k,), group)

    def build(self, force=False):
        if not force and os.path.exists(self.cache) and os.path.getmtime(self.cache) >= os.path.getmtime(self.robot.path):
            z = np.load(self.cache, allow_pickle=True)
            self.links = z["links"].item()
            return self
        import trimesh
        info = {}
        for n, (f, T, sc) in self.robot.meshes.items():
            m = trimesh.load(f, force="mesh")
            m.apply_scale(sc)
            m.apply_transform(T)
            cnt = int(min(40000, max(200, m.area / COLL_PRM["sample"] ** 2)))
            S = np.vstack([m.vertices, trimesh.sample.sample_surface_even(m, cnt)[0]])
            g = GROUP[n]
            r_t = max(0.006, min(R_TARGET[g], 0.5 * float(np.sort(m.extents)[0 if m.extents.min() > 0.004 else 1]) * THIN_K))
            C, R = fit_spheres(S, r_t, COLL_PRM["sample"], COLL_PRM["k_max"])
            self.links[n] = (C, R, g)
            info[n] = dict(k=len(R), r_t=round(r_t, 4), r_max=round(float(R.max()), 4), extent=np.round(m.extents, 3).tolist(), bulge=bulge(m, C, R))
        np.savez(self.cache, links=np.array(self.links, dtype=object))
        self.info = info
        return self

    def prep(self, cell=0.04):
        """[2026-12-04 속도] 거친 구: 링크마다 구 중심을 cell 칸으로 묶어, 묶인 작은 구를 모두 감싸는 큰 구 하나 (중심 = 평균, 반지름 = 최대 |c_i - c| + r_i).
        큰 구로 여유가 충분하면 안의 작은 구도 모두 충분 (감싸므로 정확한 하한) -> 작은 구 정밀 검사는 큰 구가 걸린 곳만. 판정 결과는 같음."""
        names = list(self.links)
        self.lnames = names
        Cl, Rr, Gg, Li, Cc, Rc, CG, CL, par = [], [], [], [], [], [], [], [], []
        for k, n in enumerate(names):
            C, R, g = self.links[n]
            key = np.floor(C / cell).astype(np.int64)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            base_idx = len(Cc)
            for j in range(int(inv.max()) + 1):
                m_ = inv == j
                c = C[m_].mean(0)
                Cc.append(c); Rc.append(float((np.linalg.norm(C[m_] - c, axis=1) + R[m_]).max())); CG.append(g); CL.append(k)
            Cl.append(C); Rr.append(R); Gg += [g] * len(R); Li += [k] * len(R); par.append(inv + base_idx)
        self.Cl, self.R, self.G, self.Li = np.vstack(Cl), np.concatenate(Rr), np.array(Gg), np.array(Li)
        self.Cc, self.Rc, self.CG, self.CLi, self.par = np.array(Cc), np.array(Rc), np.array(CG), np.array(CL), np.concatenate(par)
        self.Lname = np.array(names)[self.Li]
        return self

    def tf_arrays(self, W):
        """링크별 회전·이동 (lnames 순서). 없는 링크는 멀리 (판정에서 빠지게)."""
        Rs = np.zeros((len(self.lnames), 3, 3)); ts = np.full((len(self.lnames), 3), 1e3)
        for k, n in enumerate(self.lnames):
            T = W.get(n)
            if T is not None:
                Rs[k] = T[:3, :3]; ts[k] = T[:3, 3]
        return Rs, ts

    def world(self, W):
        """FK 결과 W 로 구를 월드로. 반환 C (N,3), R (N,), G (N,) 부위 문자열, L (N,) 링크 이름."""
        Cs, Rs, Gs, Ls = [], [], [], []
        for n, (C, R, g) in self.links.items():
            T = W.get(n)
            if T is None:
                continue
            Cs.append(C @ T[:3, :3].T + T[:3, 3]); Rs.append(R); Gs += [g] * len(R); Ls += [n] * len(R)
        return np.vstack(Cs), np.concatenate(Rs), np.array(Gs), np.array(Ls)


def held_spheres(center, axis, length, radius, err=0.0):
    """쥔 원통(캔)을 덮는 구들: 축을 따라 간격 s, 반지름 sqrt(r^2 + (s/2)^2) (+ 측정 오차)."""
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    s = max(radius, 0.01)
    n = int(math.ceil(length / s)) + 1
    t = np.linspace(-length / 2, length / 2, n)
    C = np.asarray(center, float)[None] + t[:, None] * a[None]
    R = np.full(n, math.sqrt(radius ** 2 + (length / (n - 1) / 2) ** 2) + err)
    return C, R


# ---------------------------------------------------------------------------------------------- 장애물 점
class DoorCloud:
    """문 주변 상자 안 장애물 점 (라이다·깊이). voxel 칸으로 중복만 제거 -> 거리 오차 <= 칸 대각선 (COLL_PRM err)."""

    def __init__(self, center_xy, yaw=0.0):
        self.c = np.asarray(center_xy, float)
        self.yaw = float(yaw)
        self.P = np.zeros((0, 3))
        self._keys = set()
        self._tree = None
        self.items = []                  # 장애물에서 뺄 집을 물품 원통들

    def add(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        bx, by, zt = COLL_PRM["box"]
        d = P[:, :2] - self.c
        m = (np.abs(d[:, 0]) < bx) & (np.abs(d[:, 1]) < by) & (P[:, 2] > 0.03) & (P[:, 2] < zt)
        P = P[m]
        if len(P) == 0:
            return 0
        k = np.floor(P / COLL_PRM["voxel"]).astype(np.int64)
        new = []
        for i, kk in enumerate(map(tuple, k)):
            if kk not in self._keys:
                self._keys.add(kk); new.append(i)
        if new:
            self.P = np.vstack([self.P, P[new]]); self._tree = None
        return len(new)

    def grow_item(self, center, axis, length, radius, err, gap=0.01, ext_max=0.05):
        """[2026-12-04] 잰 원통 끝에 붙은 점(뚜껑·노즐: 가늘어 측정에서 빠짐)을 물품으로 이어 봄. 반환 (center, length).
        원통 반지름 + err 안, 끝에서 축 방향으로 점이 gap 이하 간격으로 이어지는 데까지 (최대 ext_max). 받침면 쪽(아래 끝)은 늘리지 않음
        (축이 수평에 가까우면 양 끝). 근거: 12-04 실제 흐름 잰 윗끝 0.753~0.768, 실제 0.778 -> 남은 뚜껑 점과 '자기 캔 충돌' (S6 held 130 건)."""
        a = np.asarray(axis, float); a = a / np.linalg.norm(a)
        c = np.asarray(center, float)
        P = self.P
        if len(P) == 0:
            return c, float(length)
        v = P - c
        t = v @ a
        rad = np.linalg.norm(v - t[:, None] * a, axis=1)
        col = rad <= radius + err
        ends = (1.0, -1.0) if abs(a[2]) < 0.3 else ((1.0,) if a[2] > 0 else (-1.0,))
        lo, hi = -length / 2.0, length / 2.0
        for sgn in ends:
            u = np.sort(sgn * t[col & (sgn * t > length / 2.0 - gap) & (sgn * t <= length / 2.0 + ext_max)])
            reach = length / 2.0
            for x in u:
                if x - reach > gap:
                    break
                reach = max(reach, x)
            if sgn > 0:
                hi = reach
            else:
                lo = -reach
        return c + a * (lo + hi) / 2.0, float(hi - lo)

    def view(self, items):
        """[2026-12-04] 같은 점, 다른 '뺄 물품' (예: 쥔 뒤에는 뚜껑·노즐까지 물품). 점 배열은 함께 쓰고 거리 나무만 따로."""
        import copy
        v = copy.copy(self)
        v.items = list(items); v._tree = None; v.held_view = None
        return v

    def set_items(self, items):
        """items: [(center3, axis3, length, radius, err)] -> 이 원통(+err) 안 점은 거리 계산에서 뺌."""
        self.items = list(items); self._tree = None

    def _pts(self):
        P = self.P
        for c, a, L, r, e in self.items:
            a = np.asarray(a, float); a = a / np.linalg.norm(a)
            v = P - np.asarray(c, float)
            t = v @ a
            rad = np.linalg.norm(v - t[:, None] * a, axis=1)
            P = P[~((np.abs(t) <= L / 2 + e) & (rad <= r + e))]
        return P

    def cyl_clearance(self, center, axis, length, radius, err=0.0, ub=None, thr=0.115):
        """[2026-12-04 P1] 쥔 원통(캔)의 여유 [m] = 점에서 원통 표면까지 정확한 거리 - 물품 오차 - 칸 오차 - 그 점의 간격 오차.
        덮는 구(held_spheres)로 먼저 거름: 구 값은 원통 값의 하한이라, 구가 thr(손 여유 + 점수 상한 0.10) 이상이면 정밀 계산 없이 그 값.
        [이전] 덮는 구 값을 그대로 씀 -> 구가 캔 끝보다 약 4.4 cm(반지름 + 오차) 튀어나와, 받침면에서 7 cm 들어 올린 캔도 '충돌'
        (앞문 세운 캔: S7 팔 접기 held 실패 36건 모두 캔 아래 시트 면 z 0.582)."""
        Ch, Rh = held_spheres(center, axis, length, radius, err)
        cs = self.clearance(Ch, Rh, ub)
        need = cs < thr
        if not need.any():
            return float(cs.min())
        t, P_, sp = self.tree()
        idx = set()
        for lst in t.query_ball_point(Ch[need], Rh[need] + thr + COLL_PRM["err"] + COLL_PRM["sp_cap"], workers=COLL_PRM.get("workers", 1)):
            idx.update(lst)
        if not idx:
            return float(max(cs.min(), thr))
        idx = np.fromiter(idx, int)
        a = np.asarray(axis, float); a = a / np.linalg.norm(a)
        v = P_[idx] - np.asarray(center, float)
        s = v @ a
        rad = np.linalg.norm(v - s[:, None] * a, axis=1)
        ax_o = np.abs(s) - length / 2.0
        rd_o = rad - radius
        d = np.where((ax_o <= 0) & (rd_o <= 0), np.maximum(ax_o, rd_o), np.hypot(np.maximum(ax_o, 0.0), np.maximum(rd_o, 0.0)))
        c = d - err - COLL_PRM["err"] - sp[idx]
        return float(min(c.min(), max(cs.min(), thr)))

    def tree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            P = self._pts()
            t = cKDTree(P) if len(P) else None
            sp = np.zeros(len(P))
            if t is not None and COLL_PRM.get("spacing") and len(P) > COLL_PRM["sp_k"]:
                dk, _ = t.query(P, k=COLL_PRM["sp_k"] + 1, workers=COLL_PRM.get("workers", 1))
                sp = np.minimum(np.median(dk[:, 1:], axis=1) / math.sqrt(2.0), COLL_PRM["sp_cap"])
            self._tree = (t, P, sp)
        return self._tree

    def clearance(self, C, R, ub=None):
        """구마다 여유 [m] = 가장 가까운 점까지 거리 - 반지름 - 오차 상한(칸) - 그 점의 간격 오차. 점이 없으면 9.9.
        ub [2026-12-04 속도]: 이 거리 안의 점만 찾음 (판정에 필요한 거리까지만; 그보다 멀면 9.9 = 충분히 멂). 16 ms -> 1.9 ms (구 3,808, 점 26 만)."""
        t, P_, sp = self.tree()
        if t is None or len(R) == 0:
            return np.full(len(R), 9.9)
        # [2026-12-04 속도] workers: 질의를 여러 코어로 (뒷문 점 38 만 개에서 한 번 19 ms, 계획 시간의 97 %). [이전] workers 없음 (1 코어)
        if ub is None:
            d, i = t.query(C, workers=COLL_PRM.get("workers", 1))
        else:
            d, i = t.query(C, distance_upper_bound=float(ub), workers=COLL_PRM.get("workers", 1))
        far = ~np.isfinite(d)
        i = np.where(far, 0, i)
        out = d - R - COLL_PRM["err"] - sp[i]
        out[far] = 9.9
        return out


# ---------------------------------------------------------------------------------------------- 판정
_ROBOT = {}


def model():
    """URDF + 구 모델 (처음 한 번 만들고 캐시)."""
    if "m" not in _ROBOT:
        r = Robot()
        _ROBOT["r"] = r
        m = SphereModel(r).build()
        m.links = {n: v for n, v in m.links.items() if v[2] in COLL_PRM.get("groups", ("base", "arm", "hand"))}   # [2026-12-04] 판정 부위만
        _ROBOT["m"] = m.prep()
    return _ROBOT["r"], _ROBOT["m"]


def margin_of(G):
    return np.where(G == "base", COLL_PRM["m_base"], np.where(G == "hand", COLL_PRM["m_hand"], COLL_PRM["m_arm"]))


def pose_clearance(cloud, q, base, held=None, z0=0.0, after_grasp=False):
    """한 자세의 판정. 반환 dict(ok, worst (여유 - 부위 여유, 가장 작은 값), link, group, by_group {부위: 최소 여유}).
    held: None / (center, axis, length, radius, err) 월드 / dict(link, c, a, L, r, e) 링크 좌표 (손과 함께 움직이는 쥔 물품)."""
    # [2026-12-04 사용자 확인 "손이 건드려서 넘어진거네"] 쥐기 전에는 잰 몸통만 물품 (뚜껑·노즐 점 = 장애물: 손이 위에서 내려오다 노즐을 침),
    #   쥔 뒤(held 있음 또는 들기 구간 after_grasp)에는 뚜껑·노즐까지 물품 (함께 움직임) -> cloud.held_view.
    #   [이전] 모든 단계에서 늘린 원통을 뺌 -> 위에서 잡기가 노즐을 지나도 통과, 실제로 캔이 넘어짐 (실제 집기 2·3번).
    if held == "full" or after_grasp == "full":                     # [2026-12-04 근본 해법 1구간] 진입점까지: 물품 전체 = 장애물 (MoveIt: 물체 접촉 허용은 마지막 접근만)
        held = None
        if getattr(cloud, "full_view", None) is not None:
            cloud = cloud.full_view
    elif (held is not None or after_grasp) and getattr(cloud, "held_view", None) is not None:
        cloud = cloud.held_view
    r, m = model()
    W = r.fk(q, base, z0)
    if isinstance(held, dict):
        T = W[held["link"]]
        held = (T[:3, :3] @ held["c"] + T[:3, 3], T[:3, :3] @ held["a"], held["L"], held["r"], held["e"])
    # [2026-12-04 속도] 거친 구 먼저 -> 걸린 큰 구 안의 작은 구만 정밀. 큰 구 값은 작은 구 값의 하한이라 판정은 같음.
    #   [이전] C, R, G, L = m.world(W); c = cloud.clearance(C, R) (작은 구 3,808 개 전부)
    ub = float(m.Rc.max()) + max(COLL_PRM["m_base"], COLL_PRM["m_arm"], COLL_PRM["m_hand"]) + 0.10 + COLL_PRM["err"] + COLL_PRM["sp_cap"]
    Rs, ts = m.tf_arrays(W)
    Ccw = np.einsum("nij,nj->ni", Rs[m.CLi], m.Cc) + ts[m.CLi]
    cc = cloud.clearance(Ccw, m.Rc, ub)
    bad = (cc - margin_of(m.CG)) < 0.10                          # 점수 항(여유 0.10 까지)도 정확하게: 0.10 안쪽이면 정밀
    c = cc[m.par].copy()
    need = bad[m.par]
    if need.any():
        li = m.Li[need]
        Cw = np.einsum("nij,nj->ni", Rs[li], m.Cl[need]) + ts[li]
        c[need] = cloud.clearance(Cw, m.R[need], ub)
    G, L = m.G, m.Lname
    if held is not None:
        # [2026-12-04 P1] 쥔 캔은 원통까지 정확한 거리 (한 값). [이전] 덮는 구 여유 (끝이 약 4.4 cm 부풂)
        c = np.concatenate([c, [cloud.cyl_clearance(*held, ub=ub, thr=COLL_PRM["m_hand"] + 0.10)]])
        G = np.concatenate([G, ["hand"]]); L = np.concatenate([L, ["held"]])
    s = c - margin_of(G)
    i = int(np.argmin(s))
    byg = {g: round(float(c[G == g].min()), 4) for g in ("base", "arm", "hand") if (G == g).any()}
    return dict(ok=bool(s[i] >= 0.0), worst=float(s[i]), link=str(L[i]), group=str(G[i]), by_group=byg)


def _pick_view(cloud, held, after_grasp):
    """pose_clearance 와 같은 규칙으로 판정할 점 묶음(view)과 쥔 물품을 고름."""
    if held == "full" or after_grasp == "full":
        return (cloud.full_view if getattr(cloud, "full_view", None) is not None else cloud), None
    if (held is not None or after_grasp) and getattr(cloud, "held_view", None) is not None:
        return cloud.held_view, held
    return cloud, held


def pose_clearance_many(cloud, reqs, z0=0.0):
    """[2026-12-04 속도] 여러 자세를 한꺼번에: pose_clearance 와 같은 계산(같은 구·같은 점·같은 거리)을 점 묶음별로 모아
    거리 나무 질의를 몇 번만 함 (자세마다 2~3 번 -> 경로마다 view 수 x 2 번). reqs: [(q, base, held, after_grasp)]. 반환: pose_clearance 결과 목록.
    [이전] path_clearance 가 자세마다 pose_clearance (뒷문 점 38 만 개: 질의 3,292 번 = 계획 시간의 97 %)."""
    r, m = model()
    ub = float(m.Rc.max()) + max(COLL_PRM["m_base"], COLL_PRM["m_arm"], COLL_PRM["m_hand"]) + 0.10 + COLL_PRM["err"] + COLL_PRM["sp_cap"]
    P = []
    for q, base, held, ag in reqs:
        v, h = _pick_view(cloud, None if isinstance(held, str) else held, ag)   # path_clearance 와 같게: 글자 표시(구간 중간의 "full"/"lift")는 None, 점 묶음은 구간 끝 기준 ag 로
        W = r.fk(q, base, z0)
        if isinstance(h, dict):
            T = W[h["link"]]
            h = (T[:3, :3] @ h["c"] + T[:3, 3], T[:3, :3] @ h["a"], h["L"], h["r"], h["e"])
        elif isinstance(h, str):
            h = None
        Rs, ts = m.tf_arrays(W)
        P.append(dict(v=v, h=h, Rs=Rs, ts=ts, Ccw=np.einsum("nij,nj->ni", Rs[m.CLi], m.Cc) + ts[m.CLi]))
    groups = {}
    for i, p in enumerate(P):
        groups.setdefault(id(p["v"]), []).append(i)
    nC = len(m.Rc)
    for ids in groups.values():                                      # 거친 구: view 마다 한 번
        v = P[ids[0]]["v"]
        cc = v.clearance(np.vstack([P[i]["Ccw"] for i in ids]), np.tile(m.Rc, len(ids)), ub)
        for k, i in enumerate(ids):
            P[i]["cc"] = cc[k * nC:(k + 1) * nC]
    mc = margin_of(m.CG)
    for ids in groups.values():                                      # 걸린 큰 구 안의 작은 구: view 마다 한 번
        v = P[ids[0]]["v"]; Cs, Rr, owners = [], [], []
        for i in ids:
            p = P[i]
            c = p["cc"][m.par].copy(); need = ((p["cc"] - mc) < 0.10)[m.par]
            p["c"], p["need"] = c, need
            if need.any():
                li = m.Li[need]
                Cs.append(np.einsum("nij,nj->ni", p["Rs"][li], m.Cl[need]) + p["ts"][li]); Rr.append(m.R[need]); owners.append(i)
        if Cs:
            cf = v.clearance(np.vstack(Cs), np.concatenate(Rr), ub)
            o = 0
            for i, Cw in zip(owners, Cs):
                P[i]["c"][P[i]["need"]] = cf[o:o + len(Cw)]; o += len(Cw)
    out = []
    for p in P:
        c, G, L = p["c"], m.G, m.Lname
        if p["h"] is not None:
            c = np.concatenate([c, [p["v"].cyl_clearance(*p["h"], ub=ub, thr=COLL_PRM["m_hand"] + 0.10)]])
            G = np.concatenate([G, ["hand"]]); L = np.concatenate([L, ["held"]])
        s = c - margin_of(G)
        i = int(np.argmin(s))
        byg = {g: round(float(c[G == g].min()), 4) for g in ("base", "arm", "hand") if (G == g).any()}
        out.append(dict(ok=bool(s[i] >= 0.0), worst=float(s[i]), link=str(L[i]), group=str(G[i]), by_group=byg))
    return out


def path_clearance(cloud, waypoints, z0=0.0):
    """경유점 [(q, base, held)] 사이를 구 이동 <= step 이 되게 나눠 모두 판정. 첫 실패에서 멈춤.
    반환 dict(ok, worst, at (경유점 번호, 보간 비율), link, group)."""
    r, m = model()
    worst = dict(ok=True, worst=9.9)
    prev = None
    reqs, meta = [], []
    for k, wp in enumerate(waypoints):
        q, base, held = wp[0], wp[1], wp[2]                          # [2026-12-04] 4 번째 = 단계 이름 (있으면)
        ag = "full" if held == "full" else (isinstance(held, dict) or held == "lift")   # 구간 끝 기준: 진입점까지 / 쥔 뒤 / 마지막 접근(몸통만 뺌)
        if prev is None:
            segs = [(q, base, held, 1.0)]
        else:
            q0, b0, h0 = prev[0], prev[1], prev[2]
            C0 = m.world(r.fk(q0, b0, z0))[0]; C1 = m.world(r.fk(q, base, z0))[0]
            n = max(1, int(math.ceil(float(np.linalg.norm(C1 - C0, axis=1).max()) / COLL_PRM["step"])))
            segs = []
            for i in range(1, n + 1):
                t = i / n
                qi = {j: float(q0.get(j, 0.0)) * (1 - t) + float(q.get(j, 0.0)) * t for j in set(q0) | set(q)}
                dyaw = math.atan2(math.sin(base[2] - b0[2]), math.cos(base[2] - b0[2]))
                bi = (b0[0] * (1 - t) + base[0] * t, b0[1] * (1 - t) + base[1] * t, b0[2] + dyaw * t)
                segs.append((qi, bi, held if t >= 1.0 else h0, t))      # 구간 중간은 앞 경유점의 쥔 물품 상태
        for qi, bi, hi, t in segs:
            reqs.append((qi, bi, hi, ag)); meta.append((k, t, wp[3] if len(wp) > 3 else None))
        prev = (q, base, held)
    # [2026-12-04 속도] 경로의 모든 자세를 한꺼번에 판정한 뒤, 순서대로 보며 첫 실패에서 멈춤 (반환 값은 이전과 같음).
    #   [이전] 자세마다 pose_clearance(cloud, qi, bi, None if isinstance(hi, str) else hi, z0, after_grasp=ag) 를 부르고 첫 실패에서 바로 반환
    #   16 자세씩 묶음: 실패하는 경로는 실패한 묶음까지만 계산 (앞에서 멈추는 효과 유지)
    for j0 in range(0, len(reqs), 16):
        for res, (k, t, nm) in zip(pose_clearance_many(cloud, reqs[j0:j0 + 16], z0), meta[j0:j0 + 16]):
            res["name"] = nm
            if res["worst"] < worst["worst"]:
                worst = dict(res, at=(k, round(t, 3)))
            if not res["ok"]:
                return dict(worst, ok=False)
    return worst


# ---------------------------------------------------------------------------------------------- 집기 동작 경유점 (설계 3절, 실행 순서와 같게)
ARM_JN = ("arm_l1_joint", "arm_l2_joint", "arm_l3_joint", "arm_l4_joint")
STAGES = ("S1 진입 시작점", "S2 리프트 올림", "S3 직선 진입", "S4 손목 맞춤", "S5 팔 뻗기", "S6 들기", "S6 들린 자세", "S7 팔 접기", "S8 직선 후퇴", "S8 손목 수평")


def q_of(lift, ext, wrist=(0.0, 0.0, 0.0), fing=None):
    """실행 명령(stretch.arm_targets)과 같은 관절값: 팔 길이는 4 마디에 똑같이 나눔."""
    q = {"lift_joint": float(lift), "wrist_yaw_joint": float(wrist[0]), "wrist_pitch_joint": float(wrist[1]), "wrist_roll_joint": float(wrist[2])}
    for j in ARM_JN:
        q[j] = float(ext) / 4.0
    if fing is not None:
        q["gripper_finger_left_joint"] = q["gripper_finger_right_joint"] = float(fing)
    return q


def held_local(q, base, c3, axis, length, radius, err, z0=0.0, link="grasp_center_link"):
    """쥔 물품을 손(grasp_center_link) 좌표로: 쥐는 자세에서 한 번 계산하면 이후 손을 따라 움직임."""
    rob, _ = model()
    T = rob.fk(q, base, z0)[link]
    Ri, ti = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    return dict(link=link, c=Ri @ np.asarray(c3, float) + ti, a=Ri @ a, L=float(length), r=float(radius), e=float(err))


def grasp_waypoints(base_g, base_p, lift, ext, wrist, up, lift_travel, q_open, q_hold, held):
    """S1~S8 경유점 [(q, base, held)]. 들기 시작(S5->S6)은 물품이 받침면에서 떨어지는 구간이라 쥔 물품을 빼고 보고,
    들린 자세(S6) 부터 쥔 물품을 넣어 봄 (물품 바닥이 받침면에 닿아 있는 건 충돌이 아님)."""
    w0 = (0.0, 0.0, 0.0)
    lu = float(lift) + float(up)
    return [
        (q_of(lift_travel, 0.0, w0, q_open), base_p, None),
        (q_of(lift, 0.0, w0, q_open), base_p, None),
        (q_of(lift, 0.0, w0, q_open), base_g, None),
        (q_of(lift, 0.0, wrist, q_open), base_g, None),
        (q_of(lift, ext, wrist, q_open), base_g, None),
        (q_of(lu, ext, wrist, q_hold), base_g, "lift"),             # 들기: 쥔 물품은 빼고(받침면 접촉), 뚜껑·노즐은 함께 움직이므로 쥔 뒤 기준 [이전] None
        (q_of(lu, ext, wrist, q_hold), base_g, held),
        (q_of(lu, 0.0, wrist, q_hold), base_g, held),
        (q_of(lu, 0.0, wrist, q_hold), base_p, held),
        (q_of(lu, 0.0, w0, q_hold), base_p, held),
    ]


def grasp_waypoints_exec(base_g, base_p, lift, wrist, up, lift_travel, q_open, q_hold, held, approach):
    """[2026-12-04 사용자 "근본적인 해법 ... 이렇게 가자"] 실행(GraspTask: go_pre -> final_in -> align -> reach_tilt -> close -> lift_out) 순서 그대로의 경유점.
    approach = auto_core 의 tilt_approach 결과 (실행 reach_tilt 와 같은 함수): 진입점 (lift, arm) + 직선 n 단계.
    물품: 진입점까지 'full' (전체가 장애물), 직선 하강 None (잰 몸통만 뺌, 노즐 = 장애물), 들기 'lift', 쥔 뒤 held (노즐까지 물품).
    [이전] grasp_waypoints: 잡는 높이에서 팔을 수평으로 뻗기만 봄 (실행은 진입점 높이에서 뻗고 하강 -> 노즐을 쓸며 들어가 캔이 넘어짐, 실제 집기 2번)."""
    w0 = (0.0, 0.0, 0.0)
    (pl, pa), line = approach["pre"], approach["line"]
    l_g, a_g = line[-1]
    hi = max(float(pl), float(lift))
    lu = float(l_g) + float(up)
    wps = [
        (q_of(lift_travel, 0.0, w0, q_open), base_p, "full", "S1 진입 시작점"),
        (q_of(lift, 0.0, w0, q_open), base_p, "full", "S2 리프트 올림"),
        (q_of(lift, 0.0, w0, q_open), base_g, "full", "S3 직선 진입"),
        (q_of(hi, 0.0, w0, q_open), base_g, "full", "S4 리프트 (진입점 높이)"),
        (q_of(hi, 0.0, wrist, q_open), base_g, "full", "S4 손목 맞춤"),
        (q_of(pl, pa, wrist, q_open), base_g, "full", "S5 진입점까지 뻗기"),
    ]
    for i, (l_, a_) in enumerate(line):
        wps.append((q_of(l_, a_, wrist, q_open), base_g, None, "S5 직선 하강 %d/%d" % (i + 1, len(line))))
    wps += [
        (q_of(lu, a_g, wrist, q_hold), base_g, "lift", "S6 들기"),
        (q_of(lu, a_g, wrist, q_hold), base_g, held, "S6 들린 자세"),
        (q_of(lu, 0.0, wrist, q_hold), base_g, held, "S7 팔 접기"),
        (q_of(lu, 0.0, wrist, q_hold), base_p, held, "S8 직선 후퇴"),
        (q_of(lu, 0.0, w0, q_hold), base_p, held, "S8 손목 수평"),
    ]
    return wps


def path_check(cloud, wps, z0=0.0):
    """경유점 판정 (path_clearance) + 실패 단계 이름."""
    res = path_clearance(cloud, wps, z0)
    if "at" in res:
        _w = wps[res["at"][0]]
        res["stage"] = _w[3] if len(_w) > 3 else (STAGES[res["at"][0]] if res["at"][0] < len(STAGES) else str(res["at"][0]))
    return res
