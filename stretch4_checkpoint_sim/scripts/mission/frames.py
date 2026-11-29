"""차량 좌표계, 자리(P1~P5)·경유점 오프셋

차량 좌표계: 원점 = 차 중심, x = 차 앞쪽, y = 차 왼쪽, z = 위.
get_vehicle_frame() 만 차량 자세를 준다 (지금은 맵 상 차량 에셋 좌표 고정값 -> 나중에 접근 알고리즘 결과로 교체).

자리(로봇은 아래쪽 = 차 왼쪽(운전석 쪽, 시작 위치 쪽)에서 진입, 각 자리는 열린 문 개구부 바로 앞, 로봇은 차를 봄):
  P1 아래쪽 앞문 / P2 아래쪽 뒷문 / P3 후방(트렁크, 경유만) / P4 위쪽 뒷문 / P5 위쪽 앞문
오프셋 근거: 옆으로 1.45 m [기존 cobot 정적 검사: 팔 접은 그리퍼 끝이 차 옆면 밖].
  앞뒤 위치는 문마다 차 에셋에서 계산한 개구부 가운데 (닫힌 문짝이 차지하던 앞뒤 범위의 가운데, 좌우 대칭 가정 안 함).
  열린 문 끝 바깥 경유점은 옆으로 2.63 m (문 끝 약 1.99 m + 반지름 0.25 + 여유).
"""
import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from stretch_safe.config import SCENE

SIDE = 1.45          # [기존 cobot 정적 검사] 자리: 차 중심에서 옆으로 [m]
OUTSIDE = 2.63       # [기존 cobot 정적 검사] 열린 문 끝 바깥 경유점 [m]
TAIL_X = -3.20       # [선정] 후방 자리: 차 뒤 끝(약 -2.4 m)에서 0.8 m 뒤 (로봇 반지름 0.25 + 팔 접은 그리퍼 0.5 + 여유)
CORNER_X = (2.90, -3.20)   # [선정] 차를 돌아갈 때 앞·뒤 모서리 경유점 앞뒤 위치 (차 끝에서 0.5 m 이상)


@dataclass(frozen=True)
class Pose2:
    x: float
    y: float
    yaw: float           # rad

    def as_tuple(self):
        return (self.x, self.y, self.yaw)


@dataclass(frozen=True)
class VehicleFrame:
    x: float
    y: float
    yaw: float           # 차 앞쪽 방향 (월드 rad)

    def to_world(self, p: Pose2) -> Pose2:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose2(self.x + c * p.x - s * p.y, self.y + s * p.x + c * p.y, wrap(self.yaw + p.yaw))

    def to_vehicle_xy(self, xy):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        d = np.asarray(xy, float) - [self.x, self.y]
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def get_vehicle_frame() -> VehicleFrame:
    """차량 좌표계 (지금: 맵 상 차량 에셋 고정 좌표). 에셋 앞쪽은 -Y 이고 180° 돌려 놓았으므로 차 앞 = 월드 +Y."""
    x, y, _ = SCENE.car_pos
    model_front = -math.pi / 2                       # 에셋 앞쪽(-Y)
    return VehicleFrame(x, y, wrap(model_front + math.radians(SCENE.car_yaw_deg)))


DOOR_OF = {"P1": "door_fr", "P2": "door_rr", "P4": "door_rl", "P5": "door_fl"}   # 자리 -> 앞 문 (에셋 이름)


def door_ranges(scene=SCENE):
    """문마다 개구부 앞뒤 범위 (차량 x: 앞끝, 뒤끝). 차 에셋에서 닫힌 문짝 범위를 읽음.
    에셋 좌표: 앞 = -Y, 왼쪽 = +X (루트 rotateX 포함 월드 범위) -> 차량 x = -Y"""
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(scene.data_dir + scene.car_file)
    c = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
    out = {}
    for spot, d in DOOR_OF.items():
        b = c.ComputeWorldBound(st.GetPrimAtPath("/sonata/" + d)).ComputeAlignedRange()
        out[spot] = (float(-b.GetMax()[1]), float(-b.GetMin()[1]))
    return out


def interior_box(scene=SCENE):
    """차량 실내 상자 (차량 좌표 x, y, z 범위) = 차 에셋 /sonata/interior 의 경계 상자 [에셋 측정: x -1.70~1.05, y -0.80~0.80, z 0.285~1.36]"""
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(scene.data_dir + scene.car_file)
    b = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"]).ComputeWorldBound(st.GetPrimAtPath("/sonata/interior")).ComputeAlignedRange()
    mn, mx = b.GetMin(), b.GetMax()
    return dict(x=(float(-mx[1]), float(-mn[1])), y=(float(mn[0]), float(mx[0])), z=(float(mn[2]), float(mx[2])))


def interior_points(scene=SCENE):
    """차 에셋 실내 기준점 spot__* (차량 좌표 x, y, z)"""
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(scene.data_dir + scene.car_file)
    xc = UsdGeom.XformCache()
    out = {}
    for p in st.GetPrimAtPath("/sonata/interior").GetChildren():
        if p.GetName().startswith("spot__"):
            t = xc.GetLocalToWorldTransform(p).ExtractTranslation()
            out[p.GetName()[6:]] = (float(-t[1]), float(t[0]), float(t[2]))
    return out


# 기본 자리 (이전 cobot 정적 검사 값). 자리 찾기(spot_search) 결과로 apply_spots() 가 덮어씀
SPOTS: Dict[str, Pose2] = {
    "P1": Pose2(0.113, SIDE, -math.pi / 2),
    "P2": Pose2(-0.85, SIDE, -math.pi / 2),
    "P3": Pose2(TAIL_X, 0.0, 0.0),
    "P4": Pose2(-0.85, -SIDE, math.pi / 2),
    "P5": Pose2(0.113, -SIDE, math.pi / 2),
}
IS_FRONT = {"P1": True, "P2": False, "P4": False, "P5": True}
SLOW_SPOTS: Dict[str, float] = {}          # 2 cm 허용으로 정한 자리 -> 진입 속도
OUT: Dict[str, Pose2] = {}
ROUTES: Dict[Tuple[str, str], Tuple[Pose2, ...]] = {}
EXTRA_VIA: Dict[Tuple[str, str], Pose2] = {}   # 구간 실패 시 계산한 문 끝 바깥 경유점 (a->b 방향 기준)


def rebuild_routes():
    """자리·추가 경유점이 바뀌면 문 끝 바깥 경유점(OUT)과 구간 경로를 다시 만듦"""
    OUT.clear()
    OUT.update({k: Pose2(p.x, math.copysign(OUTSIDE, p.y), p.yaw) for k, p in SPOTS.items() if k in DOOR_OF})
    base = {
        ("P1", "P2"): [OUT["P1"], OUT["P2"]],
        # [확정 2026-11-28] P3 는 경유점: P2 -> P3 -> P4 를 멈추지 않는 한 경로로 (도착 판정 없음). 복귀는 같은 길 역순
        ("P2", "P4"): [OUT["P2"], Pose2(CORNER_X[1], OUTSIDE, -math.pi / 2), SPOTS["P3"],
                       Pose2(CORNER_X[1], -OUTSIDE, math.pi / 2), OUT["P4"]],
        ("P4", "P5"): [OUT["P4"], OUT["P5"]],
    }
    ROUTES.clear()
    for (a, b), via in base.items():
        if (a, b) in EXTRA_VIA:
            via = _insert_via(SPOTS[a], via, SPOTS[b], EXTRA_VIA[(a, b)])
        ROUTES[(a, b)] = tuple(via)
        ROUTES[(b, a)] = tuple(reversed(via))


def _insert_via(pa, via, pb, w):
    """추가 경유점을 경로에서 가장 가까운 선분 사이에 넣음"""
    pts = [pa] + list(via) + [pb]
    best, k = 1e9, 0
    for i in range(len(pts) - 1):
        a, b = np.array([pts[i].x, pts[i].y]), np.array([pts[i + 1].x, pts[i + 1].y])
        t = float(np.clip(np.dot([w.x, w.y] - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1))
        d = float(np.linalg.norm(a + (b - a) * t - [w.x, w.y]))
        if d < best:
            best, k = d, i
    pts.insert(k + 1, w)
    return pts[1:-1]


def apply_spots(new_spots, slow=None, extra_via=None):
    SPOTS.update(new_spots)
    SLOW_SPOTS.clear(); SLOW_SPOTS.update(slow or {})
    if extra_via is not None:
        EXTRA_VIA.clear(); EXTRA_VIA.update(extra_via)
    rebuild_routes()


rebuild_routes()


def start_to_p1(start_world: Pose2, vf: VehicleFrame):
    """시작 위치 -> P1: 문 끝 바깥 경유점을 지나 곧게 진입"""
    return (vf.to_world(OUT["P1"]),)


def route_world(a: str, b: str, vf: VehicleFrame):
    """자리 a -> b 경로 (월드 Pose2 목록, a·b 포함)"""
    pts = [SPOTS[a]] + list(ROUTES[(a, b)]) + [SPOTS[b]]
    return [vf.to_world(p) for p in pts]


# [확정] 검문 P1 -> P2 -> (P3 경유) -> P4 -> P5, 복귀 역순. 멈추는 자리만 나열 (P3 는 ROUTES 안의 경유점)
INSPECT_ORDER = ("P1", "P2", "P4", "P5")
RETURN_ORDER = ("P5", "P4", "P2", "P1")
INSPECT_SPOTS = ("P1", "P2", "P4", "P5")
VIA_SPOTS = {("P2", "P4"): "P3", ("P4", "P2"): "P3"}   # 구간 안에서 멈추지 않고 지나는 자리 (이름 표시용)
