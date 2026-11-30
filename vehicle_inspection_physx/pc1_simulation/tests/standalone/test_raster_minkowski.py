"""격자 민코프스키(라이다 점 + 높이 층별 로봇 모양) 시험: python3 -I test_raster_minkowski.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from navigation import raster_minkowski as RM  # noqa: E402

BASE = (0.0, 0.35, [(0.0, 0.0, 0.213)])                    # 베이스: 지면~0.35 m, 원
NOSE = (0.12, 0.27, [(0.25, -0.09, 0.06), (0.35, -0.09, 0.07), (0.44, -0.09, 0.09)])   # 낮은 코 (팔·그리퍼)


def wall(x0, x1, y, z0, z1, n=200):
    t = np.linspace(0, 1, n)
    return np.c_[x0 + (x1 - x0) * t, np.full(n, y), np.full(n, (z0 + z1) / 2)]


def footprint_points(p, yaw, layer):
    shape = RM.part_shape(layer[2], yaw)
    return shape + p


def test_clearance_along_path():
    obs = np.vstack([wall(-1, 1, 0.8, 0.2, 1.2), wall(-1, 1, -0.8, 0.2, 1.2)])   # 폭 1.6 복도
    res = RM.plan(obs, [BASE, NOSE], (-1.5, 0.0), (1.5, 0.0), yaw=0.0, margin=0.03)
    assert res["path"] is not None, res["reason"]
    for p in np.linspace(res["path"][0], res["path"][-1], 60):
        for layer in (BASE, NOSE):
            fp = footprint_points(p, 0.0, layer)
            pts = obs[(obs[:, 2] >= layer[0]) & (obs[:, 2] < layer[1])][:, :2]
            if len(pts):
                assert np.min([np.min(np.linalg.norm(fp - q, axis=1)) for q in pts[::5]]) > 0.0


def test_height_layers_allow_nose_under_sill():
    """차체(높이 0.35~1.2)가 앞에 있어도, 낮은 코(0.12~0.27)는 그 아래로 들어갈 수 있다. 베이스는 못 들어감."""
    body = wall(-1, 1, 0.0, 0.35, 1.2)                                   # y=0 에 차체 옆면 (지면에서 0.35 위부터)
    sill = wall(-1, 1, 0.08, 0.30, 0.34)                                  # 문턱 (코 높이보다 위)
    obs = np.vstack([body, sill])
    goal = (0.0, -0.30)                                                   # 코 끝이 y = -0.30 + 0.53 = 0.23 (차체 아래로 들어감)
    res = RM.plan(obs, [BASE, NOSE], (0.0, -1.5), goal, yaw=math.pi / 2, margin=0.02)
    assert res["path"] is not None, res["reason"]
    res2 = RM.plan(obs, [(0.0, 1.3, [(0.0, 0.0, 0.213)]), (0.0, 1.3, NOSE[2])], (0.0, -1.5), goal, yaw=math.pi / 2, margin=0.02)
    assert res2["path"] is None and "목표점" in res2["reason"]            # 높이를 무시하면 (2D) 목표가 막힘


def test_ground_points_ignored():
    gx, gy = np.meshgrid(np.linspace(-2, 2, 60), np.linspace(-2, 2, 60))
    ground = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    curb = wall(-2, 2, 1.2, 0.0, 0.28)                                   # 높이 0.14 연석
    res = RM.plan(np.vstack([ground, curb]), [BASE, NOSE], (0.0, -1.0), (0.0, 0.5), yaw=math.pi / 2, margin=0.03, ground=0.0)
    assert res["path"] is not None, res["reason"]
    res2 = RM.plan(np.vstack([ground, curb]), [BASE, NOSE], (0.0, -1.0), (0.0, 1.2), yaw=math.pi / 2, margin=0.03, ground=0.0)
    assert res2["path"] is None                                           # 연석 위는 못 감


def test_gap_too_narrow_for_nose_sideways():
    a = wall(-0.05, 0.05, 0.0, 0.2, 1.2, 10)
    obs = np.vstack([np.c_[np.zeros(80), np.linspace(0.4, 1.5, 80), np.full(80, 0.6)],
                     np.c_[np.zeros(80), np.linspace(-1.5, -0.4, 80), np.full(80, 0.6)]])   # x=0 벽, 틈 y in (-0.4, 0.4)
    tall_nose = (0.0, 1.3, [(0.0, 0.0, 0.2), (0.6, 0.0, 0.05)])
    r_side = RM.plan(obs, [tall_nose], (-1.0, 0.0), (1.0, 0.0), yaw=math.pi / 2, margin=0.02, pad=1.0)
    r_fwd = RM.plan(obs, [tall_nose], (-1.0, 0.0), (1.0, 0.0), yaw=0.0, margin=0.02, pad=1.0)
    assert r_fwd["path"] is not None and abs(r_fwd["length"] - 2.0) < 0.1
    assert r_side["path"] is None or r_side["length"] > 2.5


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
    print("ALL OK")
