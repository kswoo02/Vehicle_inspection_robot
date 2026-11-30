"""민코프스키 합 경로 시험 (omni 없이): python3 -I test_minkowski_path.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from navigation import minkowski_path as M  # noqa: E402


def test_disc_sum_exact():
    sq = M.rect((0, 0), 2.0, 1.0, 0.0)
    s = M.minkowski_disc(sq, 0.3, seg=16)
    # 변 중점까지 거리 = 반폭 + r, 꼭짓점 쪽 = 원호 (외접 근사라 약간 큼)
    assert abs(s[:, 0].max() - 1.3) < 0.01 and abs(s[:, 1].max() - 0.8) < 0.01
    corner = np.array([1.0, 0.5])
    d = np.min(np.linalg.norm(s - corner, axis=1))
    assert 0.3 - 1e-6 <= d <= 0.3 / math.cos(math.pi / 32) + 1e-6


def test_path_around_car():
    car = M.rect((0, 0), 4.8, 1.9, 0.0)                     # 차 좌표: 길이 4.8, 폭 1.9
    r = 0.213 + 0.10
    res = M.plan((-3.5, -1.8), (3.5, 1.8), [car], r)        # 왼쪽 뒤 -> 오른쪽 앞 (차를 돌아감)
    assert res["path"] is not None, res["reason"]
    P = M.densify(res["path"], 0.02)
    cl = min(M.clearance(p, [car]) for p in P)
    assert cl >= r - 1e-3, cl                                # 로봇 중심이 항상 r 이상 떨어짐
    straight = np.linalg.norm(np.subtract((3.5, 1.8), (-3.5, -1.8)))
    assert straight < res["length"] < straight + 2.5


def test_open_door_blocks():
    car = M.rect((0, 0), 4.8, 1.9, 0.0)
    door = M.door_panel((0.9, -0.95), (math.cos(math.radians(-70)), math.sin(math.radians(-70))), 1.0)   # 오른쪽 앞문 70°
    r = 0.313
    res = M.plan((2.0, -2.0), (-2.0, -2.0), [car, door], r)
    assert res["path"] is not None, res["reason"]
    P = M.densify(res["path"], 0.02)
    assert min(M.clearance(p, [car, door]) for p in P) >= r - 1e-3
    assert P[:, 1].min() < -0.95 - 1.0 * math.sin(math.radians(70)) - r + 0.05   # 문 끝을 돌아감


def test_robot_with_nose():
    """앞으로 튀어나온 코가 있는 로봇: 원으로만 보면 지나가는 틈을, 실제 모양(고정 방향)으로는 못 지나간다."""
    wall_a = M.rect((0.0, 1.0), 0.1, 1.2, 0.0)                # x=0 근처 세로 판 두 개, 틈 y in [-0.4, 0.4]
    wall_b = M.rect((0.0, -1.0), 0.1, 1.2, 0.0)
    fp_side = M.robot_footprint(0.2, nose=[(0.60, 0.0, 0.05)], yaw=math.pi / 2)   # 코가 +y: 발자국 폭 0.85 > 틈 0.8
    res_disc = M.plan((-1.0, 0.0), (1.0, 0.0), [wall_a, wall_b], 0.25)
    assert res_disc["path"] is not None and abs(res_disc["length"] - 2.0) < 1e-6       # 원(0.25)은 0.8 틈 통과
    res_fp = M.plan((-1.0, 0.0), (1.0, 0.0), [wall_a, wall_b], 0, robot=fp_side, margin=0.02)
    assert res_fp["path"] is None or res_fp["length"] > 2.5                           # 코가 옆을 향하면 틈 통과 불가 -> 돌아감
    fp_fwd = M.robot_footprint(0.2, nose=[(0.60, 0.0, 0.05)], yaw=0.0)                # 코가 진행 방향 -> 통과
    res_f = M.plan((-1.0, 0.0), (1.0, 0.0), [wall_a, wall_b], 0, robot=fp_fwd, margin=0.02)
    assert res_f["path"] is not None and abs(res_f["length"] - 2.0) < 1e-6
    # 경로 위 모든 점에서 실제 발자국이 장애물과 겹치지 않음
    P = M.densify(res_f["path"], 0.01)
    for p in P:
        poly = fp_fwd + p
        for w in (wall_a, wall_b):
            assert not any(M.inside(w, q, eps=1e-6) for q in poly) and not any(M.inside(poly, q, eps=1e-6) for q in w)


def test_frame_roundtrip():
    F = M.VehicleFrame((2.2, -7.9), math.radians(90))
    P = np.array([[1.0, 0.5], [-2.0, 1.0]])
    assert np.allclose(F.to_car(F.to_world(P)), P)
    assert np.allclose(F.to_world([[1.0, 0.0]]), [[2.2, -6.9]])


def test_goal_inside():
    car = M.rect((0, 0), 4.8, 1.9, 0.0)
    res = M.plan((-3.5, 0), (0, 1.0), [car], 0.3)
    assert res["path"] is None and "목표점" in res["reason"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
    print("ALL OK")
