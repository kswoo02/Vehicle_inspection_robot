"""차량 인식 시험 (합성 점): python3 -I test_vehicle_perception.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from navigation import minkowski_path as M  # noqa: E402
from navigation import vehicle_perception as V  # noqa: E402

rng = np.random.default_rng(0)


def car_points(center, yaw, L=4.8, W=1.86, doors=(), n=4000):
    """차 옆면·앞뒤 둘레 점 + 문 판 점 (월드), 높이 0.3~1.3."""
    F = M.VehicleFrame(center, yaw)
    t = rng.uniform(0, 1, n)
    per = 2 * (L + W)
    s = t * per
    pts = []
    for v in s:
        if v < L:
            pts.append((-L / 2 + v, -W / 2))
        elif v < L + W:
            pts.append((L / 2, -W / 2 + v - L))
        elif v < 2 * L + W:
            pts.append((L / 2 - (v - L - W), W / 2))
        else:
            pts.append((-L / 2, W / 2 - (v - 2 * L - W)))
    Q = np.array(pts) + rng.normal(0, 0.01, (n, 2))
    door_pts = []
    for hx, side, ang, dl in doors:                                   # 경첩 x, 옆(+1/-1), 열림 각, 길이
        h = np.array([hx, side * W / 2])
        d = np.array([-math.cos(math.radians(ang)), side * math.sin(math.radians(ang))])
        k = rng.uniform(0, dl, 300)
        door_pts.append(h + np.outer(k, d) + rng.normal(0, 0.01, (300, 2)))
    allq = np.vstack([Q] + door_pts)
    W3 = np.c_[F.to_world(allq), rng.uniform(0.3, 1.3, len(allq))]
    doors3 = [np.c_[F.to_world(p), rng.uniform(0.4, 1.1, len(p))] for p in door_pts]
    return W3, doors3


def test_build_car_and_doors():
    yaw = math.radians(90 + 3)
    lidar, doors3 = car_points((2.2, -7.9), yaw, doors=[(0.9, -1, 70, 1.0), (-0.2, -1, 70, 1.0)])
    seed = lidar[np.linalg.norm(lidar[:, :2] - [1.3, -7.9], axis=1) < 0.8]           # 카메라에 보인 일부분
    door_seeds = [d[: len(d) // 3] for d in doors3]                                  # 문 일부만 박스 안
    vm, why = V.build(seed, door_seeds, lidar)
    assert vm is not None, why
    assert np.linalg.norm(vm.frame.c - [2.2, -7.9]) < 0.06, vm.summary()
    dyaw = abs((vm.frame.yaw - yaw + math.pi / 2) % math.pi - math.pi / 2)
    assert dyaw < math.radians(2), vm.summary()
    assert abs(vm.length - 4.8) < 0.15 and abs(vm.width - 1.86) < 0.1, vm.summary()
    assert len(vm.doors) == 2, vm.summary()
    for d in vm.doors:
        assert abs(d["angle_deg"] - 70) < 8 and abs(d["length"] - 1.0) < 0.15, vm.summary()
    return vm


def test_one_side_visible():
    """실제 조건: 로봇 쪽 옆면만 보임 (반대편 가림). 지붕 점으로 폭 추정."""
    yaw = math.radians(90)
    lidar, doors3 = car_points((2.2, -7.9), yaw, doors=[(0.9, -1, 70, 1.0)])
    F = M.VehicleFrame((2.2, -7.9), yaw)
    Q = F.to_car(lidar[:, :2])
    vis = Q[:, 1] < 0.0                                         # 오른쪽(-y) 반만 보임 + 지붕 점 일부
    roof = np.c_[F.to_world(np.c_[rng.uniform(-1.0, 1.0, 400), rng.uniform(-0.7, 0.7, 400)]), np.full(400, 1.42)]
    lid = np.vstack([lidar[vis], roof])
    viewer = F.to_world([[0.0, -3.0]])[0]
    vm, why = V.build(lid[:300], [doors3[0][:100]], lid, viewer_xy=viewer)
    assert vm is not None, why
    assert vm.partial and len(vm.doors) == 1, vm.summary()
    yv = vm.frame.to_car([viewer])[0][1]
    near = -vm.width / 2 if yv < 0 else vm.width / 2
    assert abs(abs(F.to_car(vm.frame.to_world([[0, near]]))[0][1]) - 0.93) < 0.05, vm.summary()   # 가까운 옆면 위치는 정확


def test_prior_keeps_axis_and_sign():
    """직전 모델이 있으면, 직각 직선(열린 문 판)이 더 강해도 옆면 방향과 앞뒤 부호를 유지한다."""
    yaw = math.radians(95)
    lidar, doors3 = car_points((2.2, -7.9), yaw, doors=[(0.9, -1, 88, 1.0), (-0.2, -1, 88, 1.0)])
    extra = np.vstack([d for d in doors3] * 4)                   # 거의 직각으로 열린 문 판 점을 많이 (강한 직각 직선)
    lid = np.vstack([lidar, extra])
    vm0, _ = V.build(lidar[:300], doors3, lidar)
    vm1, why = V.build(np.zeros((0, 3)), doors3, lid, prev=vm0)
    assert vm1 is not None, why
    assert math.cos(vm1.frame.yaw - vm0.frame.yaw) > math.cos(math.radians(3)), (vm0.summary(), vm1.summary())


def test_anchor_stable_under_partial_view():
    """보이는 범위가 달라져도 (앞쪽만 / 뒤쪽만) 차 좌표계가 경첩에 묶여 그대로다."""
    yaw = math.radians(95)
    lidar, doors3 = car_points((2.2, -7.9), yaw, doors=[(0.9, -1, 70, 1.0), (-0.2, -1, 70, 1.0)])
    F = M.VehicleFrame((2.2, -7.9), yaw)
    Q = F.to_car(lidar[:, :2])
    viewer = F.to_world([[0.0, -3.0]])[0]
    vm0, _ = V.build(lidar[:300], doors3, lidar, viewer_xy=viewer)
    part = lidar[Q[:, 0] > -1.2]                                   # 뒤쪽 1.2 m 가 안 보임 -> 사각형 중심이 앞으로 밀림
    vm1, why = V.build(np.zeros((0, 3)), doors3, part, prev=vm0, viewer_xy=viewer)
    assert vm1 is not None, why
    assert np.linalg.norm(vm1.frame.c - vm0.frame.c) < 0.03, (vm0.summary(), vm1.summary())
    g_car = np.array([0.5, -1.6])                                  # 차 좌표 목표 -> 월드 위치가 그대로여야 함
    assert np.linalg.norm(vm1.frame.to_world([g_car])[0] - vm0.frame.to_world([g_car])[0]) < 0.03


def test_bad_close_view_does_not_drift():
    """가까이서 비스듬히 봐서 문 판이 엉망으로 맞춰지면 (각도·길이 다름) 차 좌표를 옮기지 않는다 (14회차: 매번 0.25 m 씩 밀림)."""
    yaw = math.radians(95)
    lidar, doors3 = car_points((2.2, -7.9), yaw, doors=[(0.9, -1, 70, 1.0), (-0.2, -1, 70, 1.0)])
    viewer = M.VehicleFrame((2.2, -7.9), yaw).to_world([[0.0, -3.0]])[0]
    vm0, _ = V.build(lidar[:300], doors3, lidar, viewer_xy=viewer)
    lid2, doors_bad = car_points((2.2, -7.9), yaw, doors=[(0.6, -1, 30, 0.55), (-0.5, -1, 5, 0.5)])   # 잘못 맞춰진 문
    vm = vm0
    for _ in range(4):                                              # 여러 번 다시 인식해도 쌓이지 않음
        vm, why = V.build(np.zeros((0, 3)), doors_bad, lid2, prev=vm, viewer_xy=viewer)
        assert vm is not None, why
    assert np.linalg.norm(vm.frame.c - vm0.frame.c) < 0.06, (vm0.summary(), vm.summary())


def test_from_behind_uses_road_axis():
    """차 뒤에서 보면 뒷면 직선이 더 강해 방향을 90° 잘못 고른다 -> 연석 직선(도로 방향)으로 후보를 고른다."""
    yaw = math.radians(95)
    F = M.VehicleFrame((2.2, -7.9), yaw)
    lidar, doors3 = car_points((2.2, -7.9), yaw, doors=[(0.9, -1, 70, 1.0), (0.9, 1, 70, 1.0)])
    Q = F.to_car(lidar[:, :2])
    rear = lidar[Q[:, 0] < -0.8]                                    # 뒤쪽만 보임
    back = np.c_[F.to_world(np.c_[np.full(1500, -2.4), rng.uniform(-0.93, 0.93, 1500)]), rng.uniform(0.3, 1.2, 1500)]   # 강한 뒷면
    t = np.linspace(-15, 10, 1500)
    curb = np.vstack([np.c_[F.to_world(np.c_[t, np.full(t.size, s)]), np.full(t.size, 0.12)] for s in (-2.9, 3.0)])   # 연석 두 줄
    lid = np.vstack([rear, back, curb])
    viewer = F.to_world([[-6.0, 0.5]])[0]
    ax = V.road_axis(lid, viewer_xy=viewer, r_max=20)
    assert ax is not None and min(abs(ax - yaw % math.pi), math.pi - abs(ax - yaw % math.pi)) < math.radians(3)
    vm, why = V.build(np.vstack([rear, back])[:300], [], lid, viewer_xy=viewer, axis_prior=ax)
    assert vm is not None, why
    d = (vm.frame.yaw - yaw) % math.pi
    assert min(d, math.pi - d) < math.radians(5), vm.summary()


def test_doors_kept_and_added_safely():
    """엉터리 문(가까이서 본 것)은 무시하고 직전 문 유지, 떨어져서 본 그럴듯한 새 문은 정합 실패여도 추가."""
    yaw = math.radians(95)
    viewer = M.VehicleFrame((2.2, -7.9), yaw).to_world([[0.0, -3.0]])[0]
    l1, d1 = car_points((2.2, -7.9), yaw, doors=[(-0.2, -1, 70, 1.0)])           # 처음: 뒷문 하나만
    vm0, _ = V.build(l1[:300], d1, l1, viewer_xy=viewer)
    assert len(vm0.doors) == 1, vm0.summary()
    l2, d2 = car_points((2.2, -7.9), yaw, doors=[(-0.2, -1, 25, 0.5), (0.9, -1, 70, 1.0)])   # 뒷문은 엉터리, 앞문은 정상
    vm1, why = V.build(np.zeros((0, 3)), d2, l2, prev=vm0, viewer_xy=viewer)
    assert vm1 is not None, why
    angs = sorted(round(d["angle_deg"]) for d in vm1.doors)
    assert len(vm1.doors) == 2 and all(abs(a - 70) < 8 for a in angs), vm1.summary()


def test_track_without_seed():
    lidar, _ = car_points((2.2, -7.9), math.radians(90))
    vm, _ = V.build(lidar[:200], [], lidar)
    vm2, why = V.build(np.zeros((0, 3)), [], lidar, prev=vm)
    assert vm2 is not None and np.linalg.norm(vm2.frame.c - vm.frame.c) < 0.03, why


def test_goal_and_path():
    vm = test_build_car_and_doors()
    r = 0.213 + 0.10
    for d in vm.doors:
        goal, yaw = V.look_goal(vm, d, standoff=0.35, r_robot=0.213)
        assert goal is not None, d
        start = vm.frame.to_car([[-0.4, -9.6]])[0]
        res = M.plan(start, goal, vm.obstacles(), r)
        assert res["path"] is not None, (res["reason"], d, goal)
        P = M.densify(res["path"], 0.02)
        assert min(M.clearance(p, vm.obstacles()) for p in P) >= r - 1e-3


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
    vm = test_build_car_and_doors()
    print("ALL OK", vm.summary())
