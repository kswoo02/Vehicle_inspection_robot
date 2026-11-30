"""auto_core 오프라인 시험 (Isaac Sim 없이): python3 -I tests/test_auto_core.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "navigation"))
import auto_core as ac  # noqa: E402

rng = np.random.default_rng(0)


def synth_scene():
    """설정 파일과 같은 배치: 차 옆면 x=1.27 (길이 방향 y, 중심 -7.9), 앞문 경첩 y=-7.0, 뒷문 경첩 y=-8.15,
    두 문 모두 70도 열림(끝이 -y 쪽). 실내 시트 점, 멀리 있는 벽(길이 10 m)."""
    P = []
    for y in np.arange(-10.3, -5.5, 0.03):
        t = abs(y + 7.9) / 2.45
        x = 1.27 + 0.25 * max(0.0, t - 0.85) / 0.15        # 앞뒤 둥근 모서리
        for z in np.arange(0.3, 1.4, 0.1):
            if -8.15 < y < -7.0 and z > 0.45:              # 앞문 개구부 (문틀 아래 문턱만 보임)
                continue
            if -9.1 < y < -8.15 and z > 0.45:              # 뒷문 개구부
                continue
            P.append((x, y, z))
    for yh, L in ((-7.0, 1.1), (-8.15, 0.95)):
        a = math.radians(70)
        d = np.array([-math.sin(a), -math.cos(a)])         # 바깥(-x), 개구부 쪽(-y)
        for t in np.arange(0, L, 0.03):
            for z in np.arange(0.3, 1.2, 0.1):
                P.append((1.27 + d[0] * t, yh + d[1] * t, z))
    for y in np.arange(-9.0, -7.1, 0.05):                  # 개구부로 보이는 실내 시트
        for x in np.arange(1.5, 2.6, 0.1):
            P.append((x, y, 0.55))
    for y in np.arange(-14, -4, 0.05):                     # 먼 벽
        P.append((-4.0, y, 0.8))
    P = np.array(P) + rng.normal(0, 0.005, (len(P), 3))
    return P


def test_car_fit():
    P = synth_scene()
    car = ac.fit_car_and_doors(P, robot_xy=(-0.6, -9.6))
    assert car is not None
    ang = math.degrees(math.atan2(car["u"][1], car["u"][0])) % 180
    assert abs(ang - 90) < 2, ang
    assert car["n"][0] < -0.99, car["n"]
    assert abs(car["side_c"][0] - 1.27) < 0.04, car["side_c"]
    assert len(car["doors"]) == 2, [d["hinge"] for d in car["doors"]]
    hs = sorted(d["hinge"][1] for d in car["doors"])
    assert abs(hs[0] + 8.15) < 0.08 and abs(hs[1] + 7.0) < 0.08, hs
    for d in car["doors"]:
        assert d["sign"] != 0
        assert 60 < d["open_deg"] < 80, d["open_deg"]
    front = max(car["doors"], key=lambda d: d["hinge"][1])
    assert abs(front["opening_center"][1] - (-7.0 - 0.55)) < 0.08, front["opening_center"]
    print("car fit ok: side x=%.3f, hinges %s, front opening center y=%.3f" %
          (car["side_c"][0], np.round(hs, 3), front["opening_center"][1]))
    return car, P


def test_plan(P):
    g = ac.Grid((0.5, -8.0), size=14.0)
    g.add_points(P)
    path = ac.plan_path(g, (-0.6, -9.6), (-0.2, -7.55), r_robot=0.215, margin=0.08)
    assert path is not None
    for a, b in zip(path[:-1], path[1:]):
        for t in np.linspace(0, 1, 20):
            p = a + (b - a) * t
            assert g.clearance(p) >= 0.215 + 0.08 - 0.051, (p, g.clearance(p))
    blocked = ac.plan_path(g, (-0.6, -9.6), (1.27, -7.0), r_robot=0.215)   # 경첩 위: 불가
    assert blocked is None
    print("plan ok: %d points, %.2f m" % (len(path), ac.path_length(path)))
    return g


def test_grasp(g):
    # 실내 점 추가 (시트 좌판 0.58, 등받이 x=2.25)
    S = [(x, y, 0.58) for x in np.arange(1.40, 2.20, 0.02) for y in np.arange(-8.1, -7.2, 0.02)]
    S += [(2.25, y, z) for y in np.arange(-8.1, -7.2, 0.02) for z in np.arange(0.6, 1.2, 0.03)]
    item = dict(center=np.array([1.80, -7.75]), z_bot=0.596, z_top=0.596 + 0.22, radius=0.033)
    W = [(item["center"][0] + item["radius"] * math.cos(a), item["center"][1] + item["radius"] * math.sin(a), z)
         for a in np.linspace(0, 2 * math.pi, 24) for z in np.arange(0.6, 0.81, 0.02)]
    g.add_points(np.array(S + W))
    kin = dict(PAD_X0=0.4401, PAD_Y=-0.0874, PAD_DZ=0.1495, base_z=0.07, r_base=0.215, ext_min=0.05, ext_max=0.52)
    plan, tried = ac.grasp_search(item, g, kin, into_yaw=0.0)
    assert plan is not None, tried[:10]
    bx, by, yaw = plan["base"]
    assert g.clearance((bx, by)) - 0.215 >= 0.08
    pad = np.array([bx, by]) + ac.rot2(yaw) @ np.array([kin["PAD_X0"] + plan["ext"], kin["PAD_Y"]])
    assert np.linalg.norm(pad - item["center"]) < 1e-6
    pre = np.array(plan["pre_base"][:2])
    assert g.clearance(pre) >= 0.215 + 0.2 and np.linalg.norm(pre - [bx, by]) > 0.25, pre
    up, ok, diag = ac.retract_lift(item, plan, g, kin)
    # 뒷문 기둥 옆 물품 (휴지 실패 사례): 비스듬한 접근을 스스로 골라야 한다
    item2 = dict(center=np.array([1.80, -8.02]), z_bot=0.596, z_top=0.70, radius=0.05)
    plan2, tried2 = ac.grasp_search(item2, g, kin, into_yaw=0.0)
    print("pillar case:", None if plan2 is None else (np.round(plan2["base"], 3), plan2["yaw_off_deg"], plan2["ext"], plan2["clear"]))
    print("grasp ok: base (%.3f, %.3f, %.1f deg) ext %.2f lift %.3f clear %s, retract up %.3f %s" %
          (bx, by, math.degrees(yaw), plan["ext"], plan["lift"], plan["clear"], up, diag), "pre", np.round(pre, 3))


def test_profile():
    """높이별 반지름: 1.4 m 높이 문틀(머리 아래, 마스트만 지나는 높이)은 베이스 통과를 막지 않아야 한다."""
    prof = [(0.0, 0.25, 0.213), (0.25, 1.47, 0.178), (1.47, 1.65, 0.244)]
    g = ac.Grid((0, 0), size=4.0, profile=prof)
    g.add_points(np.array([[0.20, y, 1.40] for y in np.arange(-0.5, 0.5, 0.02)]))   # 문틀 (높음)
    assert g.clearance((0.0, 0.0)) - 0.213 > 0.0, g.clearance((0.0, 0.0))           # 마스트 0.178 < 0.20
    g.add_points(np.array([[0.20, y, 0.15] for y in np.arange(-0.5, 0.5, 0.02)]))   # 문턱 (낮음)
    assert g.clearance((0.0, 0.0)) - 0.213 < 0.0
    print("profile ok")


def test_basket():
    P = []
    c = np.array([-0.2, -9.0])
    for a in np.linspace(0, 2 * math.pi, 200):
        for rr in (0.20, 0.215):
            P.append((c[0] + rr * math.cos(a) * 1.3, c[1] + rr * math.sin(a), 0.951))
    for z in np.arange(0.4, 0.95, 0.02):
        for a in np.linspace(0, 2 * math.pi, 60):
            P.append((c[0] + 0.21 * math.cos(a) * 1.3, c[1] + 0.21 * math.sin(a), z))
    b = ac.fit_basket(np.array(P), prior_xy=c + 0.1)
    assert np.linalg.norm(b["center"] - c) < 0.01 and abs(b["rim_z"] - 0.951) < 0.005, b
    print("basket ok:", np.round(b["center"], 3), round(b["rim_z"], 3), np.round(b["half"], 3))


def test_follower():
    f = ac.TrailFollower(d_follow=1.5, d_min=1.0)
    lynx = np.array([-2.0, 0.0])
    s = np.array([0.0, 0.0])
    dmin, dmax = 9, 0
    for k in range(400):                     # Stretch 가 0.25 m/s 로 +x 이동 4 s 후 정지
        moving = k < 200
        if moving:
            s = s + np.array([0.25 * 0.02, 0.0])
        f.push(s)
        tgt, sc, why = f.command(lynx, s, 0.25 if moving else 0.0)
        if tgt is not None:
            d = tgt - lynx
            lynx = lynx + d / max(np.linalg.norm(d), 1e-9) * min(np.linalg.norm(d), 0.4 * sc * 0.02)
        dd = np.linalg.norm(lynx - s)
        if k > 50:
            dmin, dmax = min(dmin, dd), max(dmax, dd)
    assert why in ("leader_stopped", "at_target"), why
    assert dmin >= 1.0 - 1e-6 and dmax <= 2.5, (dmin, dmax)
    print("follower ok: distance %.2f~%.2f m, final '%s'" % (dmin, dmax, why))
    tgt, _, why = f.command(lynx, s, 0.0, work=True, r_work=2.0)
    assert tgt is None and why == "too_close"


def test_kiwi():
    ps = [np.array([0.1507, 0.087]), np.array([-0.1507, 0.087]), np.array([0.0, -0.174])]
    ds = [np.array([-p[1], p[0]]) / np.linalg.norm(p) for p in ps]     # 굴림 방향 = 접선
    w = ac.kiwi_wheel_speeds((0, 0), 1.0, ps, ds, 0.05)
    assert np.allclose(w, 0.174 / 0.05, atol=1e-3), w
    v = ac.kiwi_wheel_speeds((0.2, 0), 0.0, ps, ds, 0.05)
    assert abs(v.sum()) < 1e-3
    print("kiwi ok:", np.round(v, 3))


def test_holo():
    pose = np.array([0.0, 0.0, 0.0])
    path = [np.array([0.0, 0.0]), np.array([1.0, 0.5]), np.array([2.0, 0.5])]
    v = 0.0
    for _ in range(3000):
        vel, w, v, remain, eyaw = ac.holo_cmd(tuple(pose), path, math.pi / 2, v, 0.02)
        pose[:2] += vel * 0.02
        pose[2] += w * 0.02
        if remain < 0.01 and abs(eyaw) < 0.01:
            break
    assert np.linalg.norm(pose[:2] - path[-1]) < 0.02 and abs(ac.wrap(pose[2] - math.pi / 2)) < 0.02, pose
    print("holonomic follow ok:", np.round(pose, 3))


if __name__ == "__main__":
    car, P = test_car_fit()
    g = test_plan(P)
    test_grasp(g)
    test_profile()
    test_basket()
    test_follower()
    test_kiwi()
    test_holo()
    print("ALL OK")


def test_nav_follow_sim():
    """오프라인 운동 시뮬: Stretch 경로 추종 + Lynx 자취 추종 (차동). 거리 1.0~2.5 m, 장애물 여유 확인."""
    P = synth_scene()
    g = ac.Grid((0.5, -8.0), size=14.0)
    g.add_points(P)
    s = np.array([-0.4, -9.6, math.pi / 2])
    lx = np.array([-1.6, -9.6, math.pi / 2])
    goal = np.array([1.27 - 1.54, -7.55])
    path = ac.plan_path(g, s[:2], goal, 0.215, margin=0.10)
    f = ac.TrailFollower()
    v = 0.0
    lv = 0.0
    dmin, dmax, cmin = 9, 0, 9
    dt = 1 / 60
    for k in range(60 * 40):
        vel, w, v, remain, eyaw = ac.holo_cmd(tuple(s), path, math.pi * 0 + 0.0, v, dt)
        s[:2] += vel * dt
        s[2] += w * dt
        f.push(s[:2])
        cmin = min(cmin, g.clearance(s[:2]) - 0.215)
        tgt, sc, why = f.command(lx[:2], s[:2], float(np.linalg.norm(vel)))
        if tgt is not None:
            lvc, lw, _ = ac.diff_cmd(tuple(lx), tgt, vmax=0.35 * sc)
        else:
            lvc, lw = 0.0, 0.0
        lv = float(np.clip(lvc, lv - 0.4 * dt, lv + 0.4 * dt)) if lvc > 0 else 0.0
        lx[:2] += lv * dt * np.array([math.cos(lx[2]), math.sin(lx[2])])
        lx[2] += lw * dt
        d = np.linalg.norm(lx[:2] - s[:2])
        if k > 60:
            dmin, dmax = min(dmin, d), max(dmax, d)
        if remain < 0.015 and abs(eyaw) < 0.02 and why != "follow":
            break
    assert np.linalg.norm(s[:2] - goal) < 0.03, s
    assert cmin > 0.05, cmin
    assert dmin >= 0.95 and dmax <= 2.5, (dmin, dmax)
    print("nav+follow sim ok: %.1f s, Stretch clearance >= %.2f m, Lynx distance %.2f~%.2f m" % (k * dt, cmin, dmin, dmax))


if __name__ == "__main__":
    test_nav_follow_sim()
