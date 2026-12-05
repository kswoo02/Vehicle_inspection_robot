# [단위 시험 2026-12-05] 마스트 실제 단면 여유 (auto_core._mast_rect_clear / _band_clear / body_clear_pts th). Isaac 없이 두 사본 모듈에서.
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import sys, math, importlib.util, numpy as np
for T in ("x/repo",):
    p = SIM + "navigation/auto_core.py"
    spec = importlib.util.spec_from_file_location("ac_" + T.split("/")[1], p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rect = (-0.131, -0.055, -0.120, -0.079); band = (0.5409, 1.4692)
    m.AUTO = dict(geo=dict(mast_rect=rect), mast_band=band)
    m.CLEAR_PRM["use"] = True
    prof = [(0.0, 0.248, 0.2126), (0.248, 0.5409, 0.2402), (0.5409, 1.4692, 0.1776), (1.4692, 1.6492, 0.2443)]
    def grid_with(pts):
        g = m.Grid((0.0, 0.0), size=6.0, ground=0.0, profile=prof); g.add_points(np.asarray(pts, float)); return g
    ok = []
    # 1) 로봇 왼쪽 뒤 (마스트 반대편) 1.39 m 점, 중심에서 22 cm: 원 판정 0.22-0.1776=0.042, 사각형 판정 = 사각형까지 거리 - 0.03
    q = (-0.10, 0.196, 1.39); g = grid_with([q])
    c_circle = m.body_clear_pts(g, (0.0, 0.0), 0.2126); c_rect = m.body_clear_pts(g, (0.0, 0.0), 0.2126, th=0.0)
    exp = math.hypot(0.0, 0.196 - (-0.079)) - 0.03
    ok += [abs(c_circle - (math.hypot(q[0], q[1]) - 0.1776)) < 1e-6, abs(c_rect - exp) < 1e-6]
    # 2) 같은 점, 로봇이 180° 돌면 마스트가 그 점 쪽으로 감 -> 여유 작아짐
    c_rot = m.body_clear_pts(g, (0.0, 0.0), 0.2126, th=math.pi)
    ok += [c_rot < c_rect]
    # 3) 마스트 바로 옆 (오른쪽 뒤) 점: 사각형 판정도 작음 (안전 쪽)
    g2 = grid_with([(-0.09, -0.16, 1.0)]); c3 = m.body_clear_pts(g2, (0.0, 0.0), 0.2126, th=0.0)
    ok += [abs(c3 - (0.16 - 0.120 - 0.03)) < 1e-6]
    # 4) 다른 높이 띠(베이스 0.1 m)는 원 그대로
    g3 = grid_with([(0.0, 0.30, 0.10)]); ok += [abs(m.body_clear_pts(g3, (0.0, 0.0), 0.2126, th=0.0) - (0.30 - 0.2126)) < 1e-6]
    # 5) th 없으면 이전과 같은 값 (원)
    ok += [abs(m.body_clear_pts(g, (0.0, 0.0), 0.2126, th=None) - c_circle) < 1e-12]
    # 6) 사각형 정보 없으면 원
    m.AUTO["geo"]["mast_rect"] = None; ok += [abs(m.body_clear_pts(g, (0.0, 0.0), 0.2126, th=0.0) - c_circle) < 1e-12]
    print(T, "PASS" if all(ok) else "FAIL", ok, round(c_circle, 4), round(c_rect, 4), round(c_rot, 4))
    if not all(ok): sys.exit(1)
# [2026-12-05 추가] 정지선 격자 여유 grid_clear_mast: 마스트 띠만 실제 단면, 바닥 띠 격자 그대로
for T in ("x/repo",):
    p = SIM + "navigation/auto_core.py"
    spec = importlib.util.spec_from_file_location("ac2_" + T.split("/")[1], p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rect = (-0.131, -0.055, -0.120, -0.079); band = (0.5409, 1.4692)
    m.AUTO = dict(geo=dict(mast_rect=rect), mast_band=band); m.CLEAR_PRM["use"] = True
    prof = [(0.0, 0.248, 0.2126), (0.248, 0.5409, 0.2402), (0.5409, 1.4692, 0.1776), (1.4692, 1.6492, 0.2443)]
    g = m.Grid((0.0, 0.0), size=6.0, ground=0.0, profile=prof); g.add_points(np.array([(-0.10, 0.196, 1.39)]))
    old = g.clearance_with((0.0, 0.0)) - 0.2126; new = m.grid_clear_mast(g, (0.0, 0.0), 0.2126, th=0.0); none = m.grid_clear_mast(g, (0.0, 0.0), 0.2126, th=None)
    fp_old = m.footprint_clear(g, (0.0, 0.0, 0.0), 0.2126)
    g2 = m.Grid((0.0, 0.0), size=6.0, ground=0.0, profile=prof); g2.add_points(np.array([(0.0, 0.30, 0.10)]))
    base_same = abs(m.grid_clear_mast(g2, (0.0, 0.0), 0.2126, th=0.0) - (g2.clearance_with((0.0, 0.0)) - 0.2126)) < 1e-12
    g.add_points(np.array([(0.0, -0.28, 0.10)])); after_add = m.grid_clear_mast(g, (0.0, 0.0), 0.2126, th=0.0)   # 캐시가 새 점을 반영하는가
    ok = [old < 0.08, abs(new - (0.196 + 0.079 - 0.03)) < 1e-6, abs(none - old) < 1e-12, abs(fp_old - new) < 1e-9, base_same, after_add < new]
    print(T, "grid_clear_mast", "PASS" if all(ok) else "FAIL", ok, round(old, 3), round(new, 3), round(after_add, 3))
    if not all(ok): sys.exit(1)
