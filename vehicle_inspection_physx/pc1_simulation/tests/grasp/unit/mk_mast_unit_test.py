# [단위 시험 2026-12-05] 문 앞 접근 민코프스키 마스트 띠: 원(17.8 cm) vs 실제 단면 사각형 ⊕ 3 cm. 로봇 왼쪽 뒤 1.39 m 점이 원에선 막고 사각형에선 안 막음.
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import sys, importlib.util, numpy as np
p = SIM + "navigation/raster_minkowski.py"
spec = importlib.util.spec_from_file_location("rm", p); RM = importlib.util.module_from_spec(spec); spec.loader.exec_module(RM)
x0, x1, y0, y1, pad = -0.131, -0.055, -0.120, -0.079, 0.03
pt = np.array([[-0.05, 0.15, 1.39]])                     # 로봇(원점, yaw 0) 기준 왼쪽 뒤, 마스트 반대편
L_c = [(0.5409, 1.4692, [(0.0, 0.0, 0.1776)])]
L_r = [(0.5409, 1.4692, [(x0, y0, pad), (x1, y0, pad), (x1, y1, pad), (x0, y1, pad)])]
ok = []
# 점(-0.05, 0.15): 중심 거리 0.158 < 원 0.1776 -> 원은 막음. 사각형까지 y 차 0.229 > pad -> 사각형은 안 막음.
rc = RM.plan(pt, L_c, np.array([0.0, 0.0]), np.array([0.5, 0.0]), 0.0, margin=0.0, res=0.01)
rr = RM.plan(pt, L_r, np.array([0.0, 0.0]), np.array([0.5, 0.0]), 0.0, margin=0.0, res=0.01)
fc, fr = bool(rc["cs"].free(np.array([0.0, 0.0]))), bool(rr["cs"].free(np.array([0.0, 0.0])))
print("원 출발점 비었나", fc, "| 사각형", fr); ok += [not fc, fr]
# yaw 90°: 마스트 사각형이 돌아 (0.079~0.120, -0.131~-0.055) -> 점 (-0.05, 0.15) 와 멀어 비어야 함; yaw -90°: (-0.120~-0.079, 0.055~0.131) -> 점과 x 차 0.029, y 차 0.019 -> 거리 0.035 > pad 0.03 경계
r90 = RM.plan(pt, L_r, np.array([0.0, 0.0]), np.array([0.5, 0.0]), np.pi / 2, margin=0.0, res=0.01); ok += [bool(r90["cs"].free(np.array([0.0, 0.0])))]
pt3 = np.array([[-0.10, 0.10, 1.39]])                    # yaw -90° 일 때 마스트 안쪽 -> 막아야 함
rm90 = RM.plan(pt3, L_r, np.array([0.0, 0.0]), np.array([0.5, 0.0]), -np.pi / 2, margin=0.0, res=0.01); ok += [not bool(rm90["cs"].free(np.array([0.0, 0.0])))]
pt2 = np.array([[-0.09, -0.15, 1.0]])                    # 마스트 바로 옆 (오른쪽 뒤 3 cm 밖) -> 사각형도 막아야 함
r2 = RM.plan(pt2, L_r, np.array([0.0, 0.0]), np.array([0.5, 0.0]), 0.0, margin=0.0, res=0.01)
ok += [not bool(r2["cs"].free(np.array([0.0, 0.0])))]
print("PASS" if all(ok) else "FAIL", ok); sys.exit(0 if all(ok) else 1)
