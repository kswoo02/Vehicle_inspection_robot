# [시험 2026-12-04] cyl_clearance 정확도: 알려진 점 배치에서 원통까지 거리 = 손 계산 값 (오차 항 빼고)
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import importlib.util, numpy as np
s = importlib.util.spec_from_file_location("cm", SIM + "navigation/collision_model.py")
cm = importlib.util.module_from_spec(s); s.loader.exec_module(cm)
cm.COLL_PRM["spacing"] = False
E = cm.COLL_PRM["err"]
c, a, L, r, e = np.array([0.0, 0.0, 0.7]), np.array([0.0, 0.0, 1.0]), 0.198, 0.029, 0.015
cases = [([0.0, 0.0, 0.7 - 0.099 - 0.07], 0.07), ([0.10, 0.0, 0.7], 0.10 - r), ([0.06, 0.0, 0.7 + 0.099 + 0.04], np.hypot(0.06 - r, 0.04)), ([0.035, 0.0, 0.7], 0.035 - r)]
ok = True
for p, d_true in cases:
    cl = cm.DoorCloud((0.0, 0.0)); cl.add(np.array([p]) + np.random.default_rng(0).normal(0, 1e-6, (1, 3)))
    got = cl.cyl_clearance(c, a, L, r, e, ub=0.5, thr=0.115)
    exp = d_true - e - E
    sph = cl.clearance(*cm.held_spheres(c, a, L, r, e)).min()
    print("pt", p, "exact %.4f expected %.4f (spheres %.4f)" % (got, exp, sph)); ok &= abs(got - exp) < 1e-3 or exp >= 0.115
print("PASS" if ok else "FAIL")
