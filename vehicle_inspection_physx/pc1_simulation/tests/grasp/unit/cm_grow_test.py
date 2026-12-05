# [시험 2026-12-04] grow_item: 세운 캔 몸통 위 노즐 점(가는 기둥) 이어 붙임 / 받침면 쪽은 안 늘림 / 떨어진 위쪽 점(지붕)은 안 붙임
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import importlib.util, numpy as np
s = importlib.util.spec_from_file_location("cm", SIM + "navigation/collision_model.py")
cm = importlib.util.module_from_spec(s); s.loader.exec_module(cm)
rng = np.random.default_rng(0)
body = np.c_[0.029 * np.cos(th := rng.uniform(0, 6.283, 4000)), 0.029 * np.sin(th), rng.uniform(0.58, 0.753, 4000)]
nozzle = np.c_[rng.normal(0, 0.004, 300), rng.normal(0, 0.004, 300), rng.uniform(0.753, 0.778, 300)]
seat = np.c_[rng.uniform(-0.2, 0.2, 4000), rng.uniform(-0.2, 0.2, 4000), np.full(4000, 0.578)]
roof = np.c_[rng.uniform(-0.1, 0.1, 500), rng.uniform(-0.1, 0.1, 500), np.full(500, 0.82)]
cl = cm.DoorCloud((0.0, 0.0)); cl.add(np.vstack([body, nozzle, seat, roof]))
c0, L0 = np.array([0, 0, 0.6665]), 0.173
c, L = cl.grow_item(c0, [0, 0, 1], L0, 0.029, 0.015)
top, bot = c[2] + L / 2, c[2] - L / 2
print("top %.3f (want ~0.778, < 0.82)  bottom %.3f (want 0.580 unchanged)" % (top, bot))
cl.set_items([(c, np.array([0, 0, 1.0]), L, 0.029, 0.015)])
t, P, sp = cl.tree()
left = P[(np.hypot(P[:, 0], P[:, 1]) < 0.03) & (P[:, 2] > 0.70) & (P[:, 2] < 0.80)]
print("nozzle pts left as obstacle:", len(left))
print("PASS" if abs(top - 0.778) < 0.006 and abs(bot - 0.58) < 1e-6 and len(left) == 0 else "FAIL")
