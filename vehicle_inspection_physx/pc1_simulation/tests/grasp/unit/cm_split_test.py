# [시험 2026-12-04] 쥐기 전/뒤 물품 범위: 손목 연결부(quick_connect) 바로 아래에 노즐이 오게 캔을 둠.
#   쥐기 전(held 없음): 노즐 점 = 장애물 -> 실패여야 함. 쥔 뒤(after_grasp / held): 노즐 = 물품 -> 노즐 때문에 실패하면 안 됨.
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import importlib.util, numpy as np
s = importlib.util.spec_from_file_location("cm", SIM + "navigation/collision_model.py")
cm = importlib.util.module_from_spec(s); s.loader.exec_module(cm)
r, m = cm.model()
q = cm.q_of(0.8, 0.3, (1.5708, 1.5708, 0.0), 0.3)            # 손이 아래를 향함 (위에서 잡기 자세)
base = (0.0, 0.0, 0.0)
W = r.fk(q, base, 0.0)
C, R, G, L = m.world(W) if hasattr(m, "world") else (None,) * 4
qc = C[L == "quick_connect_interface_link"]
p = qc[np.argmin(qc[:, 2])]                                   # 손목 연결부의 가장 낮은 구 중심
ftip = C[np.char.find(L.astype(str), "fingertip") >= 0][:, 2].min()
rng = np.random.default_rng(0)
top_body = p[2] - 0.035                                       # 몸통 윗끝: 연결부 3.5 cm 아래
noz = np.c_[p[0] + rng.normal(0, 0.003, 400), p[1] + rng.normal(0, 0.003, 400), rng.uniform(top_body, p[2] - 0.012, 400)]
body = np.c_[p[0] + 0.029 * np.cos(th := rng.uniform(0, 6.283, 3000)), p[1] + 0.029 * np.sin(th), rng.uniform(top_body - 0.175, top_body, 3000)]
cl = cm.DoorCloud((p[0], p[1])); cl.add(np.vstack([noz, body]))
c_meas = np.array([p[0], p[1], top_body - 0.0875]); ax = np.array([0, 0, 1.0])
cl.set_items([(c_meas, ax, 0.175, 0.029, 0.015)])
cg, Lg = cl.grow_item(c_meas, ax, 0.175, 0.029, 0.015)
cl.held_view = cl.view([(cg, ax, Lg, 0.029, 0.015)])
pre = cm.pose_clearance(cl, q, base)
post = cm.pose_clearance(cl, q, base, after_grasp=True)
print("grown top %.3f (nozzle top %.3f)" % (cg[2] + Lg / 2, noz[:, 2].max()))
print("before grasp: ok=%s worst=%.3f link=%s" % (pre["ok"], pre["worst"], pre["link"]))
print("after grasp : ok=%s worst=%.3f link=%s" % (post["ok"], post["worst"], post["link"]))
print("pre points %d, held_view points %d" % (len(cl.tree()[1]), len(cl.held_view.tree()[1])))
print("PASS" if (not pre["ok"]) and post["ok"] and len(cl.held_view.tree()[1]) < len(cl.tree()[1]) else "FAIL")
