# [단위 시험 2026-12-05] 진입점 거리 d0: 이전(반지름 + 7 cm) vs 새(물품 끝 + 7 cm). 옆 잡기는 같고 위에서 잡기만 커지는지 + 새 경유점 판정
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import sys, ast, pickle, importlib.util, numpy as np
NAV = SIM + ""
s = importlib.util.spec_from_file_location("cm", NAV + "navigation/collision_model.py"); cm = importlib.util.module_from_spec(s); s.loader.exec_module(cm)
g = {"_rn": np}
for node in ast.parse(open(NAV + "robots/robot1/reach_ik.py", encoding="utf-8").read()).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("solve_wrist_at", "tilt_approach"):
        exec(compile(ast.Module(body=[node], type_ignores=[]), "reach_ik", "exec"), g)
PAD = np.array([0.010, 0.0, 0.0]); rob = cm.model()[0]
Q_OPEN, Q_HOLD, UP, LIFT_TR = 0.299, 0.03, 0.07, 0.09
for f in sys.argv[1:]:
    S = pickle.load(open(f, "rb")); pl, it = S["plan"], S["item"]; gr = pl["grasp"]
    r = float(it["radius"]); c = np.asarray(it["center"], float)
    c3 = np.array([c[0], c[1], 0.5 * (it["z_bot"] + it["z_top"])]); L = it["z_top"] - it["z_bot"]; ax = np.asarray(it.get("axis3", (0, 0, 1.0)), float)
    cl = cm.DoorCloud(c3[:2]); cl.add(S["cloud_P"]); E = cm.COLL_PRM["item_err"]
    cl.set_items([(c3, ax, L, r, E)]); cg, Lg = cl.grow_item(c3, ax, L, r, E)
    cl.held_view = cl.view([(cg, ax, Lg, r, E)]); cl.full_view = cl.view([])
    bg = tuple(float(v) for v in pl["base"]); bp = tuple(float(v) for v in pl["pre_base"])
    Rw = np.asarray(gr["R_w"], float); p_w = c3 + np.asarray(gr["p_rel"], float); wr = tuple(pl["wrist"])
    tool = lambda l_, a_: (lambda T: T[:3, 3] + T[:3, :3] @ PAD)(rob.fk(cm.q_of(l_, a_, wr), bg, 0.0)["grasp_center_link"])
    bh = np.array([np.cos(bg[2]), np.sin(bg[2]), 0.0])
    held = cm.held_local(cm.q_of(pl["lift"], pl["ext"], wr, Q_OPEN), bg, cg, ax, Lg, r, E)
    for tag, kw in (("old", {}), ("new", dict(item=(cg, ax, Lg, r)))):
        ap = g["tilt_approach"](tool, bh, p_w, Rw[:, 0], r, **kw)
        res = cm.path_check(cl, cm.grasp_waypoints_exec(bg, bp, pl["lift"], wr, UP, LIFT_TR, Q_OPEN, Q_HOLD, held, ap))
        print("@@ %s %-14s %s d0 %.3f pre z %.3f (grown top %.3f) pre lift %.3f | ok %s worst %.4f %s" % (f.split("/")[-1][9:15], gr["name"], tag, ap["d0"], ap["pre_xyz"][2], cg[2] + Lg / 2, ap["pre"][0], res["ok"], res["worst"], res.get("stage")))
