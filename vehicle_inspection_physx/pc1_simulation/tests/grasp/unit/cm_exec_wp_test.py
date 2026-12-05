# [단위 시험 2026-12-04 근본 해법 1구간] 저장된 실제 집기 상태로 (Isaac 없이):
#  계획 경유점 = 실행 순서(grasp_waypoints_exec, tilt_approach) 일 때 판정 vs 이전 경유점(grasp_waypoints) 판정.
#  기대: 2번 실패 상태의 '위에서 잡기' 는 새 경유점에서 거부 (진입점 뻗기 또는 하강 중 노즐/캔), 1번 성공 상태의 잡기는 통과.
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
    cl.set_items([(c3, ax, L, r, E)])
    cg, Lg = cl.grow_item(c3, ax, L, r, E)
    cl.held_view = cl.view([(cg, ax, Lg, r, E)]); cl.full_view = cl.view([])
    bg = tuple(float(v) for v in pl["base"]); bp = tuple(float(v) for v in pl["pre_base"])
    Rw = np.asarray(gr["R_w"], float); p_w = c3 + np.asarray(gr["p_rel"], float); wr = tuple(pl["wrist"])
    tool = lambda l_, a_: (lambda T: T[:3, 3] + T[:3, :3] @ PAD)(rob.fk(cm.q_of(l_, a_, wr), bg, 0.0)["grasp_center_link"])
    ap = g["tilt_approach"](tool, np.array([np.cos(bg[2]), np.sin(bg[2]), 0.0]), p_w, Rw[:, 0], r)
    q5 = cm.q_of(pl["lift"], pl["ext"], wr, Q_OPEN)
    held = cm.held_local(q5, bg, cg, ax, Lg, r, E)
    old = cm.path_check(cl, cm.grasp_waypoints(bg, bp, pl["lift"], pl["ext"], wr, UP, LIFT_TR, Q_OPEN, Q_HOLD, held))
    new = cm.path_check(cl, cm.grasp_waypoints_exec(bg, bp, pl["lift"], wr, UP, LIFT_TR, Q_OPEN, Q_HOLD, held, ap))
    print("@@", f.split("/")[-1], gr["name"], "pre_xyz", np.round(ap["pre_xyz"], 3), "pre(lift,arm)", np.round(ap["pre"], 3), "grasp(lift,arm)", np.round(ap["line"][-1], 3), "plan", round(pl["lift"], 3), round(pl["ext"], 3))
    for nm, rr in (("old", old), ("new", new)):
        print("   %s ok %s worst %.3f stage %s link %s" % (nm, rr["ok"], rr["worst"], rr.get("stage"), rr.get("link")))
