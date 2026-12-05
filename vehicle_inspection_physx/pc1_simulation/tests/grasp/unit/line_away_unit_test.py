# [단위 시험 2026-12-05] grasp_task.GraspTask.line_ok: 이미 띠 안이면 여유가 줄지 않는 이동만 허용 (LINE_AWAY_PRM)
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import ast, math, types, numpy as np
F = SIM + "navigation/grasp_task.py"
src = open(F, encoding="utf-8").read(); tree = ast.parse(src)
cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GraspTask"][0]
fn = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "line_ok"][0]
prm = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "LINE_AWAY_PRM"][0]
CL = {}   # 여유 함수: x 좌표에 따라
class Grid:
    def band_clearance(self, *a, **k): return 1.0
G = dict(np=np, math=math, AUTO=dict(grid=Grid()), LINE_MARGIN=0.025, PRM=dict(m_arm=0.05), GRIP_Z=(0, 0), ARM_Z=(0, 0),
         item_xy_excl=lambda it: None, GRIPPER=types.SimpleNamespace(half_width=lambda d: 0.0), wrap=lambda a: a,
         lynx_discs=lambda r: (), base_clear=lambda g, xy, K, d, th=None: CL["f"](xy), carriage_clear=lambda g, xy, K, l, y: 9.0,
         base_why=lambda *a, **k: {}, why_txt=lambda w: "x", rot2=lambda y: np.eye(2))
exec(compile(ast.Module(body=[prm], type_ignores=[]), F, "exec"), G)
exec(compile(ast.Module(body=[fn], type_ignores=[]), F, "exec"), G)
self = types.SimpleNamespace(K=dict(PAD_X0=0, PAD_Y=0, pad_off=lambda w: [0, 0, 0]), item=dict(radius=0.03), plan=dict(lift=0.5, z=0.6, wrist=None))
ok = lambda b0, b1: G["line_ok"](self, b0, b1)
res = []
def chk(name, cond): res.append((name, bool(cond))); print("PASS" if cond else "FAIL", name)
CL["f"] = lambda xy: -0.007 + (0.0 - xy[1]) * 1.0          # y 가 줄면(-쪽) 여유 증가: 7번 1회차 (지금 -0.007, 가는 곳 0.08)
chk("띠 안에서 멀어지는 이동 허용", ok((0, 0, 0), (0, -0.09, 0)))
chk("띠 안에서 더 가까워지는 이동 막음", not ok((0, 0, 0), (0, 0.01, 0)))
CL["f"] = lambda xy: 0.078 - (xy[1] + 0.0) * 4.0           # 2회차: 지금 0.078, 가는 곳 -0.0135 (가까워짐)
chk("밖에서 띠 안으로 들어가는 이동 막음", not ok((0, 0, 0), (0, 0.025, 0)))
CL["f"] = lambda xy: 0.10
chk("여유 충분: 허용 (예전과 같음)", ok((0, 0, 0), (0.05, 0.05, 0)))
CL["f"] = lambda xy: -0.007 - 0.001 * math.sin(xy[0] * 300)   # 띠 안 옆걸음, 잡음 1 mm < tol 2 mm
chk("띠 안 같은 여유 옆걸음(잡음 tol 안) 허용", ok((0, 0, 0), (0.03, 0, 0)))
CL["f"] = lambda xy: -0.007 - xy[0] * 0.2                     # 띠 안에서 3 mm 넘게 나빠짐
chk("띠 안에서 tol 넘게 나빠지면 막음", not ok((0, 0, 0), (0.03, 0, 0)))
G["LINE_AWAY_PRM"]["use"] = False; CL["f"] = lambda xy: -0.007 + (0.0 - xy[1])
chk("끄면 예전 동작 (띠 안이면 막음)", not ok((0, 0, 0), (0, -0.09, 0)))
print("%d/%d PASS" % (sum(r[1] for r in res), len(res)))
