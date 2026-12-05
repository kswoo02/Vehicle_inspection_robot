# [시험 보조 2026-12-05] 보기 자세 후보·점수(auto_mission LOOK_VIEW_PRM, look_view_plan, _look_here_views)를 켜진 Isaac 에 올림 (그 정의만 다시 실행)
import builtins, ast
g = builtins.AUTO_NS
R = VINSP_SIM + ""
n = []
for node in ast.parse(open(R + "navigation/auto_mission.py", encoding="utf-8").read()).body:
    nm = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else (node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
    if nm in ("LOOK_VIEW_PRM", "_look_region", "look_view_inputs", "look_view_plan", "_look_here_views"):
        exec(compile(ast.Module(body=[node], type_ignores=[]), "auto_mission.py", "exec"), g); n.append(nm)
print("@@ reloaded", n, "uses plan", "look_view_plan" in g["_look_here_views"].__code__.co_names)
