# [단위 시험 2026-12-05] (1) GraspTask.close: 닿은 각 > 벌림+0.03 이면 들지 않고 놓음 / 정상 쥠은 그대로 held
#                        (2) auto_core._is_top_upright + _top_upright_pen 결과 이전과 같음. Isaac 없이 모듈 사본에 가짜 의존성.
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import asyncio, math, sys, ast, numpy as np
for T in ("repo",):
    N = SIM + "navigation/"
    calls = []
    class G:
        def __init__(s, gc): s.gc = gc
        async def close(s): return dict(s.gc)
        def open(s, *a, **k): calls.append("open")
        async def wait_still(s): pass
        def q(s): return np.array([0.30, 0.30])
    async def _sleep(t): pass
    async def _cap(*a): raise RuntimeError
    ns = dict(AUTO={}, log=lambda *a, **k: calls.append(("log", a[0] if a else "")), sim_sleep=_sleep, capture=_cap, save_image=lambda *a: None,
              _attach_prim=lambda c: ("/World/Items/SunFuel", 0.05), __name__="gt_test")
    exec(compile(open(N + "grasp_task.py", encoding="utf-8").read(), N + "grasp_task.py", "exec"), ns)
    GT = ns["GraspTask"]
    def run(qc, held=True, q_open=0.298):
        calls.clear(); ns["AUTO"].clear()
        ns["GRIPPER"] = G(dict(q_contact=qc, q=[qc, qc], target=0.05, defl=0.2, held=held, touch_s=0.3, settle_s=0.3, touch_timeout=False))
        t = object.__new__(GT); t.q_open = q_open; t.item = dict(radius=0.029); t.cls = "SunFuel"; t.plan = {}
        async def _ret(tag): calls.append(("retreat", tag))
        t.retreat_empty = _ret
        return asyncio.run(t.close()), list(calls), dict(ns["AUTO"])
    ok = []
    # 실패 사례 값 (위에서 잡기 4 회: 0.4966~0.4996, 벌림 0.296~0.299)
    for qc, op in ((0.4994, 0.298), (0.4966, 0.299), (0.5, 0.297)):
        r, c, A = run(qc, q_open=op)
        ok.append(isinstance(r, str) and r.startswith("잡기 확인 실패") and "잘못 쥠" in r and "open" in c and ("retreat", "back_after_fail") in c and "held" not in A)
    # 성공 사례 값 (11 회: 0.266~0.2927, 벌림 0.294~0.307) -> 그대로 held, 문구 없음
    for qc, op in ((0.2927, 0.307), (0.268, 0.295), (0.2912, 0.299), (0.2865, 0.296)):
        r, c, A = run(qc, q_open=op)
        ok.append(r is None and "open" not in c and A.get("held", {}).get("q_hold") == [qc, qc])
    # 경계: 벌림 + 0.03 정확히는 통과, 넘으면 거절
    ok.append(run(0.3279, q_open=0.298)[0] is None); ok.append(run(0.3285, q_open=0.298)[0] is not None)
    # 끄면 이전 동작
    ns["GRIP_REJECT_PRM"]["use"] = False; ok.append(run(0.4994)[0] is None); ns["GRIP_REJECT_PRM"]["use"] = True
    # 빈손(held False)은 이전 문구 그대로
    r = run(0.1141, held=False)[0]; ok.append(r.startswith("잡기 확인 실패 {"))
    # (2) 위에서 잡기 판정
    src = open(N + "auto_core.py", encoding="utf-8").read(); tree = ast.parse(src)
    ns2 = dict(np=np, math=math, CLEAR_PRM=dict(top_upright_tier=2.0, top_upright_deg=15.0, top_upright_exclude=True))
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("_is_top_upright", "_top_upright_pen"):
            exec(compile(ast.Module(body=[n], type_ignores=[]), N + "auto_core.py", "exec"), ns2)
    f, P = ns2["_is_top_upright"], ns2["_top_upright_pen"]
    up, lying = dict(axis3=np.array([0, 0, 1.0])), dict(axis3=np.array([1.0, 0, 0.1]))
    ok += [f("top z+1 i1", up), f("top z+1 i1", {}), not f("top z+1 i1", lying), not f("side_up z+1 i0", up), not f("side z+1 i0", up),
           P("top z+1 i1", up) == 2.0, P("top z+1 i1", lying) == 0.0, P("side_up z+1 i0", up) == 0.0,
           src.count("_is_top_upright(name, item)") == 3 and "세운 물품 위에서 잡기 제외 (%s)" in src]
    print(T, "PASS" if all(ok) else "FAIL", sum(ok), len(ok), [i for i, v in enumerate(ok) if not v])
    if not all(ok): sys.exit(1)
