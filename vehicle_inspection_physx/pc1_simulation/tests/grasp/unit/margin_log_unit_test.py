# [단위 시험 2026-12-05] _margin_log: line_ok 와 같은 식의 여유 값, line_t 기록, 판정 안 바뀜
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import sys, math, numpy as np
for T in ("repo",):
    N = SIM + "navigation/"
    obst = np.array([0.0, 0.30])                                  # 장애물 점 하나
    bc = lambda g, xy, K, discs=(), th=None: float(np.linalg.norm(np.asarray(xy) - obst)) - 0.2126 - 0.07
    cc = lambda g, xy, K, lift, yw: 9.0
    class Gr:
        def band_clearance(s, *a, **k): return 9.0
    ns = dict(AUTO=dict(grid=Gr()), base_clear=bc, carriage_clear=cc, lynx_discs=lambda r: (), LINE_MARGIN=0.025, why_txt=lambda w: "w", base_why=lambda *a, **k: {},
              item_xy_excl=lambda it: None, GRIPPER=type("G", (), {"half_width": lambda s, d: 0.03})(), rot2=lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]),
              PRM=dict(m_arm=0.05), GRIP_Z=(0, 0), ARM_Z=(0, 0), wrap=lambda a: (a + math.pi) % (2 * math.pi) - math.pi, __name__="ml")
    exec(compile(open(N + "grasp_task.py", encoding="utf-8").read(), N + "grasp_task.py", "exec"), ns)
    t = object.__new__(ns["GraspTask"]); t.K = dict(PAD_X0=0.1, PAD_Y=0.0, pad_off=lambda w: (0, 0, 0)); t.plan = dict(lift=0.5, base=(0.0, -0.02, 0.0), z=0.6, wrist=None); t.item = dict(radius=0.03)
    ok = []
    # 지금 자리 여유 0.0174 (< 0.025) -> t=0 에서 막힘
    b, tgt = (0.0, 0.0, 0.0), (0.0, 0.004, 0.0)
    r = t.line_ok(b, tgt); m = t._margin_log(b, tgt)
    ok += [r is False, t.line_t is not None and 0.5 < t.line_t <= 0.6 + 1e-9,   # [저장소 판 2026-12-05] LINE_AWAY_PRM(tol 2 mm, 같은 날 사용자 승인) 뒤로는 t=0 이 아니라 여유가 2 mm 넘게 줄어드는 곳(t 0.5~0.6)에서 막힘. [이전] t.line_t == 0.0
           abs(m["clear_now"] - round(bc(None, (0, 0), None), 4)) < 1e-9, abs(m["clear_to"] - round(bc(None, (0, 0.004), None), 4)) < 1e-9,
           abs(m["clear_plan"] - round(bc(None, (0, -0.02), None), 4)) < 1e-9, m["margin"] == 0.025, m["stand_err_mm"] == 20.0]
    # 멀리 떨어지면 통과, line_t 는 그대로 None
    t.line_t = None; r2 = t.line_ok((0.0, -0.2, 0.0), (0.0, -0.21, 0.0)); ok += [r2 is True, t.line_t is None]
    print(T, "PASS" if all(ok) else "FAIL", sum(ok), len(ok), m, [i for i, v in enumerate(ok) if not v])
    if not all(ok): sys.exit(1)
