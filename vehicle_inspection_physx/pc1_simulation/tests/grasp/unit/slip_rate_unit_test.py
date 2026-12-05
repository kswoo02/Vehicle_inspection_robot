# [단위 시험 2026-12-05] 미끄러짐 판정 slip_check (grasp_task.py) 를 기록된 실제 손가락 각 시계열로 다시 돌림. 모듈은 함수만 꺼내 씀 (Isaac 없이).
import os as _os
SIM = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..")) + "/"   # [저장소 경로] pc1_simulation/
DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data") + "/"
import ast, json, numpy as np
F = SIM + "navigation/grasp_task.py"
src = open(F, encoding="utf-8").read(); tree = ast.parse(src)
ns = {}
for n in tree.body:
    if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SLIP_GUARD_PRM" for t in n.targets)) or (isinstance(n, ast.FunctionDef) and n.name == "slip_check"):
        exec(compile(ast.Module([n], []), F, "exec"), ns)
chk, P = ns["slip_check"], ns["SLIP_GUARD_PRM"]
R = DATA
def run(ts, qs, step=0.05):
    q_hold = qs[0]; hist = []; t_next = ts[0]
    for t, q in zip(ts, qs):
        if t < t_next: continue
        t_next = t + step; hist.append((t, q)); r = chk(hist, q_hold, P)
        if r: return round(t - ts[0], 2), r
    return None, None
# [저장소 판] 원래 base_watch 기록 (6' 1차 오판 구간 t 1365~1376) 은 다음 실행에 덮여 없어짐.
#   오판 사례 = 그때 잰 느린 손가락 처짐 속도 0.0025 rad/s 를 그대로 만든 합성 시계열 (캔은 손과 같이 움직였음, 실제 미끄러짐 아님)
#   (같은 속도로 10 s 넘게 처지면 누적 양 상한 dq_max 0.025 에 걸림 - 설계대로. 실제 잘 쥔 기록은 0.0015 rad/s)
#   잘 쥠 사례 = 2026-12-05 통합 시험 A 앞 1 실제 기록 (들기 ~ 1 m 후진, 0.1 s)
def creep(rate, T=8.0, q0=0.30, dt=0.1):
    ts = [i * dt for i in range(int(T / dt) + 1)]; return ts, [q0 - rate * t for t in ts]
gh = json.load(open(R + "20261205_good_hold_afront.json"))["s"]
fs = json.load(open(R + "20261205_rear7_force.json"))["fs"]
rs_t = [r["t"] for r in fs]; rs_q = [float(np.mean(r["fing"])) for r in fs]
d_of = {round(r["t"] - fs[0]["t"], 2): (r["d_mm"], r["d_deg"]) for r in fs}
cases = [("오판 (느린 처짐 0.0025 rad/s 8 s, 합성)", *creep(0.0025), False),
         ("잘 쥠 (통합 A 앞 1, 들기~1 m 후진)", [r[0] for r in gh], [r[1] for r in gh], False),
         ("진짜 미끄러짐 (뒷문 7, 90° 돌아 빠짐)", rs_t, rs_q, True)]
ok_all = True
for name, ts, qs, want in cases:
    t_hit, r = run(ts, qs)
    ok = (t_hit is not None) == want
    extra = ""
    if want and t_hit is not None:
        k = min(d_of, key=lambda x: abs(x - t_hit)); extra = " 그때 손 안 이동 %.1f mm, 회전 %.1f°" % d_of[k]
    # 이전 판정 (dq 0.010)
    old = next((round(t - ts[0], 2) for t, q in zip(ts, qs) if qs[0] - q > 0.010), None)
    print("%s %-36s 새 판정: %s%s | 이전(dq 0.010): %s" % ("PASS" if ok else "FAIL", name, "안 걸림" if t_hit is None else "%.2f s 에 %s (dq %.4f%s)" % (t_hit, r["kind"], r["dq"], "" if r["rate"] is None else ", %.4f rad/s" % r["rate"]), extra, "안 걸림" if old is None else "%.2f s" % old))
    ok_all &= ok
# 경계: 상한, 창 쌓이기 전
h = [(0.0, 0.30), (0.1, 0.30 - 0.026)]; r = chk(h, 0.30, P); b1 = r is not None and r["kind"] == "양"
h = [(0.0, 0.30), (1.0, 0.29)]; b2 = chk(h, 0.30, P) is None
h = [(0.0, 0.30), (1.5, 0.30 - 0.0036 * 1.5)]; b3 = chk(h, 0.30, P) is not None
h = [(0.0, 0.30), (1.5, 0.30 - 0.0034 * 1.5)]; b4 = chk(h, 0.30, P) is None
print("%s 경계: 상한 0.026 걸림 %s / 창 1.5 s 전 판정 안 함 %s / 0.0036 걸림 %s / 0.0034 통과 %s" % ("PASS" if all((b1, b2, b3, b4)) else "FAIL", b1, b2, b3, b4))
ok_all &= all((b1, b2, b3, b4))
print("결과", "ALL PASS" if ok_all else "FAIL")
