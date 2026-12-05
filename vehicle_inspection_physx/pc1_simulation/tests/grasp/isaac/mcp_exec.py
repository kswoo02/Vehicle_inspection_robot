# MCP(127.0.0.1:8766) 로 Isaac 안에서 스크립트 실행: python3 -I mcp_exec.py <script.py>
import json, socket, sys
code = sys.stdin.read() if sys.argv[1] == "-" else open(sys.argv[1], encoding="utf-8").read()
# [저장소 판] 시험 폴더·모듈 경로를 Isaac 쪽 builtins 로 넘김 (시험 스크립트는 VINSP_TEST_DIR / VINSP_SIM / VINSP_LOG_DIR 이름만 씀)
import os
_here = os.path.dirname(os.path.abspath(__file__)) + "/"
_sim = os.path.abspath(os.path.join(_here, "..", "..", "..")) + "/"
code = ("import builtins as _vb, os as _vo\n_vb.VINSP_TEST_DIR = %r; _vb.VINSP_SIM = %r; _vb.VINSP_LOG_DIR = %r\n"
        "_vo.makedirs(_vb.VINSP_LOG_DIR, exist_ok=True); _vo.makedirs(_vb.VINSP_TEST_DIR + 'gn_data/snaps', exist_ok=True)\n"
        % (_here, _sim, _here + "logs/")) + code
s = socket.create_connection(("127.0.0.1", 8766), timeout=900)
s.sendall(json.dumps({"type": "simulation.execute_script", "params": {"code": code}}).encode())
buf = b""
while True:
    c = s.recv(65536)
    if not c: break
    buf += c
    try: r = json.loads(buf.decode()); break
    except json.JSONDecodeError: continue
else:
    r = json.loads(buf.decode() or "{}")
res = r.get("result", r)
print((res.get("stdout") or res.get("output") or "") + (("\n[stderr] " + res["stderr"][-1500:]) if res.get("stderr") else "") if isinstance(res, dict) else res)
if isinstance(res, dict) and res.get("status") not in (None, "success"): print("[status]", res.get("status"), res.get("message", ""))
