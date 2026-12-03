# [수정 2026-12-02 사용자] Isaac(MCP :8766) 안에서 파이썬 한 줄 실행하고 stdout 출력:  python3 -I q.py "<코드>"
import json, socket, sys
def q(code):
    s = socket.create_connection(("127.0.0.1", 8766), timeout=10); s.sendall(json.dumps({"type": "simulation.execute_script", "params": {"code": code}}).encode()); b = b""
    while True:
        c = s.recv(65536)
        if not c: break
        b += c
        try: r = json.loads(b); break
        except json.JSONDecodeError: pass
    res = r.get("result", r); res = json.loads(res) if isinstance(res, str) else res; return res["stdout"]
print(q(sys.argv[1]))
