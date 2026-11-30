"""켜져 있는 Isaac Sim(MCP 확장, 127.0.0.1:8766)에 파이썬 파일을 exec 하게 보낸다.

사용: python3 tools/isaac_inject.py ~/door_opening/ui/isaac_ui_bridge.py [--port 8766] [--wait 300]
MCP 확장이 없으면 Isaac Sim Script Editor 에서 직접:  exec(open('<파일>').read())
"""
import argparse
import json
import os
import socket
import sys
import time


def send(code: str, host: str, port: int, timeout: float = 600.0) -> dict:
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(json.dumps({"type": "simulation.execute_script", "params": {"code": code}}).encode("utf-8"))
        buf = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
            try:
                return json.loads(buf.decode("utf-8"))
            except json.JSONDecodeError:
                continue
    return json.loads(buf.decode("utf-8") or "{}")


def wait_port(host: str, port: int, wait: float) -> bool:
    t_end = time.time() + wait
    while time.time() < t_end:
        try:
            with socket.create_connection((host, port), timeout=2):
                return True
        except OSError:
            time.sleep(2)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ISAAC_MCP_PORT", 8766)))
    ap.add_argument("--wait", type=float, default=300.0, help="Isaac MCP 포트가 열릴 때까지 기다리는 시간(s)")
    a = ap.parse_args()
    path = os.path.abspath(os.path.expanduser(a.file))
    if not os.path.exists(path):
        print("파일 없음:", path)
        return 1
    if not wait_port(a.host, a.port, a.wait):
        print(f"Isaac Sim MCP 포트 {a.host}:{a.port} 가 열리지 않음 (Isaac 이 켜졌는지, MCP 확장이 켜졌는지 확인)")
        return 2
    r = send(f"exec(open({path!r}).read())", a.host, a.port)
    res = r.get("result", r)
    if isinstance(res, str):
        try:
            res = json.loads(res)
        except json.JSONDecodeError:
            pass
    print(json.dumps(res, ensure_ascii=False, indent=1)[:2000])
    ok = isinstance(res, dict) and res.get("status") == "success"
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
