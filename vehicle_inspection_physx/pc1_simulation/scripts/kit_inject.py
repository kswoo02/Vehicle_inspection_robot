"""켜져 있는 Isaac Sim (MCP 확장, 127.0.0.1:8766) 에 파이썬 파일을 exec 하게 보낸다.
사용: python3 -I kit_inject.py <파일> [--wait 초] [--port 8766]
"""
import argparse
import json
import os
import socket
import sys
import time


def send(code, host, port, timeout=900.0):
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


def wait_port(host, port, wait):
    t_end = time.time() + wait
    while time.time() < t_end:
        try:
            with socket.create_connection((host, port), timeout=2):
                return True
        except OSError:
            time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ISAAC_MCP_PORT", 8766)))
    ap.add_argument("--wait", type=float, default=10.0)
    a = ap.parse_args()
    path = os.path.abspath(os.path.expanduser(a.file))
    if not os.path.exists(path):
        print("파일 없음:", path)
        return 1
    if not wait_port(a.host, a.port, a.wait):
        print("Isaac MCP 포트 %s:%d 가 안 열림 (Isaac 이 켜졌는지 확인)" % (a.host, a.port))
        return 2
    t_end = time.time() + max(a.wait, 60.0)
    while True:
        try:
            r = send("exec(open(%r).read())" % path, a.host, a.port)
        except OSError:
            r = {"status": "error", "message": "still starting up (연결 끊김)"}
        res = r.get("result", r)
        if isinstance(res, str):
            try:
                res = json.loads(res)
            except json.JSONDecodeError:
                pass
        msg = str(res.get("message", "")) if isinstance(res, dict) else ""
        if "still starting up" in msg and time.time() < t_end:       # 포트는 열렸지만 스테이지가 아직 없음
            time.sleep(3)
            continue
        break
    ok = isinstance(res, dict) and res.get("status") == "success"
    out = (res.get("stdout") or "").strip() if isinstance(res, dict) else ""
    print(out[-1500:] if ok else json.dumps(res, ensure_ascii=False, indent=1)[:2000])
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
