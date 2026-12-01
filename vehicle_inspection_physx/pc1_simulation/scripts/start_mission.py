"""Isaac Sim(MCP 확장, 포트 8766)에 장면 구성 + 미션 시작을 보낸다. Isaac 을 먼저 띄운 뒤 실행.
    python3 -I pc1_simulation/scripts/start_mission.py            # 장면 구성 + 미션 시작 (양쪽 문)
    python3 -I pc1_simulation/scripts/start_mission.py --setup    # 장면만 구성 (미션 시작 안 함)
    python3 -I pc1_simulation/scripts/start_mission.py --abort    # 돌고 있는 미션 중단
경로는 이 파일 위치에서 계산하므로 폴더를 옮겨도 그대로 쓴다 (install.sh 로 바뀌는 경로와 무관).
"""
import json
import os
import socket
import sys

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
PORT = int(os.environ.get("MCP_PORT", "8766"))


def send(code, timeout=900):
    s = socket.create_connection(("127.0.0.1", PORT), timeout=timeout)
    s.sendall(json.dumps({"type": "simulation.execute_script", "params": {"code": code}}).encode())
    buf = b""
    while True:
        c = s.recv(1 << 16)
        if not c:
            break
        buf += c
        try:
            out = json.loads(buf)
            break
        except ValueError:
            continue
    res = out.get("result", out)
    if isinstance(res, str):
        try:
            res = json.loads(res)
        except ValueError:
            pass
    return res.get("stdout", "") if isinstance(res, dict) else str(res)


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "--abort":
        print(send('import builtins\nbuiltins.AUTO_NS["AUTO"]["abort_req"] = True\nprint("abort 요청")'))
        return
    code = ('import builtins\n'
            'builtins.AUTO_NS = {"__name__": "auto_ns"}\n'
            'exec(open(%r).read(), builtins.AUTO_NS)\n' % (SIM + "world/setup_auto.py"))
    if arg != "--setup":
        code += 'exec("import asyncio\\nAUTO_TASK = asyncio.ensure_future(mission(wait_car=False, both_sides=True))", builtins.AUTO_NS)\nprint("mission started")\n'
    print(send(code)[-2000:])
    print("상태 보기: python3 -I %sscripts/mcp_status.py" % SIM)


if __name__ == "__main__":
    main()
