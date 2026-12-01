"""Isaac(MCP 8766) 안에서 돌고 있는 미션 상태를 한 줄로 출력 (감시용).
    python3 -I /home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/pc1_simulation/scripts/mcp_status.py [--done]   (--done: 끝났거나 오류면 종료 코드 0)
"""
import json
import socket
import sys

CODE = r'''
import builtins, json
NS = builtins.AUTO_NS
s = NS["auto_status"]()
rig = NS["AUTO"].get("lidar_rig")
t = NS.get("AUTO_TASK")
print("@@" + json.dumps(dict(state=s["state"], t=s["t"], picked=s["picked"], skipped=s["skipped"], err=(s["error"] or "")[-300:],
      scans=sum(u.scans for u in rig.units.values()) if rig else None, done=bool(t and t.done()),
      last=[m for _, m in s["last"][-3:]], car_touch=sum(v["n"] for v in s["car_touch"].values())), ensure_ascii=False, default=str))
'''


def main():
    s = socket.create_connection(("127.0.0.1", 8766), timeout=30)
    s.sendall(json.dumps({"type": "simulation.execute_script", "params": {"code": CODE}}).encode())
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
        res = json.loads(res)
    line = next((l[2:] for l in res.get("stdout", "").splitlines() if l.startswith("@@")), None)
    if line is None:
        print("응답 이상:", str(res)[:300])
        return 1
    r = json.loads(line)
    print(json.dumps(r, ensure_ascii=False), flush=True)
    if "--done" in sys.argv:
        return 0 if (r["done"] or r["err"]) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
