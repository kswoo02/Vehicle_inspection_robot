"""손목 카메라 프레임 -> Roboflow 워크플로 -> 위험/안전 판정 (127.0.0.1 전용 HTTP 서비스, 기본 :8767).

원본: /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_roboflow_inspection (팀 패키지). 합치면서 자체 화면(index.html, ui.js, ui.css)은 뺐다.
화면은 차량 검문 UI(/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui)가 맡고, Isaac 브리지(vehicle_inspection_physx/pc1_simulation/ros2_bridge/isaac_ui_bridge.py)가
mission() 로그의 "inspection result" 를 감지 이벤트로 보낸다.
실행: ROBOFLOW_API_KEY 를 설정한 셸에서  ~/door_opening/.venv_inspection/bin/python /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc2_control/web/backend/inspection_rf/server.py
"""
import argparse
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Full, Queue
import re
from threading import Lock, Thread
from urllib.parse import urlsplit

from risk import InspectionError, Workflow

ROOT = Path(__file__).resolve().parent
ID = re.compile(r"[0-9a-f]{32}")
ROBOT_FRAME = re.compile(r"/api/robot/frame/([0-9a-f]{32})")
DOOR = re.compile(r"[A-Z][0-9]{1,2}|unknown")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Inspections:
    def __init__(self, workflow):
        self.workflow = workflow
        self.lock = Lock()
        self.queue = Queue(maxsize=24)
        self.robot_results = OrderedDict()
        self.state = {"mission_id": None, "phase": "idle", "decision": None, "accepted": 0,
                      "completed": 0, "errors": 0, "dropped": 0, "latest": None,
                      "alerts": [], "safe_seen": False, "last_danger": None, "uncertain": 0}
        Thread(target=self.process, daemon=True).start()

    def snapshot(self):
        with self.lock:
            return {**self.state, "alerts": list(self.state["alerts"])}

    def begin(self, mission_id):
        with self.lock:
            if self.state["mission_id"] == mission_id:
                return
            self.robot_results.clear()
            self.state.update(mission_id=mission_id, phase="scanning", decision=None,
                              accepted=0, completed=0, errors=0, dropped=0, latest=None,
                              alerts=[], safe_seen=False, last_danger=None, uncertain=0, updated_at=now())

    def robot_result(self, mission_id, frame_id):
        with self.lock:
            if self.state["mission_id"] != mission_id or frame_id not in self.robot_results:
                return 404, {}
            value = self.robot_results[frame_id]
            return (202, {}) if value is None else (200, value)

    def add(self, mission_id, frame_id, door, jpg):
        with self.lock:
            if self.state["mission_id"] != mission_id or self.state["phase"] != "scanning":
                return 409
            try:
                self.queue.put_nowait((mission_id, frame_id, door, jpg))
            except Full:
                return 503
            self.robot_results[frame_id] = None
            if len(self.robot_results) > 40:
                self.robot_results.popitem(last=False)
            self.state["accepted"] += 1
            self.state["updated_at"] = now()
        return 202

    def finish(self, mission_id, dropped, aborted):
        with self.lock:
            if self.state["mission_id"] != mission_id:
                return False
            if self.state["phase"] != "scanning":
                return True
            self.state.update(dropped=dropped, phase="aborted" if aborted else "processing",
                              updated_at=now())
            self.update_decision()
        return True

    def update_decision(self):
        state = self.state
        if state["last_danger"]:
            state["decision"] = "danger"
        elif (state["phase"] == "processing" and state["completed"] == state["accepted"]
              and state["safe_seen"] and state["errors"] == state["dropped"] == state["uncertain"] == 0):
            state["decision"] = "safe"
        else:
            state["decision"] = None
        if state["phase"] == "processing" and state["completed"] == state["accepted"]:
            state["phase"] = "finished"

    def process(self):
        while True:
            mission_id, frame_id, door, jpg = self.queue.get()
            with self.lock:
                if self.state["mission_id"] != mission_id:
                    continue
            try:
                report = self.workflow.inspect(jpg)
            except InspectionError as error:
                report = {"decision": "undetermined", "reason": str(error), "detections": [],
                          "unmapped_classes": [], "error": True}
            except Exception:
                report = {"decision": "undetermined", "reason": "검사 결과 처리에 실패했습니다.",
                          "detections": [], "unmapped_classes": [], "error": True}
            robot_result = report.pop("robot", {"detections": [], "image_size": None})
            entry = {**report, "frame_id": frame_id, "door": door, "at": now()}
            with self.lock:
                state = self.state
                if state["mission_id"] != mission_id:
                    continue
                if frame_id in self.robot_results:
                    self.robot_results[frame_id] = robot_result
                state["completed"] += 1
                state["latest"] = entry
                state["updated_at"] = entry["at"]
                if report.get("error"):
                    state["errors"] += 1
                elif report["decision"] == "safe":
                    state["safe_seen"] = True
                elif report["decision"] == "danger":
                    state["last_danger"] = entry
                    state["alerts"] = [entry, *state["alerts"][:19]]
                elif report["unmapped_classes"] or report.get("uncertain_danger"):
                    state["uncertain"] += 1
                self.update_decision()


def handler_for(inspections):
    class Handler(BaseHTTPRequestHandler):
        def local_host(self):
            port = self.server.server_port
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if port == 80:
                allowed.update(("127.0.0.1", "localhost"))
            if self.headers.get("Host") in allowed:
                return True
            self._json(403, {"error": "use the loopback host"})
            return False

        def _send(self, status, payload, media_type):
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, status, payload):
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            if not self.local_host():
                return
            path = urlsplit(self.path).path
            if path == "/api/inspection":
                self._json(200, inspections.snapshot())
            elif match := ROBOT_FRAME.fullmatch(path):
                mission = self.headers.get("X-Inspection-Mission", "")
                code, data = inspections.robot_result(mission, match[1])
                self._json(code, data)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.local_host():
                return
            path = urlsplit(self.path).path
            if self.headers.get("Origin"):
                self._json(403, {"error": "use the local camera bridge"})
                return
            mission_id = self.headers.get("X-Inspection-Mission", "")
            if not ID.fullmatch(mission_id):
                self._json(400, {"error": "invalid mission id"})
                return
            if path == "/api/mission/start":
                inspections.begin(mission_id)
                self._json(200, {"ok": True})
            elif path == "/api/mission/end":
                try:
                    dropped = int(self.headers.get("X-Inspection-Dropped", "0"))
                    if not 0 <= dropped <= 100000:
                        raise ValueError
                except ValueError:
                    self._json(400, {"error": "invalid dropped count"})
                    return
                ok = inspections.finish(mission_id, dropped, self.headers.get("X-Inspection-Aborted") == "1")
                self._json(200 if ok else 409, {"ok": ok})
            elif path == "/api/frame":
                frame_id = self.headers.get("X-Inspection-Frame", "")
                door = self.headers.get("X-Inspection-Door", "")
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if (not ID.fullmatch(frame_id) or not DOOR.fullmatch(door)
                    or not 4 <= length <= 2 * 1024 * 1024 or self.headers.get_content_type() != "image/jpeg"):
                    self._json(400, {"error": "invalid frame"})
                    return
                self.connection.settimeout(3)
                try:
                    jpg = self.rfile.read(length)
                except TimeoutError:
                    self._json(408, {"error": "frame read timed out"})
                    return
                if len(jpg) != length or not jpg.startswith(b"\xff\xd8") or not jpg.endswith(b"\xff\xd9"):
                    self._json(400, {"error": "invalid JPEG"})
                    return
                status = inspections.add(mission_id, frame_id, door, jpg)
                self._json(status, {"ok": status == 202})
            else:
                self._json(404, {"error": "not found"})

        def log_message(self, _, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--probe", type=Path, metavar="IMAGE",
                        help="이미지 한 장으로 워크플로 판정 확인")
    args = parser.parse_args()
    try:
        workflow = Workflow.from_env()
    except InspectionError as error:
        parser.exit(2, f"{error}\n")
    except (ImportError, TypeError, ValueError):
        parser.exit(2, "inference-sdk 최신 버전과 검사 환경변수 설정을 확인하세요.\n")
    if args.probe is not None:
        try:
            print(json.dumps(workflow.inspect(args.probe.read_bytes()), ensure_ascii=False, indent=2))
        except (InspectionError, OSError) as error:
            parser.exit(2, f"{error}\n")
        return
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(Inspections(workflow))) as server:
        print(f"검사 서비스 http://127.0.0.1:{args.port}/api/inspection", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
