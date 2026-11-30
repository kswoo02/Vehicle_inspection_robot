"""Send captured RGB frames to the localhost inspection service without blocking Isaac."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from io import BytesIO
import json
import math
import os
import re
from threading import BoundedSemaphore, Lock
from time import monotonic
from uuid import uuid4


class InspectionBridge:
    def __init__(self, port, wait_s=6.0):
        self.port = port
        self.wait_s = wait_s
        self.mission_id = uuid4().hex
        self.dropped = 0
        self.lock = Lock()
        self.pending = BoundedSemaphore(8)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inspection-ui")
        self.accepting = True
        self.server_ready = False
        self.executor.submit(self.start)

    @classmethod
    def from_env(cls):
        port = os.environ.get("INSPECTION_UI_PORT")
        if not port:
            return None
        try:
            value = int(port)
            wait_s = float(os.environ.get("INSPECTION_WAIT_S", "6"))
            if not 1 <= value <= 65535 or not math.isfinite(wait_s) or not 0 < wait_s <= 30:
                raise ValueError
        except ValueError:
            print("[inspection] 포트는 1~65535, 응답 대기는 0초 초과 30초 이하여야 합니다.")
            return None
        return cls(value, wait_s)

    def send(self, path, body=None, **headers):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=1.5)
        try:
            conn.request("POST", path, body, {
                "X-Inspection-Mission": self.mission_id, **headers,
            })
            with conn.getresponse() as response:
                response.read()
                return 200 <= response.status < 300
        except (OSError, HTTPException):
            return False
        finally:
            conn.close()

    def start(self):
        self.server_ready = self.send("/api/mission/start")
        if not self.server_ready:
            print("[inspection] 로컬 검사 서비스에 연결할 수 없습니다.")

    def submit(self, rgb, door):
        if not self.accepting:
            return
        if not self.pending.acquire(blocking=False):
            self.record_drop()
            return
        door = door if isinstance(door, str) and re.fullmatch(r"[A-Z][0-9]{1,2}", door) else "unknown"
        frame_id = uuid4().hex
        sent = self.executor.submit(self.frame, frame_id, rgb, door)
        return frame_id, sent

    def record_drop(self):
        with self.lock:
            self.dropped += 1

    def frame(self, frame_id, rgb, door):
        delivered = False
        try:
            if not self.server_ready:
                return
            from PIL import Image

            with BytesIO() as buffer:
                Image.fromarray(rgb, mode="RGB").save(buffer, "JPEG", quality=91)
                jpg = buffer.getvalue()
            delivered = self.send("/api/frame", jpg, **{
                "Content-Type": "image/jpeg", "X-Inspection-Frame": frame_id,
                "X-Inspection-Door": door,
            })
        except Exception:
            print("[inspection] 손목 카메라 영상 전송에 실패했습니다.")
        finally:
            if not delivered:
                self.record_drop()
            self.pending.release()
        return delivered

    async def result(self, ticket):
        if ticket is None:
            return None
        frame_id, future = ticket
        deadline = monotonic() + self.wait_s
        while not future.done() and monotonic() < deadline:
            await asyncio.sleep(.05)
        if not future.done() or not future.result():
            return None
        while monotonic() < deadline:
            timeout = min(deadline - monotonic(), 1.5)
            request = self.executor.submit(self.read_result, frame_id, max(.01, timeout))
            while not request.done() and monotonic() < deadline:
                await asyncio.sleep(.05)
            if not request.done():
                return None
            status, result = request.result()
            if status != 202:
                return result if status == 200 else None
            await asyncio.sleep(.15)
        return None

    def read_result(self, frame_id, timeout):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("GET", f"/api/robot/frame/{frame_id}",
                         headers={"X-Inspection-Mission": self.mission_id})
            with conn.getresponse() as response:
                return response.status, json.loads(response.read())
        except (OSError, HTTPException, ValueError):
            return 0, None
        finally:
            conn.close()

    def finish(self, aborted=False):
        if not self.accepting:
            return
        self.accepting = False
        self.executor.submit(self.end, aborted)
        self.executor.shutdown(wait=False)

    def end(self, aborted):
        if self.server_ready and not self.send("/api/mission/end", **{
            "X-Inspection-Dropped": str(self.dropped),
            "X-Inspection-Aborted": "1" if aborted else "0",
        }):
            print("[inspection] 검사 종료 상태를 전송하지 못했습니다.")
