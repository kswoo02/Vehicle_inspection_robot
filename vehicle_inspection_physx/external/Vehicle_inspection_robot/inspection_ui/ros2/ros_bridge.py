"""ROS 2 ↔ 검문 서버 연결 노드 (골격).

실행 (저장소 inspection_ui/ 에서):
    source /opt/ros/jazzy/setup.bash
    source config/ros_env.sh
    .venv/bin/python ros2/ros_bridge.py          # SERVER_URL 기본 http://127.0.0.1:8000

로봇 → 서버: 아래 토픽(std_msgs/String, data는 JSON)을 받아 POST /api/events 로 보낸다.
    /inspection/state      {"robot": "robot1", "state": "수색 중", "zone": "UB-12", "event": "..."}
    /inspection/pose       {"robot": "robot1", "x": -1.6, "y": 2.2, "yaw": 90}   ← 차량 기준 좌표(m, 차 중심 원점, 앞쪽 +y)
    /inspection/capture    {"zone": "UB-12", "kind": "수색", "ok": true, "image": "images/..."}  (이미지는 먼저 POST /api/images)
                           kind: "수색" | "확인 촬영",  간극 부족: {"zone": "UB-78", "ok": false, "reason": "하부 간극 부족"}
    /inspection/detection  {"zone": "UB-56", "item": "위치추적기", "confidence": 0.93, "box": [x1, y1, x2, y2], "pos": [x, y, z]}
    /inspection/retrieval  {"zone": "UB-56", "item": "위치추적기", "ok": true}  또는 {"ok": false, "reason": "도달 불가"}
    /inspection/alerts     {"kind": "차량 움직임", "zone": "UB-12", "message": "..."}
    /inspection/done       {"status": "완료"}  또는 {"status": "중단", "reason": "..."}
  inspection_id 를 빼면 마지막 start 명령의 검문 번호를 자동으로 붙인다.
  구간 코드: UB-12(하부 1→2 우측면), UB-34(3→4 후면), UB-56(5→6 좌측면), UB-78(7→8 전면)

서버 → 로봇: /ws/robot 의 명령을 받아
    start  → /inspection/command(String JSON)로 발행 후 /inspection/start 서비스(std_srvs/Trigger) 호출
    stop, resume → /inspection/command 로 발행 (로봇 쪽 처리 TODO)
"""
import asyncio
import json
import os
import queue
import threading
import urllib.error
import urllib.parse   # [수정] 이미지 업로드 쿼리 ([원본] 없음)
import urllib.request

import rclpy
import websockets
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

SERVER_URL = os.environ.get("SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
WS_URL = SERVER_URL.replace("http", "ws", 1) + "/ws/robot"

# 토픽 → 서버 이벤트 종류
TOPICS = {
    "/inspection/state": "state",
    "/inspection/pose": "pose",
    "/inspection/capture": "capture",
    "/inspection/detection": "detection",
    "/inspection/retrieval": "retrieval",
    "/inspection/alerts": "alert",
    "/inspection/done": "done",
    "/inspection/vehicle": "vehicle",   # [수정] 차량 정차 {"stopped": true} ([원본] 없음)
}
# [수정] 이미지 토픽 (sensor_msgs/CompressedImage, format "png", header.frame_id = JSON 메타):
#   /inspection/capture_image  frame_id {"inspection_id", "zone", "kind"} -> POST /api/images 후 capture 이벤트
#   /inspection/view_image     frame_id {"name": "lidar", "caption"}      -> POST /api/view/<name> (진행 상황 라이다 화면)
# [원본] (없음)


class InspectionBridge(Node):
    def __init__(self) -> None:
        super().__init__("inspection_bridge")
        self.inspection_id: int | None = None
        self.outbox: queue.Queue = queue.Queue(maxsize=1000)  # 콜백을 막지 않도록 HTTP 전송은 별도 스레드
        for topic, kind in TOPICS.items():
            self.create_subscription(String, topic, lambda msg, k=kind, t=topic: self.on_topic(k, t, msg), 10)
        # [수정] 이미지 토픽 구독 ([원본] 없음)
        from sensor_msgs.msg import CompressedImage
        self.create_subscription(CompressedImage, "/inspection/capture_image", lambda m: self.on_image("capture", m), 5)
        self.create_subscription(CompressedImage, "/inspection/view_image", lambda m: self.on_image("view", m), 2)
        self.command_pub = self.create_publisher(String, "/inspection/command", 10)
        self.start_client = self.create_client(Trigger, "/inspection/start")
        threading.Thread(target=self.sender, daemon=True).start()
        threading.Thread(target=lambda: asyncio.run(self.command_loop()), daemon=True).start()
        self.get_logger().info(f"검문 서버 연결: {SERVER_URL}")

    # ---------- 로봇 → 서버 ----------
    def on_topic(self, kind: str, topic: str, msg: String) -> None:
        try:
            body = json.loads(msg.data)
            if not isinstance(body, dict):
                raise ValueError("JSON 객체가 아님")
        except ValueError as e:
            self.get_logger().warning(f"{topic}: JSON 해석 실패 ({e}) — 무시")
            return
        body["type"] = kind
        if "inspection_id" not in body and self.inspection_id is not None:
            body["inspection_id"] = self.inspection_id
        try:
            self.outbox.put_nowait(body)
        except queue.Full:
            self.get_logger().warning("전송 대기열이 가득 참 — 이벤트 버림")

    # [수정] 이미지 토픽 -> 전송 대기열 (실제 업로드는 sender 스레드)
    def on_image(self, kind: str, msg) -> None:
        try:
            meta = json.loads(msg.header.frame_id or "{}")
        except ValueError:
            self.get_logger().warning(f"{kind} 이미지: frame_id JSON 해석 실패 — 무시")
            return
        job = {"_image": kind, "meta": meta, "ext": (msg.format or "png").split(";")[0].strip().lower() or "png",
               "data": bytes(msg.data)}
        if kind == "view":                                     # 라이다 화면은 최신 1장만 의미 있음: 가득 차면 버림
            try:
                self.outbox.put_nowait(job)
            except queue.Full:
                pass
            return
        try:
            self.outbox.put_nowait(job)
        except queue.Full:
            self.get_logger().warning("전송 대기열이 가득 참 — 사진 버림")

    def send_image(self, job: dict) -> None:
        meta = job["meta"]
        if job["_image"] == "view":
            q = urllib.parse.urlencode({"caption": meta.get("caption", "")})
            req = urllib.request.Request(f"{SERVER_URL}/api/view/{meta.get('name', 'lidar')}?{q}", data=job["data"], method="POST",
                                         headers={"Content-Type": "application/octet-stream"})
            urllib.request.urlopen(req, timeout=5).read()
            return
        iid = meta.get("inspection_id", self.inspection_id)
        q = urllib.parse.urlencode({"inspection_id": iid, "zone": meta.get("zone"), "ext": job["ext"]})
        req = urllib.request.Request(f"{SERVER_URL}/api/images?{q}", data=job["data"], method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        ok, path = True, None
        try:
            path = json.loads(urllib.request.urlopen(req, timeout=15).read() or b"{}").get("path")
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            ok = False
            self.get_logger().warning(f"사진 업로드 실패: {e}")
        ev = {"type": "capture", "inspection_id": iid, "zone": meta.get("zone"), "kind": meta.get("kind", "수색"),
              "ok": ok and bool(path), "image": path, "reason": None if (ok and path) else "사진 업로드 실패"}
        r = urllib.request.Request(SERVER_URL + "/api/events", data=json.dumps(ev).encode(), method="POST",
                                   headers={"Content-Type": "application/json"})
        urllib.request.urlopen(r, timeout=5).read()
    # [원본] (없음)

    def sender(self) -> None:
        while True:
            body = self.outbox.get()
            # [수정] 이미지 작업 ([원본] 없음)
            if "_image" in body:
                try:
                    self.send_image(body)
                except (urllib.error.URLError, TimeoutError) as e:
                    self.get_logger().warning(f"이미지 전송 실패: {e}")
                continue
            req = urllib.request.Request(SERVER_URL + "/api/events", data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=5).read()
            except urllib.error.HTTPError as e:
                detail = json.loads(e.read() or b"{}").get("detail", e.reason)
                self.get_logger().warning(f"서버가 {body['type']} 이벤트를 거절: {detail}")
            except (urllib.error.URLError, TimeoutError) as e:
                self.get_logger().error(f"서버에 연결할 수 없습니다 ({SERVER_URL}): {e}")

    # ---------- 서버 → 로봇 ----------
    async def command_loop(self) -> None:
        while rclpy.ok():
            try:
                async with websockets.connect(WS_URL) as ws:
                    self.get_logger().info("로봇 명령 채널 연결됨 (/ws/robot)")
                    async for raw in ws:
                        self.on_command(json.loads(raw))
            except (OSError, websockets.WebSocketException) as e:
                self.get_logger().warning(f"명령 채널 끊김: {e} — 3초 후 다시 연결")
                await asyncio.sleep(3)

    def on_command(self, cmd: dict) -> None:
        self.get_logger().info(f"서버 명령: {cmd}")
        self.command_pub.publish(String(data=json.dumps(cmd, ensure_ascii=False)))
        if cmd.get("cmd") == "start":
            self.inspection_id = cmd.get("inspection_id")
            if not self.start_client.service_is_ready():
                self.get_logger().error("/inspection/start 서비스가 없습니다 — 로봇(Isaac Sim) 쪽 노드를 확인하세요")
                return
            self.start_client.call_async(Trigger.Request()).add_done_callback(self.on_started)
        elif cmd.get("cmd") in ("stop", "resume"):
            pass  # TODO: 로봇 쪽 정지·재개 처리 (현재는 /inspection/command 발행만)

    def on_started(self, future) -> None:
        res = future.result()
        if res is not None and res.success:
            self.get_logger().info(f"로봇 검사 시작: {res.message}")
        else:
            self.get_logger().error(f"로봇이 시작을 거절: {getattr(res, 'message', '응답 없음')}")


def main() -> None:
    rclpy.init()
    node = InspectionBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
