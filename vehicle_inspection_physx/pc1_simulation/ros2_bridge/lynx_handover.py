"""ROS 2 coordination between Stretch and Lynx in the PhysX scene."""

import json
import math
import time
from uuid import uuid4

from pc1_simulation.control.lynx_controller import LynxController, SCAN, SENSOR_TTL, Scan, TARGET


COMMAND = "/robot2/handover/command"
STATUS = "/robot2/handover/status"
FOLLOW = "/robot2/follow/cmd_vel_raw"


def decode(message):
    try:
        value = json.loads(message.data)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def finite(value):
    return type(value) in (int, float) and -1_000_000 < value < 1_000_000


class LynxHandover:
    def __init__(self, scene, app):
        import rclpy
        from geometry_msgs.msg import Twist, Vector3Stamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        self.scene = scene
        self.visual = bool(scene.get("LYNX_DEMO_SCENE"))
        self.controller = None
        if self.visual:
            self.prepare_visual()
        self.message = String
        self.pending = None
        self.reply = None
        self.active = None
        self.kind = None
        self.motion_id = None
        self.close_feedback = None
        self.next_close_feedback = 0.0
        self.last_command = 0.0
        self.docked = False
        self.closed = False
        self.completed = {}
        self.client = rclpy.create_node("stretch_handover")
        self.receiver = rclpy.create_node("lynx_handover")
        self.commands = self.client.create_publisher(String, COMMAND, 10)
        self.status = self.receiver.create_publisher(String, STATUS, 10)
        self.client.create_subscription(String, STATUS, self.on_status, 10)
        self.receiver.create_subscription(String, COMMAND, self.on_command, 10)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        if self.visual:
            from sensor_msgs.msg import LaserScan
            self.receiver.create_subscription(Vector3Stamped, TARGET, self.on_target, qos)
            self.receiver.create_subscription(LaserScan, SCAN, self.on_scan, qos)
        else:
            self.receiver.create_subscription(Twist, FOLLOW, self.on_follow, qos)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.client)
        self.executor.add_node(self.receiver)
        self.update = app.get_update_event_stream().create_subscription_to_pop(
            self.spin, name="vinsp.lynx_handover",
        )

    def _now(self):
        """[수정 2026-12-03 사용자] Lynx 타이머·센서 유효시간을 시뮬레이션 시간으로 (실시간보다 느리게 돌면 벽시계 40 s 가
        시뮬 수십 초로 줄어 call_timeout). [원본] time.monotonic()"""
        return float(self.scene["AUTO"].get("t", 0.0))

    def prepare_visual(self):
        import numpy as np
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        render = stage.GetPrimAtPath("/Pkg/lynx/ROS2_Lidar_Graph/RenderProduct")
        targets = render.GetRelationship("inputs:cameraPrim").GetTargets() if render else []
        if len(targets) != 1 or not stage.GetPrimAtPath(targets[0]):
            raise RuntimeError("Lynx /robot2/scan 설정을 찾지 못함")
        usd_pose = self.scene["_usd_world"]
        self.scan_mount = np.linalg.solve(usd_pose(self.scene["L_BASE"]), usd_pose(str(targets[0])))
        self.scan_mount[:3, :3] /= np.linalg.norm(self.scan_mount[:3, :3], axis=0)
        auto = self.scene["AUTO"]
        geo = auto["geo"]
        robot = self.scene["robot2"]
        self.controller = LynxController(geo["lynx_lo"], geo["lynx_hi"], robot.WHEEL_R,
                                         robot.wheel_sample, robot.wheels_still, lambda: robot.R2.get("sign", 1.0))
        auto["lynx_visual"] = True

    def on_target(self, message):
        target = message.vector
        self.controller.see(self._now(), target.x, target.y, target.z)

    def on_scan(self, message):
        scan = Scan.from_message(message, self.scan_mount, isaac=True)
        self.controller.scan = None if scan is None else (self._now(), scan)

    def step(self):
        auto = self.scene["AUTO"]
        velocity = self.controller.step(self._now(), work=auto.get("work", False))
        self.scene["robot2"].wheels(*velocity)
        auto["lynx"] = {"mode": self.controller.mode, "why": self.controller.why}

    def publish(self, publisher, payload):
        publisher.publish(self.message(data=json.dumps(payload, allow_nan=False)))

    def on_status(self, message):
        status = decode(message)
        if status.get("event") == "close_follow":
            if self.motion_id is not None and status.get("id") == self.motion_id:
                depth = status.get("depth")
                self.close_feedback = (self._now(), depth) if finite(depth) and depth > 0.0 else None
            return
        state = status.get("state")
        if self.pending is not None and status.get("id") == self.pending and isinstance(state, str):
            self.reply = state

    def close_follow_ready(self, maximum):
        feedback = self.close_feedback
        return (feedback is not None and self._now() - feedback[0] <= SENSOR_TTL
                and feedback[1] <= maximum)

    def on_follow(self, message):
        v, w = message.linear.x, message.angular.z
        auto = self.scene["AUTO"]
        if math.isfinite(v) and math.isfinite(w):
            auto["lynx_follow_cmd"] = (self._now(), v, w)
        else:
            auto.pop("lynx_follow_cmd", None)

    def stop_motion(self, *, backoff=False):
        if self.controller is None:
            self.scene["lynx_hold"](backoff=backoff)
        else:
            self.controller.stop()
            self.motion_id = None
            self.close_feedback = None
            if self.active is not None:
                request_id, self.active = self.active, None
                self.finish(request_id, "cancelled")
        self.scene["robot2"].wheels(0.0, 0.0)

    def finish(self, request_id, state):
        self.completed[request_id] = state
        self.publish(self.status, {"id": request_id, "state": state})

    def on_command(self, message):
        command = decode(message)
        request_id, kind = command.get("id"), command.get("command")
        if not isinstance(request_id, str) or not request_id or len(request_id) > 64:
            return
        if self.controller is not None and kind == "cancel":
            if request_id in (self.active, self.motion_id):
                self.stop_motion()
            if request_id not in self.completed:
                self.finish(request_id, "cancelled")
            return
        if request_id in self.completed:
            self.finish(request_id, self.completed[request_id])
            return
        if self.controller is not None:
            self.on_visual_command(request_id, kind, command)
            return
        if kind == "stop":
            if self.active == request_id:
                self.last_command = self.scene["AUTO"].get("t", 0.0)
                return
            interrupted, self.active = self.active, None
            self.docked = False
            self.stop_motion()
            if interrupted is not None:
                self.finish(interrupted, "cancelled")
            self.finish(request_id, "done")
            return
        if kind == "cancel":
            if request_id == self.active:
                self.stop_motion()
                self.active = None
            self.finish(request_id, "cancelled")
            return
        if request_id == self.active:
            self.last_command = self.scene["AUTO"].get("t", 0.0)
            return
        if self.active is not None:
            self.finish(request_id, "busy")
            return
        self.last_command = self.scene["AUTO"].get("t", 0.0)
        if kind == "follow":
            self.docked = False
            self.scene["lynx_follow"]()
            self.finish(request_id, "done")
        elif kind == "hold":
            self.docked = False
            self.stop_motion(backoff=command.get("backoff") is True)
            self.active, self.kind = request_id, kind
        elif kind == "call":
            path, yaw = command.get("path"), command.get("yaw")
            if not isinstance(path, list) or not 2 <= len(path) <= 2048 or not finite(yaw) or not all(
                isinstance(point, list) and len(point) == 2 and all(map(finite, point)) for point in path
            ):
                self.finish(request_id, "invalid")
                return
            self.scene["lynx_goto"](path, yaw)
            self.active = request_id
            self.kind, self.docked = kind, False
        elif kind == "go":
            distance = command.get("distance")
            if not self.docked or not finite(distance) or not 0 < distance <= 1.0:
                self.finish(request_id, "invalid")
                return
            self.scene["lynx_back"](distance)
            self.active = request_id
            self.kind, self.docked = kind, False
        else:
            self.finish(request_id, "invalid")

    def on_visual_command(self, request_id, kind, command):
        now = self._now()
        if request_id == self.active:
            self.last_command = now
            return
        if kind == "call" and ("path" in command or "yaw" in command):
            self.finish(request_id, "invalid")
            return
        if self.active is not None and kind not in ("stop", "hold"):
            self.finish(request_id, "busy")
            return
        # [수정 2026-12-02] yield 명령의 angle 전달 ([원본] angle 없음)
        status = self.controller.command(kind, now, at_basket=command.get("at_basket") is True,
                                         distance=command.get("distance"), angle=command.get("angle"))
        if status is not None:
            if status == "done":
                self.motion_id = request_id
                self.close_feedback = None
                self.next_close_feedback = now
            self.finish(request_id, status)
            return
        if self.active is not None:
            self.finish(self.active, "cancelled")
        self.active, self.last_command = request_id, now
        if kind in ("stop", "hold"):
            self.motion_id = None
            self.close_feedback = None
            self.scene["robot2"].wheels(0.0, 0.0)

    def spin(self, _event):
        for _ in range(4):
            self.executor.spin_once(timeout_sec=0.0)
        now = self._now()
        if (self.controller is not None and self.controller.mode == "follow_close"
                and now >= self.next_close_feedback):
            self.publish(self.status, {"event": "close_follow", "id": self.motion_id,
                                       "depth": self.controller.close_follow_depth(now)})
            self.next_close_feedback = now + 0.10
        if self.active is not None and self.controller is not None:
            status = self.controller.result
            if self.scene["AUTO"].get("cb_error"):
                status = "aborted"
            elif status is None and self._now() - self.last_command > 2.0:
                status = "timeout"
            if status is not None:
                request_id, self.active = self.active, None
                if status != "done":
                    self.stop_motion()
                self.finish(request_id, status)
        elif self.active is not None:
            auto = self.scene["AUTO"]
            state = (auto.get("lynx") or {}).get("status")
            if self.kind == "hold" and not auto.get("cb_error"):
                lx, ly, _ = self.scene["lynx_pose"]()
                sx, sy, _ = self.scene["base_pose2d"]()
                state = "run" if auto.get("work") and math.hypot(lx - sx, ly - sy) < auto["r_work"] else "done"
            if state == "run" and auto.get("t", 0.0) - self.last_command > 2.0:
                state = "timeout"
            if state != "run":
                request_id, self.active = self.active, None
                self.docked = self.kind == "call" and state in ("done", "gap_stop")
                self.stop_motion()
                self.finish(request_id, state or "aborted")

    async def request(self, kind, *, timeout, **fields):
        if self.pending is not None:
            raise RuntimeError("Lynx 명령이 이미 진행 중입니다")
        self.pending, self.reply = uuid4().hex, None
        command = {"id": self.pending, "command": kind, **fields}
        next_send = 0.0

        def complete():
            nonlocal next_send
            if self.closed or self.reply is not None:
                return True
            now = self._now()
            if now >= next_send:
                self.publish(self.commands, command)
                next_send = now + 0.25
            return False

        try:
            await self.scene["sim_wait"](complete, timeout=timeout)
            return self.reply or ("cancelled" if self.closed else "timeout")
        finally:
            if self.reply is None and not self.closed:
                self.publish(self.commands, {"id": self.pending, "command": "cancel"})
            self.pending = None

    def close(self):
        self.closed = True
        self.update = None
        try:
            if self.scene["AUTO"].get("lynx"):
                self.stop_motion()
        finally:
            self.executor.shutdown()
            self.client.destroy_node()
            self.receiver.destroy_node()
