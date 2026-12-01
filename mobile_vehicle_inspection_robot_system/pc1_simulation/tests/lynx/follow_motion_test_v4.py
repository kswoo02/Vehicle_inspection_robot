
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


ROOT = Path(__file__).resolve().parents[2]

LOG_PATH = (
    ROOT / "tests" / "lynx"
    / "20261201_follow_motion_test_v4.txt"
)


class FollowMotionTest(Node):

    def __init__(self):

        super().__init__("follow_motion_test_v4")

        # 초기 시험용 속도 제한
        self.max_linear = 0.2
        self.max_angular = 0.4

        # 안전 시간 제한
        # Must remain below the Isaac Sim Watchdog's 0.5 s safety timeout.
        # YOLO inference is reduced to 416px to keep command updates timely.
        self.command_timeout = 0.45
        self.test_duration = 120.0

        self.start_time = None
        self.last_command = None
        self.last_log = 0.0
        self.last_state = None

        self.linear = 0.0
        self.angular = 0.0

        self.finished = False

        self.log_file = LOG_PATH.open(
            "a",
            encoding="utf-8",
            buffering=1
        )

        self.log_file.write(
            "\n=== FOLLOW MOTION TEST V4 ===\n"
        )

        # YOLO V5 명령 수신
        self.subscription = self.create_subscription(
            Twist,
            "/robot2/follow/cmd_vel_raw",
            self.command_callback,
            10
        )

        # 기존 Drive Controller로 전달
        self.publisher = self.create_publisher(
            Twist,
            "/robot2/cmd_vel",
            1
        )

        # 20Hz 제어
        self.timer = self.create_timer(
            0.05,
            self.control_callback
        )

        self.get_logger().info(
            "Follow Motion Test V4 started"
        )

    def command_callback(self, msg):

        if self.finished:
            return

        v = msg.linear.x
        w = msg.angular.z

        if (
            not math.isfinite(v)
            or not math.isfinite(w)
            or v < 0.0
        ):
            self.linear = 0.0
            self.angular = 0.0
            self.last_command = None

            if self.start_time is not None:
                self.finished = True

            return

        self.linear = min(
            self.max_linear,
            v
        )

        self.angular = max(
            -self.max_angular,
            min(self.max_angular, w)
        )

        self.last_command = time.monotonic()

        # 첫 번째 유효 명령부터 시험 시간 계산
        if self.start_time is None:
            self.start_time = time.monotonic()

    def publish_velocity(self, v, w):

        msg = Twist()

        msg.linear.x = float(v)
        msg.angular.z = float(w)

        self.publisher.publish(msg)

    def control_callback(self):

        now = time.monotonic()

        v = 0.0
        w = 0.0

        if self.finished:

            state = "TEST_FINISHED"

        elif self.start_time is None:

            state = "WAITING_COMMAND"

        elif now - self.start_time >= self.test_duration:

            self.finished = True
            state = "TEST_FINISHED"

        elif (
            self.last_command is None
            or now - self.last_command > self.command_timeout
        ):

            state = "COMMAND_TIMEOUT"

        else:

            v = self.linear
            w = self.angular

            if v == 0.0 and w == 0.0:
                state = "HOLD"

            elif v == 0.0:
                state = "ALIGN"

            else:
                state = "FOLLOW"

        self.publish_velocity(v, w)

        if state != self.last_state or now - self.last_log >= 1.0:

            self.last_state = state

            self.last_log = now

            elapsed = (
                now - self.start_time
                if self.start_time is not None
                else 0.0
            )

            command_age = (
                now - self.last_command
                if self.last_command is not None
                else float("inf")
            )
            line = (
                f"State={state} | "
                f"Elapsed={elapsed:.2f}s | "
                f"Linear={v:.3f} | "
                f"Angular={w:.3f} | "
                f"CommandAge={command_age:.3f}s"
            )

            self.get_logger().info(line)

            self.log_file.write(
                time.strftime("%H:%M:%S")
                + " | " + line + "\n"
            )


def main():

    rclpy.init()

    node = FollowMotionTest()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if rclpy.ok():
            node.publish_velocity(0.0, 0.0)

        node.log_file.close()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":

    main()
