
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan


ROOT = Path(__file__).resolve().parents[2]

LOG_PATH = (
    ROOT / "tests" / "lynx"
    / "20261201_follow_safety_test_v1.txt"
)


class FollowSafetyController(Node):

    def __init__(self):

        super().__init__("follow_safety_test_v1")

        # Safety configuration
        self.max_linear = 0.15
        self.max_angular = 0.3

        self.slow_distance = 1.0
        self.stop_distance = 0.6

        self.scan_timeout = 0.5
        self.command_timeout = 0.5

        self.front_angle = 30.0

        # Self Filter blind sectors
        self.blind_sectors = [
            (-141.0, -123.0),
            (-61.0, -53.0),
            (53.0, 61.0),
            (123.0, 141.0),
        ]

        # Latest command
        self.raw_linear = 0.0
        self.raw_angular = 0.0

        self.command_valid = False
        self.last_command = None

        # Latest scan
        self.last_scan = None
        self.scan_valid = False

        self.front_distance = math.inf
        self.all_distance = math.inf

        self.zero_count = 0
        self.invalid_count = 0
        self.masked_count = 0
        self.inf_count = 0

        self.last_log = 0.0

        self.log_file = LOG_PATH.open(
            "a",
            encoding="utf-8",
            buffering=1
        )

        self.log_file.write(
            "\n=== FOLLOW SAFETY TEST V1 ===\n"
        )

        # YOLO follow command
        self.command_sub = self.create_subscription(
            Twist,
            "/robot2/follow/cmd_vel_raw",
            self.command_callback,
            10
        )

        # Filtered LiDAR
        self.scan_sub = self.create_subscription(
            LaserScan,
            "/robot2/scan_filtered",
            self.scan_callback,
            qos_profile_sensor_data
        )

        # TEST ONLY: not connected to drive
        self.publisher = self.create_publisher(
            Twist,
            "/robot2/follow/cmd_vel_safe_test",
            10
        )

        # 20 Hz
        self.timer = self.create_timer(
            0.05,
            self.control_callback
        )

        self.get_logger().info(
            "Follow Safety V1 started - TEST ONLY"
        )

    # =============================================
    # Receive YOLO command
    # =============================================

    def command_callback(self, msg):

        self.last_command = time.monotonic()

        v = msg.linear.x
        w = msg.angular.z

        self.command_valid = (
            math.isfinite(v)
            and math.isfinite(w)
            and v >= 0.0
        )

        if not self.command_valid:

            self.raw_linear = 0.0
            self.raw_angular = 0.0

            return

        self.raw_linear = min(
            self.max_linear, v
        )

        self.raw_angular = max(
            -self.max_angular,
            min(self.max_angular, w)
        )

    # =============================================
    # Check blind sector
    # =============================================

    def is_blind(self, angle):

        return any(
            start <= angle <= end
            for start, end in self.blind_sectors
        )

    # =============================================
    # Receive filtered LiDAR
    # =============================================

    def scan_callback(self, msg):

        self.last_scan = time.monotonic()
        self.scan_valid = False

        self.front_distance = math.inf
        self.all_distance = math.inf

        self.zero_count = 0
        self.invalid_count = 0
        self.masked_count = 0
        self.inf_count = 0

        if (
            not msg.ranges
            or not math.isfinite(msg.angle_min)
            or not math.isfinite(msg.angle_increment)
            or msg.angle_increment == 0.0
            or not math.isfinite(msg.range_min)
            or not math.isfinite(msg.range_max)
            or not 0.0 <= msg.range_min < msg.range_max
        ):
            return

        front_ranges = []
        all_ranges = []

        for i, distance in enumerate(msg.ranges):

            angle = math.degrees(
                msg.angle_min
                + i * msg.angle_increment
            )

            angle = (
                (angle + 180.0) % 360.0
            ) - 180.0

            # Expected self-filter NaN
            if self.is_blind(angle):

                self.masked_count += 1
                continue

            # Zero measurement
            if distance == 0.0:

                self.zero_count += 1
                continue

            # Infinity: not yet verified
            if distance == math.inf:

                self.inf_count += 1
                continue

            # Unexpected NaN or invalid range
            if (
                not math.isfinite(distance)
                or distance < msg.range_min
                or distance > msg.range_max
            ):

                self.invalid_count += 1
                continue

            all_ranges.append(distance)

            if abs(angle) <= self.front_angle:

                front_ranges.append(distance)

        if front_ranges:

            self.front_distance = min(
                front_ranges
            )

        if all_ranges:

            self.all_distance = min(
                all_ranges
            )

        # Conservative policy for initial test
        self.scan_valid = (
            bool(front_ranges)
            and bool(all_ranges)
            and self.zero_count == 0
            and self.invalid_count == 0
            and self.inf_count == 0
        )

    # =============================================
    # Safety decision
    # =============================================

    def compute_safe(self):

        now = time.monotonic()

        if self.last_command is None:

            return 0.0, 0.0, "WAIT_COMMAND"

        if now - self.last_command > self.command_timeout:

            return 0.0, 0.0, "COMMAND_TIMEOUT"

        if not self.command_valid:

            return 0.0, 0.0, "INVALID_COMMAND"

        if self.last_scan is None:

            return 0.0, 0.0, "WAIT_SCAN"

        if now - self.last_scan > self.scan_timeout:

            return 0.0, 0.0, "SCAN_TIMEOUT"

        if not self.scan_valid:

            return 0.0, 0.0, "INVALID_SCAN"

        v = self.raw_linear
        w = self.raw_angular

        if v == 0.0 and w == 0.0:

            return 0.0, 0.0, "HOLD"

        # Rotation safety
        if abs(w) > 0.0:

            if self.all_distance <= self.stop_distance:

                return 0.0, 0.0, "ROTATION_BLOCKED"

        # Forward safety
        if self.front_distance <= self.stop_distance:

            return 0.0, 0.0, "OBSTACLE_STOP"

        # Proportional obstacle slowdown
        if self.front_distance < self.slow_distance:

            scale = (
                self.front_distance
                - self.stop_distance
            ) / (
                self.slow_distance
                - self.stop_distance
            )

            scale = max(0.0, min(1.0, scale))

            return v * scale, w * scale, "SLOW"

        return v, w, "GO"

    # =============================================
    # Publish safe test command
    # =============================================

    def publish_command(self, v, w):

        msg = Twist()

        msg.linear.x = float(v)
        msg.angular.z = float(w)

        self.publisher.publish(msg)

    # =============================================
    # Control loop
    # =============================================

    def control_callback(self):

        v, w, state = self.compute_safe()

        self.publish_command(v, w)

        now = time.monotonic()

        if now - self.last_log >= 1.0:

            self.last_log = now

            line = (
                f"State={state} | "
                f"Front={self.front_distance:.3f}m | "
                f"AllMin={self.all_distance:.3f}m | "
                f"RawV={self.raw_linear:.3f} | "
                f"RawW={self.raw_angular:.3f} | "
                f"SafeV={v:.3f} | "
                f"SafeW={w:.3f} | "
                f"Zero={self.zero_count} | "
                f"Invalid={self.invalid_count} | "
                f"Inf={self.inf_count} | "
                f"Masked={self.masked_count} | "
                f"Motion=False"
            )

            self.get_logger().info(line)

            self.log_file.write(
                time.strftime("%H:%M:%S")
                + " | " + line + "\n"
            )


def main():

    rclpy.init()

    node = FollowSafetyController()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if rclpy.ok():

            node.publish_command(0.0, 0.0)

        node.log_file.close()
        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
