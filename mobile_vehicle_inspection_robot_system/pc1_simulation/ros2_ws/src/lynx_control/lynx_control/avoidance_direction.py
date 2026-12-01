
import math
import time

import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class AvoidanceDirection(Node):

    def __init__(self):

        super().__init__("avoidance_direction")

        self.stop_distance = 0.5
        self.slow_distance = 0.8
        self.side_clearance = 0.8
        self.scan_timeout = 0.5

        self.front = math.inf
        self.left = math.inf
        self.right = math.inf

        self.scan_valid = False
        self.last_scan_time = None

        self.subscription = self.create_subscription(
            LaserScan,
            "/robot2/scan_filtered",
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.timer = self.create_timer(
            1.0,
            self.control_callback
        )

        self.get_logger().info(
            "Avoidance Direction Started (DRY RUN)"
        )

    def scan_callback(self, msg):

        sectors = {
            "front": [],
            "left": [],
            "right": []
        }

        valid_counts = {
            "front": 0,
            "left": 0,
            "right": 0
        }

        total_counts = {
            "front": 0,
            "left": 0,
            "right": 0
        }

        invalid = 0

        for i, distance in enumerate(msg.ranges):

            angle = math.degrees(
                msg.angle_min
                + i * msg.angle_increment
            )

            angle = (angle + 180) % 360 - 180

            if -30 <= angle <= 30:
                sector = "front"

            elif 30 < angle <= 90:
                sector = "left"

            elif -90 <= angle < -30:
                sector = "right"

            else:
                continue

            total_counts[sector] += 1

            # Known self-filtered blind sectors.
            masked = (
                53 <= angle <= 61
                or -61 <= angle <= -53
            )

            if masked:
                continue

            # No return from the LiDAR.
            if distance == -1.0 or distance == math.inf:

                valid_counts[sector] += 1
                continue

            if (
                math.isfinite(distance)
                and msg.range_min <= distance <= msg.range_max
            ):

                valid_counts[sector] += 1

                sectors[sector].append(distance)

            else:

                invalid += 1

        self.front = min(
            sectors["front"],
            default=math.inf
        )

        self.left = min(
            sectors["left"],
            default=math.inf
        )

        self.right = min(
            sectors["right"],
            default=math.inf
        )

        coverage_ok = all(
            total_counts[s] > 0
            and valid_counts[s] / total_counts[s] >= 0.8
            for s in sectors
        )

        self.scan_valid = (
            invalid == 0
            and coverage_ok
        )

        self.last_scan_time = time.monotonic()

    def decide_direction(self):

        if self.last_scan_time is None:
            return "WAITING_FOR_SCAN"

        if (
            time.monotonic() - self.last_scan_time
            > self.scan_timeout
        ):
            return "SENSOR_TIMEOUT"

        if not self.scan_valid:
            return "INVALID_SCAN"

        if self.front >= self.slow_distance:
            return "GO"

        if self.front > self.stop_distance:
            return "SLOW"

        left_clear = (
            self.left >= self.side_clearance
        )

        right_clear = (
            self.right >= self.side_clearance
        )

        if not left_clear and not right_clear:
            return "BLOCKED"

        if left_clear and not right_clear:
            return "TURN_LEFT"

        if right_clear and not left_clear:
            return "TURN_RIGHT"

        if self.left >= self.right:
            return "TURN_LEFT"

        return "TURN_RIGHT"

    def control_callback(self):

        state = self.decide_direction()

        self.get_logger().info(
            f"State={state} | "
            f"Front={self.front:.3f} m | "
            f"Left={self.left:.3f} m | "
            f"Right={self.right:.3f} m | "
            f"Motion=False"
        )


def main():

    rclpy.init()

    node = AvoidanceDirection()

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

