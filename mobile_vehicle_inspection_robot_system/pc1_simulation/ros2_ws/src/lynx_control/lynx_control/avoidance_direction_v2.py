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

        self.sectors = [
            "front",
            "left",
            "right"
        ]

        self.distances = {
            s: math.inf for s in self.sectors
        }

        self.stats = {}

        self.last_scan_time = None
        self.scan_valid = False
        self.candidate_valid = False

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
            "Avoidance Direction V2 Started"
        )

        self.get_logger().info(
            "Motion Disabled - DRY RUN"
        )

    def scan_callback(self, msg):

        stats = {
            sector: {
                "total": 0,
                "valid": 0,
                "masked": 0,
                "zero": 0,
                "invalid": 0,
                "hits": []
            }
            for sector in self.sectors
        }

        for i, value in enumerate(msg.ranges):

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

            stat = stats[sector]
            stat["total"] += 1

            # Known basket blind sectors.
            if 53 <= abs(angle) <= 61:

                stat["masked"] += 1
                continue

            # Observed simulator no-return values.
            if value == -1.0 or value == math.inf:

                stat["valid"] += 1
                continue

            # Zero is uncertain, not free space.
            if value == 0.0:

                stat["zero"] += 1
                continue

            if (
                math.isfinite(value)
                and msg.range_min <= value <= msg.range_max
            ):

                stat["valid"] += 1
                stat["hits"].append(value)

            else:

                stat["invalid"] += 1

        for sector in self.sectors:

            stat = stats[sector]

            self.distances[sector] = min(
                stat["hits"],
                default=math.inf
            )

            observable = (
                stat["total"] - stat["masked"]
            )

            stat["coverage"] = (
                stat["valid"] / observable
                if observable > 0
                else 0.0
            )

        self.stats = stats

        # Candidate calculation only.
        # This is NOT a motion safety approval.
        self.candidate_valid = (
            len(msg.ranges) == 3200
            and all(
                stats[s]["coverage"] >= 0.8
                and stats[s]["invalid"] == 0
                for s in self.sectors
            )
        )

        # Preserve conservative error handling.
        self.scan_valid = (
            self.candidate_valid
            and all(
                stats[s]["zero"] == 0
                for s in self.sectors
            )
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

        if not self.candidate_valid:
            return "INVALID_SCAN"

        front = self.distances["front"]
        left = self.distances["left"]
        right = self.distances["right"]

        if front >= self.slow_distance:
            return "GO"

        if front > self.stop_distance:
            return "SLOW"

        left_clear = left >= self.side_clearance
        right_clear = right >= self.side_clearance

        if not left_clear and not right_clear:
            return "BLOCKED"

        if left_clear and not right_clear:
            return "TURN_LEFT"

        if right_clear and not left_clear:
            return "TURN_RIGHT"

        if left >= right:
            return "TURN_LEFT"

        return "TURN_RIGHT"

    def control_callback(self):

        candidate = self.decide_direction()

        front = self.distances["front"]
        left = self.distances["left"]
        right = self.distances["right"]

        zero_front = self.stats.get(
            "front", {}
        ).get("zero", 0)

        zero_left = self.stats.get(
            "left", {}
        ).get("zero", 0)

        zero_right = self.stats.get(
            "right", {}
        ).get("zero", 0)

        if candidate in [
            "WAITING_FOR_SCAN",
            "SENSOR_TIMEOUT",
            "INVALID_SCAN"
        ]:

            state = candidate
            safety = "HOLD"

        elif not self.scan_valid:

            state = "DEGRADED_SCAN"
            safety = "HOLD"

        else:

            state = candidate

            # No motion approval in this test node.
            safety = "DRY_RUN"

        self.get_logger().info(
            f"State={state} | "
            f"Front={front:.3f} m | "
            f"Left={left:.3f} m | "
            f"Right={right:.3f} m | "
            f"Motion=False | "
            f"Candidate={candidate} | "
            f"Zero(F/L/R)="
            f"{zero_front}/{zero_left}/{zero_right} | "
            f"Safety={safety}"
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
