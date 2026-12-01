
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan


class LidarDiagnostic(Node):

    def __init__(self):

        super().__init__("lidar_diagnostic")

        self.last_log = {}

        self.raw_sub = self.create_subscription(
            LaserScan,
            "/robot2/scan",
            lambda msg: self.analyze(msg, "RAW"),
            qos_profile_sensor_data
        )

        self.filtered_sub = self.create_subscription(
            LaserScan,
            "/robot2/scan_filtered",
            lambda msg: self.analyze(msg, "FILTERED"),
            qos_profile_sensor_data
        )

    def analyze(self, msg, name):

        now = time.monotonic()

        if now - self.last_log.get(name, 0.0) < 2.0:
            return

        self.last_log[name] = now

        counts = {
            "valid": 0,
            "zero": 0,
            "nan": 0,
            "positive_inf": 0,
            "negative_inf": 0,
            "below_min": 0,
            "above_max": 0
        }

        valid_ranges = []
        invalid_examples = {}

        front_zero = 0
        front_invalid = 0

        for i, value in enumerate(msg.ranges):

            angle = math.degrees(
                msg.angle_min
                + i * msg.angle_increment
            )

            angle = (angle + 180.0) % 360.0 - 180.0

            if math.isnan(value):
                category = "nan"

            elif value == math.inf:
                category = "positive_inf"

            elif value == -math.inf:
                category = "negative_inf"

            elif value == 0.0:
                category = "zero"

            elif value < msg.range_min:
                category = "below_min"

            elif value > msg.range_max:
                category = "above_max"

            else:
                category = "valid"
                valid_ranges.append(value)

            counts[category] += 1

            if category != "valid":

                examples = invalid_examples.setdefault(
                    category, []
                )

                if len(examples) < 5:
                    examples.append(
                        f"{angle:.1f}deg={value}"
                    )

                if abs(angle) <= 30.0:

                    if category == "zero":
                        front_zero += 1

                    else:
                        front_invalid += 1

        print("\n" + "=" * 50)

        print(f"SCAN TYPE: {name}")
        print(f"Frame ID: {msg.header.frame_id}")
        print(f"Total points: {len(msg.ranges)}")

        print(f"Range min: {msg.range_min}")
        print(f"Range max: {msg.range_max}")

        print(
            f"Angle min: "
            f"{math.degrees(msg.angle_min):.2f}"
        )

        print(
            f"Angle max: "
            f"{math.degrees(msg.angle_max):.2f}"
        )

        for category, count in counts.items():

            print(f"{category}: {count}")

        if valid_ranges:

            print(
                f"Minimum valid: "
                f"{min(valid_ranges):.3f}m"
            )

            print(
                f"Maximum valid: "
                f"{max(valid_ranges):.3f}m"
            )

        print(f"Front zero: {front_zero}")
        print(f"Front invalid: {front_invalid}")

        print("\nInvalid examples:")

        for category, examples in invalid_examples.items():
            print(f"{category}: {examples}")

        print("=" * 50, flush=True)


def main():

    rclpy.init()

    node = LidarDiagnostic()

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
