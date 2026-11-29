import math
import time

from collections import Counter
from pathlib import Path

import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import (
    QoSProfile,
    DurabilityPolicy,
    ReliabilityPolicy
)

from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


class CostmapDiagnostic(Node):

    def __init__(self):

        super().__init__(
            "stretch4_costmap_diagnostic"
        )

        self.maps = {}
        self.scan = None

        self.report = (
            Path.home()
            / "stretch4_costmap_diagnostic.txt"
        )

        self.report.write_text("")

        self.buffer = Buffer()
        self.listener = TransformListener(
            self.buffer, self
        )

        self.topics = {

            "SLAM_MAP": "/map",

            "STATIC_LAYER":
                "/global_costmap/static_layer",

            "OBSTACLE_LAYER":
                "/global_costmap/obstacle_layer",

            "GLOBAL_COSTMAP":
                "/global_costmap/costmap"
        }

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE
        )

        self.subscriptions_list = []

        for name, topic in self.topics.items():

            sub = self.create_subscription(
                OccupancyGrid,
                topic,
                lambda msg, key=name:
                    self.maps.update({key: msg}),
                qos
            )

            self.subscriptions_list.append(sub)

        scan_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            "/scan",
            self.scan_callback,
            scan_qos
        )

    def scan_callback(self, msg):

        self.scan = msg

    def log(self, text):

        print(text, flush=True)

        with self.report.open("a") as f:
            f.write(text + "\n")

    def cell(self, msg, x, y):

        info = msg.info

        ix = math.floor(
            (x - info.origin.position.x)
            / info.resolution
        )

        iy = math.floor(
            (y - info.origin.position.y)
            / info.resolution
        )

        if not (
            0 <= ix < info.width
            and 0 <= iy < info.height
        ):

            return "OUTSIDE"

        return msg.data[
            iy * info.width + ix
        ]

    def run(self):

        self.log(
            "===== COSTMAP DIAGNOSTIC ====="
        )

        deadline = time.monotonic() + 12.0

        pose = None

        while time.monotonic() < deadline:

            rclpy.spin_once(
                self, timeout_sec=0.1
            )

            try:

                pose = self.buffer.lookup_transform(
                    "map", "base_link", Time()
                )

            except Exception:
                pass

            if (
                pose is not None
                and len(self.maps) == 4
                and self.scan is not None
            ):

                break

        if pose is None:

            self.log("Robot TF: FAIL")
            return

        x = pose.transform.translation.x
        y = pose.transform.translation.y

        self.log(
            f"Robot Position: ({x:.4f}, {y:.4f})"
        )

        # Map statistics

        for name in self.topics:

            self.log(f"\n===== {name} =====")

            msg = self.maps.get(name)

            if msg is None:

                self.log("Data: NOT RECEIVED")
                continue

            counts = Counter(msg.data)

            total = len(msg.data)

            unknown = counts[-1]
            free = counts[0]

            inflated = sum(
                n for value, n in counts.items()
                if 1 <= value <= 98
            )

            inscribed = counts[99]
            occupied = counts[100]

            self.log(
                f"Frame: {msg.header.frame_id}"
            )

            self.log(
                f"Size: {msg.info.width}"
                f" x {msg.info.height}"
            )

            for label, count in [

                ("Unknown", unknown),
                ("Free", free),
                ("Intermediate", inflated),
                ("Cost 99", inscribed),
                ("Cost 100", occupied)
            ]:

                self.log(
                    f"{label}: {count} "
                    f"({100 * count / total:.2f}%)"
                )

        # Compare the same positions.

        self.log(
            "\n===== TARGET CELL COMPARISON ====="
        )

        self.log(
            "Direction | SLAM | STATIC | "
            "OBSTACLE | GLOBAL"
        )

        for distance in [0.5, 1.0]:

            self.log(
                f"\nDistance: {distance:.2f} m"
            )

            for angle in range(0, 360, 45):

                rad = math.radians(angle)

                gx = x + distance * math.cos(rad)
                gy = y + distance * math.sin(rad)

                values = []

                for name in self.topics:

                    msg = self.maps.get(name)

                    value = (
                        self.cell(msg, gx, gy)
                        if msg is not None
                        else "N/A"
                    )

                    values.append(str(value))

                self.log(
                    f"{angle:3d} deg | "
                    + " | ".join(values)
                )

        # Raw scan statistics

        self.log(
            "\n===== LASER SCAN CHECK ====="
        )

        if self.scan is not None:

            ranges = self.scan.ranges

            valid = [
                r for r in ranges
                if math.isfinite(r)
                and self.scan.range_min <= r
                <= self.scan.range_max
            ]

            self.log(
                f"Total Rays: {len(ranges)}"
            )

            self.log(
                f"Valid Rays: {len(valid)}"
            )

            self.log(
                f"NaN Rays: "
                f"{sum(math.isnan(r) for r in ranges)}"
            )

            self.log(
                f"Inf Rays: "
                f"{sum(math.isinf(r) for r in ranges)}"
            )

            if valid:

                self.log(
                    f"Nearest Hit: {min(valid):.4f} m"
                )

                self.log(
                    f"Farthest Hit: {max(valid):.4f} m"
                )

                self.log(
                    "Hits Within 1m: "
                    f"{sum(r <= 1.0 for r in valid)}"
                )

        else:

            self.log("Scan: NOT RECEIVED")

        self.log(
            "\n===== FINAL SUMMARY ====="
        )

        self.log(
            f"Map Layers Received: "
            f"{len(self.maps)}/4"
        )

        self.log("Velocity Commands Sent: 0")
        self.log("Configuration Changed: NO")
        self.log(f"Report: {self.report}")


def main():

    rclpy.init()

    node = CostmapDiagnostic()

    try:

        node.run()

    finally:

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
