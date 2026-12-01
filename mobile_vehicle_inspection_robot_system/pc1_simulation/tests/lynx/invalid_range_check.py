import math
import time
import rclpy

from pathlib import Path
from collections import Counter
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

rclpy.init()
node = Node("invalid_range_check")

values = {
    "RAW": Counter(),
    "FILTERED": Counter()
}

counts = {"RAW": 0, "FILTERED": 0}

front_hits = {
    "RAW": [],
    "FILTERED": []
}


def inspect(msg, source):

    counts[source] += 1

    for i, value in enumerate(msg.ranges):

        angle = math.degrees(
            msg.angle_min + i * msg.angle_increment
        )

        if not -90 <= angle <= 90:
            continue

        if 53 <= abs(angle) <= 61:
            continue

        if value == -1.0:
            continue

        if value < msg.range_min:

            values[source][repr(float(value))] += 1

        elif (
            -30 <= angle <= 30
            and math.isfinite(value)
            and msg.range_min <= value <= msg.range_max
        ):

            front_hits[source].append(value)


raw_sub = node.create_subscription(
    LaserScan,
    "/robot2/scan",
    lambda msg: inspect(msg, "RAW"),
    qos_profile_sensor_data
)

filtered_sub = node.create_subscription(
    LaserScan,
    "/robot2/scan_filtered",
    lambda msg: inspect(msg, "FILTERED"),
    qos_profile_sensor_data
)

print("===== INVALID RANGE CHECK =====")
print("Collecting LiDAR data for 20 seconds...")
print("Motion: DISABLED")

start = time.monotonic()

while rclpy.ok() and time.monotonic() - start < 20:

    rclpy.spin_once(node, timeout_sec=0.1)

lines = [
    "===== INVALID RANGE CHECK =====",
    "Environment: FRONT OBSTACLE"
]

for source in values:

    lines.append(f"\nSource: {source}")
    lines.append(f"Scans: {counts[source]}")

    total = sum(values[source].values())

    lines.append(f"Invalid Points: {total}")

    if counts[source] > 0:

        lines.append(
            f"Invalid Points Per Scan: "
            f"{total / counts[source]:.2f}"
        )

        if front_hits[source]:

            lines.append(
                f"Minimum Front Distance: "
                f"{min(front_hits[source]):.4f} m"
            )

        else:

            lines.append("Front Obstacle: NOT DETECTED")

    else:

        lines.append("Result: NO DATA")

    for value, count in values[source].most_common(20):

        lines.append(
            f"Value={value} | Count={count}"
        )

result = "\n".join(lines)

root = Path(__file__).resolve().parents[2]

report = (
    root / "runtime"
    / "invalid_range_check_with_obstacle.txt"
)

report.parent.mkdir(parents=True, exist_ok=True)
report.write_text(result, encoding="utf-8")

print(result)
print(f"\n[SAVED] {report}")

node.destroy_node()

if rclpy.ok():
    rclpy.shutdown()
