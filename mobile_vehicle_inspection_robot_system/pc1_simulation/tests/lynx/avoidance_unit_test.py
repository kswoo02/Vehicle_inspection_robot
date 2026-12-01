import math
import time
import sys
import traceback

from pathlib import Path
from datetime import datetime

import rclpy
from sensor_msgs.msg import LaserScan


ROOT = Path(__file__).resolve().parents[2]

CONTROL_PATH = (
    ROOT / "ros2_ws" / "src"
    / "lynx_control" / "lynx_control"
)

REPORT = ROOT / "runtime" / "avoidance_unit_test.txt"

sys.path.insert(0, str(CONTROL_PATH))

from avoidance_direction_v2 import AvoidanceDirection


lines = []
results = []


def log(message):

    print(message, flush=True)
    lines.append(str(message))


def create_scan(
    front=math.inf,
    left=math.inf,
    right=math.inf,
    front_zeros=0,
    unexpected_nan=False,
    invalid_size=False
):

    msg = LaserScan()

    msg.header.frame_id = "robot2_lidar_frame"
    msg.angle_min = -math.pi
    msg.angle_increment = 2 * math.pi / 3200
    msg.angle_max = (
        msg.angle_min + 3199 * msg.angle_increment
    )

    msg.range_min = 0.05
    msg.range_max = 30.0
    msg.scan_time = 0.1
    msg.time_increment = 0.1 / 3200

    ranges = []
    front_indices = []

    for i in range(3200):

        angle = math.degrees(
            msg.angle_min + i * msg.angle_increment
        )

        angle = (angle + 180) % 360 - 180

        if (
            53 <= abs(angle) <= 61
            or 123 <= abs(angle) <= 141
        ):

            value = math.nan

        elif -30 <= angle <= 30:

            value = front
            front_indices.append(i)

        elif 30 < angle <= 90:

            value = left

        elif -90 <= angle < -30:

            value = right

        else:

            value = math.inf

        if value == math.inf:
            value = -1.0

        ranges.append(value)

    for index in front_indices[:front_zeros]:

        ranges[index] = 0.0

    if unexpected_nan:

        ranges[front_indices[-1]] = math.nan

    if invalid_size:

        ranges = ranges[:-100]

    msg.ranges = ranges

    return msg


def run_test(
    node,
    number,
    name,
    expected,
    scan=None,
    timeout=False,
    waiting=False,
    expected_valid=True
):

    log("")
    log("=" * 55)
    log(f"TEST {number:02d}: {name}")
    log("=" * 55)

    if waiting:

        node.last_scan_time = None

    elif scan is not None:

        node.scan_callback(scan)

    if timeout:

        node.last_scan_time = (
            time.monotonic()
            - node.scan_timeout
            - 1.0
        )

    actual = node.decide_direction()

    candidate_ok = actual == expected

    if waiting or timeout:

        validity_ok = True

    else:

        validity_ok = (
            node.scan_valid == expected_valid
        )

    passed = candidate_ok and validity_ok

    for sector in ["front", "left", "right"]:

        distance = node.distances[sector]
        stats = node.stats.get(sector, {})

        log(
            f"{sector.upper():5s} | "
            f"Distance={distance:.3f}m | "
            f"Zero={stats.get('zero', 0)} | "
            f"Invalid={stats.get('invalid', 0)} | "
            f"Coverage={stats.get('coverage', 0):.3f}"
        )

    log(f"Expected Candidate: {expected}")
    log(f"Actual Candidate: {actual}")
    log(f"Candidate Valid: {node.candidate_valid}")
    log(f"Scan Valid: {node.scan_valid}")

    log(
        "Candidate Check: "
        + ("PASS" if candidate_ok else "FAIL")
    )

    log(
        "Validity Check: "
        + ("PASS" if validity_ok else "FAIL")
    )

    result = "PASS" if passed else "FAIL"

    log(f"Result: {result}")

    results.append((number, name, result))


def main():

    rclpy.init(
        args=[
            "--ros-args",
            "-r",
            "__node:=avoidance_unit_test",
            "-r",
            "/robot2/scan_filtered:=/unit_test/unused_scan"
        ]
    )

    node = AvoidanceDirection()

    start = time.monotonic()

    try:

        log("===== LYNX AVOIDANCE UNIT TEST =====")
        log(f"Date: {datetime.now().isoformat()}")
        log(f"Source: {CONTROL_PATH}")
        log("Input: SYNTHETIC LASERSCAN")
        log("Motion: DISABLED")
        log("Live Sensor Input: NOT USED")

        tests = [

            (1, "CLEAR ENVIRONMENT", "GO",
             create_scan()),

            (2, "FAR OBSTACLE", "GO",
             create_scan(front=1.0)),

            (3, "SLOW DOWN", "SLOW",
             create_scan(front=0.65)),

            (4, "TURN LEFT", "TURN_LEFT",
             create_scan(
                 front=0.4, left=1.2, right=0.4
             )),

            (5, "TURN RIGHT", "TURN_RIGHT",
             create_scan(
                 front=0.4, left=0.4, right=1.2
             )),

            (6, "ALL BLOCKED", "BLOCKED",
             create_scan(
                 front=0.4, left=0.4, right=0.4
             )),

            (7, "LEFT WIDER", "TURN_LEFT",
             create_scan(
                 front=0.4, left=1.5, right=1.0
             )),

            (8, "RIGHT WIDER", "TURN_RIGHT",
             create_scan(
                 front=0.4, left=1.0, right=1.5
             )),

            (9, "EQUAL CLEARANCE", "TURN_LEFT",
             create_scan(front=0.4)),

            (10, "STOP BOUNDARY", "BLOCKED",
             create_scan(
                 front=0.5, left=0.4, right=0.4
             )),

            (11, "GO BOUNDARY", "GO",
             create_scan(front=0.8))
        ]

        for test in tests:

            run_test(node, *test)

        run_test(
            node, 12,
            "WAITING FOR SCAN",
            "WAITING_FOR_SCAN",
            waiting=True
        )

        run_test(
            node, 13,
            "SENSOR TIMEOUT",
            "SENSOR_TIMEOUT",
            scan=create_scan(),
            timeout=True
        )

        run_test(
            node, 14,
            "DEGRADED SCAN",
            "GO",
            scan=create_scan(front_zeros=53),
            expected_valid=False
        )

        run_test(
            node, 15,
            "EXCESSIVE ZERO VALUES",
            "INVALID_SCAN",
            scan=create_scan(front_zeros=140),
            expected_valid=False
        )

        run_test(
            node, 16,
            "UNEXPECTED NAN",
            "INVALID_SCAN",
            scan=create_scan(unexpected_nan=True),
            expected_valid=False
        )

        run_test(
            node, 17,
            "INVALID SCAN SIZE",
            "INVALID_SCAN",
            scan=create_scan(invalid_size=True),
            expected_valid=False
        )

        run_test(
            node, 18,
            "SENSOR RECOVERY",
            "GO",
            scan=create_scan()
        )

    except Exception:

        log("===== ERROR =====")
        log(traceback.format_exc())

    finally:

        log("")
        log("===== FINAL SUMMARY =====")

        for number, name, result in results:

            log(
                f"TEST {number:02d} | "
                f"{name:25s} | {result}"
            )

        passed = sum(
            result == "PASS"
            for _, _, result in results
        )

        failed = sum(
            result == "FAIL"
            for _, _, result in results
        )

        log("")
        log("Planned Tests: 18")
        log(f"Executed Tests: {len(results)}")
        log(f"Passed Tests: {passed}")
        log(f"Failed Tests: {failed}")
        log(f"Not Executed: {18 - len(results)}")
        log(f"Pass Rate: {passed / 18 * 100:.2f}%")

        log(
            f"Elapsed: "
            f"{time.monotonic() - start:.3f}s"
        )

        overall = (
            len(results) == 18 and passed == 18
        )

        log(
            "Overall Result: "
            + ("PASS" if overall else "FAIL")
        )

        log("Physical Motion Verified: False")
        log("Motion Authorized: False")

        REPORT.parent.mkdir(
            parents=True, exist_ok=True
        )

        REPORT.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        print(f"\n[SAVED] {REPORT}")

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
