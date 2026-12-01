
import math
import time

from pathlib import Path
from datetime import datetime
from collections import Counter

import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


ROOT = Path(__file__).resolve().parents[2]

REPORT = ROOT / "runtime" / "scan_validity_test.txt"

REPORT.parent.mkdir(parents=True, exist_ok=True)

TARGET_SCANS = 100

SECTORS = ["front", "left", "right"]


class ScanValidityTest(Node):

    def __init__(self):

        super().__init__("scan_validity_test")

        self.scan_count = 0
        self.pass_count = 0
        self.fail_count = 0

        self.finished = False

        self.start_time = time.monotonic()

        self.totals = {
            sector: Counter()
            for sector in SECTORS
        }

        self.invalid_angles = Counter()
        self.invalid_reasons = Counter()

        self.minimum_coverage = {
            sector: 1.0
            for sector in SECTORS
        }

        self.lines = []

        self.subscription = self.create_subscription(
            LaserScan,
            "/robot2/scan_filtered",
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.log("===== LYNX SCAN VALIDITY TEST =====")
        self.log(f"Date: {datetime.now().isoformat()}")
        self.log("Topic: /robot2/scan_filtered")
        self.log(f"Target Scans: {TARGET_SCANS}")
        self.log("Motion: DISABLED (no publisher)")
        self.log("")

    def log(self, message):

        print(message, flush=True)
        self.lines.append(str(message))

    def scan_callback(self, msg):

        if self.finished:
            return

        self.scan_count += 1

        counts = {
            sector: Counter()
            for sector in SECTORS
        }

        invalid_details = []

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

            c = counts[sector]

            c["total"] += 1

            masked = (
                53 <= angle <= 61
                or -61 <= angle <= -53
            )

            if masked:

                c["masked"] += 1
                continue

            if distance == -1.0:

                c["no_return_minus1"] += 1
                c["valid"] += 1
                continue

            if distance == math.inf:

                c["no_return_inf"] += 1
                c["valid"] += 1
                continue

            if math.isnan(distance):

                reason = "UNEXPECTED_NAN"

            elif distance == -math.inf:

                reason = "NEGATIVE_INF"

            elif distance < msg.range_min:

                reason = "BELOW_MIN_RANGE"

            elif distance > msg.range_max:

                reason = "ABOVE_MAX_RANGE"

            elif math.isfinite(distance):

                c["valid"] += 1
                c["hit"] += 1
                continue

            else:

                reason = "OTHER_INVALID"

            c["invalid"] += 1

            self.invalid_reasons[reason] += 1

            self.invalid_angles[
                (sector, round(angle, 1), reason)
            ] += 1

            invalid_details.append(
                (sector, angle, distance, reason)
            )

        scan_valid = True

        self.log("")
        self.log(
            f"===== SCAN {self.scan_count:03d} ====="
        )

        for sector in SECTORS:

            c = counts[sector]

            self.totals[sector].update(c)

            coverage = (
                c["valid"] / c["total"]
                if c["total"] > 0
                else 0.0
            )

            self.minimum_coverage[sector] = min(
                self.minimum_coverage[sector],
                coverage
            )

            if (
                coverage < 0.8
                or c["invalid"] > 0
            ):

                scan_valid = False

            self.log(
                f"{sector.upper():5s} | "
                f"Total={c['total']} | "
                f"Valid={c['valid']} | "
                f"Hit={c['hit']} | "
                f"NoReturn(-1)={c['no_return_minus1']} | "
                f"NoReturn(inf)={c['no_return_inf']} | "
                f"Masked={c['masked']} | "
                f"Invalid={c['invalid']} | "
                f"Coverage={coverage * 100:.2f}%"
            )

        for sector, angle, distance, reason in invalid_details[:20]:

            self.log(
                f"INVALID POINT | "
                f"Sector={sector} | "
                f"Angle={angle:.4f} deg | "
                f"Value={distance} | "
                f"Reason={reason}"
            )

        if len(invalid_details) > 20:

            self.log(
                f"Additional Invalid Points: "
                f"{len(invalid_details) - 20}"
            )

        if scan_valid:

            self.pass_count += 1
            self.log("Scan Result: PASS")

        else:

            self.fail_count += 1
            self.log("Scan Result: FAIL")

        if self.scan_count >= TARGET_SCANS:
            self.finished = True

    def save_report(self):

        self.log("")
        self.log("===== FINAL SUMMARY =====")

        self.log(f"Total Scans: {self.scan_count}")
        self.log(f"Passed Scans: {self.pass_count}")
        self.log(f"Failed Scans: {self.fail_count}")

        if self.scan_count:

            self.log(
                f"Pass Rate: "
                f"{self.pass_count / self.scan_count * 100:.2f}%"
            )

        self.log(
            f"Elapsed: "
            f"{time.monotonic() - self.start_time:.2f} s"
        )

        self.log("")
        self.log("===== SECTOR STATISTICS =====")

        for sector in SECTORS:

            self.log(f"\nSector: {sector.upper()}")

            for key, value in self.totals[sector].items():

                self.log(f"  {key}: {value}")

            self.log(
                f"  Minimum Coverage: "
                f"{self.minimum_coverage[sector] * 100:.2f}%"
            )

        self.log("")
        self.log("===== INVALID REASONS =====")

        if not self.invalid_reasons:

            self.log("No unexpected invalid values")

        else:

            for reason, count in self.invalid_reasons.most_common():

                self.log(f"{reason}: {count}")

        self.log("")
        self.log("===== TOP INVALID ANGLES =====")

        for (sector, angle, reason), count in (
            self.invalid_angles.most_common(30)
        ):

            self.log(
                f"Sector={sector} | "
                f"Angle={angle:.1f} deg | "
                f"Reason={reason} | "
                f"Count={count}"
            )

        overall = (
            self.scan_count == TARGET_SCANS
            and self.fail_count == 0
        )

        self.log("")
        self.log(
            "Overall Result: "
            + ("PASS" if overall else "FAIL")
        )

        REPORT.write_text(
            "\n".join(self.lines),
            encoding="utf-8"
        )

        print(f"\n[SAVED] {REPORT}", flush=True)


def main():

    rclpy.init()

    node = ScanValidityTest()

    deadline = time.monotonic() + 60.0

    try:

        while rclpy.ok() and not node.finished:

            rclpy.spin_once(
                node,
                timeout_sec=0.1
            )

            if time.monotonic() >= deadline:

                node.log("ERROR: Test timeout")
                break

    except KeyboardInterrupt:

        node.log("Test interrupted")

    finally:

        node.save_report()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
