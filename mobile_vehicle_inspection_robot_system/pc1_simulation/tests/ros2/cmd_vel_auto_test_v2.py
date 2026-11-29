import math
import time
import traceback

from pathlib import Path

import rclpy

from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

from rclpy.qos import qos_profile_sensor_data


REPORT_PATH = (
    Path.home()
    / "stretch4_cmd_vel_auto_test_v2.txt"
)

TESTS = [
    ("FORWARD",       0.1,  0.0,  0.0),
    ("BACKWARD",     -0.1,  0.0,  0.0),
    ("LEFT",          0.0,  0.1,  0.0),
    ("RIGHT",         0.0, -0.1,  0.0),
    ("ROTATE_LEFT",   0.0,  0.0,  0.3),
    ("ROTATE_RIGHT",  0.0,  0.0, -0.3)
]

COMMAND_DURATION = 3.0

PUBLISH_RATE = 10.0

MIN_TRANSLATION = 0.08
MIN_ROTATION = math.radians(10.0)

STOP_LINEAR_LIMIT = 0.01
STOP_ANGULAR_LIMIT = 0.03

MAX_ODOM_AGE = 0.5
MAX_SCAN_AGE = 1.0


def wrap(angle):

    return math.atan2(
        math.sin(angle),
        math.cos(angle)
    )


class AutoMotionTest(Node):

    def __init__(self):

        super().__init__(
            "stretch4_auto_motion_test"
        )

        self.publisher = self.create_publisher(
            Twist,
            "/cmd_vel",
            1
        )

        self.odom_subscription = (
            self.create_subscription(
                Odometry,
                "/odom",
                self.odom_callback,
                qos_profile_sensor_data
            )
        )

        self.scan_subscription = (
            self.create_subscription(
                LaserScan,
                "/scan",
                self.scan_callback,
                qos_profile_sensor_data
            )
        )

        self.pose = None
        self.velocity = None

        self.last_odom = None
        self.last_scan = None

        self.odom_count = 0
        self.scan_count = 0

        self.odom_stamp = None
        self.scan_stamp = None

        self.reports = []
        self.results = []

    def log(self, message):

        print(message, flush=True)
        self.reports.append(str(message))

    def odom_callback(self, msg):

        if (
            msg.header.frame_id != "odom"
            or msg.child_frame_id != "base_link"
        ):
            return

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        yaw = math.atan2(
            2.0 * (q.w*q.z + q.x*q.y),
            1.0 - 2.0 * (q.y*q.y + q.z*q.z)
        )

        t = msg.twist.twist

        values = (
            p.x, p.y, yaw,
            t.linear.x,
            t.linear.y,
            t.angular.z
        )

        if not all(
            math.isfinite(v)
            for v in values
        ):
            return

        stamp = (
            msg.header.stamp.sec * 1000000000
            + msg.header.stamp.nanosec
        )

        if self.odom_stamp is not None:

            if stamp <= self.odom_stamp:
                return

        self.odom_stamp = stamp

        self.pose = (
            p.x,
            p.y,
            yaw
        )

        self.velocity = (
            t.linear.x,
            t.linear.y,
            t.angular.z
        )

        self.last_odom = time.monotonic()
        self.odom_count += 1

    def scan_callback(self, msg):

        if msg.header.frame_id != "base_link":
            return

        if len(msg.ranges) != 360:
            return

        stamp = (
            msg.header.stamp.sec * 1000000000
            + msg.header.stamp.nanosec
        )

        if self.scan_stamp is not None:

            if stamp <= self.scan_stamp:
                return

        self.scan_stamp = stamp

        self.scan_count += 1
        self.last_scan = time.monotonic()

    def publish(self, vx=0.0, vy=0.0, wz=0.0):

        msg = Twist()

        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)

        self.publisher.publish(msg)

    def spin_for(
        self,
        duration,
        command=None,
        require_data=True
    ):

        start = time.monotonic()
        next_publish = start

        while time.monotonic() - start < duration:

            if not rclpy.ok():

                raise RuntimeError(
                    "ROS context stopped."
                )

            now = time.monotonic()

            if (
                command is not None
                and now >= next_publish
            ):

                self.publish(*command)

                next_publish = (
                    now + 1.0 / PUBLISH_RATE
                )

            rclpy.spin_once(
                self,
                timeout_sec=0.01
            )

            if require_data:

                self.check_data()

    def check_data(self):

        now = time.monotonic()

        if (
            self.last_odom is None
            or now - self.last_odom > MAX_ODOM_AGE
        ):

            raise RuntimeError(
                "Odometry data timeout."
            )

        if (
            self.last_scan is None
            or now - self.last_scan > MAX_SCAN_AGE
        ):

            raise RuntimeError(
                "LaserScan data timeout."
            )

    def wait_ready(self):

        start = time.monotonic()

        while time.monotonic() - start < 30.0:

            rclpy.spin_once(
                self,
                timeout_sec=0.1
            )

            if (
                self.pose is not None
                and self.last_scan is not None
                and self.publisher.get_subscription_count() > 0
            ):

                self.check_data()

                self.log("ROS Connection: READY")

                return

        raise RuntimeError(
            "Required ROS interfaces not ready."
        )

    def relative_pose(self, initial, final):

        dx = final[0] - initial[0]
        dy = final[1] - initial[1]

        c = math.cos(initial[2])
        s = math.sin(initial[2])

        return (
            c * dx + s * dy,
            -s * dx + c * dy,
            wrap(final[2] - initial[2])
        )

    def stopped(self):

        vx, vy, wz = self.velocity

        return (
            math.hypot(vx, vy) <= STOP_LINEAR_LIMIT
            and abs(wz) <= STOP_ANGULAR_LIMIT
        )


    def verify_stop(self, max_wait=5.0):

        start = time.monotonic()

        stable_since = None
        stable_samples = 0

        previous_stamp = self.odom_stamp

        next_log = start

        while time.monotonic() - start < max_wait:

            rclpy.spin_once(
                self,
                timeout_sec=0.01
            )

            self.check_data()

            now = time.monotonic()

            vx, vy, wz = self.velocity

            linear_speed = math.hypot(vx, vy)

            angular_speed = abs(wz)

            if now >= next_log:

                self.log(
                    f"STOP CHECK | "
                    f"Linear={linear_speed:.6f} m/s | "
                    f"Angular={angular_speed:.6f} rad/s"
                )

                next_log = now + 0.5

            # Evaluate fresh odometry samples only.

            if self.odom_stamp == previous_stamp:

                continue

            previous_stamp = self.odom_stamp

            if self.stopped():

                if stable_since is None:

                    stable_since = now
                    stable_samples = 1

                else:

                    stable_samples += 1

                stable_duration = (
                    now - stable_since
                )

                if (
                    stable_duration >= 0.5
                    and stable_samples >= 5
                ):

                    self.log(
                        f"Stable Stop: PASS"
                    )

                    self.log(
                        f"Stop Verification Time: "
                        f"{now - start:.3f} s"
                    )

                    self.log(
                        f"Final Linear Speed: "
                        f"{linear_speed:.6f} m/s"
                    )

                    self.log(
                        f"Final Angular Speed: "
                        f"{angular_speed:.6f} rad/s"
                    )

                    return True

            else:

                stable_since = None
                stable_samples = 0

        vx, vy, wz = self.velocity

        self.log("Stable Stop: FAIL")

        self.log(
            f"Final Linear Speed: "
            f"{math.hypot(vx, vy):.6f} m/s"
        )

        self.log(
            f"Final Angular Speed: "
            f"{abs(wz):.6f} rad/s"
        )

        return False

    def run_motion_test(
        self,
        name,
        vx,
        vy,
        wz
    ):

        self.log("")
        self.log(f"===== TEST: {name} =====")

        self.spin_for(
            1.5,
            command=(0.0, 0.0, 0.0)
        )

        if not self.verify_stop():

            raise RuntimeError(
                "Robot is not stationary."
            )

        initial = self.pose

        odom_start = self.odom_count
        scan_start = self.scan_count

        self.spin_for(
            COMMAND_DURATION,
            command=(vx, vy, wz)
        )

        self.spin_for(
            1.5,
            command=(0.0, 0.0, 0.0)
        )

        stop_ok = self.verify_stop()

        final = self.pose

        x, y, yaw = self.relative_pose(
            initial,
            final
        )

        if vx != 0.0:

            motion_ok = (
                x * math.copysign(1.0, vx)
                >= MIN_TRANSLATION
                and abs(y) <= abs(x) * 0.5
                and abs(yaw) <= math.radians(10)
            )

        elif vy != 0.0:

            motion_ok = (
                y * math.copysign(1.0, vy)
                >= MIN_TRANSLATION
                and abs(x) <= abs(y) * 0.5
                and abs(yaw) <= math.radians(10)
            )

        else:

            motion_ok = (
                yaw * math.copysign(1.0, wz)
                >= MIN_ROTATION
                and math.hypot(x, y) <= 0.08
            )

        odom_received = (
            self.odom_count - odom_start
        )

        scan_received = (
            self.scan_count - scan_start
        )

        sensor_ok = (
            odom_received >= 10
            and scan_received >= 5
        )

        passed = (
            motion_ok
            and stop_ok
            and sensor_ok
        )

        self.log(f"Local X: {x:.4f} m")
        self.log(f"Local Y: {y:.4f} m")

        self.log(
            f"Yaw Change: "
            f"{math.degrees(yaw):.2f} deg"
        )

        self.log(f"Odometry Received: {odom_received}")
        self.log(f"Scans Received: {scan_received}")

        self.log(f"Motion Direction: {motion_ok}")
        self.log(f"Physical Stop: {stop_ok}")
        self.log(f"Sensor Reception: {sensor_ok}")

        self.log(
            "Result: "
            + ("PASS" if passed else "FAIL")
        )

        self.results.append(
            (name, passed)
        )

        if not passed:

            raise RuntimeError(
                f"Motion test failed: {name}"
            )

    def run_watchdog_test(self):

        self.log("")
        self.log("===== WATCHDOG TEST =====")

        self.spin_for(
            1.5,
            command=(0.0, 0.0, 0.0)
        )

        if not self.verify_stop():

            raise RuntimeError(
                "Robot is not stationary."
            )

        # Establish actual motion first.

        self.spin_for(
            2.0,
            command=(0.1, 0.0, 0.0)
        )

        moving_speed = math.hypot(
            self.velocity[0],
            self.velocity[1]
        )

        moving = moving_speed >= 0.02

        self.log(
            f"Speed Before Command Loss: "
            f"{moving_speed:.4f} m/s"
        )

        # No zero command is sent here.
        # Stop must occur without a new command.

        start = time.monotonic()

        stop_time = None

        while time.monotonic() - start < 3.0:

            rclpy.spin_once(
                self,
                timeout_sec=0.01
            )

            self.check_data()

            elapsed = time.monotonic() - start

            if elapsed >= 0.5:

                if self.stopped():

                    candidate = elapsed

                    if self.verify_stop(max_wait=max(0.0, 3.0 - elapsed)):

                        stop_time = candidate
                        break

        stopped = stop_time is not None

        passed = moving and stopped

        self.log(f"Initial Motion: {moving}")
        self.log(f"Stopped Without Command: {stopped}")

        if stop_time is not None:

            self.log(
                f"Observed Stop Time: "
                f"{stop_time:.3f} s"
            )

        self.log(
            "Watchdog Result: "
            + ("PASS" if passed else "FAIL")
        )

        self.results.append(
            ("WATCHDOG", passed)
        )

    def run(self):

        self.log("===== AUTO MOTION TEST =====")

        self.wait_ready()

        for test in TESTS:

            self.run_motion_test(*test)

        self.run_watchdog_test()

    def save_report(self):

        self.log("")
        self.log("===== FINAL SUMMARY =====")

        for name, passed in self.results:

            self.log(
                f"{name}: "
                + ("PASS" if passed else "FAIL")
            )

        passed_count = sum(
            passed
            for _, passed in self.results
        )

        overall = (
            len(self.results) == 7
            and passed_count == 7
        )

        self.log(
            f"Completed Tests: "
            f"{len(self.results)}/7"
        )

        self.log(
            f"Passed Tests: "
            f"{passed_count}/7"
        )

        self.log(
            f"Total Odometry Received: "
            f"{self.odom_count}"
        )

        self.log(
            f"Total Scans Received: "
            f"{self.scan_count}"
        )

        self.log(
            "Overall Result: "
            + ("PASS" if overall else "FAIL")
        )

        REPORT_PATH.write_text(
            chr(10).join(self.reports),
            encoding="utf-8"
        )

        print(
            f"Report Saved: {REPORT_PATH}",
            flush=True
        )


def main():

    rclpy.init()

    node = AutoMotionTest()

    try:

        node.run()

    except KeyboardInterrupt:

        node.log("Test interrupted.")

    except Exception:

        node.log(traceback.format_exc())

    finally:

        try:

            if rclpy.ok():

                node.spin_for(
                    1.0,
                    command=(0.0, 0.0, 0.0),
                    require_data=False
                )

        finally:

            node.save_report()

            node.destroy_node()

            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":

    main()
