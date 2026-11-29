import math
import time
import traceback

from pathlib import Path
from collections import deque

import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.clock import ClockType
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rosgraph_msgs.msg import Clock

from tf2_ros import Buffer, TransformListener
from tf2_ros import TransformException


# ==========================================
# Configuration
# ==========================================

REPORT_PATH = (
    Path.home()
    / "stretch4_tf_sync_test.txt"
)

PARENT_FRAME = "odom"
CHILD_FRAME = "base_link"

TF_WAIT_LIMIT = 1.0

POSITION_ERROR_LIMIT = 0.001
YAW_ERROR_LIMIT = math.radians(0.1)

MIN_SUCCESS_RATE = 0.99

PUBLISH_RATE = 10.0

TESTS = [
    ("STATIONARY",  0.0,  0.0,  0.0, 3.0),
    ("FORWARD",     0.1,  0.0,  0.0, 4.0),
    ("BACKWARD",   -0.1,  0.0,  0.0, 4.0),
    ("LEFT",        0.0,  0.1,  0.0, 4.0),
    ("RIGHT",       0.0, -0.1,  0.0, 4.0),
    ("ROTATE_LEFT", 0.0,  0.0,  0.3, 4.0),
    ("ROTATE_RIGHT",0.0,  0.0, -0.3, 4.0),
    ("FINAL_STOP",  0.0,  0.0,  0.0, 4.0)
]


# ==========================================
# Utility functions
# ==========================================

def stamp_ns(stamp):

    return (
        stamp.sec * 1000000000
        + stamp.nanosec
    )


def ros_time(ns):

    return Time(
        nanoseconds=ns,
        clock_type=ClockType.ROS_TIME
    )


def yaw_from_quaternion(q):

    return math.atan2(
        2.0 * (q.w*q.z + q.x*q.y),
        1.0 - 2.0 * (q.y*q.y + q.z*q.z)
    )


def wrap(angle):

    return math.atan2(
        math.sin(angle),
        math.cos(angle)
    )


# ==========================================
# TF synchronization tester
# ==========================================

class TFSyncTest(Node):

    def __init__(self):

        super().__init__(
            "stretch4_tf_sync_test"
        )

        self.tf_buffer = Buffer(
            cache_time=Duration(seconds=10.0),
            node=self
        )

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self,
            spin_thread=False
        )

        self.publisher = self.create_publisher(
            Twist,
            "/cmd_vel",
            1
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            "/odom",
            self.odom_callback,
            qos_profile_sensor_data
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            "/scan",
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.clock_sub = self.create_subscription(
            Clock,
            "/clock",
            self.clock_callback,
            qos_profile_sensor_data
        )

        self.reports = []

        self.pending_scans = deque()
        self.pending_odom = deque()

        self.previous_stamp = {}

        self.reversed_count = 0
        self.invalid_count = 0

        self.clock_count = 0
        self.odom_count = 0
        self.scan_count = 0

        self.scan_tf_ok = 0
        self.scan_tf_fail = 0

        self.odom_tf_ok = 0
        self.odom_tf_fail = 0

        self.max_position_error = 0.0
        self.max_yaw_error = 0.0

        self.scan_wait_times = []
        self.odom_wait_times = []

        self.latest_pose = None
        self.latest_velocity = None

        self.last_receive = {}

        self.phase = "INITIALIZATION"

        self.phase_results = []

        self.recording = False
        self.completed = False
        self.error_occurred = False

    def log(self, message):

        print(message, flush=True)
        self.reports.append(str(message))

    def validate_stamp(self, name, ns):

        if ns < 0:

            self.invalid_count += 1
            return False

        previous = self.previous_stamp.get(name)

        if previous is not None:

            if ns < previous:

                self.reversed_count += 1

                self.log(
                    f"TIME REVERSED: {name}"
                )

                return False

            if ns == previous:
                return False

        self.previous_stamp[name] = ns

        self.last_receive[name] = (
            time.monotonic()
        )

        return True

    # ======================================
    # ROS callbacks
    # ======================================

    def clock_callback(self, msg):

        ns = stamp_ns(msg.clock)

        if not self.validate_stamp("clock", ns):
            return

        self.clock_count += 1

    def odom_callback(self, msg):

        if (
            msg.header.frame_id != PARENT_FRAME
            or msg.child_frame_id != CHILD_FRAME
        ):

            self.invalid_count += 1
            return

        ns = stamp_ns(msg.header.stamp)

        if ns <= 0:
            return

        if not self.validate_stamp("odom", ns):
            return

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        yaw = yaw_from_quaternion(q)

        pose = (
            p.x,
            p.y,
            p.z,
            yaw
        )

        t = msg.twist.twist

        velocity = (
            t.linear.x,
            t.linear.y,
            t.angular.z
        )

        if not all(
            math.isfinite(v)
            for v in pose + velocity
        ):

            self.invalid_count += 1
            return

        self.latest_pose = pose
        self.latest_velocity = velocity

        if not self.recording:
            return

        self.odom_count += 1

        self.pending_odom.append((
            ns,
            pose,
            time.monotonic(),
            self.phase
        ))

    def scan_callback(self, msg):

        if msg.header.frame_id != CHILD_FRAME:

            self.invalid_count += 1
            return

        if len(msg.ranges) != 360:

            self.invalid_count += 1
            return

        ns = stamp_ns(msg.header.stamp)

        if ns <= 0:
            return

        if not self.validate_stamp("scan", ns):
            return

        if not self.recording:
            return

        self.scan_count += 1

        self.pending_scans.append((
            ns,
            time.monotonic(),
            self.phase
        ))

    # ======================================
    # TF lookup at exact message time
    # ======================================

    def lookup_transform(self, ns):

        try:

            return self.tf_buffer.lookup_transform(
                PARENT_FRAME,
                CHILD_FRAME,
                ros_time(ns),
                timeout=Duration(seconds=0.0)
            )

        except TransformException:

            return None

    def process_scans(self):

        remaining = deque()

        while self.pending_scans:

            ns, arrival, phase = (
                self.pending_scans.popleft()
            )

            transform = self.lookup_transform(ns)

            elapsed = time.monotonic() - arrival

            if transform is not None:

                self.scan_tf_ok += 1

                self.scan_wait_times.append(
                    elapsed
                )

            elif elapsed >= TF_WAIT_LIMIT:

                self.scan_tf_fail += 1

                self.log(
                    f"SCAN TF FAIL | "
                    f"Phase={phase} | "
                    f"Stamp={ns}"
                )

            else:

                remaining.append((
                    ns,
                    arrival,
                    phase
                ))

        self.pending_scans = remaining

    def process_odom(self):

        remaining = deque()

        while self.pending_odom:

            ns, pose, arrival, phase = (
                self.pending_odom.popleft()
            )

            transform = self.lookup_transform(ns)

            elapsed = time.monotonic() - arrival

            if transform is None:

                if elapsed >= TF_WAIT_LIMIT:

                    self.odom_tf_fail += 1

                    self.log(
                        f"ODOM TF TIMEOUT | "
                        f"Phase={phase} | "
                        f"Stamp={ns}"
                    )

                else:

                    remaining.append((
                        ns,
                        pose,
                        arrival,
                        phase
                    ))

                continue

            tr = transform.transform.translation
            q = transform.transform.rotation

            tf_yaw = yaw_from_quaternion(q)

            position_error = math.sqrt(
                (pose[0] - tr.x)**2
                + (pose[1] - tr.y)**2
                + (pose[2] - tr.z)**2
            )

            yaw_error = abs(
                wrap(pose[3] - tf_yaw)
            )

            if not all(math.isfinite(v) for v in (
                position_error, yaw_error
            )):

                self.invalid_count += 1
                self.odom_tf_fail += 1
                continue

            self.max_position_error = max(
                self.max_position_error,
                position_error
            )

            self.max_yaw_error = max(
                self.max_yaw_error,
                yaw_error
            )

            self.odom_wait_times.append(
                elapsed
            )

            passed = (
                position_error
                <= POSITION_ERROR_LIMIT
                and yaw_error
                <= YAW_ERROR_LIMIT
            )

            if passed:

                self.odom_tf_ok += 1

            else:

                self.odom_tf_fail += 1

                self.log(
                    f"ODOM TF MISMATCH | "
                    f"Phase={phase} | "
                    f"Position={position_error:.6f} | "
                    f"Yaw={math.degrees(yaw_error):.6f}"
                )

        self.pending_odom = remaining

    def process_pending(self):

        self.process_scans()
        self.process_odom()

    # ======================================
    # Robot control
    # ======================================

    def publish(self, vx, vy, wz):

        msg = Twist()

        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)

        self.publisher.publish(msg)

    def check_freshness(self):

        now = time.monotonic()

        for name in ("clock", "odom", "scan"):

            last = self.last_receive.get(name)

            if last is None or now - last > 1.0:

                raise RuntimeError(
                    f"Data timeout: {name}"
                )

        if self.reversed_count > 0:

            raise RuntimeError(
                "Timestamp reversal detected."
            )

    def wait_ready(self):

        start = time.monotonic()

        while time.monotonic() - start < 30.0:

            rclpy.spin_once(
                self,
                timeout_sec=0.02
            )

            ready = (
                self.clock_count > 0
                and self.latest_pose is not None
                and "scan" in self.previous_stamp
                and self.publisher.get_subscription_count() > 0
            )

            if not ready:
                continue

            latest_scan = self.previous_stamp["scan"]

            if self.lookup_transform(latest_scan) is None:
                continue

            self.check_freshness()

            self.log("ROS Connection: READY")
            self.log("Initial TF Lookup: SUCCESS")

            return

        raise RuntimeError(
            "ROS interfaces not ready."
        )

    def run_phase(
        self,
        name,
        vx,
        vy,
        wz,
        duration
    ):

        self.phase = name

        self.log("")
        self.log(f"===== PHASE: {name} =====")

        initial = self.latest_pose

        initial_odom = self.odom_count
        initial_scan = self.scan_count

        peak_linear = 0.0
        peak_angular = 0.0

        start = time.monotonic()
        next_publish = start

        while time.monotonic() - start < duration:

            if not rclpy.ok():

                raise RuntimeError(
                    "ROS context stopped."
                )

            now = time.monotonic()

            if now >= next_publish:

                self.publish(vx, vy, wz)

                next_publish = (
                    now + 1.0 / PUBLISH_RATE
                )

            rclpy.spin_once(
                self,
                timeout_sec=0.005
            )

            self.process_pending()
            self.check_freshness()

            if self.latest_velocity is not None:

                lvx, lvy, lwz = (
                    self.latest_velocity
                )

                peak_linear = max(
                    peak_linear,
                    math.hypot(lvx, lvy)
                )

                peak_angular = max(
                    peak_angular,
                    abs(lwz)
                )

        final = self.latest_pose

        dx = final[0] - initial[0]
        dy = final[1] - initial[1]

        c = math.cos(initial[3])
        s = math.sin(initial[3])

        local_x = c*dx + s*dy
        local_y = -s*dx + c*dy

        delta_yaw = wrap(
            final[3] - initial[3]
        )

        received_odom = (
            self.odom_count - initial_odom
        )

        received_scan = (
            self.scan_count - initial_scan
        )

        sensor_ok = (
            received_odom >= 10
            and received_scan >= 5
        )

        if vx != 0.0:

            motion_ok = (
                local_x * math.copysign(1.0, vx)
                >= 0.05
            )

        elif vy != 0.0:

            motion_ok = (
                local_y * math.copysign(1.0, vy)
                >= 0.05
            )

        elif wz != 0.0:

            motion_ok = (
                delta_yaw * math.copysign(1.0, wz)
                >= math.radians(5.0)
            )

        else:

            motion_ok = True

        phase_ok = sensor_ok and motion_ok

        self.phase_results.append((
            name,
            phase_ok
        ))

        self.log(
            f"Local X: {local_x:.4f} m"
        )

        self.log(
            f"Local Y: {local_y:.4f} m"
        )

        self.log(
            f"Yaw Change: "
            f"{math.degrees(delta_yaw):.3f} deg"
        )

        self.log(
            f"Peak Linear Speed: "
            f"{peak_linear:.4f} m/s"
        )

        self.log(
            f"Peak Angular Speed: "
            f"{peak_angular:.4f} rad/s"
        )

        self.log(
            f"Odometry Received: {received_odom}"
        )

        self.log(
            f"Scan Received: {received_scan}"
        )

        self.log(
            f"Motion Confirmed: {motion_ok}"
        )

        self.log(
            f"Sensor Reception: {sensor_ok}"
        )

        self.log(
            "Phase Result: "
            + ("PASS" if phase_ok else "FAIL")
        )

        if not phase_ok:

            raise RuntimeError(
                f"Phase failed: {name}"
            )

    def stop_interval(self, duration=1.5):

        self.phase = "SETTLING"

        start = time.monotonic()
        next_publish = start

        while time.monotonic() - start < duration:

            now = time.monotonic()

            if now >= next_publish:

                self.publish(0.0, 0.0, 0.0)

                next_publish = (
                    now + 1.0 / PUBLISH_RATE
                )

            rclpy.spin_once(
                self,
                timeout_sec=0.005
            )

            self.process_pending()
            self.check_freshness()

    def drain_pending(self):

        self.recording = False

        start = time.monotonic()

        while time.monotonic() - start < 1.5:

            if not self.pending_scans and not self.pending_odom:
                break

            rclpy.spin_once(
                self,
                timeout_sec=0.01
            )

            self.process_pending()

        self.scan_tf_fail += len(
            self.pending_scans
        )

        self.odom_tf_fail += len(
            self.pending_odom
        )

        self.pending_scans.clear()
        self.pending_odom.clear()

    def run(self):

        self.log("===== TF SYNC TEST =====")

        self.wait_ready()

        self.recording = True

        for test in TESTS:

            self.run_phase(*test)

            self.stop_interval(1.5)

        self.drain_pending()

        self.completed = True

    # ======================================
    # Final report
    # ======================================

    def save_report(self):

        self.log("")
        self.log("===== FINAL SUMMARY =====")

        scan_rate = (
            self.scan_tf_ok
            / max(1, self.scan_count)
        )

        odom_rate = (
            self.odom_tf_ok
            / max(1, self.odom_count)
        )

        self.log(
            f"Completed Phases: "
            f"{len(self.phase_results)}/{len(TESTS)}"
        )

        for name, passed in self.phase_results:

            self.log(
                f"{name}: "
                + ("PASS" if passed else "FAIL")
            )

        self.log(f"Clock Messages: {self.clock_count}")

        self.log(f"Total Scans: {self.scan_count}")

        self.log(f"Scan TF Success: {self.scan_tf_ok}")

        self.log(f"Scan TF Failed: {self.scan_tf_fail}")

        self.log(
            f"Scan TF Success Rate: "
            f"{scan_rate*100:.2f}%"
        )

        self.log(
            f"Total Odometry: {self.odom_count}"
        )

        self.log(
            f"Odometry TF Success: {self.odom_tf_ok}"
        )

        self.log(
            f"Odometry TF Failed: {self.odom_tf_fail}"
        )

        self.log(
            f"Odometry TF Success Rate: "
            f"{odom_rate*100:.2f}%"
        )

        self.log(
            f"Max TF Position Error: "
            f"{self.max_position_error*1000:.4f} mm"
        )

        self.log(
            f"Max TF Yaw Error: "
            f"{math.degrees(self.max_yaw_error):.6f} deg"
        )

        if self.scan_wait_times:

            self.log(
                f"Average Scan TF Wait: "
                f"{1000*sum(self.scan_wait_times)/len(self.scan_wait_times):.2f} ms"
            )

            self.log(
                f"Max Scan TF Wait: "
                f"{1000*max(self.scan_wait_times):.2f} ms"
            )

        if self.odom_wait_times:

            self.log(
                f"Max Odometry TF Wait: "
                f"{1000*max(self.odom_wait_times):.2f} ms"
            )

        self.log(
            f"Timestamp Reversals: "
            f"{self.reversed_count}"
        )

        self.log(
            f"Invalid Messages: "
            f"{self.invalid_count}"
        )

        scan_ok = (
            self.scan_count > 0
            and scan_rate >= MIN_SUCCESS_RATE
        )

        odom_ok = (
            self.odom_count > 0
            and odom_rate >= MIN_SUCCESS_RATE
        )

        position_ok = (
            self.max_position_error
            <= POSITION_ERROR_LIMIT
        )

        yaw_ok = (
            self.max_yaw_error
            <= YAW_ERROR_LIMIT
        )

        overall = all([
            self.completed,
            not self.error_occurred,
            len(self.phase_results) == len(TESTS),
            all(passed for _, passed in self.phase_results),
            scan_ok,
            odom_ok,
            position_ok,
            yaw_ok,
            self.reversed_count == 0,
            self.invalid_count == 0
        ])

        self.log(f"Scan TF Test: {scan_ok}")
        self.log(f"Odometry TF Test: {odom_ok}")
        self.log(f"Position Agreement: {position_ok}")
        self.log(f"Yaw Agreement: {yaw_ok}")

        self.log(
            "Overall Result: "
            + ("PASS" if overall else "REVIEW REQUIRED")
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

    node = TFSyncTest()

    try:

        node.run()

    except KeyboardInterrupt:

        node.error_occurred = True
        node.log("Test interrupted.")

    except Exception:

        node.error_occurred = True
        node.log(traceback.format_exc())

    finally:

        node.recording = False

        try:

            if rclpy.ok():

                for _ in range(10):

                    node.publish(
                        0.0, 0.0, 0.0
                    )

                    rclpy.spin_once(
                        node,
                        timeout_sec=0.01
                    )

                    time.sleep(0.05)

                node.drain_pending()

        finally:

            node.save_report()

            node.destroy_node()

            if rclpy.ok():

                rclpy.shutdown()


if __name__ == "__main__":

    main()
