import math
import time
import os

from pathlib import Path

import rclpy

from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.time import Time
from rclpy.qos import (
    QoSProfile,
    DurabilityPolicy,
    ReliabilityPolicy
)

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from nav2_msgs.action import (
    NavigateToPose,
    ComputePathToPose
)
from action_msgs.msg import GoalStatus
from tf2_ros import Buffer, TransformListener


# ==========================================
# TEST CONFIGURATION
# ==========================================

DISTANCE = 0.5

POSITION_TOLERANCE = 0.10
YAW_TOLERANCE = math.radians(6.0)

STRICT_POSITION_TOLERANCE = 0.05
STRICT_YAW_TOLERANCE = math.radians(3.0)

LINEAR_STOP_LIMIT = 0.01
ANGULAR_STOP_LIMIT = 0.03

STOP_HOLD_TIME = 0.5
STOP_TIMEOUT = 5.0

NAVIGATION_TIMEOUT = 30.0

DOMAIN_ID = "116"


def normalize_angle(angle):

    return math.atan2(
        math.sin(angle),
        math.cos(angle)
    )


def quaternion_to_yaw(q):

    return math.atan2(

        2.0 * (q.w * q.z + q.x * q.y),

        1.0 - 2.0 * (
            q.y * q.y + q.z * q.z
        )
    )


class Nav2AutoTest(Node):

    def __init__(self):

        super().__init__("stretch4_nav2_auto_test")

        self.nav_client = ActionClient(
            self,
            NavigateToPose,
            "/navigate_to_pose"
        )

        self.plan_client = ActionClient(
            self,
            ComputePathToPose,
            "/compute_path_to_pose"
        )

        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer, self
        )

        self.odom = None
        self.odom_received = 0.0
        self.odom_count = 0

        self.costmap = None
        self.costmap_received = 0.0

        self.slam_map = None
        self.map_received = 0.0

        self.recoveries = 0

        self.active_goal = None
        self.cancel_confirmed = True

        self.report = (
            Path.home()
            / "stretch4_nav2_auto_test_v3.txt"
        )

        self.report.write_text("")

        qos = QoSProfile(

            depth=1,

            reliability=ReliabilityPolicy.RELIABLE,

            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )

        odom_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.create_subscription(

            Odometry,

            "/odom",

            self.odom_callback,

            odom_qos
        )

        self.create_subscription(

            OccupancyGrid,

            "/global_costmap/costmap",

            self.costmap_callback,

            qos
        )

        self.create_subscription(

            OccupancyGrid,

            "/map",

            self.map_callback,

            qos
        )


    # ==========================================
    # LOGGING AND CALLBACKS
    # ==========================================

    def log(self, message):

        print(message, flush=True)

        with self.report.open("a") as f:

            f.write(message + "\n")


    def odom_callback(self, msg):

        self.odom = msg
        self.odom_received = time.monotonic()
        self.odom_count += 1


    def costmap_callback(self, msg):

        self.costmap = msg
        self.costmap_received = time.monotonic()


    def map_callback(self, msg):

        self.slam_map = msg
        self.map_received = time.monotonic()


    def feedback_callback(self, msg):

        self.recoveries = max(

            self.recoveries,

            msg.feedback.number_of_recoveries
        )


    # ==========================================
    # ROBOT POSE
    # ==========================================

    def get_pose(self, frame="map"):

        try:

            tf = self.tf_buffer.lookup_transform(

                frame,

                "base_link",

                Time()
            )

            now_ns = self.get_clock().now().nanoseconds

            stamp_ns = (
                tf.header.stamp.sec * 1000000000
                + tf.header.stamp.nanosec
            )

            age = (now_ns - stamp_ns) / 1e9

            if abs(age) > 1.0:

                return None

            t = tf.transform.translation
            q = tf.transform.rotation

            return (

                t.x,

                t.y,

                quaternion_to_yaw(q)
            )

        except Exception:

            return None


    def make_pose(self, x, y, yaw):

        pose = PoseStamped()

        pose.header.frame_id = "map"

        pose.header.stamp.sec = 0
        pose.header.stamp.nanosec = 0

        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)

        pose.pose.orientation.z = (
            math.sin(yaw / 2.0)
        )

        pose.pose.orientation.w = (
            math.cos(yaw / 2.0)
        )

        return pose


    # ==========================================
    # DATA VALIDATION
    # ==========================================

    def data_ready(self):

        now = time.monotonic()

        return (

            self.odom is not None

            and self.costmap is not None

            and self.slam_map is not None

            and now - self.odom_received < 1.0

            and now - self.costmap_received < 3.0

            and now - self.map_received < 5.0

            and self.get_pose("map") is not None

            and self.get_pose("odom") is not None
        )


    def wait_for_data(self):

        deadline = time.monotonic() + 15.0

        while time.monotonic() < deadline:

            rclpy.spin_once(
                self, timeout_sec=0.1
            )

            if self.data_ready():

                return True

        return False


    def cell_cost(self, grid, x, y):

        info = grid.info

        origin = info.origin.position

        yaw = quaternion_to_yaw(
            info.origin.orientation
        )

        dx = x - origin.x
        dy = y - origin.y

        gx = (
            math.cos(yaw) * dx
            + math.sin(yaw) * dy
        )

        gy = (
            -math.sin(yaw) * dx
            + math.cos(yaw) * dy
        )

        ix = math.floor(gx / info.resolution)
        iy = math.floor(gy / info.resolution)

        if not (

            0 <= ix < info.width

            and 0 <= iy < info.height
        ):

            return None

        return grid.data[
            iy * info.width + ix
        ]


    def position_allowed(self, x, y):

        slam = self.cell_cost(
            self.slam_map, x, y
        )

        cost = self.cell_cost(
            self.costmap, x, y
        )

        return (

            slam == 0

            and cost is not None

            and 0 <= cost < 99
        )


    def path_allowed(self, path):

        if not path.poses:

            return False

        if path.header.frame_id != "map":

            return False

        points = [

            (
                p.pose.position.x,
                p.pose.position.y
            )

            for p in path.poses
        ]

        for x, y in points:

            if not self.position_allowed(x, y):

                return False

        # Check intermediate points as well.

        for a, b in zip(points[:-1], points[1:]):

            distance = math.hypot(
                b[0] - a[0],
                b[1] - a[1]
            )

            steps = max(
                1, math.ceil(distance / 0.025)
            )

            for i in range(steps + 1):

                ratio = i / steps

                x = a[0] + ratio * (b[0] - a[0])
                y = a[1] + ratio * (b[1] - a[1])

                if not self.position_allowed(x, y):

                    return False

        return True


    # ==========================================
    # ACTION HANDLING
    # ==========================================

    def wait_future(self, future, timeout):

        deadline = time.monotonic() + timeout

        while (

            rclpy.ok()

            and time.monotonic() < deadline
        ):

            if future.done():

                return True

            rclpy.spin_once(
                self, timeout_sec=0.1
            )

        return future.done()


    def cancel_active_goal(self):

        if self.active_goal is None:

            return True

        try:

            future = (
                self.active_goal.cancel_goal_async()
            )

            if not self.wait_future(future, 5.0):

                return False

            result_future = (
                self.active_goal.get_result_async()
            )

            if not self.wait_future(
                result_future, 5.0
            ):

                return False

            response = result_future.result()

            terminal = response.status in (

                GoalStatus.STATUS_CANCELED,

                GoalStatus.STATUS_ABORTED,

                GoalStatus.STATUS_SUCCEEDED
            )

            if terminal:

                self.active_goal = None

            return terminal

        except Exception:

            return False


    def execute_action(

        self, client, goal, timeout,
        navigation=False
    ):

        if navigation:

            future = client.send_goal_async(

                goal,

                feedback_callback=self.feedback_callback
            )

        else:

            future = client.send_goal_async(goal)

        if not self.wait_future(future, 5.0):

            # The server may accept a delayed request.
            # Do not start any subsequent motion.

            self.cancel_confirmed = False

            return None, "GOAL_RESPONSE_TIMEOUT"

        handle = future.result()

        if handle is None or not handle.accepted:

            return None, "GOAL_REJECTED"

        self.active_goal = handle

        result_future = handle.get_result_async()

        deadline = time.monotonic() + timeout

        while not result_future.done():

            if (

                time.monotonic() >= deadline

                or not rclpy.ok()
            ):

                self.cancel_confirmed = (
                    self.cancel_active_goal()
                )

                return None, "ACTION_TIMEOUT"

            rclpy.spin_once(
                self, timeout_sec=0.1
            )

            if navigation and not self.data_ready():

                self.cancel_confirmed = (
                    self.cancel_active_goal()
                )

                return None, "SENSOR_OR_TF_STALE"

        response = result_future.result()

        self.active_goal = None

        return response, "COMPLETED"


    # ==========================================
    # PATH PLANNING
    # ==========================================

    def check_plan(self, target):

        if not self.data_ready():

            return "FAIL", "DATA_NOT_READY"

        x, y, yaw = target

        if not self.position_allowed(x, y):

            return "SKIP", "GOAL_NOT_TRAVERSABLE"

        goal = ComputePathToPose.Goal()

        goal.goal = self.make_pose(
            x, y, yaw
        )

        goal.planner_id = "GridBased"
        goal.use_start = False

        response, status = self.execute_action(

            self.plan_client,

            goal,

            10.0
        )

        if response is None:

            return "FAIL", status

        result = response.result

        if (

            response.status
            != GoalStatus.STATUS_SUCCEEDED

            or result.error_code != 0
        ):

            code = result.error_code

            self.log(
                f"Planner Error Message: "
                f"{getattr(result, 'error_msg', '')}"
            )

            if code in (204, 206, 208):

                return "SKIP", f"NO_PATH_{code}"

            return "FAIL", f"PLANNER_ERROR_{code}"

        if not self.path_allowed(result.path):

            return "SKIP", "PATH_BLOCKED_OR_UNKNOWN"

        end = result.path.poses[-1].pose.position

        error = math.hypot(
            end.x - x, end.y - y
        )

        if error > POSITION_TOLERANCE:

            return "SKIP", "PATH_ENDPOINT_ERROR"

        self.log(
            f"Path Points: {len(result.path.poses)}"
        )

        return "PASS", "PATH_VALID"


    # ==========================================
    # STOP VERIFICATION
    # ==========================================

    def verify_stop(self):

        deadline = (
            time.monotonic() + STOP_TIMEOUT
        )

        stable_start = None

        last_count = self.odom_count

        linear = float("inf")
        angular = float("inf")

        while time.monotonic() < deadline:

            rclpy.spin_once(
                self, timeout_sec=0.05
            )

            if self.odom_count == last_count:

                continue

            last_count = self.odom_count

            if not self.data_ready():

                stable_start = None
                continue

            twist = self.odom.twist.twist

            linear = math.hypot(
                twist.linear.x,
                twist.linear.y
            )

            angular = abs(twist.angular.z)

            if (

                linear <= LINEAR_STOP_LIMIT

                and angular <= ANGULAR_STOP_LIMIT
            ):

                if stable_start is None:

                    stable_start = time.monotonic()

                if (

                    time.monotonic() - stable_start

                    >= STOP_HOLD_TIME
                ):

                    return True, linear, angular

            else:

                stable_start = None

        return False, linear, angular


    # ==========================================
    # NAVIGATION TEST
    # ==========================================

    def navigate(self, name, target):

        self.log(f"\n===== {name} =====")

        x, y, yaw = target

        self.log(
            f"Goal: X={x:.4f}, Y={y:.4f}, "
            f"Yaw={math.degrees(yaw):.2f} deg"
        )

        plan_status, reason = self.check_plan(
            target
        )

        if plan_status != "PASS":

            self.log(
                f"Result: {plan_status} - {reason}"
            )

            return plan_status

        start_map = self.get_pose("map")
        start_odom = self.get_pose("odom")

        if start_map is None or start_odom is None:

            return "FAIL"

        goal = NavigateToPose.Goal()

        goal.pose = self.make_pose(
            x, y, yaw
        )

        self.recoveries = 0

        start_wall = time.monotonic()

        start_sim = (
            self.get_clock().now().nanoseconds
        )

        response, status = self.execute_action(

            self.nav_client,

            goal,

            NAVIGATION_TIMEOUT,

            navigation=True
        )

        elapsed = time.monotonic() - start_wall

        sim_elapsed = (

            self.get_clock().now().nanoseconds

            - start_sim

        ) / 1e9

        self.log(
            f"Navigation Wall Time: {elapsed:.3f} s"
        )

        self.log(
            f"Navigation Sim Time: {sim_elapsed:.3f} s"
        )

        if response is None:

            self.log(f"Result: FAIL - {status}")

            return "FAIL"

        result = response.result

        self.log(
            f"Action Status: {response.status}"
        )

        self.log(
            f"Error Code: {result.error_code}"
        )

        self.log(
            f"Recoveries: {self.recoveries}"
        )

        stopped, linear, angular = (
            self.verify_stop()
        )

        final_map = self.get_pose("map")
        final_odom = self.get_pose("odom")

        if final_map is None or final_odom is None:

            self.log("Result: FAIL - FINAL_TF")

            return "FAIL"

        fx, fy, fyaw = final_map

        position_error = math.hypot(
            fx - x,
            fy - y
        )

        yaw_error = abs(
            normalize_angle(fyaw - yaw)
        )

        displacement = math.hypot(

            final_odom[0] - start_odom[0],

            final_odom[1] - start_odom[1]
        )

        rotation = normalize_angle(

            final_odom[2] - start_odom[2]
        )

        self.log(
            f"Final Position: ({fx:.4f}, {fy:.4f})"
        )

        self.log(
            f"Odom Displacement: {displacement:.4f} m"
        )

        self.log(
            f"Odom Rotation: {math.degrees(rotation):.3f} deg"
        )

        self.log(
            f"Position Error: {position_error * 100:.3f} cm"
        )

        self.log(
            f"Yaw Error: {math.degrees(yaw_error):.3f} deg"
        )

        self.log(
            f"Final Linear Speed: {linear:.6f} m/s"
        )

        self.log(
            f"Final Angular Speed: {angular:.6f} rad/s"
        )

        self.log(
            f"Stop Verified: {stopped}"
        )

        expected_distance = math.hypot(
            x - start_map[0],
            y - start_map[1]
        )

        expected_rotation = abs(
            normalize_angle(yaw - start_map[2])
        )

        # Detect false successes without motion.

        motion_ok = (

            expected_distance <= POSITION_TOLERANCE

            or displacement >= max(
                0.05,
                expected_distance - 0.15
            )
        )

        rotation_ok = (

            expected_rotation <= YAW_TOLERANCE

            or abs(rotation) >= max(
                0.1,
                expected_rotation - 0.2
            )
        )

        passed = (

            response.status
            == GoalStatus.STATUS_SUCCEEDED

            and result.error_code == 0

            and position_error <= POSITION_TOLERANCE

            and yaw_error <= YAW_TOLERANCE

            and stopped

            and motion_ok

            and rotation_ok
        )

        strict_passed = (
            passed
            and position_error <= STRICT_POSITION_TOLERANCE
            and yaw_error <= STRICT_YAW_TOLERANCE
        )

        self.log(f"Practical Pose Pass: {passed}")
        self.log(f"Strict Pose Pass: {strict_passed}")

        status = "PASS" if passed else "FAIL"

        self.log(f"Result: {status}")

        return status


    # ==========================================
    # MAIN TEST SEQUENCE
    # ==========================================

    def run(self):

        self.log(
            "===== NAV2 AUTO TEST V3 ====="
        )

        self.log(
            f"ROS Domain ID: "
            f"{os.environ.get('ROS_DOMAIN_ID')}"
        )

        if os.environ.get("ROS_DOMAIN_ID") != DOMAIN_ID:

            self.log("FAIL: WRONG DOMAIN ID")
            return

        for client in [

            self.nav_client,
            self.plan_client
        ]:

            if not client.wait_for_server(
                timeout_sec=10.0
            ):

                self.log("FAIL: ACTION SERVER")
                return

        if not self.wait_for_data():

            self.log("FAIL: DATA NOT READY")
            return

        stopped, _, _ = self.verify_stop()

        if not stopped:

            self.log("FAIL: ROBOT NOT STATIONARY")
            return

        home = self.get_pose("map")

        if home is None:

            self.log("FAIL: HOME TF")
            return

        hx, hy, hyaw = home

        self.log(
            f"Home Position: ({hx:.4f}, {hy:.4f})"
        )

        self.log(
            f"Home Yaw: {math.degrees(hyaw):.3f} deg"
        )

        diagonal = DISTANCE / math.sqrt(2.0)

        cases = [

            ("FORWARD", DISTANCE, 0.0, 0.0),

            ("BACKWARD", -DISTANCE, 0.0, 0.0),

            ("LEFT", 0.0, DISTANCE, 0.0),

            ("RIGHT", 0.0, -DISTANCE, 0.0),

            ("DIAGONAL_FL", diagonal, diagonal, 0.0),

            ("DIAGONAL_FR", diagonal, -diagonal, 0.0),

            ("DIAGONAL_BL", -diagonal, diagonal, 0.0),

            ("DIAGONAL_BR", -diagonal, -diagonal, 0.0),

            ("ROTATE_LEFT", 0.0, 0.0, math.pi / 2),

            ("ROTATE_RIGHT", 0.0, 0.0, -math.pi / 2)
        ]

        passed = 0
        skipped = 0
        failed = 0

        returns_passed = 0
        returns_attempted = 0

        completed = 0
        interrupted = False

        for name, dx, dy, dyaw in cases:

            gx = (

                hx

                + math.cos(hyaw) * dx

                - math.sin(hyaw) * dy
            )

            gy = (

                hy

                + math.sin(hyaw) * dx

                + math.cos(hyaw) * dy
            )

            gyaw = normalize_angle(
                hyaw + dyaw
            )

            result = self.navigate(

                name,

                (gx, gy, gyaw)
            )

            completed += 1

            if result == "SKIP":

                skipped += 1
                continue

            if result == "FAIL":

                failed += 1
                interrupted = True
                break

            passed += 1

            returns_attempted += 1

            result = self.navigate(

                name + "_RETURN",

                home
            )

            if result != "PASS":

                self.log(
                    "Return Failed or Blocked. "
                    "Stopping Test Sequence."
                )

                interrupted = True
                break

            returns_passed += 1

        self.log("\n===== FINAL SUMMARY =====")

        self.log(
            f"Completed Cases: {completed}/10"
        )

        self.log(
            f"Passed Cases: {passed}/10"
        )

        self.log(f"Skipped Cases: {skipped}")
        self.log(f"Failed Cases: {failed}")

        self.log(
            f"Return Tests: "
            f"{returns_passed}/{returns_attempted}"
        )

        self.log(
            f"Unattempted Cases: {10 - completed}"
        )

        self.log(
            f"Sequence Interrupted: {interrupted}"
        )

        self.log(
            f"Cancellation Confirmed: "
            f"{self.cancel_confirmed}"
        )

        if (

            passed == 10

            and returns_passed == 10

            and not interrupted

            and failed == 0
        ):

            self.log("Overall Result: PASS")

        else:

            self.log(
                "Overall Result: REVIEW REQUIRED"
            )

        self.log(f"Report File: {self.report}")


def main():

    rclpy.init()

    node = Nav2AutoTest()

    try:

        node.run()

    except KeyboardInterrupt:

        node.log("Test Interrupted by User")

    except Exception as error:

        node.log(f"Unexpected Error: {error}")

    finally:

        if node.active_goal is not None:

            confirmed = node.cancel_active_goal()

            node.log(
                f"Final Cancellation Confirmed: "
                f"{confirmed}"
            )

            if not confirmed:

                node.log(
                    "STOP ISAAC SIM AND CHECK NAV2"
                )

        if not node.cancel_confirmed:

            node.log(
                "STOP ISAAC SIM: "
                "ACTION STATE NOT CONFIRMED"
            )

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
