import math
import time
import rclpy

from pathlib import Path
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.time import Time
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import ComputePathToPose
from action_msgs.msg import GoalStatus
from tf2_ros import Buffer, TransformListener


class Nav2PathTest(Node):

    def __init__(self):

        super().__init__("stretch4_path_test")

        self.client = ActionClient(
            self,
            ComputePathToPose,
            "/compute_path_to_pose"
        )

        self.tf_buffer = Buffer()

        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        self.costmap = None

        qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )

        self.create_subscription(
            OccupancyGrid,
            "/global_costmap/costmap",
            self.map_callback,
            qos
        )

        self.report = Path.home() / (
            "stretch4_nav2_path_test.txt"
        )

        self.report.write_text("")

    def log(self, message):

        print(message, flush=True)

        with self.report.open("a") as f:
            f.write(message + "\n")

    def map_callback(self, msg):

        self.costmap = msg

    def get_robot_pose(self):

        deadline = time.monotonic() + 10.0

        while time.monotonic() < deadline:

            rclpy.spin_once(
                self,
                timeout_sec=0.1
            )

            try:

                transform = self.tf_buffer.lookup_transform(
                    "map",
                    "base_link",
                    Time()
                )

                return transform.transform

            except Exception:
                pass

        return None

    def cell_cost(self, x, y):

        info = self.costmap.info

        mx = math.floor(
            (x - info.origin.position.x)
            / info.resolution
        )

        my = math.floor(
            (y - info.origin.position.y)
            / info.resolution
        )

        if not (
            0 <= mx < info.width
            and 0 <= my < info.height
        ):
            return None

        return self.costmap.data[
            my * info.width + mx
        ]

    def compute_path(self, x, y):

        goal = ComputePathToPose.Goal()

        goal.goal = PoseStamped()

        goal.goal.header.frame_id = "map"

        goal.goal.header.stamp = (
            self.get_clock().now().to_msg()
        )

        goal.goal.pose.position.x = float(x)
        goal.goal.pose.position.y = float(y)
        goal.goal.pose.orientation.w = 1.0

        goal.planner_id = "GridBased"
        goal.use_start = False

        start_wall = time.perf_counter()

        future = self.client.send_goal_async(goal)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=10.0
        )

        if not future.done():

            return None, "GOAL_TIMEOUT"

        handle = future.result()

        if handle is None or not handle.accepted:

            return None, "GOAL_REJECTED"

        result_future = handle.get_result_async()

        rclpy.spin_until_future_complete(
            self,
            result_future,
            timeout_sec=10.0
        )

        if not result_future.done():

            handle.cancel_goal_async()

            return None, "RESULT_TIMEOUT"

        response = result_future.result()

        elapsed = (
            time.perf_counter() - start_wall
        )

        return response, elapsed

    def run(self):

        self.log(
            "===== NAV2 PATH PLANNING TEST ====="
        )

        if not self.client.wait_for_server(
            timeout_sec=10.0
        ):

            self.log("Action Server: FAIL")
            return

        self.log("Action Server: READY")

        start = self.get_robot_pose()

        if start is None:

            self.log("Robot TF: FAIL")
            return

        deadline = time.monotonic() + 10.0

        while (
            self.costmap is None
            and time.monotonic() < deadline
        ):

            rclpy.spin_once(
                self,
                timeout_sec=0.1
            )

        if self.costmap is None:

            self.log("Global Costmap: FAIL")
            return

        self.log("Global Costmap: READY")

        sx = start.translation.x
        sy = start.translation.y

        self.log(
            f"Start Position: "
            f"({sx:.4f}, {sy:.4f})"
        )

        self.log(
            f"Start Cell Cost: "
            f"{self.cell_cost(sx, sy)}"
        )

        directions = [

            ("POSITIVE_X", 1.0, 0.0),
            ("NEGATIVE_X", -1.0, 0.0),

            ("POSITIVE_Y", 0.0, 1.0),
            ("NEGATIVE_Y", 0.0, -1.0),

            ("DIAGONAL_1", 0.7071, 0.7071),
            ("DIAGONAL_2", -0.7071, 0.7071),

            ("DIAGONAL_3", -0.7071, -0.7071),
            ("DIAGONAL_4", 0.7071, -0.7071)
        ]

        passed = 0
        skipped = 0
        failed = 0

        for name, dx, dy in directions:

            x = sx + dx
            y = sy + dy

            cost = self.cell_cost(x, y)

            self.log(f"\n===== {name} =====")

            self.log(
                f"Goal: ({x:.4f}, {y:.4f})"
            )

            self.log(f"Goal Cell Cost: {cost}")

            if (
                cost is None
                or cost < 0
                or cost >= 99
            ):

                self.log(
                    "Result: SKIP - "
                    "Goal not in known traversable space"
                )

                skipped += 1
                continue

            response, elapsed = (
                self.compute_path(x, y)
            )

            if response is None:

                self.log(f"Result: FAIL ({elapsed})")
                failed += 1
                continue

            result = response.result

            poses = result.path.poses

            self.log(
                f"Action Status: {response.status}"
            )

            self.log(
                f"Error Code: {result.error_code}"
            )

            self.log(f"Path Points: {len(poses)}")

            self.log(
                f"Request Time: {elapsed:.4f} s"
            )

            if (
                response.status
                != GoalStatus.STATUS_SUCCEEDED
                or result.error_code != 0
                or not poses
            ):

                self.log("Result: FAIL")

                failed += 1
                continue

            path_length = 0.0

            for a, b in zip(poses[:-1], poses[1:]):

                path_length += math.hypot(
                    b.pose.position.x
                    - a.pose.position.x,

                    b.pose.position.y
                    - a.pose.position.y
                )

            end = poses[-1].pose.position

            error = math.hypot(
                end.x - x,
                end.y - y
            )

            self.log(
                f"Path Length: {path_length:.4f} m"
            )

            self.log(
                f"Goal Error: {error:.4f} m"
            )

            if error <= 0.15:

                self.log("Result: PASS")
                passed += 1

            else:

                self.log("Result: FAIL")
                failed += 1

        self.log(
            "\n===== INVALID GOAL TESTS ====="
        )

        info = self.costmap.info

        outside_x = (
            info.origin.position.x
            + info.width * info.resolution
            + 1.0
        )

        invalid_goals = [
            ("OUTSIDE_MAP", outside_x, sy)
        ]

        # Find an occupied cell whose surrounding
        # cells are also blocked, beyond goal tolerance.

        radius = math.ceil(
            0.15 / info.resolution
        )

        occupied_goal = None

        for iy in range(
            radius, info.height - radius
        ):

            for ix in range(
                radius, info.width - radius
            ):

                blocked = all(
                    self.costmap.data[
                        (iy + dy) * info.width
                        + ix + dx
                    ] >= 99
                    for dy in range(-radius, radius + 1)
                    for dx in range(-radius, radius + 1)
                )

                if blocked:

                    occupied_goal = (

                        info.origin.position.x
                        + (ix + 0.5)
                        * info.resolution,

                        info.origin.position.y
                        + (iy + 0.5)
                        * info.resolution
                    )

                    break

            if occupied_goal is not None:
                break

        if occupied_goal is not None:

            invalid_goals.append(
                ("OCCUPIED_GOAL", *occupied_goal)
            )

        else:

            self.log(
                "OCCUPIED_GOAL: SKIP - "
                "No suitable blocked region"
            )

        invalid_passed = 0

        for name, x, y in invalid_goals:

            self.log(f"\nTest: {name}")

            self.log(
                f"Goal: ({x:.4f}, {y:.4f})"
            )

            response, elapsed = (
                self.compute_path(x, y)
            )

            if response is None:

                self.log(
                    f"Result: REVIEW ({elapsed})"
                )

                continue

            result = response.result

            self.log(
                f"Error Code: {result.error_code}"
            )

            expected_codes = {

                "OUTSIDE_MAP": (
                    result.GOAL_OUTSIDE_MAP,
                ),

                "OCCUPIED_GOAL": (
                    result.GOAL_OCCUPIED,
                    result.NO_VALID_PATH
                )
            }

            if (
                response.status
                == GoalStatus.STATUS_ABORTED
                and result.error_code
                in expected_codes[name]
                and not result.path.poses
            ):

                self.log("Result: PASS")
                invalid_passed += 1

            else:

                self.log("Result: REVIEW REQUIRED")

        end = self.get_robot_pose()

        drift = None

        if end is not None:

            drift = math.hypot(
                end.translation.x - sx,
                end.translation.y - sy
            )

        self.log("\n===== FINAL SUMMARY =====")

        self.log(
            f"Valid Goals Passed: {passed}/8"
        )

        self.log(f"Skipped Goals: {skipped}")

        self.log(f"Failed Goals: {failed}")

        self.log(
            f"Invalid Goals Passed: "
            f"{invalid_passed}/2"
        )

        self.log(
            "Velocity Commands Sent: 0"
        )

        if drift is not None:

            self.log(
                f"Map Pose Drift: {drift:.6f} m"
            )

        if (
            passed == 8
            and failed == 0
            and invalid_passed == 2
            and drift is not None
            and drift <= 0.02
        ):

            self.log("Overall Result: PASS")

        else:

            self.log(
                "Overall Result: REVIEW REQUIRED"
            )

        self.log(f"Report File: {self.report}")


def main():

    rclpy.init()

    node = Nav2PathTest()

    try:

        node.run()

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == "__main__":
    main()
