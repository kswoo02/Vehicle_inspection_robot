import math
import time

from geometry_msgs.msg import Twist


class CmdVelSubscriber:

    def __init__(
        self,
        node,
        timeout=0.5
    ):

        self.node = node
        self.timeout = float(timeout)

        self.latest = (0.0, 0.0, 0.0)

        self.last_receive = None

        self.received_count = 0
        self.invalid_count = 0
        self.watchdog_count = 0

        self.watchdog_active = True

        self.subscription = (
            node.create_subscription(
                Twist,
                "/cmd_vel",
                self.callback,
                1
            )
        )

        node.get_logger().info(
            "CmdVel Subscriber initialized."
        )

    def callback(self, msg):

        values = (
            float(msg.linear.x),
            float(msg.linear.y),
            float(msg.angular.z)
        )

        self.received_count += 1

        if not all(
            math.isfinite(v)
            for v in values
        ):

            self.latest = (0.0, 0.0, 0.0)
            self.last_receive = None
            self.invalid_count += 1
            self.watchdog_active = True

            self.node.get_logger().warning(
                "Invalid command rejected."
            )

            return

        self.latest = values
        self.last_receive = time.monotonic()
        self.watchdog_active = False

    def get_command(self):

        if self.last_receive is None:

            return 0.0, 0.0, 0.0

        elapsed = (
            time.monotonic()
            - self.last_receive
        )

        if elapsed > self.timeout:

            if not self.watchdog_active:

                self.watchdog_count += 1

                self.node.get_logger().warning(
                    "WATCHDOG: Wheel targets set to zero."
                )

            self.watchdog_active = True

            return 0.0, 0.0, 0.0

        return self.latest
