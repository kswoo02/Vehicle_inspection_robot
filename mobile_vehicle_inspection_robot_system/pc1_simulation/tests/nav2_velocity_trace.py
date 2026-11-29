import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data


class VelocityTrace(Node):

    def __init__(self):

        super().__init__("nav2_velocity_trace")

        self.start = time.monotonic()

        self.topics = {
            "NAV": "/cmd_vel_nav",
            "SMOOTH": "/cmd_vel_smoothed",
            "FINAL": "/cmd_vel",
            "ODOM": "/odom"
        }

        self.values = {
            key: None for key in self.topics
        }

        self.counts = {
            key: 0 for key in self.topics
        }

        self.subscriptions_list = []

        self.report = (
            Path.home() / "stretch4_velocity_trace.txt"
        )

        self.file = self.report.open("w")

        self.log("===== NAV2 VELOCITY TRACE =====")

        for key, topic in self.topics.items():

            msg_type = Odometry if key == "ODOM" else Twist

            sub = self.create_subscription(
                msg_type,
                topic,
                lambda msg, k=key: self.callback(k, msg),
                qos_profile_sensor_data
            )

            self.subscriptions_list.append(sub)

    def log(self, text):

        print(text, flush=True)

        self.file.write(text + "\n")
        self.file.flush()

    def callback(self, key, msg):

        twist = msg.twist.twist if key == "ODOM" else msg

        self.values[key] = (
            twist.linear.x,
            twist.linear.y,
            twist.angular.z,
            time.monotonic()
        )

        self.counts[key] += 1

    def sample(self):

        now = time.monotonic()
        elapsed = now - self.start

        lines = [f"T={elapsed:7.2f}s"]

        for key in self.topics:

            data = self.values[key]

            if data is None:

                lines.append(f"{key}: NO DATA")
                continue

            vx, vy, wz, received = data

            age = now - received

            lines.append(
                f"{key}: "
                f"X={vx:+.4f} "
                f"Y={vy:+.4f} "
                f"W={wz:+.4f} "
                f"Age={age:.2f}s"
            )

        self.log(" | ".join(lines))

    def finish(self):

        self.log("\n===== MESSAGE COUNTS =====")

        for key, count in self.counts.items():

            self.log(f"{key}: {count}")

        self.log("===== TRACE COMPLETE =====")

        self.file.close()


def main():

    rclpy.init()

    node = VelocityTrace()

    last_sample = 0.0

    try:

        while rclpy.ok():

            rclpy.spin_once(node, timeout_sec=0.05)

            now = time.monotonic()

            if now - last_sample >= 0.25:

                node.sample()
                last_sample = now

            if now - node.start >= 110.0:

                break

    except KeyboardInterrupt:

        pass

    finally:

        node.finish()
        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
