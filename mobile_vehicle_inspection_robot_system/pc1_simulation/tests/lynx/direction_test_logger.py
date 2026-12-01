
import json
import time
from pathlib import Path

import rclpy

from rclpy.node import Node
from rcl_interfaces.msg import Log


ROOT = Path(__file__).resolve().parents[2]

OUTPUT = (
    ROOT / "runtime"
    / "direction_test_live.jsonl"
)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT.write_text("")


class ObstacleTestLogger(Node):

    def __init__(self):

        super().__init__("direction_test_logger")

        self.count = 0

        self.subscription = self.create_subscription(
            Log,
            "/rosout",
            self.log_callback,
            100
        )

        print("===== TEST LOGGER READY =====")
        print(f"Output: {OUTPUT}", flush=True)

    def log_callback(self, msg):

        if msg.name != "avoidance_direction":
            return

        if "State=" not in msg.msg:
            return

        record = {
            "time": time.monotonic(),
            "message": msg.msg
        }

        with OUTPUT.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(record) + "\n"
            )

        self.count += 1

        print(
            f"[LOG {self.count:04d}] {msg.msg}",
            flush=True
        )


def main():

    rclpy.init()

    node = ObstacleTestLogger()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        print(f"Total Logs: {node.count}")
        print(f"Saved: {OUTPUT}")

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
