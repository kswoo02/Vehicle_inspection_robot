
from pathlib import Path

import numpy as np
import cv2
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


ROOT = Path(__file__).resolve().parents[2]

OUTPUT = (
    ROOT / "tests" / "lynx"
    / "20261201_depth_raw_inspection.txt"
)


class DepthInspection(Node):

    def __init__(self):

        super().__init__("depth_raw_inspection")

        self.bridge = CvBridge()
        self.finished = False

        self.subscription = self.create_subscription(
            Image,
            "/robot2/camera/depth",
            self.callback,
            qos_profile_sensor_data
        )

    def callback(self, msg):

        if self.finished:
            return

        depth = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="passthrough"
        )

        lines = [
            "RAW DEPTH INSPECTION",
            "=" * 60,
            f"Encoding: {msg.encoding}",
            f"Shape: {depth.shape}",
            f"Dtype: {depth.dtype}",
        ]

        def inspect(name, data):

            finite = np.isfinite(data)
            values = data[finite]

            lines.append(f"\n[{name}]")
            lines.append(f"Total: {data.size}")
            lines.append(f"Finite: {np.sum(finite)}")
            lines.append(f"NaN: {np.sum(np.isnan(data))}")
            lines.append(f"Inf: {np.sum(np.isinf(data))}")
            lines.append(f"Zero: {np.sum(data == 0)}")
            lines.append(f"Negative: {np.sum(data < 0)}")

            valid = (
                finite
                & (data >= 0.1)
                & (data <= 10.0)
            )

            lines.append(
                f"Valid 0.1~10m: {np.sum(valid)}"
            )

            if values.size > 0:

                lines.append(
                    f"Min: {np.min(values)}"
                )

                lines.append(
                    f"Max: {np.max(values)}"
                )

                lines.append(
                    f"Median: {np.median(values)}"
                )

                lines.append(
                    f"Mean: {np.mean(values)}"
                )

        # Entire depth image
        inspect("FULL IMAGE", depth)

        # Last YOLO bounding box center
        u, v = 327, 137

        roi = depth[
            v - 10:v + 11,
            u - 10:u + 11
        ]

        inspect("TARGET ROI", roi)

        lines.append("\n[SAMPLE PIXELS]")

        points = [
            (327, 137),
            (320, 180),
            (320, 250),
            (320, 300),
            (100, 180),
            (540, 180),
        ]

        for x, y in points:

            lines.append(
                f"Pixel ({x}, {y}): {depth[y, x]}"
            )

        result = "\n".join(lines)

        OUTPUT.write_text(
            result,
            encoding="utf-8"
        )

        np.save(
            OUTPUT.with_suffix(".npy"),
            depth
        )

        # Save depth visualization
        valid = np.isfinite(depth) & (depth > 0)

        preview = np.zeros(
            depth.shape,
            dtype=np.uint8
        )

        preview[valid] = (
            np.clip(depth[valid], 0, 10)
            / 10.0 * 255
        ).astype(np.uint8)

        colored = cv2.applyColorMap(
            preview,
            cv2.COLORMAP_JET
        )

        colored[~valid] = 0

        cv2.rectangle(
            colored,
            (u - 10, v - 10),
            (u + 10, v + 10),
            (255, 255, 255),
            1
        )

        cv2.imwrite(
            str(OUTPUT.with_suffix(".png")),
            colored
        )

        print(result)
        print(f"\nSaved: {OUTPUT}")

        self.finished = True


def main():

    rclpy.init()

    node = DepthInspection()

    try:

        while rclpy.ok() and not node.finished:

            rclpy.spin_once(
                node,
                timeout_sec=0.1
            )

    except KeyboardInterrupt:
        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
