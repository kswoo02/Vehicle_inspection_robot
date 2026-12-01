
import time
from collections import deque

import cv2
import numpy as np
import rclpy

from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data

from yolo_rgb_test import YoloRgbTest, ROOT


LOG_PATH = (
    ROOT / "tests" / "lynx"
    / "20261201_yolo_depth_test_v2.txt"
)

MAX_TIME_DIFF = 0.05
ROI_X_START = 0.20
ROI_X_END = 0.80

ROI_Y_START = 0.82
ROI_Y_END = 0.93
MIN_DEPTH = 0.1
MAX_DEPTH = 10.0
MIN_VALID_RATIO = 0.5


def stamp_sec(msg):
    return (
        msg.header.stamp.sec
        + msg.header.stamp.nanosec * 1e-9
    )


class YoloDepthTest(YoloRgbTest):

    def __init__(self):

        super().__init__()

        self.rgb_stamp = None
        self.rgb_frame_id = None
        self.depth_buffer = deque(maxlen=10)

        self.depth_subscription = self.create_subscription(
            Image,
            "/robot2/camera/depth",
            self.depth_callback,
            qos_profile_sensor_data
        )

        self.log_file = LOG_PATH.open(
            "a",
            encoding="utf-8",
            buffering=1
        )

        self.log_file.write(
            "\n=== YOLO RGB-D TEST ===\n"
        )

    def image_callback(self, msg):

        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8"
            )

            self.rgb_stamp = stamp_sec(msg)
            self.rgb_frame_id = msg.header.frame_id

        except Exception as e:
            self.get_logger().error(str(e))

    def depth_callback(self, msg):

        try:

            if msg.encoding != "32FC1":
                self.get_logger().error(
                    f"Unexpected encoding: {msg.encoding}"
                )
                return

            depth = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="passthrough"
            )

            self.depth_buffer.append(
                (
                    stamp_sec(msg),
                    msg.header.frame_id,
                    depth
                )
            )

        except Exception as e:
            self.get_logger().error(str(e))

    def process_frame(self):

        if self.latest_frame is None:
            return

        if not self.depth_buffer:
            return

        frame = self.latest_frame
        rgb_stamp = self.rgb_stamp

        # Find the closest depth timestamp
        depth_stamp, depth_frame_id, depth = min(
            self.depth_buffer,
            key=lambda item: abs(item[0] - rgb_stamp)
        )

        time_diff = abs(depth_stamp - rgb_stamp)

        if time_diff > MAX_TIME_DIFF:
            return

        self.latest_frame = None

        height, width = frame.shape[:2]

        if depth.shape != (height, width):
            self.get_logger().error(
                "RGB and Depth dimensions differ"
            )
            return

        if depth_frame_id != self.rgb_frame_id:
            self.get_logger().error(
                "RGB and Depth frame IDs differ"
            )
            return

        result = self.model.predict(
            source=frame,
            conf=0.5,
            imgsz=640,
            device=self.device,
            verbose=False
        )[0]

        annotated = result.plot()

        self.frame_count += 1

        image_cx = width / 2.0

        cv2.line(
            annotated,
            (int(image_cx), 0),
            (int(image_cx), height - 1),
            (0, 255, 0),
            2
        )

        candidates = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls.item())

                if self.model.names[class_id] == "stretch":
                    candidates.append(box)

        message = "TARGET LOST"

        if candidates:

            target = max(
                candidates,
                key=lambda box: float(box.conf.item())
            )

            confidence = float(target.conf.item())

            x1, y1, x2, y2 = (
                target.xyxy[0].cpu().tolist()
            )

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            error_x = cx - image_cx
            normalized = error_x / image_cx

            u = int(cx)
            v = int(cy)

            # Limit ROI to the bounding box
            # and image boundaries
            # Dynamic bottom ROI
            box_width = x2 - x1
            box_height = y2 - y1

            left = max(
                0,
                int(x1 + box_width * ROI_X_START)
            )

            right = min(
                width,
                int(x1 + box_width * ROI_X_END)
            )

            top = max(
                0,
                int(y1 + box_height * ROI_Y_START)
            )

            bottom = min(
                height,
                int(y1 + box_height * ROI_Y_END)
            )

            roi = depth[top:bottom, left:right]

            # Remove invalid depth values
            valid_mask = (
                np.isfinite(roi)
                & (roi >= MIN_DEPTH)
                & (roi <= MAX_DEPTH)
            )

            valid_depth = roi[valid_mask]

            valid_ratio = (
                valid_depth.size / roi.size
                if roi.size > 0 else 0.0
            )

            distance = None

            if (
                valid_depth.size > 0
                and valid_ratio >= MIN_VALID_RATIO
            ):
                distance = float(
                    np.median(valid_depth)
                )

            cv2.circle(
                annotated,
                (u, v),
                5,
                (0, 0, 255),
                -1
            )

            if right > left and bottom > top:

                cv2.rectangle(
                    annotated,
                    (left, top),
                    (right - 1, bottom - 1),
                    (0, 255, 255),
                    2
                )

            if distance is not None:

                distance_text = f"{distance:.3f} m"

            else:

                distance_text = "INVALID"

            message = (
                f"Confidence={confidence:.3f} | "
                f"Center=({cx:.1f}, {cy:.1f}) | "
                f"ErrorX={error_x:+.1f}px | "
                f"Normalized={normalized:+.3f} | "
                f"Depth={distance_text} | "
                f"Valid={valid_ratio*100:.1f}% | "
                f"Sync={time_diff*1000:.1f}ms"
            )

            labels = [
                f"Depth: {distance_text}",
                f"ErrorX: {error_x:+.1f} px",
                f"Normalized: {normalized:+.3f}",
                f"Valid Depth: {valid_ratio*100:.1f}%",
                f"Sync: {time_diff*1000:.1f} ms"
            ]

            for i, label in enumerate(labels):

                cv2.putText(
                    annotated,
                    label,
                    (10, 25 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    1
                )

        else:

            cv2.putText(
                annotated,
                "TARGET LOST",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "Lynx YOLO RGB-D Test",
            annotated
        )

        now = time.monotonic()

        if now - self.last_log >= 1.0:

            self.last_log = now

            line = (
                f"Frame={self.frame_count} | "
                + message
            )

            self.get_logger().info(line)

            self.log_file.write(
                time.strftime("%H:%M:%S")
                + " | " + line + "\n"
            )


def main():

    rclpy.init()
    node = None

    try:

        node = YoloDepthTest()

        while rclpy.ok():

            rclpy.spin_once(
                node,
                timeout_sec=0.02
            )

            node.process_frame()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass

    finally:

        cv2.destroyAllWindows()

        if node is not None:
            node.log_file.close()
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
