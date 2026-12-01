
import time
import math
from collections import deque

import cv2
import numpy as np
import rclpy

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data

from yolo_rgb_test import YoloRgbTest, ROOT


# =========================================================
# Configuration
# =========================================================

LOG_PATH = (
    ROOT / "tests" / "lynx"
    / "20261201_yolo_follow_test_v5.txt"
)

MAX_TIME_DIFF = 0.05

MIN_DEPTH = 0.1
MAX_DEPTH = 10.0
MIN_VALID_RATIO = 0.5

# Dynamic bottom ROI
ROI_X_START = 0.20
ROI_X_END = 0.80

ROI_Y_START = 0.82
ROI_Y_END = 0.93

# Display colors (BGR)
COLOR_WHITE = (245, 245, 245)
COLOR_GREEN = (160, 240, 160)
COLOR_RED = (80, 80, 255)
COLOR_CYAN = (255, 220, 0)
COLOR_CENTER = (0, 200, 0)
COLOR_PANEL = (20, 20, 20)


# =========================================================
# Timestamp conversion
# =========================================================

# Follow controller: publish candidate commands only.
RAW_TOPIC = "/robot2/follow/cmd_vel_raw"
TARGET_DEPTH = 1.5
DEPTH_TOLERANCE = 0.1
MAX_LINEAR = 0.15
MAX_ANGULAR = 0.3
KP_LINEAR = 0.2
KP_ANGULAR = 0.5
ANGLE_DEADBAND = 0.05
SENSOR_TIMEOUT = 0.5


def compute_follow(distance, error, confidence):
    if distance is None or not all(math.isfinite(x) for x in (distance, error, confidence)):
        return 0.0, 0.0, "INVALID"
    if not MIN_DEPTH <= distance <= MAX_DEPTH or not -1.0 <= error <= 1.0 or not 0.5 <= confidence <= 1.0:
        return 0.0, 0.0, "INVALID"
    if distance <= TARGET_DEPTH - DEPTH_TOLERANCE:
        return 0.0, 0.0, "TOO_CLOSE"
    w = 0.0 if abs(error) <= ANGLE_DEADBAND else max(-MAX_ANGULAR, min(MAX_ANGULAR, -KP_ANGULAR * error))
    if abs(error) > ANGLE_DEADBAND:
        return 0.0, w, "ALIGN"
    if distance <= TARGET_DEPTH + DEPTH_TOLERANCE:
        return 0.0, 0.0, "HOLD"
    v = min(MAX_LINEAR, KP_LINEAR * (distance - TARGET_DEPTH - DEPTH_TOLERANCE))
    return v, 0.0, "FOLLOW"


def stamp_sec(msg):

    return (
        msg.header.stamp.sec
        + msg.header.stamp.nanosec * 1e-9
    )


# =========================================================
# YOLO RGB-D Test Node
# =========================================================

class YoloDepthTest(YoloRgbTest):

    def __init__(self):

        super().__init__()

        self.raw_publisher = self.create_publisher(Twist, RAW_TOPIC, 10)
        self.rgb_received_at = None
        self.last_status_log = 0.0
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
            "\n=== YOLO RGB-D FOLLOW TEST V5 - RAW COMMAND TEST ===\n"
        )

        self.get_logger().info(
            "YOLO Follow V5 started - RAW COMMAND TEST"
        )

        self.get_logger().info(
            f"Log file: {LOG_PATH}"
        )

    # =====================================================
    # RGB callback
    # =====================================================

    def image_callback(self, msg):

        try:

            self.latest_frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8"
            )

            self.rgb_stamp = stamp_sec(msg)
            self.rgb_received_at = time.monotonic()

            self.rgb_frame_id = msg.header.frame_id

        except Exception as e:
            self.latest_frame = None
            self.rgb_received_at = None
            self.report_stop("RGB_CONVERSION_ERROR")
            self.get_logger().error(str(e))

    # =====================================================
    # Depth callback
    # =====================================================

    def depth_callback(self, msg):

        try:

            if msg.encoding != "32FC1":

                self.get_logger().error(
                    f"Unexpected encoding: {msg.encoding}"
                )

                self.depth_buffer.clear()
                self.report_stop("DEPTH_ENCODING_ERROR")
                return

            depth = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="passthrough"
            )

            self.depth_buffer.append(
                (
                    stamp_sec(msg),
                    msg.header.frame_id,
                    depth,
                    time.monotonic()
                )
            )

        except Exception as e:
            self.depth_buffer.clear()
            self.report_stop("DEPTH_CONVERSION_ERROR")
            self.get_logger().error(str(e))

    # =====================================================
    # Information panel
    # =====================================================

    def draw_panel(
        self,
        image,
        labels,
        distance_valid=True
    ):

        overlay = image.copy()

        panel_width = 360
        panel_height = 15 + len(labels) * 25

        cv2.rectangle(
            overlay,
            (5, 5),
            (panel_width, panel_height),
            COLOR_PANEL,
            -1
        )

        image = cv2.addWeighted(
            overlay,
            0.85,
            image,
            0.15,
            0
        )

        for i, label in enumerate(labels):

            color = COLOR_WHITE

            if i == 0:

                color = (
                    COLOR_GREEN
                    if distance_valid
                    else COLOR_RED
                )

            cv2.putText(
                image,
                label,
                (15, 27 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA
            )

        return image

    # =====================================================
    # Frame processing
    # =====================================================

    def publish_raw(self, linear=0.0, angular=0.0):
        msg = Twist()
        msg.linear.x = float(linear)
        msg.angular.z = float(angular)
        self.raw_publisher.publish(msg)

    def report_stop(self, reason):
        # Publish immediately, independently of the log throttle.
        self.publish_raw()
        now = time.monotonic()
        if now - self.last_status_log >= 1.0:
            self.last_status_log = now
            line = f"State={reason} | Linear=0.000 | Angular=0.000 | RawOnly=True"
            self.get_logger().info(line)
            self.log_file.write(time.strftime("%H:%M:%S") + " | " + line + "\n")
            # Replace old display so stale motion is not shown.
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.imshow("Lynx YOLO Follow V5 - RAW COMMAND TEST", self.draw_panel(
                blank, [reason, "Linear: 0.000 m/s", "Angular: 0.000 rad/s", "RAW CMD - NOT CONNECTED"], False))

    def process_frame(self):

        if self.rgb_received_at is None or time.monotonic() - self.rgb_received_at > SENSOR_TIMEOUT:
            self.report_stop("RGB_TIMEOUT")
            return
        if self.latest_frame is None:
            return

        if not self.depth_buffer:
            self.report_stop("WAITING_DEPTH")
            return

        frame = self.latest_frame
        rgb_stamp = self.rgb_stamp

        # Find the closest depth timestamp
        depth_stamp, depth_frame_id, depth, depth_received_at = min(
            self.depth_buffer,
            key=lambda item: abs(
                item[0] - rgb_stamp
            )
        )

        time_diff = abs(
            depth_stamp - rgb_stamp
        )

        if time_diff > MAX_TIME_DIFF or time.monotonic() - depth_received_at > SENSOR_TIMEOUT:
            self.report_stop("DEPTH_SYNC_OR_TIMEOUT")
            return

        self.latest_frame = None

        height, width = frame.shape[:2]

        # Check RGB-D dimensions
        if depth.shape != (height, width):

            self.get_logger().error(
                "RGB and Depth dimensions differ"
            )
            self.report_stop("DIMENSION_MISMATCH")
            return

        # Check camera frame IDs
        if depth_frame_id != self.rgb_frame_id:

            self.get_logger().error(
                "RGB and Depth frame IDs differ"
            )
            self.report_stop("FRAME_MISMATCH")
            return

        # =================================================
        # YOLO inference
        # =================================================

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

        # Camera center line
        cv2.line(
            annotated,
            (int(image_cx), 0),
            (int(image_cx), height - 1),
            COLOR_CENTER,
            2
        )

        # =================================================
        # Select Stretch 4 target
        # =================================================

        candidates = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(
                    box.cls.item()
                )

                if self.model.names[class_id] == "stretch":

                    candidates.append(box)

        message = "State=TARGET_LOST | Linear=0.000 | Angular=0.000 | RawOnly=True"

        if candidates:

            target = max(
                candidates,
                key=lambda box: float(
                    box.conf.item()
                )
            )

            confidence = float(
                target.conf.item()
            )

            x1, y1, x2, y2 = (
                target.xyxy[0].cpu().tolist()
            )

            # =============================================
            # Bounding Box center
            # =============================================

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            error_x = cx - image_cx

            normalized = error_x / image_cx

            u = int(cx)
            v = int(cy)

            # =============================================
            # Dynamic bottom ROI
            # =============================================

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

            roi = depth[
                top:bottom,
                left:right
            ]

            # =============================================
            # Remove invalid depth values
            # =============================================

            valid_mask = (
                np.isfinite(roi)
                & (roi >= MIN_DEPTH)
                & (roi <= MAX_DEPTH)
            )

            valid_depth = roi[valid_mask]

            valid_ratio = (
                valid_depth.size / roi.size
                if roi.size > 0
                else 0.0
            )

            distance = None

            if (
                valid_depth.size > 0
                and valid_ratio >= MIN_VALID_RATIO
            ):

                distance = float(
                    np.median(valid_depth)
                )

            # =============================================
            # Draw target center
            # =============================================

            cv2.circle(
                annotated,
                (u, v),
                5,
                COLOR_RED,
                -1,
                cv2.LINE_AA
            )

            # =============================================
            # Draw depth ROI
            # =============================================

            if right > left and bottom > top:

                cv2.rectangle(
                    annotated,
                    (left, top),
                    (right - 1, bottom - 1),
                    COLOR_CYAN,
                    2
                )

            # =============================================
            # Format measurement results
            # =============================================

            if distance is not None:

                distance_text = (
                    f"{distance:.3f} m"
                )

            else:

                distance_text = "INVALID"

            linear, angular, state = compute_follow(distance, normalized, confidence)
            if time.monotonic() - min(self.rgb_received_at, depth_received_at) > SENSOR_TIMEOUT:
                linear, angular, state = 0.0, 0.0, "STALE_RESULT"

            self.publish_raw(linear, angular)

            message = (
                f"Confidence={confidence:.3f} | "
                f"Center=({cx:.1f}, {cy:.1f}) | "
                f"ErrorX={error_x:+.1f}px | "
                f"Normalized={normalized:+.3f} | "
                f"Depth={distance_text} | "
                f"Valid={valid_ratio * 100:.1f}% | "
                f"Sync={time_diff * 1000:.1f}ms | "
                f"State={state} | Linear={linear:.3f} | Angular={angular:.3f} | RawOnly=True"
            )

            # =============================================
            # Display information panel
            # =============================================

            labels = [
                f"Depth: {distance_text}",
                f"ErrorX: {error_x:+.1f} px",
                f"Normalized: {normalized:+.3f}",
                f"Valid Depth: {valid_ratio * 100:.1f}%",
                f"Sync: {time_diff * 1000:.1f} ms",
                f"Confidence: {confidence * 100:.1f}%",
                f"State: {state}",
                f"Linear: {linear:.3f} m/s",
                f"Angular: {angular:.3f} rad/s",
                "RAW CMD - NOT CONNECTED"
            ]

            annotated = self.draw_panel(
                annotated,
                labels,
                distance_valid=(distance is not None)
            )

        else:

            # =============================================
            # Target lost
            # =============================================

            self.publish_raw()
            annotated = self.draw_panel(
                annotated,
                ["TARGET LOST", "Linear: 0.000 m/s", "Angular: 0.000 rad/s", "RAW CMD - NOT CONNECTED"],
                distance_valid=False
            )

        # =================================================
        # Display result
        # =================================================

        cv2.imshow(
            "Lynx YOLO Follow V5 - RAW COMMAND TEST",
            annotated
        )

        # =================================================
        # Save log every second
        # =================================================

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
                + " | "
                + line
                + "\n"
            )


# =========================================================
# Main
# =========================================================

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

            if rclpy.ok():
                node.publish_raw()

            node.log_file.close()

            node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
