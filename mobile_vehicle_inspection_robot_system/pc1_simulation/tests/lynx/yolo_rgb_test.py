import time
from pathlib import Path

import cv2
import torch
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "assets" / "yolo"
    / "robot_following_yolo11s_best.pt"
)


class YoloRgbTest(Node):

    def __init__(self):

        super().__init__("yolo_rgb_test")

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(MODEL_PATH)

        self.bridge = CvBridge()

        self.device = (
            0 if torch.cuda.is_available()
            else "cpu"
        )

        self.model = YOLO(str(MODEL_PATH))

        self.latest_frame = None
        self.frame_count = 0
        self.last_log = 0.0

        self.subscription = self.create_subscription(
            Image,
            "/robot2/camera/rgb",
            self.image_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            f"Model: {MODEL_PATH}"
        )

        self.get_logger().info(
            f"Classes: {self.model.names}"
        )

        self.get_logger().info(
            f"Device: {self.device}"
        )

        self.get_logger().info(
            "Waiting for RGB image..."
        )

    def image_callback(self, msg):

        try:

            self.latest_frame = (
                self.bridge.imgmsg_to_cv2(
                    msg,
                    desired_encoding="bgr8"
                )
            )

        except Exception as e:

            self.get_logger().error(str(e))

    def process_frame(self):

        if self.latest_frame is None:
            return

        frame = self.latest_frame
        self.latest_frame = None

        start = time.monotonic()

        result = self.model.predict(
            source=frame,
            conf=0.5,
            imgsz=640,
            device=self.device,
            verbose=False
        )[0]

        elapsed = time.monotonic() - start

        annotated = result.plot()

        self.frame_count += 1

        boxes = result.boxes

        count = len(boxes) if boxes is not None else 0

        cv2.putText(
            annotated,
            f"Objects: {count} | Inference: {elapsed*1000:.1f} ms",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        cv2.imshow("Lynx YOLO RGB Test", annotated)

        now = time.monotonic()

        if now - self.last_log >= 1.0:

            self.last_log = now

            self.get_logger().info(
                f"Frame={self.frame_count} | "
                f"Objects={count} | "
                f"Inference={elapsed*1000:.1f}ms"
            )

            if boxes is not None:

                for box in boxes:

                    class_id = int(box.cls.item())
                    confidence = float(box.conf.item())

                    name = self.model.names[class_id]

                    self.get_logger().info(
                        f"Detected={name} | "
                        f"Confidence={confidence:.3f}"
                    )


def main():

    rclpy.init()

    node = None

    try:

        node = YoloRgbTest()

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
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
