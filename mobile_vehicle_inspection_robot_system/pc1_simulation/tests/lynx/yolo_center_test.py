
import time

import cv2
import rclpy

from yolo_rgb_test import YoloRgbTest, ROOT


LOG_PATH = (
    ROOT / "tests" / "lynx"
    / "20261201_yolo_center_test.txt"
)


class YoloCenterTest(YoloRgbTest):

    def __init__(self):

        super().__init__()

        self.log_file = LOG_PATH.open(
            "a",
            encoding="utf-8",
            buffering=1
        )

        self.log_file.write(
            "\n=== YOLO CENTER TEST ===\n"
        )

    def process_frame(self):

        if self.latest_frame is None:
            return

        frame = self.latest_frame
        self.latest_frame = None

        height, width = frame.shape[:2]

        # Camera image center
        image_cx = width / 2.0
        image_cy = height / 2.0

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

        # Image center line
        cv2.line(
            annotated,
            (int(image_cx), 0),
            (int(image_cx), height - 1),
            (0, 255, 0),
            2
        )

        cv2.circle(
            annotated,
            (int(image_cx), int(image_cy)),
            5,
            (0, 255, 0),
            -1
        )

        boxes = result.boxes

        target = None
        best_confidence = -1.0

        # Select the most confident Stretch
        if boxes is not None:

            for box in boxes:

                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                if self.model.names[class_id] != "stretch":
                    continue

                if confidence > best_confidence:

                    target = box
                    best_confidence = confidence

        message = (
            f"Frame={self.frame_count} | "
            f"TARGET LOST"
        )

        if target is not None:

            x1, y1, x2, y2 = (
                target.xyxy[0].cpu().tolist()
            )

            # Bounding box center
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            # Horizontal pixel error
            error_x = cx - image_cx

            # Normalized error: -1.0 to +1.0
            normalized_error = error_x / image_cx

            # Temporary center deadband
            if abs(normalized_error) <= 0.05:
                direction = "CENTER"
            elif normalized_error < 0:
                direction = "LEFT"
            else:
                direction = "RIGHT"

            # Target center
            cv2.circle(
                annotated,
                (int(cx), int(cy)),
                6,
                (0, 0, 255),
                -1
            )

            # Horizontal error line
            cv2.line(
                annotated,
                (int(image_cx), int(cy)),
                (int(cx), int(cy)),
                (0, 255, 255),
                2
            )

            cv2.putText(
                annotated,
                f"Center: ({cx:.1f}, {cy:.1f})",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            cv2.putText(
                annotated,
                f"Error: {error_x:+.1f} px",
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            cv2.putText(
                annotated,
                f"Normalized: {normalized_error:+.3f}",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            cv2.putText(
                annotated,
                f"Direction: {direction}",
                (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            message = (
                f"Frame={self.frame_count} | "
                f"Confidence={best_confidence:.3f} | "
                f"Center=({cx:.1f}, {cy:.1f}) | "
                f"ErrorX={error_x:+.1f}px | "
                f"Normalized={normalized_error:+.3f} | "
                f"Direction={direction} | "
                f"Inference={elapsed*1000:.1f}ms"
            )

        else:

            cv2.putText(
                annotated,
                "TARGET LOST",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "Lynx YOLO Center Test",
            annotated
        )

        now = time.monotonic()

        if now - self.last_log >= 1.0:

            self.last_log = now

            self.get_logger().info(message)

            self.log_file.write(
                time.strftime("%H:%M:%S")
                + " | " + message + "\n"
            )


def main():

    rclpy.init()

    node = None

    try:

        node = YoloCenterTest()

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
