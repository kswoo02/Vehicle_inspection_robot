"""Publish Lynx RGB-D observations of Stretch, including while Lynx is stopped."""

import argparse
from collections import deque
import math
from pathlib import Path
import time

import numpy as np

from pc1_simulation.control.lynx_controller import TARGET


MODEL = Path(__file__).resolve().parents[2] / "shared/models/team_v1/robot_det/best.pt"
MAX_PAIR_SKEW = 0.15
MAX_FRAME_AGE = 0.75


def stamp(message):
    value = message.header.stamp
    return value.sec + value.nanosec * 1e-9


# [수정 2026-12-02] 거리는 박스 아래쪽 '바퀴 달린 몸체(베이스)' 영역에서 가장 가까운 덩어리로 잰다.
#   기존 칸(가운데 50%·높이 77~91%)은 Stretch 가 움직이며 옆을 보이거나 팔이 박스를 넓히면 뒤 배경(차·도로)이 섞여
#   퍼짐 검사에 걸려 None -> Lynx 가 depth_unavailable 로 멈췄다 (t=28~42 s, 46~48 s 실측).
#   베이스 영역(가로 10~90%, 높이 75~97%)의 유효 깊이 중 가까운 쪽 10% 값부터 +0.35 m(베이스 두께) 안의 점만 모아 중앙값.
BASE_X = (0.10, 0.90)
BASE_Y = (0.75, 0.97)
BASE_DEPTH_BAND = 0.35


def depth_in_box(box, depth):
    height, width = depth.shape
    x1, y1, x2, y2 = box
    xlo = max(0, int(x1 + BASE_X[0] * (x2 - x1)))
    xhi = min(width, int(x1 + BASE_X[1] * (x2 - x1)))
    ylo = max(0, int(y1 + BASE_Y[0] * (y2 - y1)))
    yhi = min(height, int(y1 + BASE_Y[1] * (y2 - y1)))
    if xhi <= xlo or yhi <= ylo:
        return None
    roi = depth[ylo:yhi, xlo:xhi]
    valid = roi[np.isfinite(roi) & (roi >= 0.15) & (roi <= 10.0)]
    if valid.size < 20:
        return None
    near = float(np.percentile(valid, 10))
    body = valid[(valid >= near - 0.05) & (valid <= near + BASE_DEPTH_BAND)]
    if body.size < max(15, 0.05 * roi.size):
        return None
    return float(np.median(body))


def depth_in_box_center_band(box, depth):   # [원본] 아래 함수가 원래 depth_in_box (비교용으로 이름만 바꿔 남김)
    height, width = depth.shape
    x1, y1, x2, y2 = box
    xlo = max(0, int(x1 + 0.25 * (x2 - x1)))
    xhi = min(width, int(x2 - 0.25 * (x2 - x1)))
    ylo = max(0, int(y1 + 0.77 * (y2 - y1)))
    yhi = min(height, int(y1 + 0.91 * (y2 - y1)))
    roi = depth[ylo:yhi, xlo:xhi]
    if xhi <= xlo or yhi <= ylo or roi.size < 9:
        return None
    valid = roi[np.isfinite(roi) & (roi >= 0.15) & (roi <= 10.0)]
    # [수정 2026-12-02] 멀리서는(약 4 m 이상) Stretch 몸통이 띠 폭보다 가늘어 배경(10 m 밖·무한대)이 절반 넘게 섞인다.
    #   실측: 4.7 m 에서 띠 22x24 px 중 유효 39% (값은 4.20~4.45 m 로 고름) -> 거리 None -> Lynx 가 "depth_unavailable" 로 정지.
    #   유효 점이 20 개 이상이고 띠의 15% 이상이면 받아들인다 (퍼짐 검사는 아래 그대로).
    # [원본] if valid.size < 0.5 * roi.size:
    if valid.size < max(20, 0.15 * roi.size):
        return None
    distance = float(np.median(valid))
    if np.percentile(valid, 80) - np.percentile(valid, 20) > max(0.3, 0.2 * distance):
        return None
    return distance


def target_observation(box, depth, rgb_shape, intrinsics):
    x1, _, x2, _ = box
    focal, center = intrinsics
    bearing = math.atan2(center - (x1 + x2) / 2.0, focal)
    distance = depth_in_box(box, depth) if depth is not None and depth.shape == rgb_shape[:2] else None
    return distance, bearing


def main():
    import cv2
    import rclpy
    import torch
    from cv_bridge import CvBridge, CvBridgeError
    from geometry_msgs.msg import Vector3Stamped
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--show", action="store_true", help="Show the current YOLO detections.")
    parser.add_argument("--horizontal-fov", type=float, default=70.0,
                        help="Fallback camera field of view in degrees when CameraInfo is unavailable.")
    args = parser.parse_args()
    if not 0 < args.horizontal_fov < 180:
        parser.error("--horizontal-fov must be between 0 and 180")

    class Vision(Node):
        def __init__(self):
            super().__init__("lynx_stretch_vision")
            self.model = YOLO(str(args.model))
            self.bridge = CvBridge()
            self.device = 0 if torch.cuda.is_available() else "cpu"
            self.rgb = None
            self.depth = deque(maxlen=6)
            self.info = None
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.publisher = self.create_publisher(Vector3Stamped, TARGET, qos)
            self.create_subscription(Image, "/robot2/camera/rgb", self.on_rgb, qos)
            self.create_subscription(Image, "/robot2/camera/depth", self.on_depth, qos)
            self.create_subscription(CameraInfo, "/robot2/camera/camera_info", self.on_info, qos)
            self.get_logger().info(f"Stretch YOLO model {args.model} on {self.device}")

        def on_rgb(self, message):
            self.rgb = time.monotonic(), message

        def on_depth(self, message):
            self.depth.append((time.monotonic(), message))

        def on_info(self, message):
            if message.k[0] > 0 and message.width:
                self.info = message

        def publish(self, rgb, observation, confidence=0.0):
            target = Vector3Stamped()
            target.header = rgb.header
            if observation is not None:
                distance, bearing = observation
                target.vector.x = distance if distance is not None else 0.0
                target.vector.y = bearing
                target.vector.z = confidence
            self.publisher.publish(target)

        def matched_depth(self, rgb, now):
            eligible = [(received, depth) for received, depth in self.depth
                        if depth.header.frame_id == rgb.header.frame_id
                        and now - received <= MAX_FRAME_AGE]
            if not eligible:
                return None, now
            received, depth = min(eligible, key=lambda entry: abs(stamp(entry[1]) - stamp(rgb)))
            if abs(stamp(depth) - stamp(rgb)) > MAX_PAIR_SKEW or depth.encoding not in ("16UC1", "mono16", "32FC1"):
                return None, now
            try:
                distances = self.bridge.imgmsg_to_cv2(depth, "passthrough").astype(np.float32)
            except (CvBridgeError, RuntimeError, ValueError):
                return None, now
            if depth.encoding != "32FC1":
                distances *= 0.001
            return distances, received

        def process(self):
            if self.rgb is None:
                return True
            received, rgb = self.rgb
            self.rgb = None
            now = time.monotonic()
            if now - received > MAX_FRAME_AGE:
                self.publish(rgb, None)
                return True
            try:
                image = self.bridge.imgmsg_to_cv2(rgb, "bgr8")
            except (CvBridgeError, RuntimeError, ValueError) as error:
                self.get_logger().warning(str(error))
                self.publish(rgb, None)
                return True
            distances, depth_received = self.matched_depth(rgb, now)
            width = image.shape[1]
            if self.info is None:
                intrinsics = (width / (2 * math.tan(math.radians(args.horizontal_fov) / 2)), (width - 1) / 2)
            else:
                scale = width / self.info.width
                intrinsics = (self.info.k[0] * scale, self.info.k[2] * scale)
            result = self.model.predict(image, imgsz=640, conf=0.5, device=self.device, verbose=False)[0]
            detection = None
            if result.boxes is not None:
                for x1, y1, x2, y2, confidence, label in result.boxes.data.cpu().tolist():
                    if result.names[int(label)].casefold() != "stretch":
                        continue
                    measured = target_observation((x1, y1, x2, y2), distances, image.shape, intrinsics)
                    if detection is None or confidence > detection[0]:
                        detection = confidence, measured
            finished = time.monotonic()
            if detection is not None and finished - received <= MAX_FRAME_AGE:
                confidence, (distance, bearing) = detection
                if finished - depth_received > MAX_FRAME_AGE:
                    distance = None
                self.publish(rgb, (distance, bearing), confidence)
            else:
                self.publish(rgb, None)
            if args.show:
                cv2.imshow("Lynx — Stretch YOLO", result.plot())
                return cv2.waitKey(1) & 0xff != ord("q")
            return True

    rclpy.init()
    node = None
    try:
        node = Vision()
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            for _ in range(2):
                rclpy.spin_once(node, timeout_sec=0.0)
            if not node.process():
                break
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
