"""머리 JT128 2개 점 구름 -> base_footprint 기준 한 점 구름 (자기 몸 제거). 시뮬레이션/실물 공통.

구독  /jt128/left/points, /jt128/right/points (센서 좌표, frame_id = lidar_*_link)
발행  /jt128/points (base_footprint, 두 센서 합침)
자기 몸: base_footprint 수직축에서 body_radius 안 (마스트·머리·베이스). 팔을 뻗었을 때 팔은 아직 안 뺌.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from tf2_ros import Buffer, TransformListener


def tf_matrix(t):
    q = t.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z]
    return T


class CloudMerge(Node):
    def __init__(self):
        super().__init__("cloud_merge")
        self.declare_parameter("base_frame", "base_footprint")
        self.declare_parameter("body_radius", 0.30)
        self.base = self.get_parameter("base_frame").value
        self.r_body = float(self.get_parameter("body_radius").value)
        self.buf = Buffer()
        self.tfl = TransformListener(self.buf, self)
        self.last = {}
        self.pub = self.create_publisher(PointCloud2, "/jt128/points", 5)
        for side in ("left", "right"):
            self.create_subscription(PointCloud2, "/jt128/%s/points" % side, lambda m, s=side: self.on_cloud(s, m), 5)

    def on_cloud(self, side, msg):
        try:
            T = tf_matrix(self.buf.lookup_transform(self.base, msg.header.frame_id, Time()))   # 장착은 고정 -> 최신 정적 TF
        except Exception as e:
            self.get_logger().warn("TF 없음 %s: %s" % (msg.header.frame_id, e), throttle_duration_sec=5.0)
            return
        P = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        if len(P):
            P = P @ T[:3, :3].T + T[:3, 3]
            P = P[np.hypot(P[:, 0], P[:, 1]) > self.r_body]
        self.last[side] = (msg.header.stamp, P)
        if len(self.last) == 2 and side == "right":                  # 두 센서가 모두 들어오면 합쳐서 낸다
            Q = np.vstack([p for _, p in self.last.values()]).astype(np.float32)
            out = pc2.create_cloud_xyz32(msg.header, Q)
            out.header.frame_id = self.base
            self.pub.publish(out)


def main():
    rclpy.init()
    n = CloudMerge()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
