"""ROS 2 경계 + 바퀴 오도메트리 시험 (PC2 쪽에서 실행, ROS 2 Jazzy).

    env -u LD_LIBRARY_PATH bash -c 'source /opt/ros/jazzy/setup.bash && source /home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/pc2_control/ros2_ws/install/setup.bash \
        && python3 /home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/pc1_simulation/tests/ros2/odom_drift_test.py'

/cmd_vel 로 정해진 동작(앞으로 1 m, 왼쪽 0.5 m, 180도 회전, 앞으로 1 m)을 보내고 /odom 을 기록해 output/odom_test.json 에 저장.
정답 비교는 Isaac 안의 평가 기록(ROS2_IO["truth"])과 시각(stamp)으로 맞춰서 한다 (compare 는 MCP 로).
"""
import json
import math
import os
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

PLAN = [  # (vx, vy, wz, 시뮬레이션 시간 s)
    (0.20, 0.0, 0.0, 5.0),
    (0.0, 0.0, 0.0, 1.0),
    (0.0, 0.20, 0.0, 2.5),
    (0.0, 0.0, 0.0, 1.0),
    (0.0, 0.0, 0.40, math.pi / 0.40),
    (0.0, 0.0, 0.0, 1.0),
    (0.20, 0.0, 0.0, 5.0),
    (0.0, 0.0, 0.0, 2.0),
]


class T(Node):
    def __init__(self):
        super().__init__("odom_drift_test")
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.odom = []
        self.mapp = []                                            # slam 보정 자세 map -> base_footprint
        self.t = None
        self.buf = Buffer()
        self.tfl = TransformListener(self.buf, self)
        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(Clock, "/clock", self.on_clock, 10)

    def on_clock(self, m):
        self.t = m.clock.sec + m.clock.nanosec * 1e-9

    def on_odom(self, m):
        q = m.pose.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.odom.append((t, m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w)))
        try:
            tf = self.buf.lookup_transform("map", "base_footprint", Time())
            r = tf.transform.rotation
            tt = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
            self.mapp.append((tt, tf.transform.translation.x, tf.transform.translation.y, 2 * math.atan2(r.z, r.w)))
        except Exception:
            pass


def main():
    rclpy.init()
    n = T()
    t_wall = time.time()
    while n.t is None or not n.odom:
        rclpy.spin_once(n, timeout_sec=0.1)
        if time.time() - t_wall > 30:
            raise SystemExit("/clock 또는 /odom 이 오지 않음")
    t0 = n.t
    marks = []
    for vx, vy, wz, dur in PLAN:
        ts = n.t
        marks.append((ts, vx, vy, wz))
        while n.t - ts < dur:
            msg = Twist()
            msg.linear.x, msg.linear.y, msg.angular.z = vx, vy, wz
            n.pub.publish(msg)
            rclpy.spin_once(n, timeout_sec=0.02)
    out = dict(t0=t0, t1=n.t, marks=marks, odom=[o for o in n.odom if o[0] >= t0 - 0.5],
               mapp=[o for o in n.mapp if o[0] >= t0 - 0.5])
    path = os.path.expanduser("/home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/output/odom_test.json")
    json.dump(out, open(path, "w"))
    print("saved", path, "odom n", len(out["odom"]), "sim", round(n.t - t0, 1), "s", "last", [round(v, 3) for v in n.odom[-1]])
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
