"""바퀴 엔코더 부호·순서 확인: 몸체 명령별로 /joint_states 바퀴 속도를 URDF 기구학 예측과 비교."""
import os
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import JointState

sys.path.insert(0, os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc2_control/ros2_ws/src/vinsp_base"))
from vinsp_base import kiwi  # noqa: E402

W = kiwi.wheels_from_urdf(os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6/urdf/stretch4_sg4_omni.urdf"))


class P(Node):
    def __init__(self):
        super().__init__("wheel_sign_probe")
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.v = []
        self.create_subscription(JointState, "/joint_states", self.cb, 50)

    def cb(self, m):
        try:
            self.v.append([m.velocity[m.name.index(n)] for n in W["names"]])
        except ValueError:
            pass


rclpy.init()
n = P()
for cmd in ([0.15, 0, 0], [0, 0.15, 0], [0, 0, 0.4]):
    n.v = []
    t = time.time()
    while time.time() - t < 4.0:
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = (float(c) for c in cmd)
        n.pub.publish(m)
        rclpy.spin_once(n, timeout_sec=0.02)
    meas = np.median(np.array(n.v[len(n.v) // 2:]), axis=0) if n.v else None
    print("cmd", cmd, "URDF 예측", np.round(kiwi.wheels_from_body(W, cmd), 3).tolist(), "측정", None if meas is None else np.round(meas, 3).tolist(), flush=True)
    t = time.time()
    while time.time() - t < 1.5:
        n.pub.publish(Twist())
        rclpy.spin_once(n, timeout_sec=0.02)
print("순서", W["names"])
rclpy.shutdown()
