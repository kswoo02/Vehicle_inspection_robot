"""바퀴 엔코더 오도메트리 노드 (시뮬레이션/실물 공통).

구독  /joint_states (바퀴 관절 위치)
발행  /odom (nav_msgs/Odometry, frame odom -> base_footprint), TF odom -> base_footprint
파라미터 urdf_path (바퀴 위치·방향·반지름을 여기서 읽음)
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import TransformBroadcaster

from vinsp_base import kiwi


class WheelOdometry(Node):
    def __init__(self):
        super().__init__("wheel_odometry")
        self.declare_parameter("urdf_path", "")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_footprint")
        self.W = kiwi.wheels_from_urdf(self.get_parameter("urdf_path").value)
        self.odom_frame = self.get_parameter("odom_frame").value
        self.base_frame = self.get_parameter("base_frame").value
        self.pose = (0.0, 0.0, 0.0)
        self.prev = None
        self.tf = TransformBroadcaster(self)
        self.pub = self.create_publisher(Odometry, "/odom", 20)
        self.create_subscription(JointState, "/joint_states", self.on_js, 50)
        self.get_logger().info("바퀴 %s, 반지름 %.4f m" % (self.W["names"], self.W["radius"]))

    def on_js(self, msg):
        try:
            idx = [msg.name.index(n) for n in self.W["names"]]
        except ValueError:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        q = np.array([msg.position[i] for i in idx])
        if self.prev is None or t <= self.prev[0]:
            self.prev = (t, q)
            return
        dt = t - self.prev[0]
        dq = np.arctan2(np.sin(q - self.prev[1]), np.cos(q - self.prev[1]))   # 연속 관절 위치가 ±π 에서 감겨 나와도 (Isaac) 차이는 바르게
        d = kiwi.body_from_wheels(self.W, dq)
        self.prev = (t, q)
        self.pose = kiwi.integrate(self.pose, d)
        x, y, th = self.pose
        qz, qw = math.sin(th / 2), math.cos(th / 2)
        tf = TransformStamped()
        tf.header.stamp = msg.header.stamp
        tf.header.frame_id = self.odom_frame
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation.z, tf.transform.rotation.w = qz, qw
        self.tf.sendTransform(tf)
        o = Odometry()
        o.header = tf.header
        o.child_frame_id = self.base_frame
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = qz, qw
        o.twist.twist.linear.x, o.twist.twist.linear.y = d[0] / dt, d[1] / dt
        o.twist.twist.angular.z = d[2] / dt
        self.pub.publish(o)


def main():
    rclpy.init()
    n = WheelOdometry()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
