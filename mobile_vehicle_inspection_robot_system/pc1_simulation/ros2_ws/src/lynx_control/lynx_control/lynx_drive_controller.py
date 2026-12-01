
import math
import time

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState


class LynxDriveController(Node):

    def __init__(self):
        super().__init__('lynx_drive_controller')

        # 실제 측정한 로봇 제원
        self.wheel_radius = 0.144186
        self.track_width = 0.455

        # 초기 테스트용 속도 제한
        self.max_linear = 0.25
        self.max_angular = 0.5

        # 자동 정지 시간
        self.timeout = 0.5

        self.linear = 0.0
        self.angular = 0.0
        self.last_command = None

        self.joint_names = [
            'fl_wheel_joint',
            'fr_wheel_joint',
            'rl_wheel_joint',
            'rr_wheel_joint'
        ]

        self.publisher = self.create_publisher(
            JointState,
            '/robot2/wheel_commands',
            10
        )

        self.subscription = self.create_subscription(
            Twist,
            '/robot2/cmd_vel',
            self.cmd_vel_callback,
            10
        )

        # 20Hz 제어 주기
        self.timer = self.create_timer(
            0.05,
            self.control_callback
        )

        self.get_logger().info(
            'Lynx Drive Controller Started'
        )

    def cmd_vel_callback(self, msg):

        v = msg.linear.x
        w = msg.angular.z

        if not math.isfinite(v) or not math.isfinite(w):
            self.linear = 0.0
            self.angular = 0.0
            self.last_command = None
            return

        self.linear = max(
            -self.max_linear,
            min(self.max_linear, v)
        )

        self.angular = max(
            -self.max_angular,
            min(self.max_angular, w)
        )

        self.last_command = time.monotonic()

    def control_callback(self):

        if (
            self.last_command is None
            or time.monotonic() - self.last_command
            > self.timeout
        ):
            v = 0.0
            w = 0.0

        else:
            v = self.linear
            w = self.angular

        self.publish_wheels(v, w)

    def publish_wheels(self, v, w):

        left = (
            v - w * self.track_width / 2
        ) / self.wheel_radius

        right = (
            v + w * self.track_width / 2
        ) / self.wheel_radius

        msg = JointState()

        msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        msg.name = self.joint_names

        msg.velocity = [
            left,
            right,
            left,
            right
        ]

        self.publisher.publish(msg)

    def stop(self):
        self.publish_wheels(0.0, 0.0)


def main(args=None):

    rclpy.init(args=args)

    node = LynxDriveController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.stop()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
