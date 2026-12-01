
import math
import time

import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist


class ObstacleAvoidance(Node):

    def __init__(self):
        super().__init__('obstacle_avoidance')

        # Safety parameters
        self.stop_distance = 0.5
        self.slow_distance = 0.8
        self.max_speed = 0.15
        self.scan_timeout = 0.5

        # Dry-run mode by default
        self.declare_parameter('enable_motion', False)

        self.enable_motion = (
            self.get_parameter('enable_motion')
            .get_parameter_value().bool_value
        )

        self.front_distance = math.inf
        self.scan_valid = False
        self.last_scan_time = None
        self.last_log_time = 0.0

        self.subscription = self.create_subscription(
            LaserScan,
            '/robot2/scan_filtered',
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.publisher = self.create_publisher(
            Twist,
            '/robot2/cmd_vel',
            10
        )

        self.timer = self.create_timer(
            0.05,
            self.control_callback
        )

        self.get_logger().info(
            f'Obstacle Avoidance Started | '
            f'Motion Enabled={self.enable_motion}'
        )

    def scan_callback(self, msg):

        distances = []
        invalid = 0
        points = 0

        for i, distance in enumerate(msg.ranges):

            angle = math.degrees(
                msg.angle_min
                + i * msg.angle_increment
            )

            if not -30.0 <= angle <= 30.0:
                continue

            points += 1

            if distance == -1.0 or distance == math.inf:
                continue

            if (
                math.isfinite(distance)
                and msg.range_min <= distance
                <= msg.range_max
            ):
                distances.append(distance)
            else:
                invalid += 1

        self.front_distance = (
            min(distances)
            if distances
            else math.inf
        )

        self.scan_valid = (
            points > 0 and invalid == 0
        )

        self.last_scan_time = time.monotonic()

    def control_callback(self):

        now = time.monotonic()

        velocity = 0.0

        if self.last_scan_time is None:
            state = 'WAITING_FOR_SCAN'

        elif now - self.last_scan_time > self.scan_timeout:
            state = 'SENSOR_TIMEOUT'

        elif not self.scan_valid:
            state = 'INVALID_SCAN'

        elif self.front_distance <= self.stop_distance:
            state = 'STOP'

        elif self.front_distance < self.slow_distance:

            state = 'SLOW'

            ratio = (
                self.front_distance - self.stop_distance
            ) / (
                self.slow_distance - self.stop_distance
            )

            velocity = self.max_speed * ratio

        else:
            state = 'GO'
            velocity = self.max_speed

        if self.enable_motion:

            command = Twist()
            command.linear.x = velocity
            command.angular.z = 0.0

            self.publisher.publish(command)

        if now - self.last_log_time >= 1.0:

            self.last_log_time = now

            self.get_logger().info(
                f'State={state} | '
                f'Front={self.front_distance:.3f} m | '
                f'Vx={velocity:.3f} m/s | '
                f'Motion={self.enable_motion}'
            )


def main(args=None):

    rclpy.init(args=args)
    node = ObstacleAvoidance()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        if node.enable_motion and rclpy.ok():
            node.publisher.publish(Twist())

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
