
import math
import time

import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class ObstacleDetector(Node):

    def __init__(self):
        super().__init__('obstacle_detector')

        self.subscription = self.create_subscription(
            LaserScan,
            '/robot2/scan_filtered',
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.last_log_time = 0.0

        self.get_logger().info(
            'Lynx Obstacle Detector Started'
        )

    def scan_callback(self, msg):

        sectors = {
            'FRONT': [],
            'LEFT': [],
            'RIGHT': [],
            'REAR': []
        }

        invalid = dict.fromkeys(sectors, 0)
        no_return = dict.fromkeys(sectors, 0)

        for i, distance in enumerate(msg.ranges):

            angle = math.degrees(
                msg.angle_min
                + i * msg.angle_increment
            )

            angle = (angle + 180.0) % 360.0 - 180.0

            if -30.0 <= angle <= 30.0:
                sector = 'FRONT'

            elif 30.0 < angle < 90.0:
                sector = 'LEFT'

            elif -90.0 < angle < -30.0:
                sector = 'RIGHT'

            else:
                sector = 'REAR'

            if distance == -1.0 or distance == math.inf:
                no_return[sector] += 1
                continue

            if not math.isfinite(distance):
                invalid[sector] += 1
                continue

            if not (
                msg.range_min <= distance
                <= msg.range_max
            ):
                invalid[sector] += 1
                continue

            sectors[sector].append(distance)

        now = time.monotonic()

        if now - self.last_log_time < 1.0:
            return

        self.last_log_time = now

        self.get_logger().info(
            '===== OBSTACLE DISTANCE ====='
        )

        for name, values in sectors.items():

            nearest = (
                f'{min(values):.3f} m'
                if values
                else 'NO VALID HIT'
            )

            self.get_logger().info(
                f'{name:5s} | '
                f'{nearest:12s} | '
                f'Valid={len(values)} | '
                f'NoReturn={no_return[name]} | '
                f'Invalid={invalid[name]}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = ObstacleDetector()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
