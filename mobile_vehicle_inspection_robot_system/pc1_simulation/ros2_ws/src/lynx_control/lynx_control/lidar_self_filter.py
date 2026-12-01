
import math
from copy import deepcopy

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan


class LidarSelfFilter(Node):

    def __init__(self):
        super().__init__('lidar_self_filter')

        # 자체 구조물 차폐 각도 (degree)
        self.blind_sectors = [
            (-141.0, -123.0),
            (-61.0, -53.0),
            (53.0, 61.0),
            (123.0, 141.0),
        ]

        # 원본 LiDAR 데이터 수신
        self.subscription = self.create_subscription(
            LaserScan,
            '/robot2/scan',
            self.scan_callback,
            qos_profile_sensor_data
        )

        # 필터링 데이터 발행
        self.publisher = self.create_publisher(
            LaserScan,
            '/robot2/scan_filtered',
            qos_profile_sensor_data
        )

        self.get_logger().info(
            'Lynx LiDAR Self Filter started'
        )

    def scan_callback(self, msg):

        # 원본 메시지 복사
        filtered = deepcopy(msg)

        ranges = list(msg.ranges)
        intensities = list(msg.intensities)

        # 각 측정점의 각도 계산
        for i in range(len(ranges)):

            angle_rad = (
                msg.angle_min
                + i * msg.angle_increment
            )

            angle_deg = math.degrees(angle_rad)

            # -180 ~ 180도로 정규화
            angle_deg = (
                (angle_deg + 180.0) % 360.0
            ) - 180.0

            # 자체 구조물 차폐 구간 확인
            for start, end in self.blind_sectors:

                if start <= angle_deg <= end:

                    ranges[i] = float('nan')

                    if i < len(intensities):
                        intensities[i] = 0.0

                    break

        filtered.ranges = ranges
        filtered.intensities = intensities

        # 필터링 결과 발행
        self.publisher.publish(filtered)


def main(args=None):

    rclpy.init(args=args)

    node = LidarSelfFilter()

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
