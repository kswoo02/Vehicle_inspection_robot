import math
import numpy as np

import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from rosgraph_msgs.msg import Clock
from builtin_interfaces.msg import Time


class LidarPublisher(Node):

    def __init__(self):

        super().__init__("stretch4_lidar_publisher")

        self.scan_publisher = self.create_publisher(
            LaserScan,
            "/scan",
            qos_profile_sensor_data
        )

        self.clock_publisher = self.create_publisher(
            Clock,
            "/clock",
            qos_profile_sensor_data
        )

        self.published_count = 0

        self.get_logger().info(
            "Stretch 4 LiDAR Publisher initialized."
        )

    @staticmethod
    def make_stamp(sim_time):

        if not math.isfinite(sim_time) or sim_time < 0:
            raise ValueError("Invalid simulation time.")

        total_ns = round(sim_time * 1_000_000_000)

        sec, nanosec = divmod(
            total_ns,
            1_000_000_000
        )

        stamp = Time()
        stamp.sec = int(sec)
        stamp.nanosec = int(nanosec)

        return stamp

    def publish_clock(self, sim_time):

        msg = Clock()
        msg.clock = self.make_stamp(sim_time)

        self.clock_publisher.publish(msg)

    def publish_scan(
        self,
        scan,
        sim_time,
        scan_time=0.1
    ):

        ranges = np.asarray(
            scan["ranges"],
            dtype=np.float32
        )

        if ranges.shape != (360,):
            raise ValueError("Invalid scan shape.")

        range_min = float(scan["range_min"])
        range_max = float(scan["range_max"])

        valid = (
            np.isfinite(ranges)
            & (ranges >= range_min)
            & (ranges <= range_max)
        )

        # Unknown directions are not free space.

        ranges = np.where(
            valid,
            ranges,
            np.nan
        )

        msg = LaserScan()

        msg.header.stamp = self.make_stamp(sim_time)
        msg.header.frame_id = scan["frame_id"]

        msg.angle_min = float(scan["angle_min"])
        msg.angle_max = float(scan["angle_max"])

        msg.angle_increment = float(
            scan["angle_increment"]
        )

        # Both sensors use snapshot measurements.

        msg.time_increment = 0.0
        msg.scan_time = float(scan_time)

        msg.range_min = range_min
        msg.range_max = range_max

        msg.ranges = ranges.tolist()
        msg.intensities = []

        self.scan_publisher.publish(msg)

        self.published_count += 1

        return self.published_count
