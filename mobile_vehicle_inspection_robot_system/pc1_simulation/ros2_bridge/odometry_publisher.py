import math

from nav_msgs.msg import Odometry
from builtin_interfaces.msg import Time


def make_stamp(sim_time):

    if not math.isfinite(sim_time) or sim_time < 0:
        raise ValueError("Invalid simulation time.")

    total_ns = round(
        sim_time * 1_000_000_000
    )

    sec, nanosec = divmod(
        total_ns,
        1_000_000_000
    )

    stamp = Time()

    stamp.sec = int(sec)
    stamp.nanosec = int(nanosec)

    return stamp


class OdometryPublisher:

    def __init__(self, node):

        self.publisher = node.create_publisher(
            Odometry,
            "/odom",
            10
        )

        self.published_count = 0

    def publish(self, data):

        msg = Odometry()

        msg.header.stamp = make_stamp(
            data["stamp"]
        )

        msg.header.frame_id = data["frame_id"]

        msg.child_frame_id = (
            data["child_frame_id"]
        )

        # Planar position.

        msg.pose.pose.position.x = data["x"]
        msg.pose.pose.position.y = data["y"]
        msg.pose.pose.position.z = 0.0

        # Yaw to quaternion.

        half_yaw = data["yaw"] / 2.0

        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0

        msg.pose.pose.orientation.z = (
            math.sin(half_yaw)
        )

        msg.pose.pose.orientation.w = (
            math.cos(half_yaw)
        )

        # Body-frame velocity.

        msg.twist.twist.linear.x = data["vx"]
        msg.twist.twist.linear.y = data["vy"]
        msg.twist.twist.angular.z = data["wz"]

        # Provisional simulation covariance.
        # Not calibrated from physical sensors.

        pose_cov = [0.0] * 36

        pose_cov[0] = 0.0001
        pose_cov[7] = 0.0001
        pose_cov[14] = 1000000.0

        pose_cov[21] = 1000000.0
        pose_cov[28] = 1000000.0
        pose_cov[35] = 0.0001

        twist_cov = [0.0] * 36

        twist_cov[0] = 0.001
        twist_cov[7] = 0.001
        twist_cov[14] = 1000000.0

        twist_cov[21] = 1000000.0
        twist_cov[28] = 1000000.0
        twist_cov[35] = 0.001

        msg.pose.covariance = pose_cov
        msg.twist.covariance = twist_cov

        self.publisher.publish(msg)

        self.published_count += 1
