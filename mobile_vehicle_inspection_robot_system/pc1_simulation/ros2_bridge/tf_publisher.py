import math

from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage

from .odometry_publisher import make_stamp


class TFPublisher:

    def __init__(self, node):

        self.publisher = node.create_publisher(
            TFMessage,
            "/tf",
            100
        )

        self.published_count = 0

    def publish(self, data):

        transform = TransformStamped()

        transform.header.stamp = make_stamp(
            data["stamp"]
        )

        transform.header.frame_id = (
            data["frame_id"]
        )

        transform.child_frame_id = (
            data["child_frame_id"]
        )

        transform.transform.translation.x = (
            data["x"]
        )

        transform.transform.translation.y = (
            data["y"]
        )

        transform.transform.translation.z = 0.0

        half_yaw = data["yaw"] / 2.0

        transform.transform.rotation.x = 0.0
        transform.transform.rotation.y = 0.0

        transform.transform.rotation.z = (
            math.sin(half_yaw)
        )

        transform.transform.rotation.w = (
            math.cos(half_yaw)
        )

        msg = TFMessage()

        msg.transforms = [transform]

        self.publisher.publish(msg)

        self.published_count += 1
