
import rclpy

from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros.static_transform_broadcaster import (
    StaticTransformBroadcaster
)


class LynxStaticTFPublisher(Node):

    def __init__(self):

        super().__init__('lynx_static_tf_publisher')

        self.broadcaster = StaticTransformBroadcaster(
            self
        )

        transforms = [

            # Base -> LiDAR
            self.create_transform(
                'robot2_base_link',
                'robot2_lidar_frame',
                (-0.00779, 0.0, 0.23795),
                (0.0, 0.0, 0.0, 1.0)
            ),

            # Base -> Camera Link
            self.create_transform(
                'robot2_base_link',
                'robot2_camera_link',
                (0.3, 0.0175, 0.185),
                (0.0, 0.0, 0.0, 1.0)
            ),

            # Camera Link -> Optical Frame
            self.create_transform(
                'robot2_camera_link',
                'robot2_camera_optical_frame',
                (0.0, 0.0, 0.0),
                (-0.5, 0.5, -0.5, 0.5)
            )
        ]

        self.broadcaster.sendTransform(transforms)

        self.get_logger().info(
            'Lynx Static TF published'
        )


    def create_transform(
        self,
        parent,
        child,
        translation,
        quaternion
    ):

        tf = TransformStamped()

        tf.header.stamp = (
            self.get_clock().now().to_msg()
        )

        tf.header.frame_id = parent
        tf.child_frame_id = child

        (
            tf.transform.translation.x,
            tf.transform.translation.y,
            tf.transform.translation.z
        ) = translation

        (
            tf.transform.rotation.x,
            tf.transform.rotation.y,
            tf.transform.rotation.z,
            tf.transform.rotation.w
        ) = quaternion

        return tf


def main(args=None):

    rclpy.init(args=args)

    node = LynxStaticTFPublisher()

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
