import sys
import os
import traceback

from pathlib import Path
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

reports = []
node = None
rclpy = None

def log(message):
    print(message, flush=True)
    reports.append(str(message))

try:
    import omni.kit.app

    log("===== ROS 2 COMPATIBILITY TEST =====")
    log(f"Python: {sys.version}")
    log(f"ROS_DISTRO: {os.getenv('ROS_DISTRO')}")
    log(f"ROS_DOMAIN_ID: {os.getenv('ROS_DOMAIN_ID')}")
    log(f"RMW: {os.getenv('RMW_IMPLEMENTATION')}")

    manager = (
        omni.kit.app.get_app()
        .get_extension_manager()
    )

    manager.set_extension_enabled_immediate(
        "isaacsim.ros2.bridge",
        True
    )

    for _ in range(60):
        app.update()

    log("ROS 2 Bridge: ENABLED")

    import rclpy

    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from rosgraph_msgs.msg import Clock

    log("rclpy Import: SUCCESS")
    log(f"rclpy Path: {rclpy.__file__}")
    log("LaserScan Import: SUCCESS")
    log("Clock Import: SUCCESS")
    log("Sensor QoS Import: SUCCESS")

    rclpy.init()

    node = Node("stretch4_compatibility_test")

    publisher = node.create_publisher(
        LaserScan,
        "/stretch4/test_scan",
        qos_profile_sensor_data
    )

    clock_publisher = node.create_publisher(
        Clock,
        "/stretch4/test_clock",
        10
    )

    log("ROS 2 Node: SUCCESS")
    log("LaserScan Publisher: SUCCESS")
    log("Clock Publisher: SUCCESS")

    log("===== FINAL SUMMARY =====")
    log("Overall Result: PASS")

except Exception:

    log(traceback.format_exc())
    log("Overall Result: FAIL")

finally:

    output = (
        Path.home()
        / "stretch4_ros2_compatibility_test.txt"
    )

    output.write_text(
        chr(10).join(reports),
        encoding="utf-8"
    )

    if node is not None:
        node.destroy_node()

    if rclpy is not None and rclpy.ok():
        rclpy.shutdown()

    app.close()
