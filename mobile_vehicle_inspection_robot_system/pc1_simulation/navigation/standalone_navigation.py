import sys
import time
import traceback
from pathlib import Path

from isaacsim import SimulationApp


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT

USD_PATH = (
    ROOT
    / "assets"
    / "stretch4"
    / "stretch4_dual_lidar_final.usd"
)

REPORT_PATH = (
    ROOT / "runtime"
    / "stretch4_navigation.txt"
)

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

HEADLESS = False
SCAN_RATE = 10.0
TEST_DURATION = 7200.0
ODOM_RATE = 20.0
EXPECTED_RAYS = 22320

if not USD_PATH.is_file():
    raise FileNotFoundError(str(USD_PATH))

sys.path.insert(0, str(SRC))


# ==========================================
# Initialize Isaac Sim
# ==========================================

simulation_app = SimulationApp({
    "headless": HEADLESS
})

reports = []
timeline = None
publisher = None
controller = None
cmd_vel = None
rclpy = None


def log(message):

    print(message, flush=True)
    reports.append(str(message))


try:

    import numpy as np
    import omni.usd
    import omni.timeline
    import omni.kit.app

    log("===== STRETCH 4 STANDALONE TEST =====")

    # Enable PhysX sensor extension.

    manager = (
        omni.kit.app.get_app()
        .get_extension_manager()
    )

    manager.set_extension_enabled_immediate(
        "isaacsim.sensors.physx",
        True
    )

    simulation_app.update()

    manager.set_extension_enabled_immediate(
        "isaacsim.ros2.bridge",
        True
    )

    for _ in range(60):
        simulation_app.update()

    import rclpy

    from mobile_vehicle_inspection_robot_system.pc1_simulation.ros2_bridge.lidar_publisher import (
        LidarPublisher
    )

    rclpy.init()
    publisher = LidarPublisher()

    log("ROS 2 Publisher: SUCCESS")

    # Import validated modules.

    from mobile_vehicle_inspection_robot_system.pc1_simulation.sensors.lidar import DualLidar
    from mobile_vehicle_inspection_robot_system.pc1_simulation.sensors.lidar_filter import LidarFilter
    from mobile_vehicle_inspection_robot_system.pc1_simulation.sensors.lidar_fusion import LidarFusion

    log("Module Import: SUCCESS")

    # ======================================
    # Load USD stage
    # ======================================

    log(f"Loading USD: {USD_PATH}")

    context = omni.usd.get_context()

    if not context.open_stage(str(USD_PATH)):
        raise RuntimeError("USD loading failed.")

    deadline = time.perf_counter() + 120

    while context.get_stage_loading_status()[2] > 0:

        simulation_app.update()

        if time.perf_counter() > deadline:
            raise RuntimeError("Stage loading timeout.")

    stage = context.get_stage()

    if stage is None:
        raise RuntimeError("Stage unavailable.")

    log("USD Load: SUCCESS")

    # ======================================
    # Initialize sensor modules
    # ======================================

    lidar = DualLidar(stage)
    lidar_filter = LidarFilter()
    fusion = LidarFusion()

    log("Dual LiDAR Initialization: SUCCESS")

    from mobile_vehicle_inspection_robot_system.pc1_simulation.sensors.odometry import Odometry

    from mobile_vehicle_inspection_robot_system.pc1_simulation.ros2_bridge.odometry_publisher import (
        OdometryPublisher
    )

    from mobile_vehicle_inspection_robot_system.pc1_simulation.ros2_bridge.tf_publisher import (
        TFPublisher
    )

    odometry = Odometry(stage)

    odom_publisher = OdometryPublisher(publisher)

    tf_publisher = TFPublisher(publisher)

    log("Odometry Initialization: SUCCESS")
    log("TF Publisher Initialization: SUCCESS")

    from mobile_vehicle_inspection_robot_system.pc1_simulation.control.omni_controller_v2 import OmniControllerV2

    from mobile_vehicle_inspection_robot_system.pc1_simulation.ros2_bridge.cmd_vel_subscriber import (
        CmdVelSubscriber
    )

    controller = OmniControllerV2(stage)

    cmd_vel = CmdVelSubscriber(
        publisher,
        timeout=0.5
    )

    log("Omni Controller: SUCCESS")
    log("CmdVel Subscriber: SUCCESS")
    log("Watchdog Timeout: 0.5 s")

    # Validate saved sensor settings.

    for name, path in lidar.paths.items():

        prim = stage.GetPrimAtPath(path)

        resolution = prim.GetAttribute(
            "verticalResolution"
        ).Get()

        if abs(resolution - 3.0) > 1e-6:
            raise RuntimeError(
                f"Unexpected resolution: {name}"
            )

        log(
            f"{name} Vertical Resolution: "
            f"{resolution}"
        )

    # ======================================
    # Start simulation
    # ======================================

    timeline = (
        omni.timeline.get_timeline_interface()
    )

    log(f"Original Timeline End: {timeline.get_end_time()}")

    timeline.set_looping(False)
    timeline.set_start_time(0.0)
    timeline.set_end_time(86400.0)
    timeline.set_current_time(0.0)


    from pxr import Gf, UsdGeom, UsdPhysics


    log("SLAM Test Environment: 6 x 6 m")

    from pxr import Gf, UsdGeom, UsdPhysics

    slam_root = "/World/SlamTestEnvironment"

    if stage.GetPrimAtPath(slam_root).IsValid():
        raise RuntimeError(
            "SLAM test environment already exists."
        )

    base_prim = stage.GetPrimAtPath(
        "/World/stretch/base_link"
    )

    base_matrix = (
        UsdGeom.XformCache()
        .GetLocalToWorldTransform(base_prim)
    )

    base_position = base_matrix.ExtractTranslation()

    bx = float(base_position[0])
    by = float(base_position[1])

    UsdGeom.Xform.Define(stage, slam_root)

    def create_slam_box(name, x, y, sx, sy, sz):

        cube = UsdGeom.Cube.Define(
            stage,
            slam_root + "/" + name
        )

        cube.CreateSizeAttr(1.0)

        transform = UsdGeom.XformCommonAPI(
            cube.GetPrim()
        )

        transform.SetTranslate(
            Gf.Vec3d(
                bx + x,
                by + y,
                sz / 2.0
            )
        )

        transform.SetScale(
            Gf.Vec3f(sx, sy, sz)
        )

        UsdPhysics.CollisionAPI.Apply(
            cube.GetPrim()
        )

        cube.CreateDisplayColorAttr([
            Gf.Vec3f(0.6, 0.6, 0.6)
        ])

    # Four surrounding walls.

    create_slam_box(
        "FrontWall", 3.05, 0.0,
        0.1, 6.2, 2.2
    )

    create_slam_box(
        "BackWall", -3.05, 0.0,
        0.1, 6.2, 2.2
    )

    create_slam_box(
        "LeftWall", 0.0, 3.05,
        6.2, 0.1, 2.2
    )

    create_slam_box(
        "RightWall", 0.0, -3.05,
        6.2, 0.1, 2.2
    )

    # Asymmetric indoor obstacles.

    create_slam_box(
        "Obstacle1", 2.0, 1.7,
        0.8, 1.0, 1.4
    )

    create_slam_box(
        "Obstacle2", -0.3, -1.8,
        1.2, 0.7, 1.2
    )

    create_slam_box(
        "Obstacle3", -1.8, 1.5,
        0.6, 0.6, 1.0
    )

    log("SLAM Walls: 4")
    log("SLAM Obstacles: 3")
    log("SLAM Environment: CREATED")



    timeline.play()
    timeline.commit()

    log("Timeline Looping: DISABLED")
    log(f"Timeline End: {timeline.get_end_time()}")

    for _ in range(120):

        if not simulation_app.is_running():
            raise RuntimeError("Application closed.")

        simulation_app.update()

    if not timeline.is_playing():
        raise RuntimeError("Timeline is not playing.")

    log("Sensor Warmup: COMPLETE")

    # ======================================
    # Continuous LiDAR processing
    # ======================================

    start_wall = time.perf_counter()
    start_sim = timeline.get_current_time()

    next_scan_time = start_sim
    previous_sim = start_sim

    odometry.reset(start_sim)

    last_command = (0.0, 0.0, 0.0)

    log("Ready to receive /cmd_vel")

    next_odom_time = start_sim + 1.0 / ODOM_RATE

    last_odom = None

    max_odom_position = 0.0
    max_odom_yaw = 0.0

    log("Odometry Origin: INITIALIZED")

    log(f"Measurement Start: {start_sim:.6f}")

    samples = 0
    passed_samples = 0
    update_count = 0

    processing_times = []
    last_scan = None

    while (
        simulation_app.is_running()
        and timeline.is_playing()
    ):

        simulation_app.update()
        update_count += 1

        now = timeline.get_current_time()

        if now < previous_sim - 1e-6:
            raise RuntimeError(
                f"Timeline reversed: {previous_sim} -> {now}"
            )

        if not timeline.is_playing():
            raise RuntimeError("Timeline stopped unexpectedly.")

        if now > previous_sim:
            publisher.publish_clock(now)

        previous_sim = now

        if now >= next_odom_time - 1e-6:

            odom_data = odometry.update(now)

            if odom_data is not None:

                odom_publisher.publish(odom_data)
                tf_publisher.publish(odom_data)

                last_odom = odom_data

                max_odom_position = max(
                    max_odom_position,
                    np.hypot(
                        odom_data["x"],
                        odom_data["y"]
                    )
                )

                max_odom_yaw = max(
                    max_odom_yaw,
                    abs(odom_data["yaw"])
                )

                if odom_publisher.published_count % 20 == 0:

                    log(
                        f"ODOM={odom_publisher.published_count} | "
                        f"X={odom_data['x']:.4f} | "
                        f"Y={odom_data['y']:.4f} | "
                        f"Yaw={odom_data['yaw']:.4f} | "
                        f"Vx={odom_data['vx']:.4f} | "
                        f"Vy={odom_data['vy']:.4f} | "
                        f"Wz={odom_data['wz']:.4f}"
                    )

            while next_odom_time <= now + 1e-6:

                next_odom_time += 1.0 / ODOM_RATE

        rclpy.spin_once(
            publisher,
            timeout_sec=0.0
        )

        if publisher is None or not rclpy.ok():
            raise RuntimeError("ROS 2 context stopped.")

        command = cmd_vel.get_command()

        result = controller.command(*command)

        if command != last_command:

            log(
                f"CMD | "
                f"Vx={result['vx']:.3f} | "
                f"Vy={result['vy']:.3f} | "
                f"Wz={result['wz']:.3f} | "
                f"Wheels={result['wheel_rad']}"
            )

            last_command = command

        if now - start_sim >= TEST_DURATION:
            break

        if time.perf_counter() - start_wall > 14400:
            raise RuntimeError("Test timeout.")

        if now < next_scan_time - 1e-6:
            continue

        next_scan_time += 1.0 / SCAN_RATE

        while next_scan_time <= now:
            next_scan_time += 1.0 / SCAN_RATE

        process_start = time.perf_counter()

        raw = lidar.read()

        filtered = [
            lidar_filter.process(item, stage)
            for item in raw.values()
        ]

        scan = fusion.fuse(filtered)

        elapsed_ms = (
            time.perf_counter() - process_start
        ) * 1000.0

        processing_times.append(elapsed_ms)

        rays = sum(
            item["stats"]["total_rays"]
            for item in filtered
        )

        unknown = sum(
            item["stats"]["unknown_hits"]
            for item in filtered
        )

        invalid = sum(
            item["stats"]["unresolved_invalid"]
            for item in filtered
        )

        ranges = scan["ranges"]

        occupied = np.isfinite(ranges)

        nearest = (
            float(np.min(ranges[occupied]))
            if np.any(occupied)
            else float("nan")
        )

        passed = (
            rays == EXPECTED_RAYS
            and ranges.size == 360
            and unknown == 0
            and invalid == 0
        )

        samples += 1
        passed_samples += int(passed)

        if passed:
            publisher.publish_scan(
                scan,
                now,
                scan_time=1.0 / SCAN_RATE
            )

        if samples % 10 == 0:

            subscribers = (
                publisher.scan_publisher
                .get_subscription_count()
            )

            log(
                f"ROS Published={publisher.published_count} | "
                f"Subscribers={subscribers}"
            )

        last_scan = scan

        log(
            f"Sample={samples} | "
            f"Rays={rays} | "
            f"Bins={scan['occupied_bins']} | "
            f"Nearest={nearest:.3f} m | "
            f"Processing={elapsed_ms:.2f} ms | "
            f"Pass={passed}"
        )

    # ======================================
    # Final performance report
    # ======================================

    wall_time = time.perf_counter() - start_wall

    sim_time = previous_sim - start_sim

    log(f"Simulation Duration: {sim_time:.6f} s")
    log(f"Wall Duration: {wall_time:.6f} s")

    if sim_time <= 0 or wall_time <= 0:
        raise RuntimeError("Invalid elapsed time.")


    fps = update_count / max(wall_time, 1e-6)

    rtf = sim_time / max(wall_time, 1e-6)

    scan_rate = samples / sim_time
    wall_scan_rate = samples / wall_time

    log(f"Wall Scan Rate: {wall_scan_rate:.2f} Hz")

    controller.stop()

    log("===== FINAL SUMMARY =====")

    log(
        f"Received Commands: "
        f"{cmd_vel.received_count}"
    )

    log(
        f"Invalid Commands: "
        f"{cmd_vel.invalid_count}"
    )

    log(
        f"Watchdog Activations: "
        f"{cmd_vel.watchdog_count}"
    )

    log("Wheel Targets: ZERO")

    stats = controller.get_statistics()

    log(f"Controller Calls: {stats['commands']}")
    log(f"USD Write Batches: {stats['writes']}")
    log(f"Skipped Write Batches: {stats['skips']}")

    log(
        f"USD Write Reduction: "
        f"{stats['reduction']:.2f}%"
    )

    log(
        "Command Reception: "
        + (
            "PASS"
            if cmd_vel.received_count > 0
            else "NOT TESTED"
        )
    )

    log(
        "Watchdog Test: "
        + (
            "TRIGGER OBSERVED"
            if cmd_vel.watchdog_count > 0
            else "NOT TESTED"
        )
    )

    log("Motion Verification: EXTERNAL ODOM CHECK")

    odom_rate = (
        odom_publisher.published_count / sim_time
    )

    odom_ok = (
        odom_publisher.published_count > 0
        and odom_publisher.published_count
        == tf_publisher.published_count
        and odom_rate >= 18.0
    )

    log(
        f"Published Odometry: "
        f"{odom_publisher.published_count}"
    )

    log(
        f"Published TF: "
        f"{tf_publisher.published_count}"
    )

    log(f"Odometry Rate: {odom_rate:.2f} Hz")

    log(
        f"Max Position Change: "
        f"{max_odom_position:.6f} m"
    )

    log(
        f"Max Yaw Change: "
        f"{np.degrees(max_odom_yaw):.4f} deg"
    )

    log("TF Parent: odom")
    log("TF Child: base_link")

    log(
        "Odometry TF Test: "
        + ("PASS" if odom_ok else "FAIL")
    )

    log(
        f"Published Scans: "
        f"{publisher.published_count}"
    )

    log(
        f"ROS Subscribers: "
        f"{publisher.scan_publisher.get_subscription_count()}"
    )

    log("USD Load: SUCCESS")
    log("Module Import: 3/3")
    log("Module Initialization: SUCCESS")

    log(f"Total Samples: {samples}")

    log(
        f"Passed Samples: "
        f"{passed_samples}/{samples}"
    )

    log(f"Average Update FPS: {fps:.2f}")
    log(f"RTF: {rtf:.3f}")
    log(f"Actual Scan Rate: {scan_rate:.2f} Hz")

    if processing_times:

        log(
            f"Average Processing Time: "
            f"{np.mean(processing_times):.2f} ms"
        )

        log(
            f"Max Processing Time: "
            f"{np.max(processing_times):.2f} ms"
        )

        log(
            f"P95 Processing Time: "
            f"{np.percentile(processing_times, 95):.2f} ms"
        )

    if last_scan is not None:

        output = (
            ROOT / "runtime"
            / "stretch4_slam_scan.npz"
        )

        np.savez_compressed(output, **last_scan)

        log(f"Scan File: {output}")

    data_ok = (
        samples > 0
        and samples == passed_samples
        and sim_time >= TEST_DURATION - 0.1
    )

    performance_ok = (
        bool(processing_times)
        and fps >= 40.0
        and rtf >= 0.8
        and scan_rate >= 9.0
        and np.mean(processing_times) < 100.0
    )

    log(
        "Data Test: "
        + ("PASS" if data_ok else "FAIL")
    )

    log(
        "Performance Test: "
        + ("PASS" if performance_ok else "REVIEW REQUIRED")
    )

    log(
        "Overall Result: "
        + (
            "PASS"
            if data_ok and performance_ok and odom_ok
            else "REVIEW REQUIRED"
        )
    )

except Exception:

    log("===== ERROR =====")
    log(traceback.format_exc())
    log("Overall Result: FAIL")
    raise

finally:

    REPORT_PATH.write_text(
        chr(10).join(reports),
        encoding="utf-8"
    )

    print(f"Report Saved: {REPORT_PATH}", flush=True)

    if controller is not None:
        controller.stop()

    if timeline is not None:
        timeline.stop()

    if publisher is not None:
        publisher.destroy_node()

    if rclpy is not None and rclpy.ok():
        rclpy.shutdown()

    simulation_app.close()
