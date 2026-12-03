"""Isaac Sim 5.1 <-> ROS 2 경계 (PC1). 실제 Stretch 4 드라이버가 내는 것과 같은 것만 내보낸다.

내보냄 (시뮬레이션 시간 기준 stamp, /clock 과 같은 시간)
  /clock                      rosgraph_msgs/Clock
  /joint_states               sensor_msgs/JointState  (엔코더: 바퀴·리프트·팔·손목·그리퍼. 롤러 제외 - 실물에 엔코더 없음)
  /jt128/left/points          sensor_msgs/PointCloud2 (센서 좌표, frame_id = URDF 링크 lidar_left_link, 한 바퀴 단위)
  /jt128/right/points         sensor_msgs/PointCloud2 (lidar_right_link)
받음
  /cmd_vel                    geometry_msgs/Twist (base_link 기준 vx, vy, wz) -> 옴니휠 제어기. 0.25 s 끊기면 정지(감시)

내보내지 않음: 로봇·Lynx·차의 정답 자세 (평가용 기록은 eval_truth() 로 Isaac 안에서만 꺼낸다).

사용 (setup_auto.py 다음, 같은 네임스페이스):
    exec(open('/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/ros2_bridge/ros2_io.py').read(), builtins.AUTO_NS)
    ros2_start()          # 재생 중이어야 함
    ros2_stop()
"""
import builtins as _b
import math as _m

ROS2 = _b.__dict__.setdefault("ROS2_IO", {})
ROS2_CMD_TIMEOUT = 0.25          # s (시뮬레이션 시간): 명령이 끊기면 정지 (실물 베이스 감시와 같은 역할)
ROS2_JS_PERIOD = 1.0 / 30.0      # /joint_states 주기
ROS2_LIDAR_TOPICS = {"left": ("/jt128/left/points", "lidar_left_link"),
                     "right": ("/jt128/right/points", "lidar_right_link")}


def _sim_time():
    """라이다 writer(IsaacReadSimulationTime annotator) 의 stamp 와 같은 시간: monotonic 시뮬레이션 시간.
    (SimulationManager.get_simulation_time() 은 정지 때 0 으로 돌아가서 점 구름 stamp 와 어긋났음: 12 s vs 991 s)"""
    from isaacsim.core.nodes.bindings import _isaacsim_core_nodes
    return float(_isaacsim_core_nodes.acquire_interface().get_sim_time_monotonic())


def _stamp(t):
    from builtin_interfaces.msg import Time
    s = int(t)
    return Time(sec=s, nanosec=int((t - s) * 1e9))


def ros2_stop():
    for k in ("phys_sub", "upd_sub"):
        s = ROS2.pop(k, None)
        if s is not None:
            try:
                s.unsubscribe()
            except Exception:
                pass
    for w, rp in ROS2.pop("writers", []):
        try:
            w.detach([rp])
        except Exception:
            pass
    node = ROS2.pop("node", None)
    if node is not None:
        node.destroy_node()
    ROS2["running"] = False


def ros2_start():
    """ROS 2 경계 시작. 미션(mission())과 같이 쓰지 않는다 (바퀴 명령을 서로 덮어씀)."""
    import omni.kit.app
    import omni.replicator.core as rep
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge")
    import rclpy
    from geometry_msgs.msg import Twist
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import JointState
    from omni.physx import get_physx_interface

    ros2_stop()
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("isaac_sim_io")
    ROS2["node"] = node
    pub_clock = node.create_publisher(Clock, "/clock", 10)
    pub_js = node.create_publisher(JointState, "/joint_states", 10)
    ROS2["cmd"] = None

    def _on_cmd(msg):
        ROS2["cmd"] = (msg.linear.x, msg.linear.y, msg.angular.z, _sim_time())
        ROS2["n_cmd"] = ROS2.get("n_cmd", 0) + 1
    node.create_subscription(Twist, "/cmd_vel", _on_cmd, 10)

    # 점 구름: Isaac RTX 라이다 writer (한 바퀴 버퍼, 센서 좌표)
    writers = []
    rig = AUTO["lidar_rig"]
    for side, (topic, frame) in ROS2_LIDAR_TOPICS.items():
        rp = rig.units[side].sensor.get_render_product_path()
        w = rep.writers.get("RtxLidarROS2PublishPointCloudBuffer")
        w.initialize(topicName=topic, frameId=frame, queueSize=10, nodeNamespace="")
        w.attach([rp])
        writers.append((w, rp))
    ROS2["writers"] = writers

    # 엔코더: 롤러 제외 관절
    a = art()
    names = list(a.dof_names)
    idx = [i for i, n in enumerate(names) if "roller" not in n]
    ROS2["js_names"] = [names[i] for i in idx]
    ROS2["js_idx"] = idx
    ROS2["t_js"] = -1.0
    ROS2["n_js"] = 0

    def _phys(dt):
        try:
            t = _sim_time()
            pub_clock.publish(Clock(clock=_stamp(t)))
            if t - ROS2["t_js"] >= ROS2_JS_PERIOD - 1e-6:
                ROS2["t_js"] = t
                q = a.get_joint_positions()
                v = a.get_joint_velocities()
                js = JointState()
                js.header.stamp = _stamp(t)
                js.name = ROS2["js_names"]
                js.position = [float(q[i]) for i in ROS2["js_idx"]]
                js.velocity = [float(v[i]) for i in ROS2["js_idx"]]
                pub_js.publish(js)
                ROS2["n_js"] += 1
                tr = ROS2.setdefault("truth", [])                 # 평가 전용 기록 (ROS 로 안 보냄)
                tr.append((t,) + tuple(float(v) for v in base_pose2d()))
                if len(tr) > 20000:
                    del tr[:5000]
            c = ROS2.get("cmd")
            if c is not None and t - c[3] <= ROS2_CMD_TIMEOUT:
                AUTO["cmd_out"] = holo_drive(float(c[0]), float(c[1]), float(c[2]), dt)
            else:                                               # 명령 없음/끊김 -> 바퀴 속도 0 (실물 베이스와 같음.
                AUTO["cmd_out"] = holo_drive(0.0, 0.0, 0.0, dt)  #  _hold 는 정답 자세로 버티므로 쓰지 않음)
        except Exception as e:                                  # 콜백 예외는 기록하고 멈춘다
            import traceback
            ROS2["error"] = traceback.format_exc()
            print("[ros2_io] error:", e)
            ros2_stop()

    def _upd(_e):
        try:
            rclpy.spin_once(node, timeout_sec=0.0)
        except Exception as e:
            ROS2["error"] = repr(e)

    ROS2["phys_sub"] = get_physx_interface().subscribe_physics_step_events(_phys)
    ROS2["upd_sub"] = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_upd, name="ros2_io.spin")
    ROS2["running"] = True
    ROS2["error"] = None
    print("[ros2_io] 시작: /clock /joint_states(%d 관절) %s, 받음 /cmd_vel" % (
        len(idx), " ".join(t for t, _ in ROS2_LIDAR_TOPICS.values())))


def eval_truth():
    """평가 전용 (ROS 로 내보내지 않음): base_link 정답 자세 x, y, yaw."""
    x, y, th = base_pose2d()
    return dict(t=_sim_time(), x=float(x), y=float(y), yaw=float(th))
