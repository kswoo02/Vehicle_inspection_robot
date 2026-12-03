"""녹화용 ROS 2 발행 (메인 PhysX 패키지, Isaac Sim 5.1 Kit 안 rclpy). `ros2 bag record` 로 저장한다.

사용 (setup_auto.py 다음, 같은 네임스페이스):
    exec(open('/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/ros2_bridge/ros2_record.py').read(), builtins.AUTO_NS)
    rec_start()        # 재생 중에
    rec_stop()
호스트에서:  pc1_simulation/scripts/record_bag.sh <이름>

토픽 (frame_id = world, stamp = monotonic 시뮬레이션 시간 = /clock)
  /clock, /joint_states (30 Hz), /robot/pose, /lynx/pose (10 Hz), /mission/state (2 Hz, JSON)
  /camera/head/image_raw (2 Hz), /lidar/points (2 Hz, 5 cm voxel)
  /yolo/vehicle/image, /yolo/items/image (판정할 때마다, 박스·마스크·라벨을 그린 화면)  + output/yolo_vis/*.png
  /minkowski/path (계획할 때마다)
"""
import builtins as _rb

REC = _rb.__dict__.setdefault("ROS2_REC", {})
REC_PERIOD = {"js": 1 / 30, "pose": 0.1, "state": 0.5, "head": 0.5, "lidar": 0.5}


def _rec_t():
    from isaacsim.core.nodes.bindings import _isaacsim_core_nodes
    return float(_isaacsim_core_nodes.acquire_interface().get_sim_time_monotonic())


def _rec_stamp(t):
    from builtin_interfaces.msg import Time
    s = int(t)
    return Time(sec=s, nanosec=int((t - s) * 1e9))


def _rec_img_msg(rgb, t, frame="world"):
    import numpy as np
    from sensor_msgs.msg import Image
    a = np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8)
    m = Image()
    m.header.stamp = _rec_stamp(t)
    m.header.frame_id = frame
    m.height, m.width = int(a.shape[0]), int(a.shape[1])
    m.encoding = "rgb8"
    m.step = int(a.shape[1] * 3)
    m.data = a.tobytes()
    return m


def _rec_annotate(kind, rgb, res):
    """YOLO 판정 화면: 차량 = 박스+라벨, 물품 = 마스크(위험 빨강/안전 초록)+라벨."""
    import numpy as np
    from PIL import Image as PImage, ImageDraw
    img = PImage.fromarray(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8)).convert("RGB")
    dr = ImageDraw.Draw(img)
    if kind == "vehicle":
        H, W = np.asarray(rgb).shape[:2]
        k = REC.get("veh_k", 0)
        for c, s, b in zip(res["cls_names"], res["conf"], res["boxes"]):
            x1, y1, x2, y2 = b                                          # 원본 좌표 -> 바로 세운 영상 좌표로
            col = {"sedan": (40, 120, 255), "k511a1": (40, 200, 255), "car_door": (255, 200, 0)}.get(c, (255, 255, 255))
            bb = _rec_rot_box((x1, y1, x2, y2), k, REC.get("veh_hw", (H, W)))
            dr.rectangle(bb, outline=col, width=3)
            dr.text((bb[0] + 3, max(0, bb[1] - 12)), "%s %.2f" % (c, s), fill=col)
    else:
        from pc1_simulation.navigation import item_policy as IP
        ov = np.asarray(img).copy()
        for c, s, m in res:
            col = np.array((230, 40, 40) if IP.level(c) == "danger" else (40, 200, 60))
            ov[m] = (0.5 * ov[m] + 0.5 * col).astype(np.uint8)
        img = PImage.fromarray(ov)
        dr = ImageDraw.Draw(img)
        for c, s, m in res:
            ys, xs = np.nonzero(m)
            if len(xs):
                lab = "%s %s %.2f" % (IP.label_ko(c) and c, "DANGER" if IP.level(c) == "danger" else "safe", s)
                dr.rectangle([xs.min(), ys.min(), xs.max(), ys.max()], outline=(255, 255, 255), width=1)
                dr.text((xs.min() + 2, max(0, ys.min() - 12)), lab, fill=(255, 255, 0))
    return np.asarray(img)


def _rec_rot_box(b, k, hw):
    """원본 영상 박스 -> np.rot90(원본, k) 영상 박스."""
    import numpy as np
    H, W = hw
    pts = []
    for u, v in ((b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])):
        if k == 0:
            pts.append((u, v))
        elif k == 1:
            pts.append((v, W - 1 - u))
        elif k == 2:
            pts.append((W - 1 - u, H - 1 - v))
        else:
            pts.append((H - 1 - v, u))
    P = np.array(pts, float)
    return [P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()]


def _rec_on_yolo(kind, rgb, res, k):
    """미션의 YOLO 판정 직후 호출: 판정 화면 발행 + PNG 저장."""
    import os
    from PIL import Image as PImage
    if kind == "vehicle":
        REC["veh_k"] = k or 0
        H, W = (rgb.shape[1], rgb.shape[0]) if (k or 0) % 2 else rgb.shape[:2]   # 바로 세운 영상 크기 -> 원본 크기
        REC["veh_hw"] = (H, W)
    vis = _rec_annotate(kind, rgb, res)
    t = _rec_t()
    pub = REC.get("pub", {}).get("yolo_" + kind)
    if pub is not None:
        pub.publish(_rec_img_msg(vis, t))
    d = os.path.join(V7_ROOT, "output", "yolo_vis")
    os.makedirs(d, exist_ok=True)
    REC["n_vis"] = REC.get("n_vis", 0) + 1
    PImage.fromarray(vis).save(os.path.join(d, "%03d_%s_t%.1f.png" % (REC["n_vis"], kind, AUTO.get("t", 0.0))))


def rec_stop():
    for k in ("phys_sub", "upd_sub"):
        s = REC.pop(k, None)
        if s is not None:
            try:
                s.unsubscribe()
            except Exception:
                pass
    node = REC.pop("node", None)
    if node is not None:
        node.destroy_node()
    AUTO["on_yolo"] = None
    AUTO["cam_stream"] = False
    REC["running"] = False


def rec_start():
    import json
    import math
    import numpy as np
    import omni.kit.app
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge")
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image, JointState, PointCloud2, PointField
    from std_msgs.msg import String
    from omni.physx import get_physx_interface

    rec_stop()
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("vinsp_recorder")
    REC["node"] = node
    P = REC["pub"] = dict(
        clock=node.create_publisher(Clock, "/clock", 10),
        js=node.create_publisher(JointState, "/joint_states", 10),
        pose=node.create_publisher(PoseStamped, "/robot/pose", 10),
        lynx=node.create_publisher(PoseStamped, "/lynx/pose", 10),
        state=node.create_publisher(String, "/mission/state", 10),
        head=node.create_publisher(Image, "/camera/head/image_raw", 5),
        lidar=node.create_publisher(PointCloud2, "/lidar/points", 5),
        yolo_vehicle=node.create_publisher(Image, "/yolo/vehicle/image", 5),
        yolo_items=node.create_publisher(Image, "/yolo/items/image", 5),
        path=node.create_publisher(Path, "/minkowski/path", 5),
    )
    REC["last"] = {k: -1.0 for k in REC_PERIOD}
    REC["path_id"] = None
    AUTO["on_yolo"] = _rec_on_yolo
    AUTO["cam_stream"] = True                                        # 머리 카메라 계속 렌더 (auto_sim.capture 가 끄지 않음)
    cams = AUTO.get("cams") or {}
    if "head" in cams:
        cams["head"]["rp"].hydra_texture.set_updates_enabled(True)

    def pose_msg(x, y, th, t):
        m = PoseStamped()
        m.header.stamp = _rec_stamp(t)
        m.header.frame_id = "world"
        m.pose.position.x, m.pose.position.y = float(x), float(y)
        m.pose.orientation.z, m.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        return m

    def due(k, t):
        if t - REC["last"][k] >= REC_PERIOD[k] - 1e-6:
            REC["last"][k] = t
            return True
        return False

    def _phys(dt):
        try:
            t = _rec_t()
            P["clock"].publish(Clock(clock=_rec_stamp(t)))
            if due("js", t):
                a = art()
                names = list(a.dof_names)
                idx = [i for i, n in enumerate(names) if "roller" not in n]
                q, v = a.get_joint_positions(), a.get_joint_velocities()
                js = JointState()
                js.header.stamp = _rec_stamp(t)
                js.name = [names[i] for i in idx]
                js.position = [float(q[i]) for i in idx]
                js.velocity = [float(v[i]) for i in idx]
                P["js"].publish(js)
            if due("pose", t):
                x, y, th = base_pose2d()
                P["pose"].publish(pose_msg(x, y, th, t))
                lx, ly, lth = lynx_pose()
                P["lynx"].publish(pose_msg(lx, ly, lth, t))
        except Exception as e:
            REC["error"] = repr(e)

    def _upd(_e):
        try:
            rclpy.spin_once(node, timeout_sec=0.0)
            t = _rec_t()
            if due("state", t):
                P["state"].publish(String(data=json.dumps(auto_status(), ensure_ascii=False, default=str)[:4000]))
            if due("head", t) and "head" in (AUTO.get("cams") or {}):
                a = AUTO["cams"]["head"]["annot"]["rgb"].get_data()
                if a is not None and np.asarray(a).size:
                    P["head"].publish(_rec_img_msg(np.asarray(a), t, "head_camera"))
            if due("lidar", t):
                W = AUTO["lidar_rig"].scan_world()
                if len(W):
                    _, keep = np.unique(np.floor(W / 0.05).astype(np.int64), axis=0, return_index=True)
                    Q = W[np.sort(keep)].astype(np.float32)
                    m = PointCloud2()
                    m.header.stamp = _rec_stamp(t)
                    m.header.frame_id = "world"
                    m.height, m.width = 1, int(len(Q))
                    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
                    m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 12, 12 * len(Q), True
                    m.data = Q.tobytes()
                    P["lidar"].publish(m)
            VA_ = _rb.__dict__.get("VEH_APPROACH", {})
            pw = VA_.get("path_world")
            if pw is not None and id(pw) != REC["path_id"]:
                REC["path_id"] = id(pw)
                path = Path()
                path.header.stamp = _rec_stamp(t)
                path.header.frame_id = "world"
                for p in np.asarray(pw):
                    ps = PoseStamped()
                    ps.header = path.header
                    ps.pose.position.x, ps.pose.position.y = float(p[0]), float(p[1])
                    ps.pose.orientation.w = 1.0
                    path.poses.append(ps)
                P["path"].publish(path)
        except Exception as e:
            REC["error"] = repr(e)

    REC["phys_sub"] = get_physx_interface().subscribe_physics_step_events(_phys)
    REC["upd_sub"] = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_upd, name="vinsp.rec")
    REC["running"] = True
    REC["error"] = None
    print("[rec] 녹화 토픽 발행 시작:", sorted(P))
