"""손목 D415 카메라로 차 문과 손잡이를 인식한다 (Isaac Sim 5.1, MCP execute_script 로 exec).

입력은 카메라 영상뿐이다: RGB, 깊이(distance_to_image_plane), panoptic 분할(instance_segmentation).
문/손잡이의 USD 좌표는 쓰지 않는다. 분할은 시뮬레이터가 주는 라벨(car_door, door_handle)로,
학습한 분할 모델 출력의 대역이다. detect() 는 분할 결과만 받으므로 모델로 바꿔 끼울 수 있다.

결과 (월드 좌표, m):
  handle_center  손잡이 점군 중앙값
  door_normal    문 겉면 법선 (카메라 쪽을 향함)
  door_axis      문 가로축 (수평, 손잡이 -> 경첩 방향)
  hinge_point    추정 경첩 위치 (문 점군에서 손잡이 반대쪽 끝, 손잡이 높이)
  handle_length  손잡이 길이 (door_axis 방향)
"""
import builtins
import numpy as np
import omni.kit.app
import omni.usd
import carb
from pxr import Gf, Sdf, UsdGeom
from scipy.spatial.transform import Rotation as Rot
from omni.physx import get_physx_interface

CAM_LINK = "/rbvogui/robot_wrist_mounted_camera_color_optical_frame"
CAM_PATH = CAM_LINK + "/d415_color"
W, H = 640, 360
HFOV_DEG = 69.4                     # D415 컬러 수평 화각
H_APERTURE = 20.955                 # mm (USD 기본)
FOCAL = (H_APERTURE / 2) / np.tan(np.radians(HFOV_DEG / 2))
MIN_DEPTH, MAX_DEPTH = 0.3, 4.0     # D415 유효 범위 근사

S = builtins.__dict__.setdefault("DOOR_PERCEPTION", {})


def setup(cam_link=None):
    """cam_link: 광학 프레임 링크(z 앞, y 아래). 기본은 robot1 손목 D415."""
    import omni.replicator.core as rep
    global CAM_LINK, CAM_PATH
    if cam_link:
        CAM_LINK = cam_link
        CAM_PATH = cam_link + "/rgbd_cam"
    S["cam_link"] = CAM_LINK
    stage = omni.usd.get_context().get_stage()
    cam = UsdGeom.Camera.Define(stage, CAM_PATH)
    # ROS 광학 프레임(z 앞, y 아래) -> USD 카메라(-z 앞, y 위): x 축으로 180도
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddRotateXOp().Set(180.0)
    cam.CreateFocalLengthAttr(float(FOCAL))
    cam.CreateHorizontalApertureAttr(H_APERTURE)
    cam.CreateVerticalApertureAttr(H_APERTURE * H / W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    if "rp" in S:
        for a in S["annot"].values():
            a.detach()
        S["rp"].destroy()
    rp = rep.create.render_product(CAM_PATH, (W, H))
    annot = {
        "rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
        "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
        "inst": rep.AnnotatorRegistry.get_annotator("instance_segmentation", init_params={"colorize": False}),
    }
    for a in annot.values():
        a.attach(rp)
    S["rp"], S["annot"] = rp, annot
    return CAM_PATH


def intrinsics():
    f = FOCAL / H_APERTURE * W      # 픽셀 단위 초점거리
    return f, f, W / 2.0, H / 2.0


def camera_pose_world():
    """광학 프레임(z 앞, x 오른쪽, y 아래)의 월드 자세. 물리 엔진의 링크 자세를 쓴다."""
    t = get_physx_interface().get_rigidbody_transformation(S.get("cam_link", CAM_LINK))
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(t["rotation"]).as_matrix()
    M[:3, 3] = t["position"]
    return M


async def capture(n_updates=10):
    """시간을 진행하지 않고 렌더만 돌려 annotator 데이터를 받는다.
    Replicator 는 처음 한 번만 step_async 로 초기화한다. 이후 step_async 는 MCP step_simulation 과
    섞이면 끝나지 않는 경우가 있어(5.1 에서 확인) 앱 업데이트로 렌더한다."""
    import asyncio
    import omni.replicator.core as rep
    app = omni.kit.app.get_app()
    # 매번 정지 상태에서 시작해야 분할까지 새 프레임으로 갱신된다(5.1 에서 확인).
    if not str(rep.orchestrator.get_status()).endswith("STOPPED"):
        await asyncio.wait_for(rep.orchestrator.stop_async(), 20)
    await asyncio.wait_for(rep.orchestrator.step_async(rt_subframes=4, delta_time=0.0, pause_timeline=True), 30)
    for _ in range(n_updates):
        await app.next_update_async()
    a = S["annot"]
    rgb = np.asarray(a["rgb"].get_data())[..., :3].copy()
    depth = np.asarray(a["depth"].get_data()).astype(np.float32).copy()
    inst = a["inst"].get_data()
    ids = np.asarray(inst["data"]).copy()
    info = inst["info"]
    S["frame"] = dict(rgb=rgb, depth=depth, ids=ids, info=info, T_wc=camera_pose_world())
    return S["frame"]


def _labels_for(info):
    """instance id -> 클래스 이름 (panoptic 출력의 id->라벨 표)."""
    out = {}
    id2labels = info.get("idToSemantics", {})
    for k, v in id2labels.items():
        cls = v.get("class", "") if isinstance(v, dict) else str(v)
        out[int(k)] = cls.lower()
    return out


def _backproject(mask, depth, T_wc):
    fx, fy, cx, cy = intrinsics()
    v, u = np.nonzero(mask)
    z = depth[v, u]
    ok = np.isfinite(z) & (z > MIN_DEPTH) & (z < MAX_DEPTH)
    u, v, z = u[ok], v[ok], z[ok]
    pc = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, np.ones_like(z)], 1)
    return (T_wc @ pc.T).T[:, :3], np.stack([u, v], 1)


YOLO_PY = "/home/rokey/door_opening/.venv_yolo/bin/python"
YOLO_SCRIPT = "/home/rokey/vehicle_inspection_physx/pc1_simulation/sensors/yolo_infer.py"
YOLO_WEIGHTS = "/home/rokey/vehicle_inspection_physx/shared/models/door_seg/weights/best.pt"


def yolo_masks(frame=None, conf=0.35, tag="last"):
    """RGB 만 YOLO 에 넣어 문/손잡이 마스크를 받는다 (별도 가상환경에서 실행)."""
    import os
    import subprocess
    from PIL import Image
    f = frame or S["frame"]
    d = "/home/rokey/vehicle_inspection_physx/output/yolo_io"
    os.makedirs(d, exist_ok=True)
    img, out = f"{d}/{tag}_rgb.png", f"{d}/{tag}_pred.npz"
    Image.fromarray(f["rgb"]).save(img)
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
    env["HOME"] = os.path.expanduser("~")
    r = subprocess.run([YOLO_PY, YOLO_SCRIPT, YOLO_WEIGHTS, img, out, str(conf)],
                       capture_output=True, text=True, env=env, timeout=120)
    if r.returncode != 0:
        raise RuntimeError("YOLO 추론 실패: " + r.stderr[-800:])
    z = np.load(out)
    names = list(z["names"])
    handles = [m.astype(bool) for m, c in zip(z["masks"], z["cls"]) if names[c] == "door_handle"]
    doors = [m.astype(bool) for m, c in zip(z["masks"], z["cls"]) if names[c] == "car_door"]
    S["yolo"] = dict(handles=handles, doors=doors, conf=z["conf"], cls=z["cls"], log=r.stdout.strip())
    return handles, doors


def detect_yolo(frame=None, conf=0.35):
    """실행용 인식: RGB -> YOLO 마스크 -> 깊이로 3D. 시뮬레이터 라벨은 쓰지 않는다."""
    f = frame or S["frame"]
    handles, doors = yolo_masks(f, conf)
    out = geometry_from_masks(handles, doors, f["depth"], f["T_wc"])
    out["source"] = "yolo"
    S["det"] = out
    return out


def detect(frame=None, min_handle_px=40):
    """평가용: 시뮬레이터 정답 분할로 같은 계산을 한다(YOLO 결과와 비교할 기준)."""
    f = frame or S["frame"]
    ids = f["ids"]
    lab = _labels_for(f["info"])
    handles = [ids == i for i, c in lab.items() if "door_handle" in c]
    doors = [ids == i for i, c in lab.items() if c.split(",") == ["car_door"]]
    out = geometry_from_masks(handles, doors, f["depth"], f["T_wc"], min_handle_px)
    out["source"] = "ground_truth"
    return out


def geometry_from_masks(handle_masks, door_masks, depth, T_wc, min_handle_px=40):
    """손잡이/문 마스크 + 깊이 -> 손잡이 중심, 문 법선, 가로축, 경첩 추정."""
    cands = []
    for hm in handle_masks:
        if hm.sum() < min_handle_px:
            continue
        P, uv = _backproject(hm, depth, T_wc)
        if len(P) < min_handle_px:
            continue
        cands.append((hm, P))
    if not cands:
        return dict(ok=False, reason="손잡이 없음", n_handles=len(handle_masks), n_doors=len(door_masks))
    cam = T_wc[:3, 3]
    # 가장 가까운 손잡이를 목표로 한다
    hmask, HP = min(cands, key=lambda c: np.linalg.norm(np.median(c[1], 0) - cam))
    hc = np.median(HP, 0)
    # 손잡이를 둘러싼 문: 손잡이 마스크 둘레와 가장 많이 겹치는 문 마스크
    from scipy.ndimage import binary_dilation
    ring = binary_dilation(hmask, iterations=6) & ~hmask
    dmask, best = None, 0
    for dm in door_masks:
        n = int((dm & ring).sum())
        if n > best:
            dmask, best = dm, n
    if dmask is None:
        return dict(ok=False, reason="손잡이 주변에 문 없음")
    dmask = dmask & ~binary_dilation(hmask, iterations=2)
    DP, duv = _backproject(dmask, depth, T_wc)
    # 손잡이 근처 문 겉면으로 평면 피팅 -> 법선.
    # 창 위쪽 점(유리 너머 실내)이 섞이지 않게 손잡이보다 8 cm 위까지만 쓰고, 이상치를 버리고 다시 피팅
    near = DP[(np.linalg.norm(DP - hc, axis=1) < 0.35) & (DP[:, 2] < hc[2] + 0.08)]
    if len(near) < 50:
        return dict(ok=False, reason="문 표면 점 부족")
    for _ in range(3):
        c0 = np.median(near, 0)
        _, _, vt = np.linalg.svd(near - c0, full_matrices=False)
        n = vt[2]
        res = np.abs((near - c0) @ n)
        keep = res < max(0.01, 2.5 * np.median(res))
        if keep.all():
            break
        near = near[keep]
    if np.dot(n, cam - c0) < 0:
        n = -n
    # 문 가로축: 법선과 수직인 수평 방향
    zw = np.array([0, 0, 1.0])
    ax = np.cross(zw, n)
    ax /= np.linalg.norm(ax)
    # 손잡이 높이 아래 띠의 문 점(문 평면에서 3 cm 이내)을 가로축에 투영 -> 양 끝
    band = DP[(DP[:, 2] > hc[2] - 0.15) & (DP[:, 2] < hc[2] + 0.05) & (np.abs((DP - c0) @ n) < 0.06)]
    s = (band - hc) @ ax
    s_lo, s_hi = np.percentile(s, 1), np.percentile(s, 99)
    # 경첩은 손잡이에서 더 먼 쪽 끝
    if abs(s_lo) > abs(s_hi):      # 경첩이 -ax 쪽: 축을 뒤집어 항상 손잡이 -> 경첩 방향으로
        ax = -ax
        s_h = -s_lo
    else:
        s_h = s_hi
    hinge = hc + ax * s_h
    hinge_on_surface = hinge - n * np.dot(hinge - c0, n)
    hs = (HP - hc) @ ax
    plane_res = np.abs((near - c0) @ n)
    out = dict(ok=True, handle_mask=hmask, door_mask=dmask,
               handle_center=hc, door_normal=n, door_axis=ax, hinge_point=hinge_on_surface,
               handle_length=float(np.percentile(hs, 98) - np.percentile(hs, 2)),
               handle_px=int(hmask.sum()), door_px=int(dmask.sum()),
               plane_rms_mm=float(np.sqrt((plane_res ** 2).mean()) * 1000),
               door_width=float(s_hi - s_lo))
    return out


def summary(det):
    return {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) and v.ndim == 1 else v)
            for k, v in det.items() if k not in ("handle_mask", "door_mask")}


def save_overlay(path, det=None):
    """RGB 위에 문(파랑)/손잡이(빨강) 마스크와 손잡이 중심을 그려 저장."""
    from PIL import Image, ImageDraw
    f = S["frame"]
    det = det or S.get("det")
    img = f["rgb"].astype(np.float32)
    if det and det.get("ok"):
        dm = det["door_mask"]
        hm = det["handle_mask"]
        img[dm] = img[dm] * 0.6 + np.array([40, 90, 255]) * 0.4
        img[hm] = img[hm] * 0.3 + np.array([255, 30, 30]) * 0.7
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    if det and det.get("ok"):
        T_cw = np.linalg.inv(f["T_wc"])
        fx, fy, cx, cy = intrinsics()
        d = ImageDraw.Draw(im)
        for p, col in ((det["handle_center"], (255, 255, 0)), (det["hinge_point"], (0, 255, 0))):
            pc = T_cw @ np.array([*p, 1.0])
            if pc[2] > 0:
                u, v = fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy
                d.ellipse([u - 5, v - 5, u + 5, v + 5], outline=col, width=2)
    im.save(path)
    return path


# ---- 물품 인식 (원통형: 생수, 휴지) ----
# [수정] 팀 YOLO(grasp_seg_960) 클래스 4개 ([원본] ITEM_CLASSES = ("water_bottle", "tissue_roll"))
ITEM_CLASSES = ("water_bottle", "tissue_roll", "sunfuel", "dagger")


def item_masks_gt(frame=None):
    """평가/개발용: 시뮬레이터 정답 분할에서 물품 마스크."""
    f = frame or S["frame"]
    lab = _labels_for(f["info"])
    out = {}
    for i, c in lab.items():
        for name in ITEM_CLASSES:
            if name in c.split(","):
                out.setdefault(name, []).append(f["ids"] == i)
    return out


YOLO_ITEM_WEIGHTS = "/home/rokey/vehicle_inspection_physx/shared/models/bottle_seg/weights/best.pt"


# [수정] 팀 YOLO 분할(grasp_seg_960, 4 클래스)을 계속 떠 있는 추론 서버로 부른다 (sensors/yolo_server.py, 모델 한 번만 로드).
#        클래스별 마스크와 함께 감지 목록(클래스, 신뢰도)을 S["yolo_items_dets"] 에 남긴다.
def item_masks_yolo(frame=None, conf=0.35):
    """실행용: 손목 RGB -> 팀 YOLO 마스크 {클래스: [마스크]}."""
    from pc1_simulation.sensors.yolo_client import get_client
    f = frame or S["frame"]
    r = get_client().detect("items", f["rgb"], conf=conf, tag="items")
    res, dets = {}, []
    if r["masks"] is not None:
        for m, c, s in zip(r["masks"], r["cls_names"], r["conf"]):
            if c in ITEM_CLASSES:
                res.setdefault(c, []).append(m)
                dets.append((c, float(s), m))
    S["yolo_items_log"] = r["log"]
    S["yolo_items_dets"] = dets
    return res


# [원본]
# def item_masks_yolo(frame=None, conf=0.35):
#     """실행용: RGB -> YOLO 마스크 (생수 전용 모델)."""
#     import os
#     import subprocess
#     from PIL import Image
#     f = frame or S["frame"]
#     d = "/home/rokey/vehicle_inspection_physx/output/yolo_io"
#     os.makedirs(d, exist_ok=True)
#     img, out = f"{d}/items_rgb.png", f"{d}/items_pred.npz"
#     Image.fromarray(f["rgb"]).save(img)
#     env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
#     r = subprocess.run([YOLO_PY, YOLO_SCRIPT, YOLO_ITEM_WEIGHTS, img, out, str(conf)],
#                        capture_output=True, text=True, env=env, timeout=120)
#     if r.returncode != 0:
#         raise RuntimeError("YOLO 추론 실패: " + r.stderr[-800:])
#     z = np.load(out)
#     names = list(z["names"])
#     res = {}
#     for m, c, s in zip(z["masks"], z["cls"], z["conf"]):
#         if names[c] in ITEM_CLASSES:
#             res.setdefault(names[c], []).append(m.astype(bool))
#     S["yolo_items_log"] = r.stdout.strip()
#     return res


def item_geometry(masks, frame=None, min_px=60):
    """물품 마스크 + 깊이 -> 중심(x,y), 윗면 높이, 아랫면 높이, 반지름. 원통으로 근사."""
    f = frame or S["frame"]
    depth, T_wc = f["depth"], f["T_wc"]
    cam = T_wc[:3, 3]
    out = {}
    for name, ms in masks.items():
        best = None
        for m in ms:
            from scipy.ndimage import binary_erosion
            m2 = binary_erosion(m, iterations=2)          # 가장자리(배경과 섞인 깊이) 제외
            if m2.sum() < min_px:
                continue
            P, _ = _backproject(m2, depth, T_wc)
            if len(P) < min_px:
                continue
            med = np.median(P, 0)
            v = med - cam; v[2] = 0; v /= np.linalg.norm(v)            # 수평 시선 방향
            side = np.cross([0, 0, 1.0], v)
            w = np.percentile(P @ side, 97) - np.percentile(P @ side, 3)
            r = w / 2
            front = np.percentile(P @ v, 20)                            # 보이는 앞면
            c_xy = (P - np.outer(P @ v, v)).mean(0)                     # 시선에 수직인 성분 평균
            center = c_xy + v * (front + r)
            item = dict(center=np.array([center[0], center[1]]), z_top=float(np.percentile(P[:, 2], 98)),
                        z_bot=float(np.percentile(P[:, 2], 2)), radius=float(r), n_px=int(m2.sum()),
                        dist=float(np.linalg.norm(med - cam)))
            if best is None or item["n_px"] > best["n_px"]:
                best = item
        if best:
            out[name] = best
    S["items"] = out
    return out


def release():
    """캡처가 끝나면 렌더 결과물/annotator 를 해제한다 (긴 물리 진행 중 SDG 부담 줄이기)."""
    if "rp" in S:
        for a in S["annot"].values():
            try:
                a.detach()
            except Exception:
                pass
        try:
            S["rp"].destroy()
        except Exception:
            pass
        S.pop("rp", None)
        S.pop("annot", None)
