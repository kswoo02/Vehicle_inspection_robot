"""카메라 영상 -> 물품 마스크·위치 (Isaac Sim 5.1, setup_auto.py 가 PERC 공간에 exec).

[2026-12-01 정리, 복사본] 레거시(door_opening, 로봇1 RB-Vogui+UR10e 손목 D415 로 문·손잡이 인식) 잔재 제거:
  문·손잡이 인식(detect, geometry_from_masks, yolo_masks/door_seg), 자체 카메라(setup/capture/release), 정답 분할(item_masks_gt) 삭제.
  문은 처음부터 열려 있다. 남긴 것: 카메라 사양, 역투영, 팀 YOLO 물품 마스크, 물품 원통 위치.
카메라 사양은 카메라별로 둔다 (CAMERA_SPECS). 영상 프레임에 "cam" 이름이 있으면 그 사양으로 역투영한다.
"""
import builtins
import numpy as np

H_APERTURE = 20.955                 # mm (USD 카메라 기본 가로 조리개, 초점거리는 화각에서 계산)

# 카메라별 사양. 화각·깊이 범위 출처를 함께 적는다.
CAMERA_SPECS = {
    # Stretch 4 손목: Luxonis OAK-D SR (Stretch 4 데이터시트 Rev5 "Wrist Depth Sensing: Stereo Depth Camera (Luxonis OAK-D SR)",
    #   하드웨어 가이드 "OAK-D SR camera at the roll joint"). Luxonis 공식 사양: OV9782 DFOV/HFOV/VFOV 89.5/80/55 도,
    #   기준선 20 mm, 이상적 범위 10 cm ~ 1 m, MinZ 10 cm (800P) / 5 cm (480P). 해상도·MaxZ 는 공식 페이지에 명시 없음.
    #   640x400 = 1280x800(800P) 의 절반, 16:10 (가로 80 -> 세로 55.3 도). dmin = MinZ(800P) 10 cm.
    #   dmax: 공식 MaxZ 없음. 이상적 범위는 1 m 까지지만 둘러보기 거리(약 1.6~2 m)를 위해 기존 4.0 m 유지 [미확인: 실제 정확도]
    "wrist": dict(model="OAK-D SR", hfov_deg=80.0, W=640, H=400, dmin=0.10, dmax=4.0),
    # 머리: [미확인] 레거시 D415 값 그대로 (화각 69.4 도, 0.3~4 m). Stretch 4 데이터시트: 머리 카메라는 광각 2.3MP x2
    #   (Luxonis OAK-FFC AR0234) + 12MP (OAK-FFC IMX378), 깊이 카메라 아님. 공식 화각·해상도 확인 뒤 바꿀 것.
    "head": dict(model="(미확인, 레거시 D415 값)", hfov_deg=69.4, W=640, H=360, dmin=0.3, dmax=4.0),
}


def spec(cam=None):
    return CAMERA_SPECS[cam if cam in CAMERA_SPECS else "head"]


def focal_mm(cam=None):
    return (H_APERTURE / 2) / np.tan(np.radians(spec(cam)["hfov_deg"] / 2))


def hfov(cam=None):
    return float(np.radians(spec(cam)["hfov_deg"]))


def intrinsics(cam=None):
    sp = spec(cam)
    f = focal_mm(cam) / H_APERTURE * sp["W"]      # 픽셀 단위 초점거리
    return f, f, sp["W"] / 2.0, sp["H"] / 2.0


# 이전 이름 (머리 카메라 기준, ros2_bridge 등 기존 호출용)
W, H = CAMERA_SPECS["head"]["W"], CAMERA_SPECS["head"]["H"]
FOCAL = focal_mm("head")
MIN_DEPTH, MAX_DEPTH = CAMERA_SPECS["head"]["dmin"], CAMERA_SPECS["head"]["dmax"]

S = builtins.__dict__.setdefault("ITEM_PERCEPTION", {})


def _backproject(mask, depth, T_wc, cam=None):
    """마스크 픽셀 + 깊이 -> 월드 점. cam: 카메라 이름 (사양의 화각·깊이 범위)."""
    sp = spec(cam)
    fx, fy, cx, cy = intrinsics(cam)
    v, u = np.nonzero(mask)
    z = depth[v, u]
    ok = np.isfinite(z) & (z > sp["dmin"]) & (z < sp["dmax"])
    u, v, z = u[ok], v[ok], z[ok]
    pc = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, np.ones_like(z)], 1)
    return (T_wc @ pc.T).T[:, :3], np.stack([u, v], 1)


ITEM_CLASSES = ("water_bottle", "tissue_roll", "sunfuel", "dagger")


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
            P, _ = _backproject(m2, depth, T_wc, cam=f.get("cam"))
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
