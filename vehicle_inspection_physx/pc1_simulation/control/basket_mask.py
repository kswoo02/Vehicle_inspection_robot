"""[2026-12-03 사용자] Lynx 자홍색 바구니를 Stretch 머리 카메라 RGB-D 로 찾는다 (OpenCV HSV 마스킹).

정답 좌표(lynx_pose) 대신 쓰는 관측값. 순수 함수만 둔다 (Isaac 없이 시험 가능).
  magenta_mask(rgb)              -> 자홍색 픽셀 bool 마스크
  basket_from_points(P, half, eye) -> dict(center, rim_z, half, axis, n) 또는 None
"""
import numpy as np

# OpenCV HSV (H 0~179). 자홍색(255,0,255) = H 150. 차·도로·좌석에 없는 색이라 넓게 잡아도 오검출이 적다.
MAGENTA = dict(h_lo=135, h_hi=165, s_min=110, v_min=60, min_px=150, min_pts=80)


def magenta_mask(rgb, cfg=MAGENTA):
    import cv2
    img = np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (cfg["h_lo"], cfg["s_min"], cfg["v_min"]), (cfg["h_hi"], 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m > 0


def basket_from_points(P, half, eye=None, cfg=MAGENTA):
    """자홍색 점(월드) -> 바구니 윗면 사각형. half = (반길이, 반폭) 사양값.
    eye: 카메라 xy. 한쪽 벽만 보여 폭이 모자라면 그만큼 카메라 반대쪽으로 중심을 민다."""
    P = np.asarray(P, float)
    if len(P) < cfg["min_pts"]:
        return None
    half = np.asarray(half, float)
    rim_z = float(np.percentile(P[:, 2], 97))
    top = P[P[:, 2] > rim_z - 0.06, :2]                 # 테두리 근처 (벽 윗부분)
    xy = top if len(top) >= cfg["min_pts"] // 2 else P[:, :2]
    c0 = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - c0).T))
    ax = V[:, int(np.argmax(w))]                         # 긴 축
    R = np.c_[ax, [-ax[1], ax[0]]]
    L = (xy - c0) @ R
    lo, hi = L.min(0), L.max(0)
    mid = (lo + hi) / 2
    ext = hi - lo
    if eye is not None:                                  # 보이는 폭이 사양보다 좁으면 카메라 반대쪽으로 보정
        e = (np.asarray(eye, float)[:2] - c0) @ R
        for k in range(2):
            short = 2 * half[k] - ext[k]
            if short > 0.02:
                mid[k] += -np.sign(e[k] - mid[k]) * short / 2
    center = c0 + R @ mid
    return dict(center=center, rim_z=rim_z, half=half, axis=ax, n=int(len(P)),
                extent=np.round(ext, 3).tolist())
