"""Find the Lynx basket rim in Stretch LiDAR or head-depth measurements."""

import math

import numpy as np
from scipy.ndimage import binary_dilation, label

# [수정 2026-12-02] 놓는 점: 테두리에서 이만큼 안쪽 (물품 반경 ~0.035 m + 여유), 팔 한계에서 이만큼 안쪽으로 조준
PLACE_MARGIN = 0.10
PLACE_EXT_SLACK = 0.01


def _rectangular_rim(points, dimensions, min_edges):
    if len(points) < 18:
        return None
    xy = points[:, :2]
    expected = np.sort(dimensions)
    best = None
    for angle in np.deg2rad(np.arange(0, 90, 5)):
        c, s = math.cos(angle), math.sin(angle)
        axes = np.array(((c, -s), (s, c)))
        local = xy @ axes
        low, high = np.percentile(local, (2, 98), axis=0)
        size = high - low
        if np.any(size <= 0):
            continue
        end = (local - low) / size
        occupied_edges = 0
        for axis in (0, 1):
            for value in (0.0, 1.0):
                samples = end[np.abs(end[:, axis] - value) < 0.14, 1 - axis]
                if len(samples) >= 3 and np.ptp(samples) >= 0.50:
                    occupied_edges += 1
        normalized_size = np.sort(size) / expected
        # [수정 2026-12-02 사용자] 크기 허용 살짝 넓힘 0.75~1.25 -> 0.70~1.30
        # [원본] if occupied_edges < min_edges or np.any((normalized_size < 0.75) | (normalized_size > 1.25)):
        if occupied_edges < min_edges or np.any((normalized_size < 0.70) | (normalized_size > 1.30)):
            continue
        # A filled surface can have four bounding edges too. Require an open center.
        if np.mean(np.all((end > 0.23) & (end < 0.77), axis=1)) > 0.22:
            continue
        score = float(np.linalg.norm(normalized_size - 1.0)) + 0.12 * (4 - occupied_edges)
        if best is None or score < best[0]:
            best = score, dict(center=((low + high) / 2) @ axes.T, rim_z=float(np.median(points[:, 2])),
                               half=size / 2, axis=axes[:, 0])
    return best


def locate_basket(points, origin, rim_height, half, *, max_distance, depth_hint=None,
                  min_edges=3, max_height_error=0.09):
    """Return a basket only when measured dimensions, edges and height agree."""
    distance = np.linalg.norm(points[:, :2] - origin, axis=1)
    keep = (distance <= max_distance) & (np.abs(points[:, 2] - rim_height) < max_height_error)
    if depth_hint is not None:
        keep &= np.abs(distance - depth_hint) < 0.85
    level = points[keep]
    if len(level) < 18:
        return None
    res = 0.055
    cells = np.floor((level[:, :2] - origin + max_distance) / res).astype(int)
    size = math.ceil(2.0 * max_distance / res) + 1
    raster = np.zeros((size, size), dtype=bool)
    raster[tuple(cells.T)] = True
    groups, _ = label(binary_dilation(raster))
    indices = groups[tuple(cells.T)]
    candidates = []
    for group in np.unique(indices):
        cluster = level[indices == group]
        if len(cluster) < 18 or np.linalg.norm(np.ptp(cluster[:, :2], axis=0)) > 2.0 * np.linalg.norm(half) + 0.24:
            continue
        # Prefer the top rim within the expected height band.
        top = float(np.percentile(cluster[:, 2], 92))
        rim = cluster[np.abs(cluster[:, 2] - top) < 0.035]
        result = _rectangular_rim(rim, 2 * np.asarray(half), min_edges)
        if result is not None:
            score, basket = result
            if depth_hint is not None:
                score += 0.5 * abs(np.linalg.norm(basket["center"] - origin) - depth_hint)
            candidates.append((score, basket))
    candidates.sort(key=lambda item: item[0])
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.15):
        return None
    return candidates[0][1]


def reachable_basket(points, base, kin, half, rim_height, held_bottom):
    local = (points - base[:3, 3]) @ base[:3, :3]
    x, y, z = local.T
    minimum = kin["PAD_X0"] + kin["ext_min"] + 0.02
    maximum = kin["PAD_X0"] + kin["ext_max"] - 0.01
    front = (x > minimum - max(half)) & (x < maximum + max(half))
    near_arm = np.abs(y - kin["PAD_Y"]) < max(half) + 0.16
    held_item = (x < kin["PAD_X0"] + 0.12) & (np.abs(y - kin["PAD_Y"]) < 0.12) & (z > held_bottom)
    basket = locate_basket(local[front & near_arm & ~held_item], np.zeros(2), rim_height, half,
                           max_distance=maximum + 2 * max(half), min_edges=4, max_height_error=0.12)
    # [수정 2026-12-02 사용자] 테두리 높이 허용 살짝 넓힘 0.09 -> 0.12 m (실측 테두리 0.66 m vs 설정 0.728 m, 7 cm 차이)
    # [원본] basket = locate_basket(..., max_distance=maximum + 2 * max(half), min_edges=4)
    if basket is None:
        return None
    forward, lateral = basket["center"]
    extension = math.sqrt(max(0.0, forward**2 + lateral**2 - kin["PAD_Y"]**2)) - kin["PAD_X0"]
    # [수정 2026-12-02 사용자 1번] 바구니 가운데가 팔 범위를 조금 벗어나도 버리지 않고, 바구니 안쪽 중 팔이 닿는 점(place)에 놓는다.
    #   실측: 도킹 후 바구니 가운데까지 뻗음 0.538 m > 허용 0.51 m -> None -> "바구니를 찾지 못함" (검출은 3/3 성공).
    #   가운데에서 Stretch 쪽(또는 바깥쪽)으로 시선 방향을 따라 옮기되, 테두리에서 PLACE_MARGIN 안쪽일 때만 허용.
    # [원본] if abs(lateral - kin["PAD_Y"]) > 0.16 or not kin["ext_min"] + 0.02 <= extension <= kin["ext_max"] - 0.01:
    # [원본]     return None
    # [수정 2026-12-02 사용자] 옆 어긋남 허용 살짝 넓힘 0.16 -> 0.20 m
    # [원본] if abs(lateral - kin["PAD_Y"]) > 0.16:
    if abs(lateral - kin["PAD_Y"]) > 0.20:
        return None
    place = basket["center"]
    low, high = kin["ext_min"] + 0.02, kin["ext_max"] - 0.01
    if not low <= extension <= high:
        aim = min(max(extension, low + PLACE_EXT_SLACK), high - PLACE_EXT_SLACK)
        radius = math.hypot(aim + kin["PAD_X0"], kin["PAD_Y"])
        place = basket["center"] * (radius / max(1e-6, float(np.linalg.norm(basket["center"]))))
        axis = np.asarray(basket["axis"], dtype=float)
        offset = place - basket["center"]
        inside = np.abs([offset @ axis, offset @ np.array((-axis[1], axis[0]))])
        if np.any(inside > np.asarray(basket["half"]) - PLACE_MARGIN):
            return None
    center = base @ np.r_[basket["center"], basket["rim_z"], 1.0]
    place_world = base @ np.r_[place, basket["rim_z"], 1.0]
    basket.update(center=center[:2], rim_z=float(center[2]), place=place_world[:2])
    return basket
