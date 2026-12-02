"""Find the Lynx basket rim in Stretch LiDAR or head-depth measurements."""

import math

import numpy as np
from scipy.ndimage import binary_dilation, label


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
        if occupied_edges < min_edges or np.any((normalized_size < 0.75) | (normalized_size > 1.25)):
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
                           max_distance=maximum + 2 * max(half), min_edges=4)
    if basket is None:
        return None
    forward, lateral = basket["center"]
    extension = math.sqrt(max(0.0, forward**2 + lateral**2 - kin["PAD_Y"]**2)) - kin["PAD_X0"]
    if abs(lateral - kin["PAD_Y"]) > 0.16 or not kin["ext_min"] + 0.02 <= extension <= kin["ext_max"] - 0.01:
        return None
    center = base @ np.r_[basket["center"], basket["rim_z"], 1.0]
    basket.update(center=center[:2], rim_z=float(center[2]))
    return basket
