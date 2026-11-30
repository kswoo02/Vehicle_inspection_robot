"""Recover position on the original Isaac v6 RGB-D frame."""
from math import ceil, floor

import numpy as np

GRASP_CLASSES = {"water_bottle", "tissue_roll"}


def box_region(box, shape, fraction):
    h, w = shape
    x, y, bw, bh = box
    x0 = min(w, max(0, floor(x - bw * fraction / 2)))
    x1 = min(w, max(0, ceil(x + bw * fraction / 2)))
    y0 = min(h, max(0, floor(y - bh * fraction / 2)))
    y1 = min(h, max(0, ceil(y + bh * fraction / 2)))
    return slice(y0, y1), slice(x0, x1)


def box_mask(detection, depth, limits):
    if not detection["bbox"]:
        return None
    region = box_region(detection["bbox"], depth.shape, .45)
    patch = depth[region]
    near, far = limits
    valid = np.isfinite(patch) & (patch > near) & (patch < far)
    if valid.sum() < 9:
        return None
    z = np.median(patch[valid])
    valid &= np.abs(patch - z) <= max(.03, float(z) * .035)
    if valid.sum() < 9:
        return None
    mask = np.zeros(depth.shape, dtype=bool)
    mask[region] = valid
    return mask


def polygon_mask(points, shape):
    if not points:
        return None
    from PIL import Image, ImageDraw

    image = Image.new("1", shape[::-1])
    try:
        ImageDraw.Draw(image).polygon([tuple(p) for p in points], fill=1)
    except (ValueError, OverflowError):
        return None
    return np.asarray(image, dtype=bool)


def matching_mask(box, candidates):
    if not box:
        return None
    best = None
    best_iou = .30
    for mask in candidates:
        y, x = np.nonzero(mask)
        if len(x) == 0:
            continue
        a, b = box_region(box, mask.shape, 1.)
        bw, bh = b.stop - b.start, a.stop - a.start
        mx, my, nx, ny = x.min(), y.min(), x.max() + 1, y.max() + 1
        overlap = max(0, min(b.stop, nx) - max(b.start, mx)) * max(0, min(a.stop, ny) - max(a.start, my))
        union = bw * bh + (nx - mx) * (ny - my) - overlap
        if union and overlap / union >= best_iou:
            best, best_iou = mask, overlap / union
    return best


def localize(frame, inference, masks, perception, target_class):
    if not isinstance(inference, dict):
        return [], []
    depth, pose = frame["depth"], frame["T_wc"]
    image_size = inference.get("image_size")
    if image_size is not None and image_size != list(depth.shape[::-1]):
        # A cropped/resized workflow must return geometry in the source camera frame.
        return [], []
    observations, candidates = [], []
    for det in inference.get("detections", []):
        name = det["class"]
        mask = polygon_mask(det["outline"], depth.shape)
        source = "workflow_polygon"
        if mask is None:
            mask = matching_mask(det["bbox"], masks.get(name, ()))
            source = "v6_matching_mask"
        if mask is not None and name == target_class and name in GRASP_CLASSES:
            geometry = perception["item_geometry"]({name: [mask]}, frame).get(name)
            if geometry is not None:
                x, y = geometry["center"]
                z_bot, z_top = geometry["z_bot"], geometry["z_top"]
                span = np.array([x, y, z_bot, z_top, geometry["radius"], geometry["dist"]])
                if np.isfinite(span).all() and z_top > z_bot and geometry["radius"] > 0:
                    point = [x, y, (z_bot + z_top) / 2]
                    observations.append(dict(item_class=name, position_world_m=np.round(point, 4).tolist(),
                                             distance_m=round(geometry["dist"], 4), source=source))
                    center = np.asarray(geometry["center"], dtype=float)
                    if not any(np.linalg.norm(center - x["center"]) < .02 for x in candidates):
                        candidates.append({**geometry, "center": center})
                    continue
        if mask is None:
            mask = box_mask(det, depth, (perception["MIN_DEPTH"], perception["MAX_DEPTH"]))
            source = "bbox_surface_estimate"
        if mask is not None:
            points, _ = perception["_backproject"](mask, depth, pose)
            if len(points) >= 9:
                world = np.median(points, axis=0)
                if np.isfinite(world).all():
                    observations.append(dict(item_class=name, position_world_m=np.round(world, 4).tolist(),
                                             distance_m=round(float(np.linalg.norm(world - pose[:3, 3])), 4),
                                             source=source))
    return observations, candidates
