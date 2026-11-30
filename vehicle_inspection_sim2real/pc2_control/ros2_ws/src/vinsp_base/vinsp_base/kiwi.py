"""3륜 옴니휠(kiwi) 기구학. URDF 만 읽는다 (시뮬레이터 정보 없음) -> 실물에서도 같은 코드.

바퀴 i: 위치 p_i (base_link xy), 굴림 방향 d_i = a_i x z (a_i = 바퀴 회전축), 유효 반지름 R = 롤러 중심 거리 + 롤러 반지름.
굴림 속도:  R * w_i = d_i . (v + wz * (z x p_i))      ->  A [vx vy wz]^T = R w,  A_i = [d_ix, d_iy, d_i . (z x p_i)]
"""
import math
import xml.etree.ElementTree as ET

import numpy as np


def _rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def wheels_from_urdf(path, base_link="base_link"):
    """반환 dict(names, pos (N,2), dir (N,2), radius). 바퀴 관절: 부모 base_link, continuous, 자식 링크에 롤러 관절이 붙은 것."""
    root = ET.parse(path).getroot()
    joints = root.findall("joint")
    links = {l.get("name"): l for l in root.findall("link")}
    names, pos, dirs, radii = [], [], [], []
    for j in joints:
        if j.get("type") != "continuous" or j.find("parent").get("link") != base_link:
            continue
        child = j.find("child").get("link")
        rollers = [r for r in joints if r.find("parent").get("link") == child]
        if not rollers:
            continue
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
        ax = [float(v) for v in (j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0").split()]
        a = _rpy_matrix(*rpy) @ np.array(ax)
        d = np.cross(a, [0.0, 0.0, 1.0])[:2]
        d = d / np.linalg.norm(d)
        rr = []
        for r in rollers:
            rx = [float(v) for v in r.find("origin").get("xyz").split()]
            g = links[r.find("child").get("link")].find("collision/geometry/sphere")
            rr.append(math.hypot(rx[0], rx[1]) + (float(g.get("radius")) if g is not None else 0.0))
        names.append(j.get("name"))
        pos.append(xyz[:2])
        dirs.append(d)
        radii.append(float(np.median(rr)))
    if len(names) < 3:
        raise ValueError("옴니휠 3개를 찾지 못함: %s" % names)
    return dict(names=names, pos=np.array(pos), dir=np.array(dirs), radius=float(np.median(radii)))


def matrix(W):
    p, d = W["pos"], W["dir"]
    zxp = np.c_[-p[:, 1], p[:, 0]]
    return np.c_[d, np.sum(d * zxp, axis=1)]


def body_from_wheels(W, dtheta):
    """바퀴 회전량 dtheta (rad, N) -> 몸체 이동 (dx, dy, dyaw) base_link 기준 (최소제곱)."""
    return np.linalg.pinv(matrix(W)) @ (W["radius"] * np.asarray(dtheta, float))


def wheels_from_body(W, v):
    """몸체 속도 (vx, vy, wz) -> 바퀴 각속도."""
    return matrix(W) @ np.asarray(v, float) / W["radius"]


def integrate(pose, d_body):
    """odom 자세 (x, y, yaw) 에 base_link 기준 이동을 더한다 (중간 각도)."""
    x, y, th = pose
    dx, dy, dth = d_body
    tm = th + 0.5 * dth
    c, s = math.cos(tm), math.sin(tm)
    return (x + c * dx - s * dy, y + s * dx + c * dy, math.atan2(math.sin(th + dth), math.cos(th + dth)))
