"""kiwi 기구학 시험 (ROS 없이): python3 -I test_kiwi.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vinsp_base import kiwi  # noqa: E402

URDF = os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6/urdf/stretch4_sg4_omni.urdf")


def test_urdf_wheels():
    W = kiwi.wheels_from_urdf(URDF)
    assert len(W["names"]) == 3
    assert abs(W["radius"] - 0.100) < 1e-3                       # 롤러 중심 0.075 + 롤러 0.025
    assert np.allclose(np.linalg.norm(W["pos"], axis=1), 0.174, atol=1e-3)
    return W


def test_roundtrip():
    W = kiwi.wheels_from_urdf(URDF)
    for v in ([0.2, 0, 0], [0, 0.15, 0], [0, 0, 0.5], [0.1, -0.05, 0.3]):
        w = kiwi.wheels_from_body(W, v)
        assert np.allclose(kiwi.body_from_wheels(W, w), v, atol=1e-9)


def test_integrate_circle():
    W = kiwi.wheels_from_urdf(URDF)
    pose, dt = (0.0, 0.0, 0.0), 0.01
    v = np.array([0.2, 0.0, 0.2])                                 # 반지름 1 m 원
    for _ in range(int(2 * math.pi / 0.2 / dt)):
        pose = kiwi.integrate(pose, kiwi.body_from_wheels(W, kiwi.wheels_from_body(W, v) * dt))
    assert math.hypot(pose[0], pose[1]) < 0.01, pose              # 한 바퀴 돌면 제자리


if __name__ == "__main__":
    W = test_urdf_wheels()
    test_roundtrip()
    test_integrate_circle()
    print("ALL OK  바퀴", W["names"], "R=%.3f" % W["radius"], "dir", np.round(W["dir"], 3).tolist())
