"""JT128 설정 계산 시험 (omni 없이). 실행: python3 -I /home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/pc1_simulation/tests/standalone/test_jt128_config.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from pc1_simulation.sensors import jt128_config as J  # noqa: E402


def test_published_numbers():
    assert J.CHANNELS == 128 and len(J.ELEVATION_DEG) == 128 and len(J.FIRE_TIME_NS) == 128
    assert J.POINTS_PER_SEC == 1_152_000                    # 제품 페이지 점 속도와 일치 -> 10 Hz, 0.4° 가 맞음
    assert J.FIRES_PER_REV == 900 and J.REPORT_RATE_HZ == 9000
    assert abs(J.vertical_coverage_deg() - 189.0) < 1.0     # 제품 페이지 189°
    assert abs((J.ELEVATION_DEG[1] - J.ELEVATION_DEG[0]) - 0.74) < 1e-6


def test_attrs():
    a = J.omni_lidar_attrs()
    e = "omni:sensor:Core:emitterState:s001:"
    assert len(a[e + "elevationDeg"]) == 128 and a["omni:sensor:Core:numberOfEmitters"] == 128
    assert a["omni:sensor:Core:farRangeM"] == 60.0 and a["omni:sensor:Core:scanRateBaseHz"] == 10.0
    assert max(a[e + "fireTimeNs"]) < 1e9 / 9000


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
    print("ALL OK  (수직 범위 %.1f°, 점 %d/s)" % (J.vertical_coverage_deg(), J.POINTS_PER_SEC))
