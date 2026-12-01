"""JT128 2개를 단 v6 Stretch 를 장면에 놓고 점 구름을 받아 본다 (Isaac Sim 5.1 standalone, 화면 없음).

    cd ~ && ~/isaacsim/python.sh /home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/pc1_simulation/tests/lidar/check_jt128_scene.py

확인: 센서 생성, 바퀴(한 바퀴) 점 수, 센서 회전축 방향, 차 옆면 점, 위에서 본 그림(output/jt128_topview.png)
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, ROOT)
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "enable_motion_bvh": True})   # RTX 라이다 필수 (Isaac 5.1)
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

for e in ("isaacsim.sensors.rtx", "omni.replicator.core"):
    enable_extension(e)
for _ in range(5):
    app.update()

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
from pxr import UsdGeom  # noqa: E402

from pc1_simulation.config import paths as P  # noqa: E402
from pc1_simulation.robots.robot1 import robot_jt128  # noqa: E402
from pc1_simulation.sensors.jt128_lidar import LidarRig  # noqa: E402
from pc1_simulation.world import scene  # noqa: E402


def say(*a):
    print("[jt128]", *a, flush=True)


stage = scene.build()
for _ in range(10):
    app.update()
paths = robot_jt128.attach(stage)
say("센서", paths)
for side, path in paths.items():
    T = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)).T
    say(side, "위치", T[:3, 3].round(3).tolist(), "회전축(+Z) 월드 방향", T[:3, 2].round(3).tolist())
rig = LidarRig(paths)
tl = omni.timeline.get_timeline_interface()
tl.play()
for i in range(90):
    app.update()
    rig.poll()
say("완성된 한 바퀴 수", {k: u.scans for k, u in rig.units.items()})
say("점 수 (센서별, 한 바퀴)", rig.counts())
for side, u in rig.units.items():
    R = u.scan_sensor()
    if len(R):
        car_raw = R[(np.abs(R[:, 1] + 7.9) < 2.4) & (R[:, 0] > 1.0) & (R[:, 0] < 3.4) & (R[:, 2] > 0.2)]
        say(side, "변환 전 범위 x", R[:, 0].min().round(2), R[:, 0].max().round(2), "y", R[:, 1].min().round(2), R[:, 1].max().round(2),
            "z", R[:, 2].min().round(2), R[:, 2].max().round(2), "| 변환 전 값 기준 차 근처", len(car_raw),
            "| 센서에서 거리 중앙값", np.median(np.linalg.norm(R, axis=1)).round(2))
        np.save(P.OUTPUT + "jt128_raw_%s.npy" % side, R)
W = rig.scan_world()
say("월드 점", len(W))
if len(W):
    say("x 범위", W[:, 0].min().round(2), W[:, 0].max().round(2), "y", W[:, 1].min().round(2), W[:, 1].max().round(2),
        "z", W[:, 2].min().round(2), W[:, 2].max().round(2))
    from pxr import Usd
    bc = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for name, path in (("차", P.CAR_PRIM), ("Lynx", P.LYNX_PRIM)):
        pr = stage.GetPrimAtPath(path)
        if not pr:
            say(name, "프림 없음")
            continue
        r = bc.ComputeWorldBound(pr).ComputeAlignedRange()
        lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
        inside = np.all((W >= lo - 0.05) & (W <= hi + 0.05), axis=1)
        say(name, "AABB", lo.round(2).tolist(), hi.round(2).tolist(), "안의 점", int(inside.sum()))
    d = np.linalg.norm(W[:, :2] - np.array(paths and [-0.4, -9.6]), axis=1)
    say("로봇에서 수평거리 분포 (m) 10/50/90%", np.percentile(d, [10, 50, 90]).round(2).tolist())
    os.makedirs(P.OUTPUT, exist_ok=True)
    np.save(P.OUTPUT + "jt128_world.npy", W)
    try:
        from PIL import Image
        res, x0, y0, n = 0.03, -4.0, -14.0, 400
        img = np.full((n, n, 3), 255, np.uint8)
        ix = ((W[:, 0] - x0) / res).astype(int)
        iy = ((W[:, 1] - y0) / res).astype(int)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        zc = np.clip((W[ok, 2] + 0.1) / 2.0, 0, 1)
        img[n - 1 - iy[ok], ix[ok]] = np.stack([255 * zc, 60 * np.ones_like(zc), 255 * (1 - zc)], 1).astype(np.uint8)
        Image.fromarray(img).save(P.OUTPUT + "jt128_topview.png")
        say("그림", P.OUTPUT + "jt128_topview.png", "(가로 x -4~8 m, 세로 y -14~-2 m, 색=높이)")
    except Exception as e:
        say("그림 실패", e)
tl.stop()
sys.stdout.flush()
os._exit(0)
