"""Isaac Sim에서 물품을 랜덤 위치/회전으로 스폰하는 스크립트.

사용법 (Isaac Sim > Window > Script Editor 또는 standalone 스크립트에서):
    import sys; sys.path.append("<이 폴더 경로>")
    from spawn_items import spawn_items
    spawn_items(region_min=(0.4, -0.2, 0.55), region_max=(0.7, 0.2, 0.55), seed=None)

- region_min/max: 스폰 영역(월드 좌표, m). 트렁크 바닥 위 같은 곳으로 지정.
- 에셋 경로는 이 파일 위치 기준 상대경로로 찾음 (절대경로 하드코딩 없음).
"""
import os
import random

import omni.usd
from pxr import Gf, UsdGeom

ASSET_DIR = os.path.dirname(os.path.abspath(__file__))
ITEMS = {
    "WaterBottle": "water_bottle.usda",
    "TissueRoll": "tissue_roll.usda",
    "MiniDrone": "mini_drone.usda",
}


def spawn_items(region_min, region_max, names=None, parent="/World/Items",
                seed=None, min_gap=0.22, upright_bottle_prob=0.5):
    stage = omni.usd.get_context().get_stage()
    rnd = random.Random(seed)
    names = names or list(ITEMS)
    if not stage.GetPrimAtPath(parent):
        UsdGeom.Scope.Define(stage, parent)

    placed = []
    for name in names:
        path = f"{parent}/{name}"
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
        for _ in range(50):  # 서로 겹치지 않게
            x = rnd.uniform(region_min[0], region_max[0])
            y = rnd.uniform(region_min[1], region_max[1])
            if all((x - px) ** 2 + (y - py) ** 2 >= min_gap ** 2 for px, py in placed):
                break
        placed.append((x, y))
        z = region_min[2] + 0.01

        prim = UsdGeom.Xform.Define(stage, path)
        prim.GetPrim().GetReferences().AddReference(os.path.join(ASSET_DIR, ITEMS[name]))
        rx = 0.0
        if name == "WaterBottle" and rnd.random() > upright_bottle_prob:
            rx, z = 90.0, z + 0.034  # 눕힌 생수
        prim.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        prim.AddRotateXYZOp().Set(Gf.Vec3f(rx, 0.0, rnd.uniform(0, 360)))
    return [f"{parent}/{n}" for n in names]
