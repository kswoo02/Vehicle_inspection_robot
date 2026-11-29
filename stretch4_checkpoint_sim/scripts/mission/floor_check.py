"""[확정 2026-11-29] 로봇이 지나가거나 회전하는 모든 지점 아래 바닥 충돌체 검사 (재생 전, USD 경계 상자만, 1회)

표본: 전 구간 이동 경로(static_route.legs, 복귀는 같은 길), 각 자리, 놓기 순서(자리 -> 빠져나옴 직선, 빠져나옴 지점 제자리 회전)
각 표본에서 로봇 반지름(시작 자세 로봇 경계 상자의 수평 최대 반지름) 원과 겹치는, 보조 평면 외 충돌체 중 윗면이 바닥 높이 근처인 것:
  윗면 |z| <= coplanar_tol  -> 보조 평면과 거의 같은 높이 (이중 바닥) -> 실행 중 스테이지에서 충돌 끔, 목록에 '끔'
  그 밖 (연석처럼 높이가 다름)           -> 끄지 않고 목록에 '보고만'
"""
import math

import numpy as np

from stretch_safe.config import SCENE, GROUND

EXCLUDE = ("/World/stretch", "/World/Vehicles", "/World/BasketRobots", "/World/Items")


def robot_radius(stage, robot_root):
    from pxr import UsdGeom
    bc = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
    r = bc.ComputeWorldBound(stage.GetPrimAtPath(robot_root)).ComputeAlignedRange()
    x, y, _ = SCENE.robot_start
    return max(math.hypot(cx - x, cy - y) for cx in (r.GetMin()[0], r.GetMax()[0]) for cy in (r.GetMin()[1], r.GetMax()[1]))


def samples(vf, lay):
    from mission import frames as F
    from mission.static_route import legs, path_samples
    out = []
    for name, _, wps, _ in legs(vf):
        out += [(name, float(p[0]), float(p[1])) for p, _ in path_samples(wps)]
    for spot in ("P1", "P2", "P4", "P5"):
        sp = vf.to_world(F.SPOTS[spot])
        out.append((f"{spot} 자리", sp.x, sp.y))
        if lay and spot in lay:
            o = lay[spot]["out_world"]
            for k in range(11):
                a = k / 10
                out.append((f"{spot} 빠져나옴/재진입", sp.x + (o.x - sp.x) * a, sp.y + (o.y - sp.y) * a))
            out.append((f"{spot} 놓기 회전", o.x, o.y))
    return out


def survey(stage, vf, lay, robot_root, log=print, z_band=(-0.2, 0.2)):
    """반환: [dict(path, top_z, action, where)]  action: '끔' | '보고만'"""
    from pxr import Usd, UsdGeom, UsdPhysics
    from scene.build_scene import disable_collision
    bc = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
    rad = robot_radius(stage, robot_root)
    cols = []
    for p in Usd.PrimRange(stage.GetPrimAtPath("/World"), Usd.TraverseInstanceProxies()):
        path = str(p.GetPath())
        if path.startswith(EXCLUDE) or path.startswith(SCENE.ground_path) or not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        en = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        r = bc.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        top = float(r.GetMax()[2])
        if not (z_band[0] <= top <= z_band[1]):
            continue
        cols.append((path, r, top, en is not False))
    found = {}
    for where, x, y in samples(vf, lay):
        for path, r, top, en in cols:
            dx = max(r.GetMin()[0] - x, 0.0, x - r.GetMax()[0])
            dy = max(r.GetMin()[1] - y, 0.0, y - r.GetMax()[1])
            if math.hypot(dx, dy) <= rad and path not in found:
                found[path] = dict(path=path, top_z=round(top, 4), enabled_before=en, where=where)
    for f in found.values():
        if abs(f["top_z"]) <= GROUND.coplanar_tol:
            f["action"] = "끔" if f["enabled_before"] else "이미 꺼짐"
            if f["enabled_before"]:
                disable_collision(stage, f["path"])
        else:
            f["action"] = "보고만 (높이 다름)"
        log(f"[바닥 검사] {f['path']}: 윗면 z {f['top_z']:+.4f}, 처음 걸린 곳 {f['where']} -> {f['action']}")
    log(f"[바닥 검사] 로봇 반지름 {rad:.3f} m, 표본 {len(samples(vf, lay))} 곳, 보조 평면 외 바닥 충돌체 {len(found)} 개")
    return list(found.values())


def body_heights(stage, roots):
    """재생 전 USD 높이 (기준값): {강체 경로: z}"""
    from pxr import Usd, UsdGeom, UsdPhysics
    xc = UsdGeom.XformCache()
    out = {}
    for root in roots:
        for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                out[str(p.GetPath())] = float(xc.GetLocalToWorldTransform(p).ExtractTranslation()[2])
    return out
