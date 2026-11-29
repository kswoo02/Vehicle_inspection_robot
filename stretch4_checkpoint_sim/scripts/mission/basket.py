"""바구니 로봇: 놓기 배치 계산 + 호출 인터페이스

call_basket_robot(spot, target_offset) : 실제로는 바구니 로봇에 send_goal 을 보내는 자리
wait_basket_arrived(spot, timeout)      : 실제로는 바구니 로봇의 도착 신호를 기다리는 자리
지금은 자리마다 처음부터 세워 둔 바구니 로봇으로 대신함 [확정]: call 은 로그만, wait 는 그 자리 바구니가 있으면 바로 도착.
나중에 실제 접근 로직(send_goal + 검출·tf 추종)이 붙으면 BasketRobotLink 의 두 함수만 바꿈.
"""
import math

import numpy as np

from stretch_safe.config import BASKETS
from . import frames as F
from .frames import Pose2, wrap


def place_geometry(spot, cfg=BASKETS):
    """자리 -> dict(out=Pose2 (차량, 놓기 방향), basket=(x, y) 차량, heading=차량 rad)
    out: 그 자리의 문 끝 바깥 경유점 (차량 y ±OUTSIDE), 방향 = 차를 보는 방향 + 180° + heading_offset"""
    sp = Pose2(*cfg.spots_ref[spot], F.SPOTS[spot].yaw)
    heading = wrap(sp.yaw + math.pi + math.radians(cfg.heading_offset_deg[spot]))
    out = Pose2(sp.x, math.copysign(F.OUTSIDE, sp.y), heading)
    fwd = cfg.grasp_offset_arm0[0] + cfg.place_arm
    lat = cfg.grasp_offset_arm0[1]
    c, s = math.cos(heading), math.sin(heading)
    bx, by = out.x + c * fwd - s * lat, out.y + s * fwd + c * lat
    return dict(out=out, basket=(bx, by), heading=heading)


def layout(vf, cfg=BASKETS):
    """자리 -> dict(prim, basket_world (x, y), heading_world, out_world Pose2)"""
    res = {}
    for spot in cfg.spots_ref:
        g = place_geometry(spot, cfg)
        b = vf.to_world(Pose2(g["basket"][0], g["basket"][1], g["heading"]))
        res[spot] = dict(prim=f"{cfg.root}/{spot}", basket_world=(b.x, b.y), heading_world=b.yaw,
                         out_world=vf.to_world(g["out"]), basket_vehicle=g["basket"])
    return res


def add_basket_robots(stage, lay, cfg=BASKETS):
    """재생 전: 자리마다 Lynx+바구니 패키지 장면을 참조로 넣음 (파일 수정 없음, 메모리 스테이지에만)"""
    from pxr import Gf, UsdGeom
    UsdGeom.Scope.Define(stage, cfg.root)
    for spot, L in lay.items():
        x = UsdGeom.Xform.Define(stage, L["prim"])
        x.GetPrim().GetReferences().AddReference(cfg.pkg_scene, cfg.pkg_root)
        h = L["heading_world"]
        c, s = math.cos(h), math.sin(h)
        bx = cfg.basket_origin_pkg[0] + cfg.basket_center_local[0]      # 물리(관절 반영) 바구니 가운데가 목표에 오도록
        by = cfg.basket_origin_pkg[1] + cfg.basket_center_local[1]
        t = (L["basket_world"][0] - (c * bx - s * by), L["basket_world"][1] - (s * bx + c * by), cfg.z_offset)
        x.ClearXformOpOrder()
        x.AddTranslateOp().Set(Gf.Vec3d(*t))
        x.AddRotateZOp().Set(math.degrees(h))
        for off in cfg.deactivate:
            p = stage.GetPrimAtPath(f"{L['prim']}/{off}")
            if p:
                p.SetActive(False)
    return {k: v["prim"] for k, v in lay.items()}


class BasketRobotLink:
    def __init__(self, lay, log=print, cfg=BASKETS):
        self.lay, self.log, self.cfg = lay, log, cfg
        self.calls = []

    def call_basket_robot(self, spot, target_offset):
        """[교체 자리] 실제: 바구니 로봇에 send_goal(target_offset). 지금: 로그만"""
        self.calls.append((spot, target_offset))
        self.log(f"[바구니 호출] {spot}: 목표 {target_offset} (임시 신호: send_goal 대신 로그)")

    def wait_basket_arrived(self, spot, timeout):
        """[교체 자리] 실제: 바구니 로봇 도착 신호를 timeout 까지 기다림. 지금: 그 자리 바구니 프림이 있으면 바로 도착"""
        import omni.usd
        p = omni.usd.get_context().get_stage().GetPrimAtPath(self.lay[spot]["prim"])
        ok = bool(p and p.IsActive())
        self.log(f"[바구니 도착] {spot}: {'도착 (처음부터 세워 둔 바구니)' if ok else '없음'}")
        return ok

    # ---------- 바구니 실제 위치 (물리 시작 후, 관절 반영) ----------
    def _pose(self, spot):
        """바구니 강체(<prim>/scene) 의 물리 자세 -> (원점 xyz, 회전행렬)"""
        if not hasattr(self, "_prims"):
            self._prims = {}
        if spot not in self._prims:
            from isaacsim.core.prims import SingleRigidPrim
            p = SingleRigidPrim(prim_path=self.lay[spot]["prim"] + "/scene", name="basket_" + spot)
            p.initialize()
            self._prims[spot] = p
        pos, q = self._prims[spot].get_world_pose()
        w, x, y, z = [float(v) for v in q]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return np.asarray(pos, float), R

    # 바구니 몸체 좌표는 고정 관절 회전(localRot0 X 90°)이 들어가 있어 에셋 상자 오프셋(월드 축 기준)에 곱하지 않음.
    # 위치는 물리 원점 + 놓기 방향(heading) 기준 오프셋, 높이는 물리 원점 z + 월드 z 오프셋.
    def basket_center(self, spot):
        """바구니 가운데 (월드 x, y) - 물리 원점 기준"""
        o, _ = self._pose(spot)
        h = self.lay[spot]["heading_world"]
        dx, dy = self.cfg.basket_center_local
        return float(o[0] + math.cos(h) * dx - math.sin(h) * dy), float(o[1] + math.sin(h) * dx + math.cos(h) * dy)

    def rim_z(self, spot):
        """바구니 테두리 높이 (월드) = 물리 원점 z + 에셋 테두리 오프셋"""
        o, _ = self._pose(spot)
        return float(o[2] + self.cfg.rim_local_z)

    def rim_measured(self, spot):
        """놓기 높이 기준: 물리 충돌체 레이캐스트 테두리 (없으면 rim_z)"""
        r = self.rim_raycast(spot)
        return self.rim_z(spot) if r is None else r

    def rim_raycast(self, spot, n=24):
        """바구니 가운데를 지나는 두 직선 위에서 위->아래 레이캐스트, 바구니 충돌체에 맞은 가장 높은 z (테두리)"""
        from omni.physx import get_physx_scene_query_interface
        sq = get_physx_scene_query_interface()
        bx, by = self.basket_center(spot)
        h = self.lay[spot]["heading_world"]
        u, v = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        best = None
        for axis, half in ((u, self.cfg.basket_half[0]), (v, self.cfg.basket_half[1])):
            for k in range(n + 1):
                p = np.array([bx, by]) + axis * (-half - 0.02 + (2 * half + 0.04) * k / n)
                hit = sq.raycast_closest((float(p[0]), float(p[1]), 2.0), (0, 0, -1), 3.0)
                if hit["hit"] and str(hit["collision"]).startswith(self.lay[spot]["prim"] + "/scene"):
                    z = float(hit["position"][2])
                    best = z if best is None else max(best, z)
        return best
