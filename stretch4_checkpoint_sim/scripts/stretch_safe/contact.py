"""링크별 접촉력 감시 (isaacsim.sensors.physics.ContactSensor 원시 접촉 데이터 사용)

[확정] 접촉 정지 판정 대상은 '차량과의 접촉' (config.Guard.vehicle_prefixes).
링크 접촉력 = 차량 상대 접촉 충격량 합 / dt.  바닥·자기 몸·물품(잡고 있는 물건 포함)은 판정에 넣지 않음.
"""
import numpy as np
from .config import NAMES, GUARD, PHYSICS

ITEM_PREFIXES = ("/World/Items",)     # 물품 (scene.build_scene.add_items)


class ContactMonitor:
    def __init__(self, robot):
        self.robot = robot
        self.sensors = {}          # 링크 이름 -> ContactSensor
        self.force = {}            # 링크 이름 -> 이번 스텝 접촉력 [N]
        self.partners = {}         # 링크 이름 -> 이번 스텝 상대 물체들
        self.peak = {}             # 링크 이름 -> (최대 접촉력, 상대들, 시각)
        self.item_force = {}       # 손가락 링크 -> (물품 접촉력 [N], 물품들)  집기 확인용 (정지 판정에는 안 씀)
        self.time = 0.0

    # ---------- 재생 전 ----------
    def create_sensors(self):
        """충돌체가 있는 모든 링크에 센서 생성"""
        import omni.usd
        from pxr import Usd, UsdPhysics
        from isaacsim.sensors.physics import ContactSensor
        stage = omni.usd.get_context().get_stage()
        for p in Usd.PrimRange(stage.GetPrimAtPath(self.robot.root)):
            if not p.HasAPI(UsdPhysics.RigidBodyAPI) or not self._has_collider(p):
                continue
            self.sensors[p.GetName()] = ContactSensor(prim_path=str(p.GetPath()) + "/guard_contact",
                                                      name="guard_" + p.GetName(), dt=1.0 / PHYSICS.hz,
                                                      min_threshold=0.0, max_threshold=1.0e9, radius=-1)
        return len(self.sensors)

    @staticmethod
    def _has_collider(prim):
        from pxr import Usd, UsdPhysics
        return any(c.HasAPI(UsdPhysics.CollisionAPI) for c in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))

    # ---------- 재생 후 ----------
    def initialize(self):
        for s in self.sensors.values():
            s.initialize()
            s.add_raw_contact_data_to_frame()

    def update(self, dt):
        self.time += dt
        self.force, self.partners, self.item_force = {}, {}, {}
        for link, s in self.sensors.items():
            frame = s.get_current_frame()
            if link in NAMES.finger_links:
                fi, items = self._link_force(frame, dt, ITEM_PREFIXES)
                if items:
                    self.item_force[link] = (fi, items)
            f, others = self._link_force(frame, dt)
            if not others:
                continue
            self.force[link], self.partners[link] = f, others
            if f > self.peak.get(link, (0.0,))[0]:
                self.peak[link] = (f, others, round(self.time, 3))

    def _link_force(self, frame, dt, prefixes=GUARD.vehicle_prefixes):
        if not frame.get("in_contact", False):
            return 0.0, []
        imp, others = np.zeros(3), set()
        for c in frame.get("contacts", []):
            b0, b1 = str(c["body0"]), str(c["body1"])
            other = b1 if self.robot.owns(b0) else b0
            if self.robot.owns(other) or not any(other.startswith(v) for v in prefixes):
                continue
            imp += np.asarray(c["impulse"], dtype=float)
            others.add(other)
        return float(np.linalg.norm(imp)) / dt, sorted(others)

    def all_contacts(self, dt, min_n=0.5):
        """원인 기록용: 링크 -> [(상대, 접촉력 N)] (차량·물품·바닥 등 자기 몸 밖 전부)"""
        out = {}
        for link, sn in self.sensors.items():
            fr = sn.get_current_frame()
            if not fr.get("in_contact", False):
                continue
            acc = {}
            for c in fr.get("contacts", []):
                b0, b1 = str(c["body0"]), str(c["body1"])
                other = b1 if self.robot.owns(b0) else b0
                if self.robot.owns(other):
                    continue
                acc[other] = acc.get(other, np.zeros(3)) + np.asarray(c["impulse"], dtype=float)
            row = [(o, round(float(np.linalg.norm(v)) / dt, 1)) for o, v in acc.items()]
            row = [r for r in row if r[1] >= min_n]
            if row:
                out[link] = row
        return out

    def item_contact_point(self, link, item_prefix):
        """원인 기록·집기 확인용: 그 링크와 물품 사이 접촉점 평균 위치 (월드), 없으면 None"""
        sn = self.sensors.get(link)
        if sn is None:
            return None
        fr = sn.get_current_frame()
        if not fr.get("in_contact", False):
            return None
        pts = [np.asarray(c["position"], float) for c in fr.get("contacts", [])
               if str(c["body0"]).startswith(item_prefix) or str(c["body1"]).startswith(item_prefix)]
        return np.mean(pts, axis=0) if pts else None

    # ---------- 조회 ----------
    def max_force(self, links=None):
        """(최대 접촉력, 링크, 상대들). links=None 이면 전체 링크"""
        cands = [l for l in self.force if links is None or l in links]
        if not cands:
            return 0.0, None, []
        link = max(cands, key=self.force.get)
        return self.force[link], link, self.partners[link]

    def finger_force(self):
        return self.max_force(NAMES.finger_links)

    def peak_force(self, links=None):
        cands = [l for l in self.peak if links is None or l in links]
        if not cands:
            return 0.0, None, [], None
        link = max(cands, key=lambda l: self.peak[l][0])
        f, others, t = self.peak[link]
        return f, link, others, t
