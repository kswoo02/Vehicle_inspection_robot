"""위험 물품 처리 (4단계): 집기 -> 바구니 로봇 호출 -> 놓기 -> 재개

순서 [확정 2026-11-28]
  0 검출한 시점의 손목 RGB-D 마스크 -> 3D 위치 (시뮬레이터 정답 안 씀)
  1 손목 수평·정면 -> 팔 수축 (시점 자세에서 빼냄)
  2 도달 계산 (리프트·팔·손목 yaw, Lula FK). 안 닿으면 '도달 불가' [FAIL]
  3 손가락 벌림 -> 리프트 -> 손목 yaw -> 팔 (덜 편 위치 -> 목표) -> 손가락 닫음 -> 손가락 사이 물체 확인
     방법: 손가락 마찰 1회 (확정 재질, USD 게인). 미끄러지면(그리퍼 기준 2 cm) Surface Gripper 로 자동 전환해 같은 시점부터 다시
  4 리프트 살짝 올림 -> 물품을 집은 채 팔 수축
  5 문 구간에서 직선으로 빠져나옴 (0.15 m/s) -> 제자리 회전 (팔 방향을 바구니 쪽으로)
  6 바구니 로봇 호출 / 도착 대기 (지금은 처음부터 세워 둔 바구니)
  7 [확정] 바구니 앞에서 완전히 정지(1 s)한 뒤에만 리프트를 바구니 테두리 + 여유로 올림 (회전·이동 중에는 0.6 m 이하)
    -> 리프트 오차 5 mm 이하 -> 팔 연장 -> 바구니 위에서 손가락 벌림 -> 바구니 안 확인
  8 팔 수축 -> 리프트 0.6 m 이하 -> 다시 회전 -> 원래 자리로 직선 진입 -> (호출 쪽) 저장한 시점부터 재개
바구니 가운데·테두리 높이는 물리 시작 후 실제 바구니 자세(고정 관절 반영) 기준 [확정]
미끄러짐 측정·바구니 안 확인에는 물품의 실제 자세를 씀 (검증용 측정값, 동작 판단에는 안 씀).
"""
import math

import numpy as np

from stretch_safe.config import finger_open_for, finger_gap, GRASP, BASKETS, BASE, PATH, CAMERAS, NAMES, JOINTS, SCENE, LIFT_SETTLE, TRAVEL
from stretch_safe.geometry import _mat
from . import frames as F
from .arrival import check_arrival
from .states import Step, State

WRIST_CAM = NAMES.wrist_camera_frames[0]


class ToolSolver:
    """그리퍼 중심을 목표 점에 두는 (리프트, 팔, 손목 yaw). 손목 pitch 0 (수평). 리프트는 높이로, 팔·yaw 는 수평 위치로 (뉴턴, FK 수치 미분)"""

    def __init__(self, geo, cfg=GRASP):
        self.geo, self.cfg = geo, cfg
        q0 = geo.q(0.0, 0.0, 0.0, 0.0)
        self.z0 = float(geo.frame_world((0.0, 0.0), 0.0, q0, NAMES.grasp_frame)[2])   # 리프트 0 일 때 그리퍼 중심 높이

    def tool(self, xy, yaw, lift, arm, wyaw):
        return np.asarray(self.geo.frame_world(xy, yaw, self.geo.q(lift, arm, wyaw, 0.0), NAMES.grasp_frame), float)

    def solve(self, xy, yaw, target, wyaw0=0.0):
        target = np.asarray(target, float)
        lift = float(target[2] - self.z0)
        x = np.array([0.3, wyaw0], float)
        h = 1e-4
        for _ in range(8):
            r = self.tool(xy, yaw, lift, x[0], x[1])[:2] - target[:2]
            J = np.column_stack([(self.tool(xy, yaw, lift, x[0] + h, x[1])[:2] - target[:2] - r) / h,
                                 (self.tool(xy, yaw, lift, x[0], x[1] + h)[:2] - target[:2] - r) / h])
            x = x - np.linalg.solve(J, r)
        res = float(np.linalg.norm(self.tool(xy, yaw, lift, x[0], x[1]) - target))
        ok = (JOINTS.lift.lo <= lift <= JOINTS.lift.hi and JOINTS.arm.lo <= x[0] <= JOINTS.arm.hi
              and JOINTS.wrist_yaw.lo <= x[1] <= JOINTS.wrist_yaw.hi and res <= self.cfg.solve_tol)
        return dict(ok=bool(ok), lift=round(lift, 4), arm=round(float(x[0]), 4), wrist_yaw=round(float(x[1]), 4),
                    residual_mm=round(res * 1000, 2))


def localize(frame, mask, s, geo, cam=CAMERAS, cfg=GRASP):
    """마스크 + 깊이 -> 월드 점들 -> 원통 근사 (중심 x, y, 아래 z, 위 z, 반지름). 카메라 자세 = 실제 관절 + 베이스 자세 + Lula FK"""
    depth = np.asarray(frame["depth"], float)
    v, u = np.nonzero(mask)
    z = depth[v, u]
    ok = np.isfinite(z) & (z > cfg.depth_range[0]) & (z < cfg.depth_range[1])
    u, v, z = u[ok], v[ok], z[ok]
    if len(z) < 30:
        return None
    # 마스크 안에 손가락(가까움)·배경(멂) 점이 섞일 수 있음 -> 중앙값 깊이 근처만 물체로 봄
    band = np.abs(z - np.median(z)) <= cfg.depth_band
    u, v, z = u[band], v[band], z[band]
    if len(z) < 30:
        return None
    f = (cam.width / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
    pc = np.stack([(u - cam.width / 2) / f * z, (v - cam.height / 2) / f * z, z, np.ones_like(z)], 1)   # 광학 좌표 (z 앞, y 아래)
    j = s.pose()
    q = geo.q(j["lift"], j["arm"], j["wrist_yaw"], j["wrist_pitch"])
    p, R = geo.kin.compute_forward_kinematics(WRIST_CAM, q)
    xy, yaw = s.robot.pose()[0][:2], s.robot.yaw()
    T = geo.base_pose(xy, yaw) @ _mat(np.asarray(p), np.asarray(R))
    pts = (T @ pc.T).T[:, :3]
    cam_xy = T[:2, 3]
    med = np.median(pts[:, :2], axis=0)
    view = (med - cam_xy) / max(float(np.linalg.norm(med - cam_xy)), 1e-9)
    side = np.array([-view[1], view[0]])
    lat = (pts[:, :2] - med) @ side
    r = float(np.percentile(lat, 95) - np.percentile(lat, 5)) / 2
    c = med + view * r                                      # 보이는 겉면 -> 중심 (반지름만큼 안쪽)
    z_top = float(np.percentile(pts[:, 2], 98))
    # 보이는 부분이 위쪽뿐일 수 있음 (손가락 사이로 뚜껑만 등) -> 집는 높이 = 보인 꼭대기 - 병 높이 절반 [에셋 측정 크기]
    return dict(center=c, z_top=z_top, z_grasp=z_top - cfg.item_half_height, z_bottom=z_top - 2 * cfg.item_half_height,
                z_visible_bottom=float(np.percentile(pts[:, 2], 2)), radius=r, n=int(len(z)))


def _T(p, q):
    w, x, y, z = [float(v) for v in q]
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                 [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                 [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = p
    return T


def _quat(R):
    from pxr import Gf
    q = Gf.Matrix3d(*R.T.flatten().tolist()).ExtractRotation().GetQuat()
    im = q.GetImaginary()
    return np.array([q.GetReal(), im[0], im[1], im[2]])


def item_max_diameter(item_path):
    """[확정 2026-11-29] 장면에 들어간 물품 충돌체 중 가장 굵은 지름 [m] (월드 스케일 반영). Cylinder/Capsule 은 반지름, 그 밖은 수평 경계 상자"""
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics
    st = omni.usd.get_context().get_stage()
    bc = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
    best, src = 0.0, None
    for p in Usd.PrimRange(st.GetPrimAtPath(item_path), Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        M = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)
        # [버그 수정 2026-11-29] 수평 배율 = 행 벡터 길이 (회전과 무관). 전에는 성분 최댓값이라 물품이 돌아가 있으면 지름이 작게 나옴 (P5 55.8 mm)
        sx = max(math.hypot(M.GetRow(0)[0], M.GetRow(0)[1]), math.hypot(M.GetRow(1)[0], M.GetRow(1)[1]))
        if p.IsA(UsdGeom.Cylinder) or p.IsA(UsdGeom.Capsule):
            d = 2.0 * float(p.GetAttribute("radius").Get()) * sx
        else:
            r = bc.ComputeWorldBound(p).ComputeAlignedRange()
            d = float(min(r.GetMax()[0] - r.GetMin()[0], r.GetMax()[1] - r.GetMin()[1]))
        if d > best:
            best, src = d, str(p.GetPath())
    if src is None:
        raise RuntimeError(f"{item_path} 충돌체 없음 (지름을 읽을 수 없음)")
    return best, src


def item_collider(item_path, which=""):
    """[2026-11-29] 잡을 충돌체의 지름과 경로. which = 충돌체 이름(예 "Neck"), 비우면 가장 굵은 것"""
    if not which:
        return item_max_diameter(item_path)
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics
    st = omni.usd.get_context().get_stage()
    for p in Usd.PrimRange(st.GetPrimAtPath(item_path), Usd.TraverseInstanceProxies()):
        if p.GetName() == which and p.HasAPI(UsdPhysics.CollisionAPI):
            M = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)
            sx = max(math.hypot(M.GetRow(0)[0], M.GetRow(0)[1]), math.hypot(M.GetRow(1)[0], M.GetRow(1)[1]))
            return 2.0 * float(p.GetAttribute("radius").Get()) * sx, str(p.GetPath())
    raise RuntimeError(f"{item_path} 에 충돌체 {which} 없음")


def create_item_sensors(stage, scene=SCENE):
    """재생 전: 생수에 접촉 센서 (원인 기록용: 생수 <-> 차량 접촉). 반환 {이름: ContactSensor}"""
    from isaacsim.sensors.physics import ContactSensor
    out = {}
    for name, it in scene.items.items():
        if "water" in it[0]:
            out[name] = ContactSensor(prim_path=f"/World/Items/{name}/diag_contact", name="diag_" + name, dt=1.0 / 60.0,
                                      min_threshold=0.0, max_threshold=1.0e9, radius=-1)
    return out


class ItemWatch:
    """물품 실제 자세 (검증 측정용)"""

    def __init__(self, scene=SCENE):
        from isaacsim.core.prims import SingleRigidPrim
        self.prims = {}
        for name in scene.items:
            p = SingleRigidPrim(prim_path=f"/World/Items/{name}", name="item_" + name)
            p.initialize()
            self.prims[name] = p

    def pos(self, name):
        return np.asarray(self.prims[name].get_world_pose()[0], float)

    def pose(self, name):
        p, q = self.prims[name].get_world_pose()
        return _T(np.asarray(p, float), np.asarray(q, float))

    def set_pose(self, name, T):
        self.prims[name].set_world_pose(T[:3, 3], _quat(T[:3, :3]))

    def set_pose_usd(self, name, T):
        """[버그 수정 2026-11-29] kinematic 부착 중: USD 변환(화면)에 씀. 물리 뷰에만 쓰면 화면의 생수가 바닥에 남음.
        kinematic 강체는 USD 변환을 따라가므로 물리 자세도 같이 움직임"""
        import omni.usd
        from pxr import Gf, UsdGeom
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(f"/World/Items/{name}")
        xf = UsdGeom.Xformable(prim)
        ops = xf.GetOrderedXformOps()
        if [o.GetOpName() for o in ops] != ["xformOp:translate", "xformOp:orient"]:
            xf.ClearXformOpOrder()
            xf.AddTranslateOp(); xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            ops = xf.GetOrderedXformOps()
        q = _quat(T[:3, :3])                           # (w, x, y, z)
        ops[0].Set(Gf.Vec3d(*[float(v) for v in T[:3, 3]]))
        ops[1].Set(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))

    def usd_pos(self, name):
        """화면(USD) 기준 위치"""
        import omni.usd
        from pxr import UsdGeom
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(f"/World/Items/{name}")
        return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation(), float)

    def set_kinematic(self, name, on):
        import omni.usd
        from pxr import UsdPhysics
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(f"/World/Items/{name}")
        UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Set(bool(on))
        if not on:
            self.prims[name].set_linear_velocity(np.zeros(3))
            self.prims[name].set_angular_velocity(np.zeros(3))

    def nearest(self, xy):
        return min(self.prims, key=lambda n: float(np.linalg.norm(self.pos(n)[:2] - np.asarray(xy)[:2])))


def grasp_physics_report(robot_root, items, item_watch=None, log=print):
    """원인 확인용 기록 (동작 안 바꿈): 손가락 충돌체에 실제로 묶인 물리 재질·마찰, 생수 재질·마찰·결합 방식, 질량"""
    import omni.usd
    from pxr import Usd, UsdPhysics, UsdShade
    st = omni.usd.get_context().get_stage()

    def mat_info(col):
        m, rel = UsdShade.MaterialBindingAPI(col).ComputeBoundMaterial("physics")
        if not m:
            return dict(material=None, note="물리 재질 없음 -> PhysX 기본값 (정지 0.5 / 운동 0.5, 결합 average)")
        mp = m.GetPrim()

        def a(n):
            at = mp.GetAttribute(n)
            return at.Get() if at and at.HasAuthoredValue() else None
        return dict(material=str(mp.GetPath()), static=a("physics:staticFriction"), dynamic=a("physics:dynamicFriction"),
                    restitution=a("physics:restitution"), combine=a("physxMaterial:frictionCombineMode") or "average (기본)",
                    binding_rel=str(rel.GetPath()) if rel else None)

    def colliders(root):
        return [p for p in Usd.PrimRange(st.GetPrimAtPath(root), Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    for p in Usd.PrimRange(st.GetPrimAtPath(robot_root)):
        if p.GetName() in NAMES.finger_links:
            cs = colliders(str(p.GetPath()))
            log(f"[집기 물리] 손가락 {p.GetName()}: 충돌체 {len(cs)}")
            for c in cs:
                log(f"[집기 물리]    {c.GetPath()} ({c.GetTypeName()}): {mat_info(c)}")
    for name in items:
        if "Water" not in name:
            continue
        root = f"/World/Items/{name}"
        rp = st.GetPrimAtPath(root)
        mass_usd = rp.GetAttribute("physics:mass").Get() if rp.GetAttribute("physics:mass") else None
        mass_px = None
        if item_watch is not None:
            try:
                mass_px = float(item_watch.prims[name].get_mass())
            except Exception as e:                    # noqa: BLE001
                mass_px = f"읽기 실패 {e!r}"
        log(f"[집기 물리] 생수 {name}: 질량 USD {mass_usd} kg / PhysX {mass_px}")
        for c in colliders(root):
            log(f"[집기 물리]    {c.GetPath()} ({c.GetTypeName()}): {mat_info(c)}")
        break                                          # 생수는 같은 에셋이라 하나만


class HazardHandler:
    def __init__(self, ex, s, insp, geo, vf, link, sg_ctl=None, log=print, cfg=GRASP, item_sensors=None):
        self.ex, self.s, self.insp, self.geo, self.vf, self.link = ex, s, insp, geo, vf, link
        self.sg, self.log, self.cfg = sg_ctl, log, cfg
        self.solver = ToolSolver(geo)
        self.items = ItemWatch()
        self.method = cfg.initial_method       # [확정 2026-11-29] "kinematic" (kinematic 부착, 시뮬레이션 처리)
        grasp_physics_report(robot_root=s.robot.root, items=list(self.items.prims), item_watch=self.items, log=log)
        self.friction_slip = None          # 마찰 실패 시 미끄러진 거리 [m]
        self.results = []                  # 처리 기록
        self.false_dets = []               # 오검출(차량 밖) 기록
        self.finger_rows = []              # 단계별 손가락 목표·실제·손끝 거리
        self.open_rad = None               # [확정 2026-11-29] 물품마다 충돌체 지름 + 양쪽 여유 (handle 에서 계산)
        self.cabin = F.interior_box()      # 차량 실내 상자 (차량 좌표)
        log(f"[검출 판정] 차량 실내 상자 (차량 좌표): { {k: tuple(round(x, 3) for x in v) for k, v in self.cabin.items()} }")
        self._slip = None                  # (물품, 기준 상대 위치, 최대)
        self._carry = None                 # kinematic 부착: (물품, 그리퍼 기준 자세 4x4)
        self._diag = None                  # 원인 기록: dict(name, t, acc, rows)
        self.diag_log = []                 # (자리, 단계, 기록 행들)
        self.sensors = item_sensors or {}
        for sn in self.sensors.values():
            sn.initialize()
            sn.add_raw_contact_data_to_frame()
        ex.sim.add(self._on_step)

    # ---------- 공통 ----------
    def _joint(self, stage, targets, timeout=40.0):
        self.ex.run(self.insp._joint_step(stage, targets, timeout))

    def _base_settle(self, label):
        self.ex.run(self.insp.arrive(label))

    def _move_line(self, label, goal_world):
        """현재 자세 -> goal 직선 (문 구간 속도 0.15 m/s), 도착 판정"""
        s = self.s
        p, yaw = s.robot.pose()[0], s.robot.yaw()
        wps = [(float(p[0]), float(p[1]), yaw), goal_world.as_tuple()]
        self.ex.run(Step(label, State.MOVE, start=lambda: s.move_path(wps, lambda xy: BASE.door_vmax),
                         done=lambda: not s.busy(), done_desc="직선 끝", timeout=PATH.move_timeout,
                         measure=lambda: s.robot.pose()[0][:2].round(3).tolist()))
        check_arrival(self.ex, s, label + " 도착", log=self.log)

    def _turn(self, label, yaw_world):
        s = self.s
        self.ex.run(Step(label, State.MOVE, start=lambda: s.turn_in_place(yaw_world, PATH.place_turn_yaw_tol),
                         done=lambda: not s.busy(), done_desc="회전 끝", timeout=PATH.move_timeout,
                         measure=lambda: dict(yaw_deg=round(math.degrees(s.robot.yaw()), 2))))
        check_arrival(self.ex, s, label + " 도착", log=self.log, yaw_tol=PATH.place_turn_yaw_tol)

    def _grasp_point(self):
        T = self.geo.base_pose(self.s.robot.pose()[0][:2], self.s.robot.yaw())
        j = self.s.pose()
        p, R = self.geo.kin.compute_forward_kinematics(NAMES.grasp_frame, self.geo.q(j["lift"], j["arm"], j["wrist_yaw"], j["wrist_pitch"]))
        return T @ _mat(np.asarray(p), np.asarray(R))

    def _item_rel(self, name):
        Tg = self._grasp_point()
        p = self.items.pos(name) + np.array([0.0, 0.0, self.cfg.item_half_height])
        return (np.linalg.inv(Tg) @ np.append(p, 1.0))[:3]

    def _on_step(self, dt):
        if getattr(self, "_torque", None) is not None:    # 토크 닫기: 매 스텝
            if self.cfg.couple_mode == "soft":
                q = self.s.robot.joint_positions(list(NAMES.fingers))
                e = float(q[1] - q[0])
                self.s.robot.joint_efforts(list(NAMES.fingers), [self._torque + self.cfg.k_sym * e, self._torque - self.cfg.k_sym * e])
            else:
                self.s.robot.joint_efforts([NAMES.fingers[0]], [self._torque])
        ld = getattr(self, "_lift_diag", None)
        if ld is not None:                              # [2026-11-29] 상승 중 0.25 s 마다 병 기울기, 손가락별 접촉 링크·접촉력
            ld["t"] += dt; ld["acc"] += dt
            if ld["acc"] >= self.cfg.carry_period:
                ld["acc"] = 0.0
                p, q = self.items.prims[ld["name"]].get_world_pose()
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (float(q[1]) ** 2 + float(q[2]) ** 2)))))
                sc = self._side_contacts(ld["name"])
                self._lift_rows.append(dict(t=round(ld["t"], 2), bottle_z=round(float(p[2]), 4), tilt_deg=round(tilt, 2),
                                            rel_mm=round(float(np.linalg.norm(self._rel_body(ld["name"]) - ld["rel0"])) * 1000, 1),
                                            left={k.replace("gripper_", ""): v for k, v in sc["left"]["forces"].items() if v > 0},
                                            right={k.replace("gripper_", ""): v for k, v in sc["right"]["forces"].items() if v > 0}))
        w = getattr(self, "_watch", None)
        if w is not None and self.s.error is None:      # [확정 2026-11-29] 운반 중 0.25 s 마다 병-그리퍼 상대 이동 < 1 cm
            w["acc"] += dt
            if w["acc"] >= self.cfg.carry_period:
                w["acc"] = 0.0
                d = float(np.linalg.norm(self._rel_body(w["name"]) - w["ref"]))
                w["max"] = max(w["max"], d)
                if d > self.cfg.carry_rel_tol:
                    self.s.error = dict(why="운반 중 생수 미끄러짐", rel_move_mm=round(d * 1000, 1), limit_mm=self.cfg.carry_rel_tol * 1000,
                                        bottle=np.round(self.items.pos(w["name"]), 3).tolist())
                    self.slip_fault = (w["spot"], w["name"])
        if self._carry is not None:                    # kinematic 부착: 그리퍼 자세를 따라감
            name, rel = self._carry
            self.items.set_pose_usd(name, self._grasp_point() @ rel)
        if self._diag is not None:
            self._diag_step(dt)
        if self._slip is None:
            return
        name, ref, mx = self._slip
        d = float(np.linalg.norm(self._item_rel(name) - ref))
        if d > mx:
            self._slip = (name, ref, d)

    def _slip_now(self):
        name, ref, mx = self._slip
        return float(np.linalg.norm(self._item_rel(name) - ref)), mx

    # ---------- 처리 ----------
    def handle(self, spot, view, rec):
        """반환 'done' (놓기 완료) 또는 'regrasp' (마찰 미끄러짐 -> SG 로 같은 시점부터 다시). 실패는 [FAIL]"""
        ex, s, cfg = self.ex, self.s, self.cfg
        dets = rec[3]
        for d in dets:                                 # 인터페이스 결과 {class, mask, score} -> 로그용 px
            d["px"] = int(np.asarray(d["mask"]).sum())
        det = max(dets, key=lambda d: d["px"])
        frame = self.insp.last_frame
        loc = localize(frame, det["mask"], s, self.geo)
        # [확정 2026-11-29] 위치 계산이 안 되거나(유효 깊이 점 < 30) 추정 위치가 차량 실내 상자 밖이면 '오검출(차량 밖)' 기록, 다음 시점으로
        why = None
        if loc is None:
            why = "위치 계산 안 됨 (유효 깊이 점 < 30)"
        else:
            vxy = self.vf.to_vehicle_xy(loc["center"][:2])
            b = self.cabin
            inside = b["x"][0] <= vxy[0] <= b["x"][1] and b["y"][0] <= vxy[1] <= b["y"][1] and b["z"][0] <= loc["z_grasp"] <= b["z"][1]
            if not inside:
                why = "추정 위치 차량 실내 상자 밖 (차량 %s, z %.3f)" % (np.round(vxy, 3).tolist(), loc["z_grasp"])
        if why is not None:
            self.false_dets.append(dict(spot=spot, view=view, cls=det["class"], conf=round(det["score"], 3), px=det["px"], why=why))
            self.log(f"[오검출(차량 밖)] {spot} 시점{view} {det['class']} {det['score']:.2f} {det['px']} px: {why} -> 다음 시점으로")
            return "false"
        gz = loc["z_grasp"]
        target = np.array([loc["center"][0], loc["center"][1], gz])
        name = self.items.nearest(target)
        truth = self.items.pos(name)
        self.log(f"[위험 물품] {spot} 시점{view} {det['class']} {det['score']:.2f}: 추정 중심 {np.round(target, 3).tolist()} "
                 f"(반지름 {loc['radius'] * 100:.1f} cm, 점 {loc['n']}) / 실제 {name} {np.round(truth, 3).tolist()} "
                 f"-> 수평 오차 {np.linalg.norm(truth[:2] - target[:2]) * 100:.1f} cm, 중심 3D 오차 {np.linalg.norm(truth + np.array([0, 0, cfg.item_half_height]) - target) * 100:.1f} cm  방법 {self.method}")
        if cfg.attach_mode == "physical":                    # [확정 2026-11-29] 병 몸통 가운데 높이 (어깨 아래)를 잡음
            target = np.array([target[0], target[1], loc["z_bottom"] + self._body_offset(name)])
            self.method = "physical"
        rec_out = dict(spot=spot, view=view, item=name, method=self.method, est=np.round(target, 3).tolist())
        # 1 빼냄
        for k, v in (("wrist_pitch", 0.0), ("wrist_yaw", 0.0), ("arm", 0.0)):
            self._joint(f"{spot} 집기 준비 {k} {v:.2f}", {k: v})
        # 2 도달
        xy, yaw = s.robot.pose()[0][:2], s.robot.yaw()
        sol = self.solver.solve(xy, yaw, target)
        self.log(f"[도달] {spot} {name}: {sol}")
        if sol["ok"] and abs(sol["wrist_yaw"]) > cfg.yaw_hold:      # [확정 2026-11-29] 손목 정면 집기만
            self.results.append(dict(rec_out, result="집기 보류(각도)", solve=sol))
            self.log(f"[집기 보류(각도)] {spot} 시점{view} {name}: 필요한 손목 yaw {sol['wrist_yaw']:+.3f} rad > {cfg.yaw_hold} -> 집지 않고 검문 계속")
            return "false"
        if not sol["ok"]:
            self.results.append(dict(rec_out, result="도달 불가", solve=sol))
        ex.check(sol["ok"], f"{spot} 집기 도달", "도달 가능 (리프트 0~1.2, 팔 0~0.52, 손목 한계 안, 잔차 <= %.0f mm)" % (cfg.solve_tol * 1000),
                 dict(result="도달 불가", **sol))
        # 3 집기
        from . import grasp_geom as _GGh
        dia, dsrc = item_collider(f"/World/Items/{name}", getattr(_GGh, "TARGET", ""))   # 잡는 충돌체 (몸통 또는 목)
        dref, _ = item_max_diameter(f"/World/Items/{cfg.contact_item_ref}")
        self.open_rad = finger_open_for(dia, dref)
        self.log(f"[손가락 벌림] {spot} {name}: 충돌체 최대 지름 {dia * 1000:.1f} mm ({dsrc.split('/')[-1]}) + 양쪽 {cfg.open_side_margin * 1000:.0f} mm "
                 f"-> {self.open_rad:.3f} rad (빈 간격 {finger_gap(self.open_rad, dref) * 1000:.1f} mm, 기준 물품 지름 {dref * 1000:.1f} mm)")
        if getattr(self, "drift", None) is not None:
            self.drift.stop(spot, "집기 시작")
        if cfg.attach_mode == "physical":
            self.physical_pick(spot, name, sol, dia, dref)
        else:
            n_ev = len(s.joints.events)
            for desc, tgt in ((f"{spot} 손가락 벌림 {self.open_rad:.3f}", {"gripper": self.open_rad}),
                              (f"{spot} 리프트 집기 높이 {sol['lift']:.3f}", {"lift": sol["lift"]}),
                              (f"{spot} 손목 yaw {sol['wrist_yaw']:.3f}", {"wrist_yaw": sol["wrist_yaw"]}),
                              (f"{spot} 팔 접근 {max(0.0, sol['arm'] - cfg.approach_back):.3f}", {"arm": max(0.0, sol["arm"] - cfg.approach_back)}),
                              (f"{spot} 팔 집기 {sol['arm']:.3f}", {"arm": sol["arm"]})):
                self._joint(desc, tgt)
                if "손가락 벌림" in desc or "팔 집기" in desc:
                    self._finger_log(spot, "벌림" if "손가락" in desc else "접근 끝", self.open_rad)
                # [버그 수정 2026-11-29] 접근 중 접촉 정지 -> 그 자리에서 [FAIL] (전에는 팔이 물러난 채 손가락을 닫음)
                ex.check(len(s.joints.events) == n_ev, "집기 접근", "접촉 정지 없음",
                         dict(spot=spot, step=desc, events=[vars(e) for e in s.joints.events[n_ev:]]))
            d_open = self._tip_dist()
            self._joint(f"{spot} 손가락 닫음", {"gripper": cfg.finger_close})
            ex.sim.run(cfg.close_settle_s)
            d_close = self._finger_log(spot, "닫음", cfg.finger_close)
            ex.check(d_close < d_open, f"{spot} 집기 확인", "닫음에서 손끝 링크 사이 거리가 작아짐 (명령 방향)",
                     dict(open_mm=round(d_open * 1000, 1), close_mm=round(d_close * 1000, 1)))
            fing = float(np.mean(s.robot.joint_positions(list(NAMES.fingers))))
            Tg = self._grasp_point()
            near = float(np.linalg.norm(self.items.pos(name)[:2] - Tg[:2, 3]))
            touch = {k: (round(f, 1), v) for k, (f, v) in s.contacts.item_force.items()}
            touched = any(any(p.startswith(f"/World/Items/{name}") for p in v) for _, v in touch.values())
            grasp_meas = dict(finger_rad=round(fing, 3), grasp_item_xy_cm=round(near * 100, 1), finger_contacts=touch)
            self.log(f"[집기 확인] {spot} {name}: {grasp_meas}")
            ex.check(fing >= cfg.closed_min and near <= cfg.near_max and touched, f"{spot} 집기 확인",
                     "손가락 사이 물체 (손가락 >= %.2f rad, 그리퍼-물품 <= %.0f cm, 손가락-물품 접촉)" % (cfg.closed_min, cfg.near_max * 100), grasp_meas)
            self._slip = (name, self._item_rel(name), 0.0)
            # 4 부착 -> 띄우고 팔 수축 [확정 2026-11-29 2차]: 마찰 띄우기 없음. 손가락 양쪽 끝 접촉 확인 직후(병이 손가락 사이 제자리) kinematic 부착
            tips = {k: v for k, v in s.contacts.item_force.items() if "fingertip" in k and any(p.startswith(f"/World/Items/{name}") for p in v[1])}
            ex.check(len(tips) == 2, f"{spot} kinematic 부착", "손가락 양쪽 끝이 생수에 닿아 있음 (부착 직전)",
                     dict(contacts={k: (round(f, 1), v) for k, (f, v) in s.contacts.item_force.items()}))
            # [확정 2026-11-29] 손끝 간격: 두 손끝 접촉점 사이 거리 = 물품 지름 +- tip_gap_tol 일 때만 부착
            pl = s.contacts.item_contact_point("gripper_fingertip_left_link", f"/World/Items/{name}")
            pr = s.contacts.item_contact_point("gripper_fingertip_right_link", f"/World/Items/{name}")
            gap = None if pl is None or pr is None else float(np.linalg.norm((pl - pr)[:2]))
            gm = dict(contact_gap_mm=None if gap is None else round(gap * 1000, 1), diameter_mm=round(dia * 1000, 1), tip_link_dist_mm=round(d_close * 1000, 1))
            self.log(f"[손끝 간격] {spot} {name}: {gm}")
            ex.check(gap is not None and abs(gap - dia) <= cfg.tip_gap_tol, "집기 확인", "손끝 간격 (두 손끝 접촉점 수평 거리 = 물품 지름 +- %.0f cm)" % (cfg.tip_gap_tol * 100), gm)
            self.grip_hold = self._angle_for_gap(dia, dref)
            self._attach(spot, name)
            self._diag_start(spot, name, "띄우기(부착)")
            self._joint(f"{spot} 리프트 띄움 +{cfg.lift_off:.2f}", {"lift": sol["lift"] + cfg.lift_off})
            self._diag_mark("팔 수축(부착)")
            self._joint(f"{spot} 물품 든 채 팔 수축", {"arm": 0.0})
            self._diag_stop()
            self._render_check(spot, name, "팔 수축 뒤")

        stage = []
        if self._slipped(spot, "팔 수축 뒤", stage, rec_out):
            return self._recover(spot, stage, rec_out)
        # 5 빠져나옴 -> 회전
        g = self.link.lay[spot]
        spot_w = self.vf.to_world(F.SPOTS[spot])
        out_w = F.Pose2(g["out_world"].x, g["out_world"].y, spot_w.yaw)
        self._move_line(f"{spot} 문 구간 빠져나옴", out_w); stage.append("exit")
        if self._slipped(spot, "빠져나온 뒤", stage, rec_out):
            return self._recover(spot, stage, rec_out)
        self._turn(f"{spot} 바구니 쪽 회전", g["heading_world"]); stage.append("turn")
        if self._slipped(spot, "회전 뒤", stage, rec_out):
            return self._recover(spot, stage, rec_out)
        # 6 바구니 로봇
        self.link.call_basket_robot(spot, tuple(round(v, 3) for v in g["basket_vehicle"]))
        ok = self.link.wait_basket_arrived(spot, timeout=PATH.arrive_timeout)
        ex.check(ok, f"{spot} 바구니 로봇", "도착", dict(prim=g["prim"]))
        self._base_settle(f"{spot} 놓기 자리")
        # 7 놓기
        hang = target[2] - loc["z_bottom"]             # 그리퍼 중심 - 병 바닥 (집은 높이 기준)
        bx, by = self.link.basket_center(spot)                       # 물리 시작 후 실제 바구니 (관절 반영)
        ptarget = np.array([bx, by, self.link.rim_measured(spot) + BASKETS.rim_margin + hang])
        xy, yaw = s.robot.pose()[0][:2], s.robot.yaw()
        psol = self.solver.solve(xy, yaw, ptarget)
        self.log(f"[놓기 계산] {spot}: 바구니 중심 {np.round(ptarget, 3).tolist()} -> {psol}")
        ex.check(psol["ok"], f"{spot} 놓기 도달", "도달 가능", psol)
        self._joint(f"{spot} 리프트 바구니 높이 {psol['lift']:.3f}", {"lift": psol["lift"]})
        self._joint(f"{spot} 손목 yaw {psol['wrist_yaw']:.3f}", {"wrist_yaw": psol["wrist_yaw"]})
        self._joint(f"{spot} 팔 바구니 위 {psol['arm']:.3f}", {"arm": psol["arm"]}); stage.append("extend")
        if self._slipped(spot, "바구니 위 (놓기 전)", stage, rec_out):
            return self._recover(spot, stage, rec_out)
        slip_d, slip_max = self._slip_now()
        if cfg.attach_mode == "physical":
            self._watch = None                         # 벌리면 병이 손에서 떨어지므로 운반 감시 끝
            self._slip = None
            self.torque_off()
            self._finger_log(spot, "놓기 전", self.close_target)
            self._joint(f"{spot} 손가락 벌림 (놓기)", {"gripper": self.open_rad})
            self._finger_log(spot, "놓기 벌림", self.open_rad)
            ex.sim.run(cfg.release_wait_s)
        else:
            d_hold = self._finger_log(spot, "놓기 전 (부착 중)", self.grip_hold)
            self._joint(f"{spot} 손가락 벌림 (놓기)", {"gripper": self.open_rad})
            d_rel = self._finger_log(spot, "놓기 벌림", self.open_rad)
            ex.check(d_rel - d_hold >= cfg.release_open_min, f"{spot} 놓기", "벌림에서 손끝 링크 사이 거리가 커짐 (부착 풀기 전)",
                     dict(hold_mm=round(d_hold * 1000, 1), open_mm=round(d_rel * 1000, 1)))
            self._detach(name)                             # 손끝이 벌어진 것을 확인한 뒤 동적 물체로
            self._slip = None
            ex.sim.run(cfg.release_settle_s)
        inb = self._in_basket(spot, name)
        self.log(f"[놓기 확인] {spot} {name}: {inb}")
        if not inb["inside"]:
            self.fail_dump(spot, name, "놓기 확인")
        ex.check(inb["inside"], f"{spot} 놓기 확인", "생수 위치: 바구니 내부 상자 (테두리 안쪽, 바닥 위 ~ 테두리 아래)", inb)
        # 8 돌아옴
        self._joint(f"{spot} 팔 수축 (놓은 뒤)", {"arm": 0.0})
        self._joint(f"{spot} 손목 정면", {"wrist_yaw": 0.0})
        self._joint(f"{spot} 리프트 이동 높이 {TRAVEL.lift_max:.2f} (이동 전)", {"lift": min(TRAVEL.lift_max, s.joints.actual("lift"))})
        self._turn(f"{spot} 자리 방향 회전", spot_w.yaw)
        self._move_line(f"{spot} 자리로 직선 진입", spot_w)
        self.results.append(dict(rec_out, result="놓기 완료", grasp="물리 집기" if cfg.attach_mode == "physical" else "kinematic 부착(시뮬레이션 처리)", slip_max_cm=round(slip_max * 100, 2),
                                 friction_slip_cm=None if self.friction_slip is None else round(self.friction_slip * 100, 2),
                                 basket=inb))
        self.log(f"[위험 물품 처리 완료] {spot} {name}: 방법 {self.method}, 운반 중 최대 미끄러짐 {slip_max * 100:.2f} cm")
        return "done"

    # ---------- 물리 집기 [확정 2026-11-29 3차] ----------
    def _body_offset(self, name):
        """병 원점(바닥) -> 잡는 충돌체 가운데 높이 [m] (장면 에셋에서 읽음). 잡는 충돌체 = grasp_geom.TARGET (없으면 가장 굵은 것)"""
        import omni.usd
        from pxr import UsdGeom
        from . import grasp_geom as GG
        dia, src = item_collider(f"/World/Items/{name}", getattr(GG, "TARGET", ""))
        st = omni.usd.get_context().get_stage()
        bc = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
        r = bc.ComputeRelativeBound(st.GetPrimAtPath(src), st.GetPrimAtPath(f"/World/Items/{name}")).ComputeAlignedRange()
        return float((r.GetMin()[2] + r.GetMax()[2]) / 2)

    def _joint_v(self, stage, targets, v):
        """속도를 지정한 관절 이동 (리프트 0.02 m/s, 팔 0.05 m/s 등)"""
        s = self.s

        def start():
            for k, t in targets.items():
                s.ramp_to(k, t, v=v)
        self.ex.run(Step(stage, State.SCAN, entry=lambda: s.base.still, entry_desc="베이스 정지", start=start,
                         done=lambda: not s.joints.busy() and not s.joints.escaping,
                         done_desc=", ".join("%s %.3f @ %.2f" % (k, t, v) for k, t in targets.items()), timeout=60.0,
                         measure=lambda: dict(joints=s.pose())))

    def _side_contacts(self, name):
        """손가락 양쪽: 링크별 생수 접촉력, 쪽마다 접촉점 평균 (손가락 안쪽 링크 포함)"""
        s = self.s
        pre = f"/World/Items/{name}"
        out = {}
        for side in ("left", "right"):
            links = (f"gripper_finger_{side}_link", f"gripper_fingertip_{side}_link", f"aruco_fingertip_{side}_link")
            forces = {l: round(s.contacts.item_force.get(l, (0.0, []))[0], 1) for l in links}
            pts = [p for p in (s.contacts.item_contact_point(l, pre) for l in links) if p is not None]
            out[side] = dict(forces=forces, touch=any(f > 0 for f in forces.values()) or bool(pts),
                             point=np.mean(pts, axis=0) if pts else None)
        return out

    def _tip_origins(self):
        from omni.physx import get_physx_interface
        px = get_physx_interface()
        return [np.asarray(px.get_rigidbody_transformation(self.s.robot.find(n))["position"], float)
                for n in ("gripper_fingertip_left_link", "gripper_fingertip_right_link")]

    def _bottle_body(self, name):
        return self.items.pos(name) + np.array([0.0, 0.0, self._body_off])

    def _rel_body(self, name):
        """병 몸통 가운데의 그리퍼 기준 위치"""
        return (np.linalg.inv(self._grasp_point()) @ np.append(self._bottle_body(name), 1.0))[:3]

    def fail_dump(self, spot, name, why):
        """실패 순간 기록: 손가락 각도 2개, 링크별 접촉력, 병-그리퍼 상대 위치, 손목 카메라 사진"""
        try:
            q = self.s.robot.joint_positions(list(NAMES.fingers))
            rel = self._rel_body(name) if getattr(self, "_body_off", None) is not None else None
            cont = self.s.contacts.all_contacts(1.0 / 60.0)
            frames = self.insp.cams.capture(("wrist",))
            paths = self.insp.cams.save(frames, self.insp.out, f"{spot}_FAIL_{why.replace(' ', '_').replace('/', '')}")
            self.log(f"[실패 기록] {spot} {name} ({why}): 손가락 {np.round(q, 4).tolist()}, 병-그리퍼 상대 {None if rel is None else np.round(rel, 4).tolist()}, "
                     f"사진 {paths[0]}")
            for link, row in sorted(cont.items()):
                if "roller" not in link and "wheel" not in link:
                    self.log(f"[실패 기록]     {link}: {row}")
        except Exception as e:                         # noqa: BLE001
            self.log(f"[실패 기록] 기록 중 오류 {e!r}")

    def _pfail(self, spot, name, stage, cond, meas):
        self.fail_dump(spot, name, stage)
        self.ex.check(False, stage, cond, meas)

    def settle_check(self, names=None):
        """[확정 2026-11-29] 물리 시작 후 2 s 자리 잡은 뒤: 속도 < 1 cm/s, 각속도 < 0.1 rad/s, 기울기 < 5°. 아니면 [FAIL] '생수 배치 / 떨림'"""
        cfg = self.cfg
        self.ex.sim.run(cfg.settle_s)
        for name in (names or list(SCENE.item_spot)):
            pr = self.items.prims[name]
            v = float(np.linalg.norm(pr.get_linear_velocity())); w = float(np.linalg.norm(pr.get_angular_velocity()))
            p, q = pr.get_world_pose()
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (float(q[1]) ** 2 + float(q[2]) ** 2)))))
            partners = set()
            sn = self.sensors.get(name)
            if sn is not None:
                fr = sn.get_current_frame()
                for c in fr.get("contacts", []) if fr.get("in_contact", False) else []:
                    for b in (str(c["body0"]), str(c["body1"])):
                        if not b.startswith(f"/World/Items/{name}"):
                            partners.add(b.split("/")[-1])
            meas = dict(item=name, pos=np.round(np.asarray(p, float), 4).tolist(), v_cm_s=round(v * 100, 2), w_rad_s=round(w, 3),
                        tilt_deg=round(tilt, 2), contacts=sorted(partners))
            self.log(f"[생수 배치] {meas}")
            self.ex.check(v < cfg.settle_v and w < cfg.settle_w and tilt < cfg.settle_tilt_deg, "생수 배치", "떨림 없음 (2 s 뒤 속도 < 1 cm/s, 각속도 < 0.1 rad/s, 기울기 < 5°)", meas)

    def physical_pick(self, spot, name, sol, dia, dref):
        """벌림 -> 간격 확인 -> 접근(손가락 안쪽까지) -> 지름 각도 - 조임 각도로 닫음 -> 확인 -> 3 cm 상승 -> 상대 이동 확인 -> 팔 수축(운반 감시 시작)"""
        ex, s, cfg = self.ex, self.s, self.cfg
        self._cur = (spot, name)
        self._body_off = self._body_offset(name)
        from . import grasp_geom as GG
        geo_c = getattr(GG, "RESULT", None)
        if geo_c is None or not geo_c.get("stable", True) or geo_c.get("depth") is None:
            self._pfail(spot, name, f"{spot} 접촉 기하", "현 오프셋 <= 3 mm 인 안정 깊이 (앞뒤 2 mm)", dict(result=None if geo_c is None else
                        {k: geo_c.get(k) for k in ("approx", "offset_pred", "cx", "samples")}))
        theta_d = geo_c["theta_contact"]                 # [확정 2026-11-29] 충돌체 기하에서 계산한 접촉 각도 (손끝 기준 보정값 대신)
        self.close_target = max(0.0, theta_d - cfg.squeeze_torque / cfg.finger_kp)
        depth = geo_c["depth"]
        self.log(f"[물리 집기] {spot} {name}: 지름 {dia * 1000:.1f} mm -> 접촉 각도(계산) {theta_d:.4f} rad, 조임 {cfg.squeeze_torque / cfg.finger_kp:.4f} rad "
                 f"-> 닫기 목표 {self.close_target:.4f} rad / 잡는 높이 = 병 바닥 + {self._body_off:.3f} m / 팔 +{depth * 1000:.1f} mm 더 넣음 "
                 f"(예측 현 오프셋 {geo_c['offset_pred'] * 1000:.2f} mm, 예측 접촉점 간격 {geo_c['gap_pred'] * 1000:.1f} mm)")
        # [확정 2026-11-29] 현 오프셋은 기록만 (통과 기준 아님)
        n_ev = len(s.joints.events)

        def stop_check(desc):
            ex.check(len(s.joints.events) == n_ev, "집기 접근", "접촉 정지 없음",
                     dict(spot=spot, step=desc, events=[vars(e) for e in s.joints.events[n_ev:]]))
        # 1) 벌림 -> 간격 확인  [확정 2026-11-29] 벌림 = 실제 잡는 자리(cx)에서 '지름 + 양쪽 15 mm' 원에 닿는 각도 (접촉 기하)
        th_open = GG.open_angle(geo_c["cx"], dia / 2 + cfg.open_side_margin)
        if th_open is None or th_open > cfg.finger_open:
            self._pfail(spot, name, f"{spot} 집기 준비", "벌림 각도 (지름 + 양쪽 %.0f mm) <= 손가락 상한 %.2f rad" % (cfg.open_side_margin * 1000, cfg.finger_open),
                        dict(open_rad=th_open, cx=geo_c["cx"]))
        self.open_rad = th_open
        self._joint(f"{spot} 손가락 벌림 {self.open_rad:.3f}", {"gripper": self.open_rad})
        q = s.robot.joint_positions(list(NAMES.fingers))
        clr = GG.clearance_along(float(min(q)), geo_c["cx"], geo_c["cx"] + cfg.approach_back + geo_c["depth"], dia / 2)
        self._finger_log(spot, "벌림", self.open_rad)
        self.log(f"[집기 준비] {spot} {name}: 벌림 {self.open_rad:.4f} rad (잡는 자리 x {geo_c['cx']:.3f} 에서 지름 + 양쪽 {cfg.open_side_margin * 1000:.0f} mm), "
                 f"접근 경로 최소 여유 {clr * 1000:.1f} mm (한쪽, 기준 {cfg.pre_gap_extra / 2 * 1000:.0f} mm = 지름 + {cfg.pre_gap_extra * 100:.0f} cm)")
        if clr < cfg.pre_gap_extra / 2:
            self._pfail(spot, name, f"{spot} 집기 준비", "접근 전 간격 >= 지름 + %.0f cm (접근 경로 한쪽 여유 >= %.0f mm)" % (cfg.pre_gap_extra * 100, cfg.pre_gap_extra / 2 * 1000),
                        dict(clear_mm=round(clr * 1000, 1), open_rad=round(self.open_rad, 4)))
        arm_in = sol["arm"] + depth
        if not (JOINTS.arm.lo <= arm_in <= JOINTS.arm.hi):
            self._pfail(spot, name, f"{spot} 접촉 기하", "필요한 팔 길이가 도달 범위 안 (0 ~ %.2f m)" % JOINTS.arm.hi,
                        dict(arm_solve=sol["arm"], depth_mm=round(depth * 1000, 1), arm_needed=round(arm_in, 4)))
        for desc, tgt in ((f"{spot} 리프트 집기 높이 {sol['lift']:.3f}", {"lift": sol["lift"]}),
                          (f"{spot} 손목 yaw {sol['wrist_yaw']:.3f}", {"wrist_yaw": sol["wrist_yaw"]}),
                          (f"{spot} 팔 접근 {max(0.0, sol['arm'] - cfg.approach_back):.3f}", {"arm": max(0.0, sol["arm"] - cfg.approach_back)}),
                          (f"{spot} 팔 집기 (손가락 안쪽까지) {arm_in:.3f}", {"arm": arm_in})):
            self._joint(desc, tgt)
            stop_check(desc)
        self._finger_log(spot, "접근 끝", self.open_rad)
        # 2) 닫음 -> 0.5 s   [확정 2026-11-29 5차] 묶은 손가락이면 목표 각도 없이 일정 토크로 닫음 (병이 막는 곳에서 멈춤)
        if cfg.couple_mode:
            self.torque_on(cfg.grip_torque)
            tw = self._wait_fingers_still(cfg.close_settle_max_s)
            ex.sim.run(cfg.close_wait_s)
            self._finger_log(spot, f"닫음 (토크 {cfg.grip_torque} N·m, {tw:.1f} s 뒤 멈춤)", float("nan"))
        else:
            self._joint(f"{spot} 손가락 닫음 (목표 {self.close_target:.4f})", {"gripper": self.close_target})
            ex.sim.run(cfg.close_wait_s)
            self._finger_log(spot, "닫음", self.close_target)
        q = s.robot.joint_positions(list(NAMES.fingers))
        sc = self._side_contacts(name)
        gap = None if sc["left"]["point"] is None or sc["right"]["point"] is None else float(np.linalg.norm((sc["left"]["point"] - sc["right"]["point"])[:2]))
        tl, tr = self._tip_origins()
        c = self._bottle_body(name)
        u = (tr - tl)[:2]; nu = float(np.linalg.norm(u))
        line_d = abs(float(np.cross(u / max(nu, 1e-9), (c - tl)[:2]))) if nu > 1e-6 else None
        meas = dict(finger_rad=np.round(q, 4).tolist(), diff_rad=round(abs(float(q[0] - q[1])), 4),
                    contacts={k: v["forces"] for k, v in sc.items()}, contact_gap_mm=None if gap is None else round(gap * 1000, 1),
                    diameter_mm=round(dia * 1000, 1), center_to_tip_line_cm=None if line_d is None else round(line_d * 100, 2))
        meas["approach_target_offset_cm"] = 0.0           # [2026-11-29] 접근 목표는 병 가운데 (0 cm), 실제 오프셋은 center_to_tip_line_cm
        chord = None
        if sc["left"]["point"] is not None and sc["right"]["point"] is not None:
            pl2, pr2 = sc["left"]["point"][:2], sc["right"]["point"][:2]
            uu = pr2 - pl2
            if float(np.linalg.norm(uu)) > 1e-9:
                chord = abs(float(np.cross(uu / np.linalg.norm(uu), c[:2] - pl2)))
        meas["chord_offset_mm"] = None if chord is None else round(chord * 1000, 2)
        meas["chord_offset_pred_mm"] = round(geo_c["offset_pred"] * 1000, 2)
        meas["gap_pred_mm"] = round(geo_c["gap_pred"] * 1000, 1)
        self.log(f"[집기 확인] {spot} {name}: {meas}")
        # [확정 2026-11-29] 통과 기준은 상승 확인만. 닫은 뒤 값(접촉 링크·힘·간격·현 오프셋·선 거리·각도 차)은 기록만
        ok = True
        if not ok:
            self._pfail(spot, name, f"{spot} 집기 확인", "두 손가락 접촉 + 손끝 간격 지름 +- %.0f cm + 현 오프셋 <= 3 mm + 병 중심-손끝선 <= %.0f cm + 손가락 각도 차 < %.2f rad"
                        % (cfg.tip_gap_tol * 100, cfg.line_tol * 100, cfg.finger_diff_tol), meas)
        self._save_wrist(spot, "after_close")
        # 3) 3 cm 수직 상승 (0.02 m/s) -> 1 s -> 상대 이동 < 5 mm   [0.25 s 마다 병 기울기·손가락별 접촉 링크·접촉력 기록]
        rel0 = self._rel_body(name)
        self._lift_rows = []
        self._lift_diag = dict(name=name, acc=cfg.carry_period, t=0.0, rel0=rel0)
        self._joint_v(f"{spot} 리프트 상승 +{cfg.lift_test:.2f} (집기 확인)", {"lift": sol["lift"] + cfg.lift_test}, cfg.lift_test_speed)
        ex.sim.run(cfg.lift_hold_s)
        self._lift_diag = None
        d = float(np.linalg.norm(self._rel_body(name) - rel0))
        _p, _q = self.items.prims[name].get_world_pose()
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (float(_q[1]) ** 2 + float(_q[2]) ** 2)))))
        lift_meas = dict(rel_move_mm=round(d * 1000, 1), tilt_deg=round(tilt, 2), bottle_z=round(float(self.items.pos(name)[2]), 3), finger_rad=np.round(s.robot.joint_positions(list(NAMES.fingers)), 4).tolist(),
                         contacts={k: v["forces"] for k, v in self._side_contacts(name).items()})
        self.log(f"[상승 확인] {spot} {name}: {lift_meas}")
        self._save_wrist(spot, "after_lift")
        for r in self._lift_rows:
            self.log("[상승 기록]     ", r)
        if d >= cfg.lift_rel_tol or tilt >= cfg.settle_tilt_deg:
            self._pfail(spot, name, f"{spot} 상승 확인", "3 cm 상승 1 s 뒤 병-그리퍼 상대 이동 < %.0f mm + 병 기울기 < %.0f°" % (cfg.lift_rel_tol * 1000, cfg.settle_tilt_deg), lift_meas)
        # 4) 팔 수축 (0.05 m/s), 운반 중 0.25 s 마다 상대 이동 < 1 cm (넘으면 즉시 멈춤)
        self._slip = (name, self._item_rel(name), 0.0)
        self._watch = dict(name=name, spot=spot, ref=self._rel_body(name), acc=0.0, max=0.0)
        self._joint_v(f"{spot} 생수 든 채 팔 수축", {"arm": 0.0}, cfg.retract_speed)
        self.log(f"[운반 감시] {spot} {name}: 팔 수축 뒤 상대 이동 최대 {self._watch['max'] * 1000:.1f} mm (기준 {cfg.carry_rel_tol * 1000:.0f} mm)")

    # ---------- 묶은 손가락 토크 닫기 [확정 2026-11-29 5차] ----------
    def torque_on(self, tau):
        """힘 제어로 닫기. soft: 두 손가락 강성 0, 매 스텝 τ_L = τ_g + k(θR-θL), τ_R = τ_g - k(θR-θL) (두 관절 모두 + 가 벌림이라 부호 대응 그대로)
        mimic: 왼손가락만 강성 0 + 토크 (오른손가락은 모방 관절)"""
        s = self.s
        F = list(NAMES.fingers) if self.cfg.couple_mode == "soft" else [NAMES.fingers[0]]
        self._kp_saved = (F, s.robot.joint_gains(F))
        s.robot.set_joint_gains(F, [0.0] * len(F), self._kp_saved[1][1])
        self._torque = -abs(float(tau))              # 닫는 쪽 = 각도 감소
        self.log(f"[토크 닫기] 켬 ({self.cfg.couple_mode}): 강성 {np.round(self._kp_saved[1][0], 1).tolist()} -> 0, 쥐는 토크 {self._torque:+.2f} N·m, k_sym {self.cfg.k_sym}")

    def torque_off(self):
        s = self.s
        if getattr(self, "_torque", None) is None:
            return
        self._torque = None
        F, (kp, kd) = self._kp_saved
        q = s.robot.joint_positions(list(NAMES.fingers))
        s.robot.joint_efforts(F, [0.0] * len(F))
        s.ramp_to("gripper", float(np.mean(q)))       # 위치 목표를 지금 각도로 맞춘 뒤 강성 복원 (튀지 않게)
        s.robot.set_joint_gains(F, kp, kd)
        self.log(f"[토크 닫기] 끔: 강성 {np.round(kp, 1).tolist()} 복원, 위치 {np.round(q, 4).tolist()} rad")

    def _wait_fingers_still(self, tmax):
        t, last = 0.0, None
        while t < tmax:
            self.ex.sim.run(0.1); t += 0.1
            q = self.s.robot.joint_positions(list(NAMES.fingers))
            if last is not None and float(np.max(np.abs(q - last))) < 0.0005:
                break
            last = q
        return t

    def _save_wrist(self, spot, tag):
        frames = self.insp.cams.capture(("wrist",))
        p = self.insp.cams.save(frames, self.insp.out, f"{spot}_grasp_{tag}")
        self.log(f"[사진] {spot} {tag}: {p[0]}")

    # ---------- 화면 기준 확인 [2026-11-29] ----------
    def _render_check(self, spot, name, when):
        """손목 카메라 분할 영상에 생수가 보이고(손가락 사이), 화면(USD) 위치와 물리 위치가 1 cm 안에서 같은지"""
        frames = self.insp.cams.capture(("wrist",))
        self.insp.cams.save(frames, self.insp.out, f"{spot}_grasp_check")
        ids, id2path = frames["wrist"].get("instance", (None, {}))
        root = f"/World/Items/{name}"
        px, cu, cv = 0, None, None
        if ids is not None:
            hit = [int(k) for k, p in id2path.items() if str(p) == root or str(p).startswith(root + "/")]
            m = np.isin(ids, hit)
            px = int(m.sum())
            if px:
                ys, xs = np.nonzero(m); cu, cv = int(xs.mean()), int(ys.mean())
        du = float(np.linalg.norm(self.items.usd_pos(name) - self.items.pos(name)))
        meas = dict(when=when, bottle_px=px, centroid=(cu, cv), usd_vs_physics_cm=round(du * 100, 2))
        self.log(f"[화면 확인] {spot} {name}: {meas}")
        self.ex.check(px >= 300 and du <= 0.01, f"{spot} 집기 확인", "화면: 손목 카메라에 생수가 보임 (>= 300 px) + 화면 위치 = 물리 위치 (1 cm)", meas)

    # ---------- 손가락 기록 [확정 2026-11-29] ----------
    def _angle_for_gap(self, dia, dref):
        """빈 간격 = 물품 지름 이 되는 손가락 각도 (부착 중 두 손가락을 같은 각도로 유지)"""
        lo, hi = 0.0, self.cfg.finger_open
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if finger_gap(mid, dref) < dia else (lo, mid)
        return (lo + hi) / 2

    def _tip_dist(self):
        from omni.physx import get_physx_interface
        px = get_physx_interface()
        a, b = (np.asarray(px.get_rigidbody_transformation(self.s.robot.find(n))["position"], float)
                for n in ("gripper_fingertip_left_link", "gripper_fingertip_right_link"))
        return float(np.linalg.norm(a - b))

    def _finger_log(self, spot, label, target):
        q = self.s.robot.joint_positions(list(NAMES.fingers))
        d = self._tip_dist()
        self.finger_rows.append(dict(spot=spot, step=label, target=[round(float(target), 3)] * 2, actual=np.round(q, 4).tolist(), tip_dist_mm=round(d * 1000, 1)))
        self.log(f"[손가락] {spot} {label}: 목표 [{target:.3f}, {target:.3f}] 실제 {np.round(q, 4).tolist()} 손끝 링크 사이 {d * 1000:.1f} mm")
        return d

    # ---------- kinematic 부착 (시뮬레이션 처리) ----------
    def _attach(self, spot, name):
        rel = np.linalg.inv(self._grasp_point()) @ self.items.pose(name)
        self.items.set_kinematic(name, True)
        self._carry = (name, rel)
        self._slip = (name, self._item_rel(name), 0.0)    # 부착 뒤 미끄러짐 기준 다시 잡음 (부착 전 마찰 미끄러짐은 따로 기록)
        # [확정 2026-11-29 2차] 부착 중 생수-로봇 링크 충돌 끔 (필터 쌍). 손가락은 벌리지 않고 지금 각도로 유지 (놓을 때만 엶)
        self._filter_robot(name, True)
        # [버그 수정 2026-11-29] 전에는 왼쪽 손가락 값 하나(두 손가락이 같이 돌면 0.5)로 두 손가락을 잡아 집는 순간 188 mm 로 펼쳐짐.
        #   -> 물품 지름에 맞는 같은 각도로 두 손가락을 유지 (생수는 kinematic·충돌 꺼짐이라 밀지 않음)
        self.s.ramp_to("gripper", self.grip_hold)
        self.log(f"[집기] {spot} {name}: 부착 중 손가락 유지 {self.grip_hold:.3f} rad (물품 지름 간격)")
        self.log(f"[집기] {spot} {name}: kinematic 부착 (시뮬레이션 처리), 그리퍼 기준 위치 {np.round(rel[:3, 3], 3).tolist()}")

    def _detach(self, name):
        if self._carry is not None:
            self._carry = None
            self.items.set_kinematic(name, False)
            self._filter_robot(name, False)
            self.log(f"[집기] {name}: 부착 해제 -> 동적 물체, 생수-로봇 충돌 다시 켬")

    def _filter_robot(self, name, on):
        """생수 <-> 로봇 강체 링크 충돌 필터 쌍 (UsdPhysics.FilteredPairsAPI, 실행 중 장면에만. 원본 USD 저장 안 함)"""
        import omni.usd
        from pxr import Usd, UsdPhysics
        st = omni.usd.get_context().get_stage()
        prim = st.GetPrimAtPath(f"/World/Items/{name}")
        api = UsdPhysics.FilteredPairsAPI.Apply(prim)
        rel = api.CreateFilteredPairsRel()
        if on:
            links = [p.GetPath() for p in Usd.PrimRange(st.GetPrimAtPath(self.s.robot.root)) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            rel.SetTargets(links)
            self.log(f"[집기] {name}: 생수-로봇 충돌 끔 (필터 쌍 {len(links)} 링크)")
        else:
            rel.ClearTargets(True)

    # ---------- 원인 기록 (동작 안 바꿈) ----------
    def _diag_start(self, spot, name, phase):
        self._diag = dict(spot=spot, name=name, phase=phase, t=0.0, acc=self.cfg.diag_period, rows=[])

    def _diag_mark(self, phase):
        if self._diag is not None:
            self._diag["phase"] = phase

    def _diag_step(self, dt):
        d = self._diag
        d["t"] += dt; d["acc"] += dt
        if d["acc"] < self.cfg.diag_period:
            return
        d["acc"] = 0.0
        f = self.s.robot.joint_positions(NAMES.fingers)
        cf = {k.replace("gripper_", ""): round(self.s.contacts.item_force.get(k, (0.0, []))[0], 1) for k in NAMES.finger_links}
        veh = 0.0
        sn = self.sensors.get(d["name"])
        if sn is not None:
            fr = sn.get_current_frame()
            imp = np.zeros(3)
            for c in fr.get("contacts", []) if fr.get("in_contact", False) else []:
                if str(c["body0"]).startswith("/World/Vehicles") or str(c["body1"]).startswith("/World/Vehicles"):
                    imp += np.asarray(c["impulse"], float)
            veh = round(float(np.linalg.norm(imp)) * 60.0, 1)
        sl = round(self._slip_now()[0] * 100, 2) if self._slip else None
        d["rows"].append(dict(t=round(d["t"], 2), phase=d["phase"], finger_rad=np.round(f, 3).tolist(), contact_N=cf, bottle_vehicle_N=veh, slip_cm=sl))

    def _diag_stop(self):
        d, self._diag = self._diag, None
        self.diag_log.append((d["spot"], d["name"], d["rows"]))
        self.log(f"[원인 기록] {d['spot']} {d['name']} 띄우기·팔 수축 (0.25 s 간격, 손가락 각도 / 손가락 링크별 생수 접촉력 / 생수-차량 접촉력 / 미끄러짐):")
        for r in d["rows"]:
            self.log("[원인 기록]    ", r)

    def _slipped(self, spot, when, stage, rec_out):
        d, mx = self._slip_now()
        self.log(f"[미끄러짐] {spot} {when}: 지금 {d * 100:.2f} cm, 최대 {mx * 100:.2f} cm (방법 {self.method})")
        if max(d, mx) <= self.cfg.slip_fail:
            return False
        if self.method in ("surface", "kinematic"):
            self.results.append(dict(rec_out, result=f"{self.method} 미끄러짐", slip_cm=round(max(d, mx) * 100, 2), when=when))
            self.ex.check(False, f"{spot} 운반 ({when})", "부착한 물품 미끄러짐 <= %.0f cm" % (self.cfg.slip_fail * 100),
                          dict(slip_cm=round(max(d, mx) * 100, 2), method=self.method))
        self.friction_slip = max(d, mx)
        self.results.append(dict(rec_out, result="마찰 미끄러짐 -> SG 전환", slip_cm=round(self.friction_slip * 100, 2), when=when))
        self.log(f"[집기 전환] {spot}: 손가락 마찰 미끄러짐 {self.friction_slip * 100:.2f} cm ({when}) -> Surface Gripper 로 같은 시점부터 다시")
        return True

    def _recover(self, spot, stage, rec_out):
        """마찰 실패: 손가락 벌림 -> 팔 수축 -> (돌았으면) 다시 회전 -> (나왔으면) 자리로 진입. 호출 쪽이 같은 시점부터 다시 검사"""
        self._slip = None
        self._joint(f"{spot} 손가락 벌림 (전환)", {"gripper": self.open_rad})
        self._joint(f"{spot} 팔 수축 (전환)", {"arm": 0.0})
        self._joint(f"{spot} 손목 정면 (전환)", {"wrist_yaw": 0.0})
        self._joint(f"{spot} 리프트 이동 높이 (전환)", {"lift": min(TRAVEL.lift_max, self.s.joints.actual("lift"))})
        spot_w = self.vf.to_world(F.SPOTS[spot])
        if "turn" in stage:
            self._turn(f"{spot} 자리 방향 회전 (전환)", spot_w.yaw)
        if "exit" in stage:
            self._move_line(f"{spot} 자리로 직선 진입 (전환)", spot_w)
        self.method = "surface"
        return "regrasp"

    def _in_basket(self, spot, name, cfg=BASKETS):
        p = self.items.pos(name)
        bx, by = self.link.basket_center(spot)
        h = self.link.lay[spot]["heading_world"]
        d = p[:2] - np.array([bx, by])
        lx, ly = math.cos(h) * d[0] + math.sin(h) * d[1], -math.sin(h) * d[0] + math.cos(h) * d[1]
        floor = self._basket_floor(spot, bx, by)
        inside = abs(lx) <= cfg.basket_half[0] and abs(ly) <= cfg.basket_half[1] and p[2] < self.link.rim_z(spot) and \
            (floor is None or p[2] >= floor - 0.02)
        return dict(inside=bool(inside), local_xy_cm=(round(lx * 100, 1), round(ly * 100, 1)), z=round(float(p[2]), 3),
                    bottle_xyz=np.round(p, 3).tolist(), basket_floor_z=None if floor is None else round(floor, 3), rim_z=round(self.link.rim_z(spot), 3))

    def _basket_floor(self, spot, bx, by):
        """바구니 바닥 높이: 가운데에서 15 cm 옆을 위에서 아래로 (생수를 피해) 레이캐스트, 바구니 충돌체 첫 면"""
        from omni.physx import get_physx_scene_query_interface
        hits = []

        def cb(h):
            hits.append((float(h.distance), str(h.collision), float(h.position[2])))
            return True
        get_physx_scene_query_interface().raycast_all((bx + 0.15, by, 2.0), (0, 0, -1), 2.5, cb)
        hits = sorted(h for h in hits if h[1].startswith(self.link.lay[spot]["prim"]) and "lynx" not in h[1])
        return hits[0][2] if hits else None
