"""정적 충돌 검사 (시뮬레이션 스텝 없이)

로봇: 링크마다 충돌 메쉬를 감싸는 링크 좌표계 상자(OBB)
      자세는 Lula FK (v6 omni URDF + lula/stretch4_robot_description.yaml)
주변: PhysX 장면 질의 overlap_box 로 차량(문 열린 상태) 충돌체와 겹침 검사
      바닥과 로봇 자기 자신은 제외
"""
import math
import os
import numpy as np
from .config import NAMES, TRAVEL, STATIC, GUARD, ASSET

BOX_MARGIN = 0.01     # [선정] 상자 여유 [m] (보수적으로 조금 크게)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LULA_DESC = ASSET.path("lula/stretch4_robot_description.yaml")
URDF = ASSET.path(ASSET.urdf)            # [확정] v6 omni URDF (질량 보정, 링크·관절 이름 원본과 같음, 롤러는 cspace 밖 = 고정)


def _mat(pos, R):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = pos
    return T


def _usd_to_np(m):
    """Gf.Matrix4d (행벡터 규약) -> numpy 열벡터 규약 4x4"""
    return np.array(m).T


class RobotGeometry:
    """링크 OBB + Lula FK 로 임의 자세의 링크 상자를 월드 좌표로 계산"""

    def __init__(self, robot, margin=BOX_MARGIN):
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
        self.robot, self.margin = robot, margin
        self.kin = LulaKinematicsSolver(robot_description_path=LULA_DESC, urdf_path=URDF)
        self.kin.bfgs_orientation_weight = 0.3   # [선정] 기본 100 은 방향을 너무 강하게 맞춰 옆 오차 1 cm 이상에서 실패
        self.cspace = self.kin.get_joint_names()
        self.frames = set(self.kin.get_all_frame_names())
        self.boxes = self._link_boxes()
        self.T_top_base = self._top_to_base_link()

    # ---------- 준비 ----------
    def _link_boxes(self):
        """링크 이름 -> (상자 중심, 반 길이)  링크 좌표계, 충돌체들의 합집합"""
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics, Gf
        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                           UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
        boxes = {}
        for link in Usd.PrimRange(stage.GetPrimAtPath(self.robot.root)):
            if not link.HasAPI(UsdPhysics.RigidBodyAPI) or link.GetName() not in self.frames:
                continue
            rng = Gf.Range3d()
            for c in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
                # 충돌 API 는 메쉬의 부모 Xform 에 붙어 있음 (임포터 구조) -> 그 하위 전체 범위
                if c.HasAPI(UsdPhysics.CollisionAPI):
                    rng.UnionWith(cache.ComputeRelativeBound(c, link).ComputeAlignedRange())
            if not rng.IsEmpty():
                lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
                boxes[link.GetName()] = ((lo + hi) / 2, (hi - lo) / 2 + self.margin)
        if not boxes:
            raise RuntimeError("충돌 상자를 하나도 만들지 못함 (검사 무효)")
        return boxes

    def _top_to_base_link(self):
        import omni.usd
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        xc = UsdGeom.XformCache()
        top = _usd_to_np(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(self.robot.root)))
        base = _usd_to_np(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(self.robot.find(NAMES.base_link))))
        return np.linalg.inv(top) @ base

    # ---------- 자세 ----------
    def q(self, lift, arm, wrist_yaw=0.0, pitch=0.0, roll=0.0):
        values = {"lift_joint": lift, "wrist_yaw_joint": wrist_yaw, "wrist_pitch_joint": pitch,
                  "wrist_roll_joint": roll, **{j: arm / 4 for j in NAMES.arm}}
        return np.array([values[n] for n in self.cspace])

    def base_pose(self, xy, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        T_top = np.eye(4); T_top[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T_top[:3, 3] = [xy[0], xy[1], 0.002]
        return T_top @ self.T_top_base

    # 손가락 관절은 Lula 에서 0 으로 고정 -> 벌린 상태는 관절 프레임(손가락 링크 원점, z 축) 기준으로 직접 돌림 [2026-11-29]
    FINGER_CHAINS = (("gripper_finger_left_link", ("gripper_finger_left_link", "gripper_fingertip_left_link")),
                     ("gripper_finger_right_link", ("gripper_finger_right_link", "gripper_fingertip_right_link")))

    def link_boxes_world(self, xy, yaw, q, links=None, finger=None):
        """[(링크, 중심, 반 길이, 회전행렬)]. finger: 손가락 관절 각도 [rad] (None = Lula 고정값 0)"""
        T_wb = self.base_pose(xy, yaw)
        Tl = {}
        for name in self.boxes:
            if links is not None and name not in links:
                continue
            p, R = self.kin.compute_forward_kinematics(name, q)
            Tl[name] = T_wb @ _mat(np.asarray(p), np.asarray(R))
        if finger:
            c, s = math.cos(finger), math.sin(finger)
            Rz = np.eye(4); Rz[:2, :2] = [[c, -s], [s, c]]
            for joint_link, chain in self.FINGER_CHAINS:
                p, R = self.kin.compute_forward_kinematics(joint_link, q)
                J = T_wb @ _mat(np.asarray(p), np.asarray(R))
                M = J @ Rz @ np.linalg.inv(J)
                for name in chain:
                    if name in Tl:
                        Tl[name] = M @ Tl[name]
        out = []
        for name, T in Tl.items():
            c_, h = self.boxes[name]
            out.append((name, (T @ np.append(c_, 1.0))[:3], h, T[:3, :3]))
        return out

    def frame_world(self, xy, yaw, q, frame):
        p, R = self.kin.compute_forward_kinematics(frame, q)
        return (self.base_pose(xy, yaw) @ _mat(np.asarray(p), np.asarray(R)))[:3, 3]

    # ---------- 도달 ----------
    def reach(self, xy, yaw, target_world, warm=None):
        """그리퍼 수평(베이스 +x 방향)으로 target 에 닿는 cspace 해. (성공, q)"""
        T_bw = np.linalg.inv(self.base_pose(xy, yaw))
        tb = (T_bw @ np.append(np.asarray(target_world, float), 1.0))[:3]
        warm = self.q(0.5, 0.0) if warm is None else warm
        q, ok = self.kin.compute_inverse_kinematics(NAMES.grasp_frame, tb, np.array([1.0, 0.0, 0.0, 0.0]),
                                                    warm_start=warm, position_tolerance=0.01,
                                                    orientation_tolerance=0.15)
        return bool(ok), np.asarray(q)

    def footprint_radius(self, q, links=None):
        """주어진 자세에서 그리퍼 링크 상자 꼭짓점의 베이스 중심 기준 최대 수평 거리"""
        worst = 0.0
        for name, c, h, R in self.link_boxes_world((0.0, 0.0), 0.0, q, links):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        p = c + R @ (h * np.array([sx, sy, sz]))
                        worst = max(worst, float(np.hypot(p[0], p[1])))
        return worst


def obb_overlap(a, b):
    """두 상자(중심, 반 길이, 회전행렬)의 겹침: 분리축 정리(SAT), 15 개 축"""
    (ca, ha, Ra), (cb, hb, Rb) = a, b
    d = cb - ca
    axes = [Ra[:, i] for i in range(3)] + [Rb[:, i] for i in range(3)]
    axes += [np.cross(Ra[:, i], Rb[:, j]) for i in range(3) for j in range(3)]
    for ax in axes:
        n = np.linalg.norm(ax)
        if n < 1e-9:
            continue
        ax = ax / n
        ra = sum(ha[i] * abs(Ra[:, i] @ ax) for i in range(3))
        rb = sum(hb[i] * abs(Rb[:, i] @ ax) for i in range(3))
        if abs(d @ ax) > ra + rb:
            return False
    return True


def self_hits(boxes, movers, others):
    """movers 링크 상자가 others 링크 상자와 겹치는 쌍 (자기 충돌은 꺼져 있어 물리로는 안 잡히므로 정적으로 확인)"""
    by = {n: (c, h, R) for n, c, h, R in boxes}
    return [(m, o) for m in movers if m in by for o in others if o in by and obb_overlap(by[m], by[o])]


class OverlapChecker:
    """PhysX overlap_box: 로봇 링크 상자와 겹치는 (로봇·바닥 제외) 충돌체"""

    def __init__(self, robot):
        from omni.physx import get_physx_scene_query_interface
        self.sq = get_physx_scene_query_interface()
        self.robot = robot

    def radius_hits(self, xy, radius, z_levels):
        """로봇 반지름 원기둥 근사: 중심 (x, y) 에 반지름 radius 구를 여러 높이로 쌓아 겹침 검사"""
        import carb
        found = set()

        def report(hit):
            path = hit.rigid_body or hit.collision
            if not self.robot.owns(path) and not any(path.startswith(g) for g in GUARD.ground_prefixes):
                found.add(path)
            return True
        for z in z_levels:
            self.sq.overlap_sphere(float(radius), carb.Float3(float(xy[0]), float(xy[1]), float(z)), report, False)
        return sorted(found)

    def clearance(self, boxes, targets, max_d, iters=7):
        """상자들과 targets(프림 경로 접두사) 사이 최소 거리를 max_d 까지 찾음.
        상자를 d 만큼 키워 겹치는지 보는 이분 탐색 (상자로 재므로 실제보다 짧게 나오는 보수적 값).
        반환: (최소 거리, 링크, 상대)  max_d 이상이면 (max_d, None, None)"""
        best = (max_d, None, None)
        for name, c, h, R in boxes:
            hit = self._hits_one(c, h + max_d, R, targets)
            if not hit:
                continue
            lo, hi = 0.0, max_d
            for _ in range(iters):
                mid = (lo + hi) / 2
                if self._hits_one(c, h + mid, R, targets):
                    hi = mid
                else:
                    lo = mid
            if lo < best[0]:
                best = (lo, name, (self._hits_one(c, h + hi, R, targets) or hit)[0])
        return best

    def _hits_one(self, c, h, R, targets):
        import carb
        from pxr import Gf
        q = Gf.Matrix3d(*R.T.flatten().tolist()).ExtractRotation().GetQuat()
        im = q.GetImaginary()
        found = []

        def report(hit):
            path = hit.rigid_body or hit.collision
            if any(path.startswith(t) for t in targets):
                found.append(path)
            return True
        self.sq.overlap_box(carb.Float3(*h.tolist()), carb.Float3(*c.tolist()),
                            carb.Float4(im[0], im[1], im[2], q.GetReal()), report, False)
        return found

    def hits(self, boxes):
        import carb
        from pxr import Gf
        found = {}
        for name, c, h, R in boxes:
            q = Gf.Matrix3d(*R.T.flatten().tolist()).ExtractRotation().GetQuat()
            im = q.GetImaginary()
            others = []

            def report(hit):
                path = hit.rigid_body or hit.collision
                if not self.robot.owns(path) and not any(path.startswith(g) for g in GUARD.ground_prefixes):
                    others.append(path)
                return True
            self.sq.overlap_box(carb.Float3(*h.tolist()), carb.Float3(*c.tolist()),
                                carb.Float4(im[0], im[1], im[2], q.GetReal()), report, False)
            if others:
                found[name] = sorted(set(others))
        return found
