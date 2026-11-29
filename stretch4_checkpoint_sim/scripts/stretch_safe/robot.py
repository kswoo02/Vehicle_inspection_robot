"""로봇 상태 읽기·쓰기 (관절, 자세, 바퀴 속도). 모든 명령은 joint_indices 지정 (DOF 61, 롤러 48 에는 명령 없음). 다른 모듈은 Isaac API 대신 이것만 씀."""
import math
import numpy as np
from .config import NAMES


def _stage():
    import omni.usd
    return omni.usd.get_context().get_stage()


class RobotHandle:
    def __init__(self, root_path: str, articulation=None):
        self.root = root_path
        self.art = articulation
        self.idx = {}

    # ---------- 프림 찾기 ----------
    def find(self, name: str) -> str:
        from pxr import Usd
        for p in Usd.PrimRange(_stage().GetPrimAtPath(self.root)):
            if p.GetName() == name:
                return str(p.GetPath())
        raise KeyError(f"{name} 를 {self.root} 아래에서 찾지 못함")

    def articulation_root(self) -> str:
        from pxr import Usd, UsdPhysics
        for p in Usd.PrimRange(_stage().GetPrimAtPath(self.root)):
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                return str(p.GetPath())
        raise KeyError("articulation root 없음: " + self.root)

    def owns(self, prim_path: str) -> bool:
        return str(prim_path).startswith(self.root)

    # ---------- 재생 후 초기화 ----------
    def initialize(self):
        if self.art is None:
            from isaacsim.core.prims import SingleArticulation
            self.art = SingleArticulation(prim_path=self.articulation_root(), name="stretch_safe")
            self.art.initialize()
        self.idx = {n: i for i, n in enumerate(self.art.dof_names)}

    # ---------- 관절 ----------
    def dofs(self, names):
        return [self.idx[n] for n in names]

    def joint_positions(self, names=None):
        q = np.asarray(self.art.get_joint_positions(), dtype=float)
        return q if names is None else q[self.dofs(names)]

    def joint_velocities(self, names=None):
        v = np.asarray(self.art.get_joint_velocities(), dtype=float)
        return v if names is None else v[self.dofs(names)]

    def command(self, names, positions, velocities=None):
        """위치 목표(+목표 속도). PhysX 구동 힘 = kp·(x*-x) + kd·(v*-v)"""
        from isaacsim.core.utils.types import ArticulationAction
        positions = np.asarray(positions, dtype=float)
        velocities = np.zeros_like(positions) if velocities is None else np.asarray(velocities, dtype=float)
        self.art.apply_action(ArticulationAction(joint_positions=positions, joint_velocities=velocities,
                                                 joint_indices=np.array(self.dofs(names))))

    # ---------- 베이스 ----------
    def pose(self):
        p, q = self.art.get_world_pose()
        return np.asarray(p, dtype=float), np.asarray(q, dtype=float)

    def yaw(self) -> float:
        w, x, y, z = self.pose()[1]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def roll_pitch_deg(self):
        w, x, y, z = self.pose()[1]
        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
        return roll, pitch

    def base_speed(self):
        v = np.asarray(self.art.get_linear_velocity(), dtype=float)
        w = np.asarray(self.art.get_angular_velocity(), dtype=float)
        return float(np.linalg.norm(v[:2])), float(abs(w[2]))

    def wheel_drive_mode(self, names, hold, kp, kd, max_effort=None):
        """[2026-11-29] 바퀴 구동 전환 (실행 중): hold=True 이면 지금 각도로 위치 유지. 반환: 바꾼 뒤 읽은 (강성, 감쇠)"""
        from isaacsim.core.utils.types import ArticulationAction
        v = self.art._articulation_view
        idx = np.array(self.dofs(names))
        n = len(idx)
        v.set_gains(kps=np.full((1, n), float(kp)), kds=np.full((1, n), float(kd)), joint_indices=idx)
        if max_effort is not None:
            v.set_max_efforts(np.full((1, n), float(max_effort)), joint_indices=idx)
        if hold:
            q = self.joint_positions(names)
            self.art.apply_action(ArticulationAction(joint_positions=q, joint_velocities=np.zeros(n), joint_indices=idx))
        kps, kds = v.get_gains(joint_indices=idx)
        return np.asarray(kps, float).reshape(-1)[:n], np.asarray(kds, float).reshape(-1)[:n]

    def joint_gains(self, names):
        v = self.art._articulation_view
        kps, kds = v.get_gains(joint_indices=np.array(self.dofs(names)))
        return np.asarray(kps, float).reshape(-1), np.asarray(kds, float).reshape(-1)

    def set_joint_gains(self, names, kps, kds):
        v = self.art._articulation_view
        idx = np.array(self.dofs(names))
        v.set_gains(kps=np.asarray(kps, float).reshape(1, -1), kds=np.asarray(kds, float).reshape(1, -1), joint_indices=idx)

    def joint_efforts(self, names, efforts):
        """[2026-11-29] 관절 토크 명령 (강성 0 일 때 힘 제어)"""
        self.art.set_joint_efforts(np.asarray(efforts, float), joint_indices=np.array(self.dofs(names)))

    def wheel_velocities(self, names, velocities):
        """바퀴 관절 속도 명령 (joint_indices 지정, 롤러 제외)"""
        from isaacsim.core.utils.types import ArticulationAction
        self.art.apply_action(ArticulationAction(joint_velocities=np.asarray(velocities, dtype=float),
                                                 joint_indices=np.array(self.dofs(names))))

    def to_world_dir(self, dx, dy):
        c, s = math.cos(self.yaw()), math.sin(self.yaw())
        return np.array([c * dx - s * dy, s * dx + c * dy])
