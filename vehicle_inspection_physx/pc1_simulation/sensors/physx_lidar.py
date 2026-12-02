"""머리 라이다 2개 = Isaac PhysX 회전 라이다 (isaacsim.sensors.physx.RotatingLidarPhysX, Isaac Sim 5.1).

- 장착: 로봇 USD 의 lidar_left_link / lidar_right_link (공식 Stretch 4 URDF 의 JT128 위치) 아래 자식 프림.
- 시야·회전: config 의 PHYSX_LIDAR (JT128 에 맞춘 360° x 180°, 10 Hz). 물리 스텝마다 그 스텝에 회전한 열만 쏜다.
- 한 바퀴 모으기: 스텝마다 그 순간 센서 자세로 월드 좌표로 바꿔 쌓고, 방위각이 한 바퀴 돌면 한 바퀴로 확정 (주행 중 왜곡 작음).
- PhysX 라이다는 충돌체만 맞힌다 (화면 메시 아님). 충돌체 없는 맵 물체는 world/setup_auto.py 가 메모리에서 충돌체를 붙인다.
- 인터페이스는 sensors/jt128_lidar.py (RTX) 와 같다: LidarRig.poll(), .units[side].scans, .scan_world(), .counts()
"""
import numpy as np

PHYSX_LIDAR = dict(fov=(360.0, 180.0),        # 수평, 수직 (JT128: 360 x 189 반구 -> 장착 기울기로 덮음)
                   resolution=(0.5, 2.0),      # 수평, 수직 deg (JT128 0.4 x 0.74 보다 거침: 물리 레이캐스트 비용)
                   rotation_hz=10.0,           # JT128 과 같음
                   valid_range=(0.10, 40.0))   # JT128 근거리 0.1, 반사율 10% 40 m


def _pose(path):
    import omni.usd
    from pxr import UsdGeom
    p = omni.usd.get_context().get_stage().GetPrimAtPath(path)
    return np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T


class PhysxLidarUnit:
    def __init__(self, prim_path, name, cfg=PHYSX_LIDAR, sensor_pose=_pose):
        from isaacsim.sensors.physx import RotatingLidarPhysX
        self.path = prim_path
        self.sensor_pose = sensor_pose
        self.sensor = RotatingLidarPhysX(prim_path=prim_path, name=name, rotation_frequency=cfg["rotation_hz"],
                                         fov=cfg["fov"], resolution=cfg["resolution"], valid_range=cfg["valid_range"])
        self.I = self.sensor._lidar_sensor_interface
        self.rmax = cfg["valid_range"][1]
        self._acc, self._az_prev, self._az_sum = [], None, 0.0
        self._last = np.zeros((0, 3))
        self.scans = 0

    def step(self):
        """물리 스텝마다: 이번 스텝 열들을 월드 좌표로 쌓고, 한 바퀴가 차면 확정. 새 한 바퀴면 True."""
        pc = np.asarray(self.I.get_point_cloud_data(self.path), float)
        az = np.asarray(self.I.get_azimuth_data(self.path), float)
        if pc.size == 0 or az.size == 0:
            return False
        P = pc.reshape(-1, 3)
        d = np.linalg.norm(P, axis=1)
        P = P[d < self.rmax - 1e-3]                                   # 최대 거리 = 안 맞음
        T = self.sensor_pose(self.path)
        self._acc.append(P @ T[:3, :3].T + T[:3, 3])
        a0 = float(az[0])
        span = float(np.ptp(az)) + (float(az[1] - az[0]) if az.size > 1 else 0.0)
        new = False
        if self._az_prev is not None and a0 < self._az_prev - 1e-6:   # 방위각이 처음으로 돌아옴 -> 한 바퀴 확정
            self._last = np.vstack(self._acc[:-1]) if len(self._acc) > 1 else np.zeros((0, 3))
            self._acc = self._acc[-1:]
            self.scans += 1
            new = True
        self._az_prev = a0
        self._az_sum += span
        return new

    def poll(self):
        return False                                                  # 물리 스텝 콜백(LidarRig)이 갱신함

    def scan_world(self):
        return self._last

    def scan_sensor(self):
        return self._last


class LidarRig:
    """머리 라이다 2개 묶음 (PhysX). 물리 스텝 콜백에서 한 바퀴를 모은다."""

    def __init__(self, paths, cfg=PHYSX_LIDAR, sensor_pose=_pose):
        from omni.physx import get_physx_interface
        self.units = {side: PhysxLidarUnit(p, "physx_lidar_" + side, cfg, sensor_pose) for side, p in paths.items()}
        self._sub = get_physx_interface().subscribe_physics_step_events(self._on_step)

    def _on_step(self, dt):
        for u in self.units.values():
            try:
                u.step()
            except Exception:
                pass

    def close(self):
        if self._sub is not None:
            self._sub.unsubscribe()
            self._sub = None

    def poll(self):
        return {s: False for s in self.units}

    def scan_world(self, self_mask=None):
        P = [u.scan_world() for u in self.units.values()]
        P = np.vstack([p for p in P if len(p)]) if any(len(p) for p in P) else np.zeros((0, 3))
        if self_mask is not None and len(P):
            P = P[~self_mask(P)]
        return P

    def counts(self):
        return {s: len(u.scan_world()) for s, u in self.units.items()}


def attach(stage, mounts, name="physx_lidar"):
    """mounts {side: 링크 경로} 아래에 PhysX 라이다 프림 경로를 정한다 (센서 객체는 LidarRig 가 만든다)."""
    out = {}
    for side, link in mounts.items():
        if not stage.GetPrimAtPath(link):
            raise RuntimeError("라이다 장착 프레임 없음: %s" % link)
        p = link + "/" + name
        if stage.GetPrimAtPath(p):
            stage.RemovePrim(p)
        out[side] = p
    return out
