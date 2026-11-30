"""JT128 라이다 읽기 (Isaac Sim 5.1 RTX). 실제 로봇에서는 이 모듈만 드라이버 토픽 구독으로 바꾸면 된다.

- 한 바퀴(0.1 s) 단위 점 구름을 센서 좌표로 받고, 센서 자세(TF)로 월드 좌표로 바꾼다.
- 두 라이다를 합치고, 자기 몸(로봇 모델 치수)과 들고 있는 물품 근처 점을 지운다.
  (실제 센서도 자기 몸을 찍으므로 필요. 정답 물체 id 는 쓰지 않는다)
"""
import numpy as np


class JT128:
    def __init__(self, prim_path, name):
        from isaacsim.sensors.rtx import LidarRtx
        self.path = prim_path
        self.sensor = LidarRtx(prim_path=prim_path, name=name)
        self.sensor.attach_annotator("IsaacCreateRTXLidarScanBuffer")
        self._last = np.zeros((0, 3))
        self._last_T = None
        self.scans = 0

    def poll(self):
        """매 렌더 프레임 부른다. 한 바퀴 버퍼는 한 바퀴가 끝나는 프레임에만 점을 내므로, 나온 프레임의 점과
        그때 센서 자세를 기억한다. 새 한 바퀴가 들어왔으면 True."""
        # annotator 에서 직접 읽는다 (LidarRtx.get_current_frame 은 World 의 initialize() 콜백이 있어야 갱신됨)
        d = self.sensor.get_annotators()["IsaacCreateRTXLidarScanBuffer"].get_data()
        pts = d.get("data") if isinstance(d, dict) else d
        if pts is None or len(pts) == 0:
            return False
        self._last = np.asarray(pts, float).reshape(-1, 3)
        self._last_T = self.pose()
        self.scans += 1
        return True

    def scan_sensor(self):
        """마지막으로 완성된 한 바퀴 (N,3) 센서 좌표. 아직 없으면 (0,3)."""
        return self._last

    def pose(self):
        """센서 -> 월드 4x4 (USD 현재 자세)."""
        import omni.usd
        from pxr import UsdGeom
        p = omni.usd.get_context().get_stage().GetPrimAtPath(self.path)
        return np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T

    def scan_world(self):
        """마지막 한 바퀴를 그 바퀴가 끝났을 때의 센서 자세로 월드 좌표로 바꾼다 (움직이는 중 왜곡은 한 바퀴 0.1 s 분)."""
        P = self._last
        if len(P) == 0 or self._last_T is None:
            return np.zeros((0, 3))
        T = self._last_T
        return (T[:3, :3] @ P.T).T + T[:3, 3]


class LidarRig:
    """머리 JT128 2개 묶음."""

    def __init__(self, paths):
        self.units = {side: JT128(p, "jt128_" + side) for side, p in paths.items()}

    def poll(self):
        return {s: u.poll() for s, u in self.units.items()}

    def scan_world(self, self_mask=None):
        P = [u.scan_world() for u in self.units.values()]
        P = np.vstack([p for p in P if len(p)]) if any(len(p) for p in P) else np.zeros((0, 3))
        if self_mask is not None and len(P):
            P = P[~self_mask(P)]
        return P

    def counts(self):
        return {s: len(u.scan_sensor()) for s, u in self.units.items()}


def body_mask(base_T, r_base, mast_xy=None, mast_r=0.0, extra=0.05):
    """로봇 몸 근처 점 (베이스 원 + 마스트) 을 고르는 함수를 만든다. base_T: base_link 4x4 (월드)."""
    Ti = np.linalg.inv(base_T)

    def mask(P):
        L = (Ti[:3, :3] @ P.T).T + Ti[:3, 3]
        m = np.hypot(L[:, 0], L[:, 1]) < r_base + extra
        if mast_xy is not None:
            m |= np.hypot(L[:, 0] - mast_xy[0], L[:, 1] - mast_xy[1]) < mast_r + extra
        return m
    return mask
