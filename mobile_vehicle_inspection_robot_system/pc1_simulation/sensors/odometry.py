import math
import numpy as np

from pxr import Gf, UsdGeom


class Odometry:

    def __init__(
        self,
        stage,
        base_path="/World/stretch/base_link"
    ):

        self.stage = stage
        self.base_path = base_path

        self.initial = None
        self.previous = None
        self.previous_time = None

        if not stage.GetPrimAtPath(base_path).IsValid():
            raise RuntimeError("Base link not found.")

    @staticmethod
    def wrap(angle):

        return math.atan2(
            math.sin(angle),
            math.cos(angle)
        )

    def read_pose(self):

        cache = UsdGeom.XformCache()

        prim = self.stage.GetPrimAtPath(
            self.base_path
        )

        if not prim.IsValid():
            raise RuntimeError("Invalid base link.")

        matrix = cache.GetLocalToWorldTransform(
            prim
        )

        position = matrix.ExtractTranslation()

        forward = matrix.TransformDir(
            Gf.Vec3d(1.0, 0.0, 0.0)
        )

        yaw = math.atan2(
            float(forward[1]),
            float(forward[0])
        )

        pose = np.array([
            float(position[0]),
            float(position[1]),
            yaw
        ], dtype=np.float64)

        if not np.all(np.isfinite(pose)):
            raise RuntimeError("Invalid robot pose.")

        return pose

    def reset(self, sim_time):

        pose = self.read_pose()

        self.initial = pose.copy()
        self.previous = pose.copy()
        self.previous_time = sim_time

    def update(self, sim_time):

        if self.initial is None:
            self.reset(sim_time)
            return None

        dt = sim_time - self.previous_time

        if dt < 0:
            raise RuntimeError("Odometry time reversed.")

        if dt <= 1e-8:
            return None

        current = self.read_pose()

        # Position relative to initial pose.

        dx = current[0] - self.initial[0]
        dy = current[1] - self.initial[1]

        c0 = math.cos(self.initial[2])
        s0 = math.sin(self.initial[2])

        x = c0 * dx + s0 * dy
        y = -s0 * dx + c0 * dy

        yaw = self.wrap(
            current[2] - self.initial[2]
        )

        # World-frame velocity.

        world_vx = (
            current[0] - self.previous[0]
        ) / dt

        world_vy = (
            current[1] - self.previous[1]
        ) / dt

        # Convert velocity to body frame.

        c = math.cos(current[2])
        s = math.sin(current[2])

        vx = c * world_vx + s * world_vy
        vy = -s * world_vx + c * world_vy

        wz = self.wrap(
            current[2] - self.previous[2]
        ) / dt

        self.previous = current.copy()
        self.previous_time = sim_time

        result = {
            "frame_id": "odom",
            "child_frame_id": "base_link",

            "stamp": float(sim_time),

            "x": float(x),
            "y": float(y),
            "yaw": float(yaw),

            "vx": float(vx),
            "vy": float(vy),
            "wz": float(wz)
        }

        return result
