import math
import re
import numpy as np

from pxr import UsdPhysics


class OmniController:

    H = np.array([
        [-5.0,  8.660254, 1.74],
        [-5.0, -8.660254, 1.74],
        [10.0,  0.0,      1.74]
    ], dtype=np.float64)

    MAX_LINEAR_SPEED = 0.15
    MAX_ANGULAR_SPEED = 0.3

    def __init__(
        self,
        stage,
        robot_path="/World/stretch"
    ):

        self.stage = stage
        self.robot_path = robot_path
        self.drives = {}

        self.discover_wheels()
        self.stop()

    def discover_wheels(self):

        for prim in self.stage.Traverse():

            path = str(prim.GetPath())

            if not path.startswith(
                self.robot_path + "/joints/"
            ):
                continue

            if not prim.IsA(
                UsdPhysics.RevoluteJoint
            ):
                continue

            name = prim.GetName().lower()

            if "roller" in name:
                continue

            match = re.search(
                r"wheel_?([012])(?:_|$)",
                name
            )

            if match is None:
                continue

            attr = prim.GetAttribute(
                "drive:angular:physics:targetVelocity"
            )

            if not attr.IsValid():
                continue

            index = int(match.group(1))

            if index in self.drives:
                raise RuntimeError(
                    f"Duplicate wheel: {index}"
                )

            self.drives[index] = attr

            print(
                f"Wheel {index}: {path}",
                flush=True
            )

        if set(self.drives) != {0, 1, 2}:
            raise RuntimeError(
                "Unable to discover all wheels."
            )

    def limit_velocity(self, vx, vy, wz):

        values = np.array(
            [vx, vy, wz],
            dtype=np.float64
        )

        if not np.all(np.isfinite(values)):
            return 0.0, 0.0, 0.0

        speed = math.hypot(vx, vy)

        if speed > self.MAX_LINEAR_SPEED:

            scale = (
                self.MAX_LINEAR_SPEED / speed
            )

            vx *= scale
            vy *= scale

        wz = float(np.clip(
            wz,
            -self.MAX_ANGULAR_SPEED,
            self.MAX_ANGULAR_SPEED
        ))

        return vx, vy, wz

    def command(self, vx, vy, wz):

        vx, vy, wz = self.limit_velocity(
            vx, vy, wz
        )

        velocity = np.array([
            vx, vy, wz
        ])

        wheel_rad = self.H @ velocity

        wheel_deg = np.degrees(wheel_rad)

        try:

            for index in range(3):

                success = self.drives[index].Set(
                    float(wheel_deg[index])
                )

                if not success:
                    raise RuntimeError(
                        f"Wheel {index} command failed."
                    )

        except Exception:

            self.stop()
            raise

        return {
            "vx": vx,
            "vy": vy,
            "wz": wz,
            "wheel_rad": wheel_rad.tolist(),
            "wheel_deg": wheel_deg.tolist()
        }

    def stop(self):

        for attr in self.drives.values():

            attr.Set(0.0)
