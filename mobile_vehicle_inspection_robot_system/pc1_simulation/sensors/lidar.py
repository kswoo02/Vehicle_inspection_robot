import numpy as np

from pxr import UsdGeom
from isaacsim.sensors.physx import _range_sensor


class DualLidar:

    def __init__(self, stage, robot_path="/World/stretch"):

        self.stage = stage
        self.robot_path = robot_path

        self.base_path = robot_path + "/base_link"

        self.paths = {
            "left": (
                robot_path
                + "/head_link/lidar_left_link/PhysX_Lidar"
            ),
            "right": (
                robot_path
                + "/head_link/lidar_right_link/PhysX_Lidar"
            )
        }

        self.interface = (
            _range_sensor.acquire_lidar_sensor_interface()
        )

        self.validate()

    def validate(self):

        base = self.stage.GetPrimAtPath(self.base_path)

        if not base.IsValid():
            raise RuntimeError("Base link not found.")

        for name, path in self.paths.items():

            prim = self.stage.GetPrimAtPath(path)

            if not prim.IsValid() or not prim.IsActive():
                raise RuntimeError(
                    f"Invalid LiDAR: {name}"
                )

            if prim.GetTypeName() != "Lidar":
                raise RuntimeError(
                    f"Unexpected sensor type: {name}"
                )

            if not prim.GetAttribute("highLod").Get():
                raise RuntimeError(
                    f"High LOD disabled: {name}"
                )

            if not prim.GetAttribute("enableSemantics").Get():
                raise RuntimeError(
                    f"Semantics disabled: {name}"
                )

    def read_sensor(self, name, cache):

        path = self.paths[name]

        ranges = np.asarray(
            self.interface.get_linear_depth_data(path),
            dtype=np.float64
        ).copy()

        xyz = np.asarray(
            self.interface.get_point_cloud_data(path),
            dtype=np.float64
        ).copy()

        raw_paths = self.interface.get_prim_data(path)

        if raw_paths is None:
            raise RuntimeError("Prim data unavailable.")

        paths = np.asarray([
            value.decode("utf-8", errors="replace")
            if isinstance(value, bytes)
            else str(value)
            for value in np.asarray(
                raw_paths,
                dtype=object
            ).reshape(-1)
        ], dtype=str)

        if ranges.shape != (360, 31):
            raise RuntimeError(
                f"Unexpected scan shape: {ranges.shape}"
            )

        if xyz.size != ranges.size * 3:
            raise RuntimeError("XYZ size mismatch.")

        if paths.size != ranges.size:
            raise RuntimeError("Prim count mismatch.")

        sensor = self.stage.GetPrimAtPath(path)

        base = self.stage.GetPrimAtPath(
            self.base_path
        )

        sensor_world = cache.GetLocalToWorldTransform(
            sensor
        )

        base_world = cache.GetLocalToWorldTransform(
            base
        )

        transform = (
            sensor_world * base_world.GetInverse()
        )

        return {
            "name": name,
            "ranges": ranges.reshape(-1),
            "xyz": xyz.reshape(-1, 3, order="C"),
            "paths": paths,
            "transform": np.asarray(
                transform,
                dtype=np.float64
            )
        }

    def read(self):

        cache = UsdGeom.XformCache()

        return {
            name: self.read_sensor(name, cache)
            for name in self.paths
        }
