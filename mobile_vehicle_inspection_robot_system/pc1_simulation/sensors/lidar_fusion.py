import numpy as np


class LidarFusion:

    def __init__(
        self,
        angle_bins=360,
        min_range=0.1,
        max_range=15.0,
        min_height=0.05,
        max_height=1.8
    ):

        self.angle_bins = angle_bins

        self.min_range = min_range
        self.max_range = max_range

        self.min_height = min_height
        self.max_height = max_height

        self.angle_min = -np.pi

        self.angle_increment = (
            2.0 * np.pi / angle_bins
        )

        self.angle_max = (
            self.angle_min
            + (angle_bins - 1)
            * self.angle_increment
        )

    def transform_to_base(self, scan):

        xyz = scan["xyz"]

        if len(xyz) == 0:
            return np.empty((0, 3))

        homogeneous = np.column_stack([
            xyz,
            np.ones(len(xyz))
        ])

        return (
            homogeneous @ scan["transform"]
        )[:, :3]

    def height_filter(self, xyz):

        planar = np.hypot(
            xyz[:, 0],
            xyz[:, 1]
        )

        mask = (
            np.all(np.isfinite(xyz), axis=1)
            & (xyz[:, 2] >= self.min_height)
            & (xyz[:, 2] <= self.max_height)
            & (planar >= self.min_range)
            & (planar <= self.max_range)
        )

        return xyz[mask]

    def fuse(self, scans):

        points = []

        for scan in scans:

            base_xyz = self.transform_to_base(scan)

            filtered = self.height_filter(base_xyz)

            points.append(filtered)

        if points:

            xyz = np.concatenate(
                points,
                axis=0
            )

        else:

            xyz = np.empty((0, 3))

        # Unobserved directions remain unknown.

        ranges = np.full(
            self.angle_bins,
            np.nan,
            dtype=np.float32
        )

        if len(xyz):

            angles = np.arctan2(
                xyz[:, 1],
                xyz[:, 0]
            )

            distances = np.hypot(
                xyz[:, 0],
                xyz[:, 1]
            )

            indices = np.floor(
                (angles - self.angle_min)
                / self.angle_increment
                + 0.5
            ).astype(np.int64) % self.angle_bins

            temporary = np.full(
                self.angle_bins,
                np.inf
            )

            np.minimum.at(
                temporary,
                indices,
                distances
            )

            occupied = np.isfinite(temporary)

            ranges[occupied] = temporary[occupied]

        return {
            "frame_id": "base_link",

            "ranges": ranges,

            "angle_min": self.angle_min,
            "angle_max": self.angle_max,
            "angle_increment": self.angle_increment,

            "range_min": self.min_range,
            "range_max": self.max_range,

            "occupied_bins": int(
                np.count_nonzero(np.isfinite(ranges))
            ),

            "retained_points": len(xyz)
        }
