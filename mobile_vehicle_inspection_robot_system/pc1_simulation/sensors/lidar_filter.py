import numpy as np


class LidarFilter:

    def __init__(
        self,
        robot_path="/World/stretch",
        ground_path="/World/GroundPlane",
        min_range=0.1,
        max_range=15.0
    ):

        self.robot_path = robot_path
        self.ground_path = ground_path
        self.min_range = min_range
        self.max_range = max_range

    @staticmethod
    def path_mask(paths, root):

        return (
            (paths == root)
            | np.char.startswith(paths, root + "/")
        )

    def process(self, scan, stage):

        ranges = scan["ranges"]
        paths = scan["paths"]
        xyz = scan["xyz"]

        self_mask = self.path_mask(
            paths,
            self.robot_path
        )

        ground_mask = self.path_mask(
            paths,
            self.ground_path
        )

        excluded = self_mask | ground_mask

        valid_range = (
            np.isfinite(ranges)
            & (ranges >= self.min_range - 1e-6)
            & (ranges <= self.max_range + 1e-6)
        )

        known_paths = {
            path
            for path in set(paths)
            if path.startswith("/")
            and stage.GetPrimAtPath(path).IsValid()
        }

        known = np.asarray([
            path in known_paths
            for path in paths
        ], dtype=bool)

        valid_xyz = np.all(
            np.isfinite(xyz),
            axis=1
        )

        hit_candidate = (
            valid_range
            & (ranges < self.max_range - 0.01)
        )

        obstacle_mask = (
            hit_candidate
            & known
            & valid_xyz
            & ~excluded
        )

        unknown_hits = (
            hit_candidate
            & ~excluded
            & (~known | ~valid_xyz)
        )

        unresolved = (
            ~valid_range & ~excluded
        )

        stats = {
            "total_rays": int(ranges.size),

            "self_hits": int(
                np.count_nonzero(self_mask)
            ),

            "ground_hits": int(
                np.count_nonzero(ground_mask)
            ),

            "obstacle_hits": int(
                np.count_nonzero(obstacle_mask)
            ),

            "excluded_invalid": int(
                np.count_nonzero(
                    ~valid_range & excluded
                )
            ),

            "unresolved_invalid": int(
                np.count_nonzero(unresolved)
            ),

            "unknown_hits": int(
                np.count_nonzero(unknown_hits)
            )
        }

        return {
            "name": scan["name"],
            "ranges": ranges[obstacle_mask],
            "xyz": xyz[obstacle_mask],
            "paths": paths[obstacle_mask],
            "transform": scan["transform"],
            "stats": stats
        }
