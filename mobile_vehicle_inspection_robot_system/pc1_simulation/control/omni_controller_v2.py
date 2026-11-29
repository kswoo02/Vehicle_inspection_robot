import numpy as np

from .omni_controller import OmniController


class OmniControllerV2(OmniController):

    def __init__(self, stage):

        self.last_wheels = None

        self.command_count = 0
        self.write_count = 0
        self.skip_count = 0

        super().__init__(stage)

    def command(self, vx, vy, wz):

        self.command_count += 1

        vx, vy, wz = self.limit_velocity(
            vx, vy, wz
        )

        velocity = np.array([
            vx, vy, wz
        ])

        wheel_rad = self.H @ velocity
        wheel_deg = np.degrees(wheel_rad)

        same_command = (
            self.last_wheels is not None
            and np.array_equal(
                self.last_wheels,
                wheel_deg
            )
        )

        if same_command:

            self.skip_count += 1

        else:

            try:

                for index in range(3):

                    success = self.drives[index].Set(
                        float(wheel_deg[index])
                    )

                    if not success:

                        raise RuntimeError(
                            f"Wheel {index} write failed."
                        )

                self.last_wheels = wheel_deg.copy()

                self.write_count += 1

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

        self.last_wheels = None

        failed = []

        for index, attr in self.drives.items():

            try:

                if not attr.Set(0.0):
                    failed.append(index)

            except Exception:

                failed.append(index)

        if failed:

            raise RuntimeError(
                f"Wheel stop failed: {failed}"
            )

        self.last_wheels = np.zeros(3)

    def get_statistics(self):

        reduction = 0.0

        if self.command_count > 0:

            reduction = (
                self.skip_count
                / self.command_count
                * 100.0
            )

        return {
            "commands": self.command_count,
            "writes": self.write_count,
            "skips": self.skip_count,
            "reduction": reduction
        }
