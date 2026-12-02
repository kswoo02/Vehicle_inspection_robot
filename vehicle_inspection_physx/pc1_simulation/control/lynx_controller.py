"""Robot-local motion controller for the Lynx basket carrier."""

from dataclasses import dataclass
import math

import numpy as np


TARGET = "/robot2/vision/stretch"
SCAN = "/robot2/scan"
FOLLOW_DEPTH = 1.50
DOCK_DEPTH = 0.45
RETREAT_DISTANCE = 0.80
SENSOR_TTL = 0.8
ZERO = (0.0, 0.0)


@dataclass
class Scan:
    points: np.ndarray
    angles: np.ndarray
    unknown: np.ndarray
    step: float
    sampled_range: float

    @classmethod
    def from_message(cls, message, mount, *, isaac=False):
        depth = np.asarray(message.ranges, dtype=float)
        step = float(message.angle_increment)
        low, high = message.range_min, message.range_max
        if (len(depth) < 2 or not math.isfinite(message.angle_min)
                or not math.isfinite(step) or step <= 0.0
                or not 355 <= math.degrees(step * len(depth)) <= 365
                or not 0 <= low < high < math.inf):
            return None
        hit = np.isfinite(depth) & (depth > 0.0) & (depth >= low) & (depth < high)
        clear = np.isposinf(depth) | (depth == high)
        if isaac:
            clear |= depth == -1.0
        direction = message.angle_min + np.arange(len(depth)) * step
        rays = np.column_stack((np.cos(direction), np.sin(direction))) @ mount[:2, :2].T
        angles = np.arctan2(rays[:, 1], rays[:, 0])
        points = depth[hit, None] * rays[hit] + mount[:2, 3]
        return cls(points, angles, ~(hit | clear), step, high - np.linalg.norm(mount[:2, 3]))

    def permits(self, velocity, turning, lo, hi):
        # The scan must have measured the direction of travel far enough for the
        # hull and stopping buffer. Unknown returns never become obstacles or free space.
        extent = float(np.linalg.norm(np.maximum(-lo, hi)))
        buffer = 0.10 + abs(velocity) * 0.5
        if self.sampled_range < extent + buffer:
            return False
        direction = 0 if velocity >= 0 else math.pi
        pivot = not velocity and turning
        sector = np.cos(self.angles - direction) >= (-0.20 if turning else 0.0)
        missing = self.unknown & (True if pivot else sector)
        padded = np.r_[False, missing, missing, False].astype(np.int8)
        edges = np.flatnonzero(np.diff(padded))
        if len(edges) and np.max(edges[1::2] - edges[::2]) * self.step >= math.radians(5):
            return False
        x, y = self.points.T
        outside = (x < lo[0]) | (x > hi[0]) | (y < lo[1]) | (y > hi[1])
        if pivot and np.any(outside & (x*x + y*y <= (extent + buffer) ** 2)):
            return False
        if turning and velocity:
            for horizon in (0.25, 0.5):
                angle = turning * horizon
                c, s = math.cos(angle), math.sin(angle)
                dx = x - velocity * s / turning
                dy = y - velocity * (1.0 - c) / turning
                projected_x, projected_y = c * dx + s * dy, -s * dx + c * dy
                if np.any(outside & (projected_x >= lo[0]) & (projected_x <= hi[0])
                          & (projected_y >= lo[1] - 0.03) & (projected_y <= hi[1] + 0.03)):
                    return False
        if velocity > 0.0:
            front = (x >= hi[0]) & (x <= hi[0] + buffer)
        elif velocity < 0.0:
            front = (x <= lo[0]) & (x >= lo[0] - buffer)
        else:
            return True
        side_margin = 0.06 + abs(turning) * extent * 0.5
        return not np.any(front & (y >= lo[1] - side_margin) & (y <= hi[1] + side_margin))


class LynxController:
    """Accept vision observations continuously and move only in a commanded mode."""

    def __init__(self, lo, hi, wheel_radius, wheel_angles, wheels_still, wheel_sign):
        self.lo = np.asarray(lo)
        self.hi = np.asarray(hi)
        self.wheel_radius = wheel_radius
        self.wheel_angles = wheel_angles
        self.wheels_still = wheels_still
        self.wheel_sign = wheel_sign
        self.target = None
        self.scan = None
        self.mode = "hold"
        self.why = "hold"
        self.deadline = 0.0
        self.travel = np.zeros(2)
        self.previous = None
        self.arrival_requested = False
        self.result = None
        self.stopping_result = None

    def see(self, now, depth, bearing, confidence):
        if math.isfinite(bearing) and abs(bearing) <= 0.9 and 0.5 <= confidence <= 1.0:
            usable_depth = depth if 0.15 <= depth <= 10.0 else None
            self.target = (now, usable_depth, bearing)
        else:
            self.target = None

    def stop(self, at_basket=False):
        self.arrival_requested = at_basket and self.mode == "dock"
        self.mode = "stopping"
        self.why = "stopping"
        self.result = None
        self.stopping_result = "done"

    def command(self, kind, now, *, at_basket=False, distance=None):
        if kind in ("stop", "hold"):
            if at_basket and self.mode != "dock":
                return "invalid"
            self.stop(at_basket)
            return None
        if kind == "go":
            if self.mode != "docked" or type(distance) not in (float, int) or distance != RETREAT_DISTANCE:
                return "invalid"
            wheels = self._encoder_sample()
            if wheels is None:
                return "encoder_unavailable"
            self.previous = wheels
            self.travel[:] = 0.0
            self.deadline = now + 30.0
            self.mode = "reverse"
            self.result = None
            return None
        if kind not in ("follow", "wait", "call"):
            return "invalid"
        if self.mode not in ("hold", "wait", "follow"):
            return "busy"
        self.mode = "dock" if kind == "call" else kind
        self.deadline = now + 90.0
        self.result = None
        return "done"

    def _encoder_sample(self):
        wheels = np.asarray(self.wheel_angles(), dtype=float)
        return wheels.copy() if wheels.shape == (4,) and np.isfinite(wheels).all() else None

    def _end_reverse(self, status):
        self.stop()
        self.stopping_result = status
        self.why = status
        return ZERO

    def _reverse(self, now):
        wheels = self._encoder_sample()
        if wheels is None:
            return self._end_reverse("encoder_unavailable")
        delta = (wheels - self.previous + math.pi) % (2 * math.pi) - math.pi
        self.previous = wheels
        self.travel -= delta.reshape(2, 2).mean(axis=1) * self.wheel_radius * self.wheel_sign()
        remaining = RETREAT_DISTANCE - float(self.travel.mean())
        if remaining <= 0.0:
            return self._end_reverse("done")
        if now >= self.deadline:
            return self._end_reverse("timeout")
        correction = float(np.clip(1.5 * (self.travel[1] - self.travel[0]), -0.10, 0.10))
        if abs(correction) < 0.015:
            correction = 0.0
        return -min(0.12, max(0.04, remaining)), correction

    def _track(self, now, work):
        if work:
            self.why = "stretch_working"
            return ZERO
        if self.mode == "dock" and now >= self.deadline:
            self.mode, self.why = "hold", "call_timeout"
            return ZERO
        if self.target is None or now - self.target[0] > SENSOR_TTL:
            self.why = "target_unavailable"
            return ZERO
        _, depth, bearing = self.target
        if depth is None and self.mode != "wait":
            self.why = "depth_unavailable"
            return ZERO
        angular = 0.0
        if abs(bearing) > math.radians(3):
            cap = 0.55 if self.mode == "follow" else 0.25
            angular = math.copysign(min(cap, max(0.16, 1.7 * abs(bearing))), bearing)
        self.why = "tracking"
        if self.mode == "wait" or abs(bearing) > math.radians(8):
            return 0.0, angular
        goal, cap = (FOLLOW_DEPTH, 0.25) if self.mode == "follow" else (DOCK_DEPTH, 0.08)
        # [수정 2026-12-02] 호출(dock)인데 아직 멀면(추종 거리보다 멀리) 추종 속도로 다가오고, 가까워지면 저속 0.08 m/s 로.
        #   실측: 4.6 m 에서 0.08 m/s 로만 오면 40 초에 1.7 m 밖에 못 와서 Stretch 의 호출 제한 시간(40 초)에 걸림.
        # [수정 2026-12-02 사용자] 호출(dock) 접근 속도 상한 4배: 0.08 -> 0.32 m/s (가까워지면 0.45·(거리-목표) 로 저절로 줄어듦)
        if self.mode == "dock":
            cap = 0.32
        return min(cap, 0.45 * max(0.0, depth - goal)), angular

    def step(self, now, *, work=False):
        if self.mode == "stopping":
            if self.wheels_still():
                self.mode = "docked" if self.arrival_requested else "hold"
                self.result = self.stopping_result
            return ZERO
        if self.mode in ("hold", "docked"):
            self.why = self.mode
            return ZERO
        velocity, turning = self._reverse(now) if self.mode == "reverse" else self._track(now, work)
        if not (velocity or turning):
            return ZERO
        if self.scan is None or now - self.scan[0] > SENSOR_TTL:
            self.why = "scan_unavailable"
            return ZERO
        if not self.scan[1].permits(velocity, turning, self.lo, self.hi):
            if self.mode == "reverse":
                return self._end_reverse("blocked")
            self.why = "obstacle_or_unknown"
            return ZERO
        self.why = "reverse" if self.mode == "reverse" else "tracking"
        return velocity, turning
