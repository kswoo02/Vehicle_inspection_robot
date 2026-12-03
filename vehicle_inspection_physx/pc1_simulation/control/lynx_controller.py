"""Robot-local motion controller for the Lynx basket carrier."""

from dataclasses import dataclass
import math

import numpy as np


TARGET = "/robot2/vision/stretch"
SCAN = "/robot2/scan"
FOLLOW_DEPTH = 1.50
CLOSE_DEPTH = 1.15
CLOSE_START_DEPTH = 1.28
CLOSE_MAX_DEPTH = 1.55
FOLLOW_BACKOFF_START = 0.18
FOLLOW_BACKOFF_STOP = 0.08
FOLLOW_BACKOFF_SPEED = 0.12
DOCK_DEPTH = 0.45
RETREAT_DISTANCE = 0.80
SENSOR_TTL = 0.8
ZERO = (0.0, 0.0)
# [수정 2026-12-02 사용자] Stretch 를 놓치면 빠져나간 쪽으로 제자리 회전하며 찾는다.
#   화면 가장자리 쪽(|방향| >= SEARCH_EDGE)에서 사라졌을 때만 (가운데서 가려진 경우는 기존대로 정지),
#   SEARCH_TURN rad/s 로 최대 SEARCH_TIMEOUT 초 (회전도 라이다 permits 검사를 그대로 받음).
SEARCH_EDGE = 0.30
SEARCH_TURN = 0.40
SEARCH_TIMEOUT = 15.0
YIELD_TRACK = 0.50   # [수정 2026-12-02] 비키기 회전각 계산용 좌우 바퀴 간격 (m, 미끄럼 포함 추정치)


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
            # [수정 2026-12-02 사용자] Isaac 라이다는 못 맞힌 빔을 -1 또는 0.0 으로 준다. 0.0 도 '비어 있음'으로 본다.
            #   실측: 트인 방향 21° (302 빔) 가 전부 0.0, 같은 방향 물리 광선 500 m 무충돌 -> '모름'으로 보여
            #   obstacle_or_unknown 이 0.25 s 마다 반복, 반대편 모서리에서 Lynx 정지 -> 건너가기 실패.
            #   라이다는 Lynx 몸 안쪽이라 5 cm 안 실제 물체로 0 이 나올 일은 없다.
            # [원본] clear |= depth == -1.0
            clear |= (depth == -1.0) | (depth == 0.0)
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
        self.follow_backing = False
        self.why = "hold"
        self.deadline = 0.0
        self.travel = np.zeros(2)
        self.previous = None
        self.arrival_requested = False
        self.result = None
        self.stopping_result = None
        self.last_seen = None   # [수정 2026-12-02] (시각, 방향) 마지막으로 Stretch 가 보인 때

    def see(self, now, depth, bearing, confidence):
        if math.isfinite(bearing) and abs(bearing) <= 0.9 and 0.5 <= confidence <= 1.0:
            usable_depth = depth if 0.15 <= depth <= 10.0 else None
            self.target = (now, usable_depth, bearing)
            self.last_seen = (now, bearing)   # [수정 2026-12-02] 놓쳤을 때 찾을 방향
        else:
            self.target = None

    def stop(self, at_basket=False):
        self.arrival_requested = at_basket and self.mode == "dock"
        self.mode = "stopping"
        self.follow_backing = False
        self.why = "stopping"
        self.result = None
        self.stopping_result = "done"

    def command(self, kind, now, *, at_basket=False, distance=None, angle=None):   # [수정 2026-12-02] angle (yield)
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
        # [수정 2026-12-02 사용자] 비키기: 제자리에서 angle 만큼 돌고 distance 만큼 앞으로 간 뒤 다시 -angle 돌아 원래 방향을 본다.
        #   위치 추정 없이 바퀴 엔코더(좌/우 이동 차)로만 회전·이동량을 잰다. 라이다 permits 검사는 step() 에서 그대로.
        if kind == "yield":
            if (type(angle) not in (float, int) or not math.isfinite(angle) or not 0.2 <= abs(angle) <= math.pi
                    or type(distance) not in (float, int) or not 0.1 <= distance <= 1.0):
                return "invalid"
            if self.mode not in ("hold", "wait", "follow", "follow_close"):
                return "busy"
            wheels = self._encoder_sample()
            if wheels is None:
                return "encoder_unavailable"
            self.previous = wheels
            self.yield_plan = [["turn", float(angle)], ["drive", float(distance)], ["turn", -float(angle)]]
            self.follow_backing = False
            self.deadline = now + 40.0
            self.mode = "yield"
            self.why = "yield"
            self.result = None
            return None
        if kind not in ("follow", "follow_close", "wait", "call"):
            return "invalid"
        if self.mode not in ("hold", "wait", "follow", "follow_close"):
            return "busy"
        mode = "dock" if kind == "call" else kind
        if mode != self.mode:
            self.follow_backing = False
        self.mode = mode
        self.why = self.mode
        self.deadline = now + 90.0
        self.result = None
        return "done"

    def close_follow_depth(self, now):
        """Return spacing while close follow has valid observations and clear travel."""
        if self.mode != "follow_close" or self.why != "tracking" or self.target is None or self.scan is None:
            return None
        seen, depth, bearing = self.target
        scan_time, scan = self.scan
        if (depth is None or depth < CLOSE_DEPTH - FOLLOW_BACKOFF_START
                or abs(bearing) > math.radians(18)
                or now - seen > SENSOR_TTL or now - scan_time > SENSOR_TTL
                or not scan.permits(0.05, 0.0, self.lo, self.hi)):
            return None
        return depth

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

    def _yield(self, now):
        """[수정 2026-12-02] 비키기 진행 (엔코더 기준). 좌/우 앞쪽 이동 차 / 바퀴 폭 = 회전각."""
        wheels = self._encoder_sample()
        if wheels is None:
            return self._end_reverse("encoder_unavailable")
        if now >= self.deadline:
            return self._end_reverse("timeout")
        delta = (wheels - self.previous + math.pi) % (2 * math.pi) - math.pi
        self.previous = wheels
        side = delta.reshape(2, 2).mean(axis=1) * self.wheel_radius * self.wheel_sign()   # 앞쪽 + (왼, 오른)
        while self.yield_plan:
            phase = self.yield_plan[0]
            if phase[0] == "turn":
                phase[1] -= float(side[1] - side[0]) / YIELD_TRACK
                side = np.zeros(2)
                if abs(phase[1]) < 0.05:
                    self.yield_plan.pop(0)
                    continue
                self.why = "yield_turn"
                return 0.0, math.copysign(min(0.5, max(0.15, 1.2 * abs(phase[1]))), phase[1])
            phase[1] -= float(side.mean())
            side = np.zeros(2)
            if phase[1] <= 0.0:
                self.yield_plan.pop(0)
                continue
            self.why = "yield_drive"
            return min(0.15, max(0.05, phase[1])), 0.0
        return self._end_reverse("done")

    def _track(self, now, work):
        if work:
            self.why = "stretch_working"
            return ZERO
        if self.mode == "dock" and now >= self.deadline:
            self.mode, self.why = "hold", "call_timeout"
            return ZERO
        if self.target is None or now - self.target[0] > SENSOR_TTL:
            # [수정 2026-12-02 사용자] 화면 가장자리로 빠져나갔으면 그쪽으로 돌며 찾기 ([원본] 바로 target_unavailable 정지)
            seen = self.last_seen
            if (self.mode in ("follow", "follow_close", "dock") and seen is not None
                    and abs(seen[1]) >= SEARCH_EDGE and now - seen[0] <= SEARCH_TIMEOUT):
                self.why = "searching"
                return 0.0, math.copysign(SEARCH_TURN, seen[1])
            self.why = "target_unavailable"
            return ZERO
        _, depth, bearing = self.target
        if depth is None and self.mode != "wait":
            self.why = "depth_unavailable"
            return ZERO
        following = self.mode in ("follow", "follow_close")
        if following:
            goal = CLOSE_DEPTH if self.mode == "follow_close" else FOLLOW_DEPTH
            offset = FOLLOW_BACKOFF_STOP if self.follow_backing else FOLLOW_BACKOFF_START
            self.follow_backing = depth < goal - offset
            if self.follow_backing:
                self.why = "backing_away"
                return -min(FOLLOW_BACKOFF_SPEED, 0.45 * (goal - depth)), 0.0
        angular = 0.0
        if abs(bearing) > math.radians(3):
            cap = 0.55 if following else 0.25
            angular = math.copysign(min(cap, max(0.16, 1.7 * abs(bearing))), bearing)
        self.why = "tracking"
        if self.mode == "wait" or abs(bearing) > math.radians(8):
            return 0.0, angular
        if following:
            cap = 0.22 if self.mode == "follow_close" else 0.25
        else:
            goal, cap = DOCK_DEPTH, 0.32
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
        # [수정 2026-12-02] yield 분기 추가 ([원본] velocity, turning = self._reverse(now) if self.mode == "reverse" else self._track(now, work))
        if self.mode == "reverse":
            velocity, turning = self._reverse(now)
        elif self.mode == "yield":
            velocity, turning = self._yield(now)
        else:
            velocity, turning = self._track(now, work)
        if not (velocity or turning):
            return ZERO
        if self.scan is None or now - self.scan[0] > SENSOR_TTL:
            self.why = "scan_unavailable"
            return ZERO
        if not self.scan[1].permits(velocity, turning, self.lo, self.hi):
            if self.mode in ("reverse", "yield"):   # [수정 2026-12-02] yield 도 막히면 끝 ([원본] == "reverse")
                return self._end_reverse("blocked")
            self.why = "obstacle_or_unknown"
            return ZERO
        if self.mode == "reverse":
            self.why = "reverse"
        return velocity, turning
