"""사다리꼴(가속-등속-감속) 프로파일. 관절 램프(규칙 5)와 베이스 이동(규칙 1·2)에 같이 씀."""
import math


class TrapezoidProfile:
    """start -> goal 을 최고 속도 vmax, 가속도 amax 로 잇는 1차원 프로파일. 거리가 짧으면 삼각형."""

    def __init__(self, start: float, goal: float, vmax: float, amax: float):
        self.start, self.goal = float(start), float(goal)
        self.amax = float(amax)
        dist = abs(self.goal - self.start)
        self.sign = 1.0 if self.goal >= self.start else -1.0
        if dist < 1e-9:
            self.t_acc = self.t_flat = self.v_peak = self.duration = 0.0
            return
        t_acc = vmax / amax
        if amax * t_acc * t_acc >= dist:                       # 등속 구간 없음
            t_acc = math.sqrt(dist / amax)
            self.v_peak, self.t_flat = amax * t_acc, 0.0
        else:
            self.v_peak, self.t_flat = vmax, (dist - amax * t_acc * t_acc) / vmax
        self.t_acc = t_acc
        self.duration = 2 * t_acc + self.t_flat

    def velocity(self, t: float) -> float:
        if self.duration == 0.0 or t <= 0.0 or t >= self.duration:
            return 0.0
        if t < self.t_acc:
            return self.sign * self.amax * t
        if t < self.t_acc + self.t_flat:
            return self.sign * self.v_peak
        return self.sign * self.amax * (self.duration - t)

    def position(self, t: float) -> float:
        if self.duration == 0.0 or t >= self.duration:
            return self.goal
        if t <= 0.0:
            return self.start
        a, ta = self.amax, self.t_acc
        if t < ta:
            s = 0.5 * a * t * t
        elif t < ta + self.t_flat:
            s = 0.5 * a * ta * ta + self.v_peak * (t - ta)
        else:
            td = self.duration - t
            s = abs(self.goal - self.start) - 0.5 * a * td * td
        return self.start + self.sign * s


class Decelerator:
    """현재 속도에서 일정 감속도로 0 까지 줄임 (접촉 급정지)"""

    def __init__(self, v0: float, dec: float):
        self.v0, self.dec = float(v0), float(dec)
        self.duration = abs(self.v0) / self.dec if self.dec > 0 else 0.0

    def velocity(self, t: float) -> float:
        if t >= self.duration:
            return 0.0
        return self.v0 - math.copysign(self.dec * t, self.v0)
