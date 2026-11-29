"""베이스 구동: 옴니휠 (HolonomicController 바퀴 속도) 로 직선·회전·경로 이동, 정지 유지, 접촉 급정지

- 직선·회전은 사다리꼴 속도 프로파일 (규칙 1·2)
- 멈춰 있을 때는 바퀴 속도 0 을 계속 지정 -> 제자리 유지
- 실제 이동량이 명령의 92~98% -> 경로 이동은 위치 되먹임(PathFollower)으로 도착 보정
- 움직이는 동안 로봇 어느 링크든 접촉력 > 18 N 이면 감속 1.0 m/s² 이하로 급정지 (추가 규칙 2)
"""
import math
from dataclasses import dataclass
import numpy as np
from .config import WHEEL_BRAKE, BASE, GUARD
from .profile import TrapezoidProfile, Decelerator
from .wheels import OmniBase


@dataclass
class BaseStopEvent:
    time: float
    link: str
    force: float
    partners: list


class _Motion:
    """한 번의 직선(방향 단위벡터) 또는 회전 동작"""
    def __init__(self, kind, profile, direction=None):
        self.kind, self.profile, self.direction, self.t = kind, profile, direction, 0.0

    def command(self, dt):
        self.t += dt
        v = self.profile.velocity(self.t)
        return (self.direction * v, 0.0) if self.kind == "line" else (np.zeros(2), v)

    @property
    def done(self):
        return self.t >= self.profile.duration


class _PathMotion:
    """경유점 경로 따라가기 (path.PathFollower). 시간 초과는 호출 쪽 단계가 판정"""
    def __init__(self, robot, follower):
        self.robot, self.follower = robot, follower

    def command(self, dt):
        p, _ = self.robot.pose()
        return self.follower.command(p[:2], self.robot.yaw(), dt)

    @property
    def done(self):
        return self.follower.done


class BaseDriver:
    def __init__(self, robot, contacts, log=print):
        self.robot, self.contacts, self.log = robot, contacts, log
        self.omni = OmniBase(robot)
        self.motion = None
        self.last_follower = None
        self.stopping = None          # (선속도 감속기 x, y, 각속도 감속기, 경과 시간)
        self.cmd_v, self.cmd_w = np.zeros(2), 0.0
        self.events = []
        self.time = 0.0
        self.last_dt = 0.0
        self.still_time = 0.0
        self.win = (float("inf"), float("inf"))
        self._hist = []
        self.braked = False            # [확정 2026-11-29] 정지 중 바퀴 브레이크
        self.brake_yaw0 = 0.0
        self.brake_events = []
        self.hold_fault = None

    # ---------- 명령 ----------
    def translate(self, dx, dy, vmax):
        dist = float(np.hypot(dx, dy))
        if dist < 1e-9:
            return 0.0
        direction = self.robot.to_world_dir(dx, dy) / dist
        prof = TrapezoidProfile(0.0, dist, vmax, BASE.lin_acc)
        self.motion = _Motion("line", prof, direction)
        self.log(f"[베이스] 직선 {dist:.3f} m, 최고 {vmax} m/s, 가속 {BASE.lin_acc} m/s², {prof.duration:.2f} s")
        return prof.duration

    def rotate(self, dyaw):
        if abs(dyaw) < 1e-9:
            return 0.0
        prof = TrapezoidProfile(0.0, dyaw, BASE.ang_vmax, BASE.ang_acc)
        self.motion = _Motion("turn", prof)
        self.log(f"[베이스] 회전 {np.degrees(dyaw):.1f} 도, {prof.duration:.2f} s")
        return prof.duration

    def follow(self, waypoints, vmax_at):
        """waypoints: [(x, y, yaw)] 월드. 모서리 원호로 멈추지 않고 지남. 반환: 예상 시간 [s]"""
        from .path import SmoothPath, SpeedProfile, PathFollower
        path = SmoothPath(waypoints)
        prof = SpeedProfile(path, vmax_at)
        self.last_follower = PathFollower(path, prof)     # 도착 판정 결과 (timed_out, result) 를 단계가 읽음
        self.motion = _PathMotion(self.robot, self.last_follower)
        t_old = SpeedProfile(path, vmax_at, corners=False).duration
        self.log(f"[베이스] 경로 {path.length:.2f} m, 경유점 {len(waypoints)} 개, 예상 {prof.duration:.1f} s (모퉁이 감속 전 {t_old:.1f} s, +{prof.duration - t_old:.1f} s)")
        if prof.corner_limits:
            self.log("[베이스] 모퉁이 감속:", [c[3] for c in prof.corner_limits])
        return prof.duration

    def turn_to(self, yaw_target, yaw_tol=None):
        """제자리 회전 (되먹임, 도착 판정 PATH). 반환: 예상 시간 [s]"""
        from .path import TurnFollower
        p, _ = self.robot.pose()
        self.last_follower = TurnFollower(p[:2], self.robot.yaw(), yaw_target, yaw_tol=yaw_tol)
        self.motion = _PathMotion(self.robot, self.last_follower)
        self.log(f"[베이스] 제자리 회전 {math.degrees(self.last_follower.dyaw):.1f} 도 (되먹임), 예상 {self.last_follower.duration:.1f} s")
        return self.last_follower.duration

    def _brake(self, on):
        b = WHEEL_BRAKE
        if on:
            kps, kds = self.robot.wheel_drive_mode(self.omni.wheels, True, b.kp, b.kd, b.max_effort)
            self.brake_yaw0 = self.robot.yaw()
        else:
            kps, kds = self.robot.wheel_drive_mode(self.omni.wheels, False, b.drive_kp, b.drive_kd, b.max_effort)
        self.braked = on
        self.brake_events.append((round(self.time, 2), on))
        if len(self.brake_events) <= 2 or not on:
            self.log(f"[바퀴 브레이크] {'건' if on else '풂'} t={self.time:.2f}s: 바꾼 뒤 읽은 강성 {np.round(kps, 1).tolist()}, 감쇠 {np.round(kds, 1).tolist()}")

    # ---------- 상태 ----------
    def still_report(self):
        v, w = self.win
        return dict(win_v_mps=round(v, 4), win_w_radps=round(w, 4), still_s=round(self.still_time, 2), moving=self.moving)

    @property
    def moving(self):
        return self.motion is not None or self.stopping is not None

    @property
    def still(self):
        """규칙 3: 속도 < 0.01 이 still_hold_s 동안 이어짐"""
        return self.still_time >= BASE.still_hold_s

    # ---------- 매 물리 스텝 ----------
    def update(self, dt):
        self.time += dt
        self.last_dt = dt
        if self.motion is not None:
            self._check_contact()
        if self.stopping is not None:
            vxy, wz = self._stop_command(dt)
        elif self.motion is not None:
            vxy, wz = self.motion.command(dt)
            f = getattr(self.motion, "follower", None)
            if f is not None and f.fault is not None:
                self.log(f"[베이스 정지] t={self.time:.2f}s 문 구간 옆 오차 {f.fault} -> 감속 {BASE.estop_lin_dec} m/s²")
                self._start_stop()
                vxy, wz = self._stop_command(dt)
            elif self.motion.done:
                self.motion = None
        else:
            vxy, wz = np.zeros(2), 0.0
        self.cmd_v, self.cmd_w = vxy, wz
        idle = self.motion is None and self.stopping is None
        if not idle and self.braked:
            self._brake(False)
        if idle and not self.braked and self.still:
            self._brake(True)
        if self.braked:
            import math as _m
            dy = _m.degrees(_m.atan2(_m.sin(self.robot.yaw() - self.brake_yaw0), _m.cos(self.robot.yaw() - self.brake_yaw0)))
            if abs(dy) > WHEEL_BRAKE.hold_yaw_fail_deg and self.hold_fault is None:
                self.hold_fault = dict(why="정지 유지 실패", yaw_change_deg=round(dy, 3), limit_deg=WHEEL_BRAKE.hold_yaw_fail_deg, t=round(self.time, 2))
                self.log(f"[바퀴 브레이크] 정지 유지 실패: 방향 {dy:+.3f}° (기준 {WHEEL_BRAKE.hold_yaw_fail_deg}°)")
        else:
            self.omni.command_world(vxy, wz)
        v, w = self.window_speed(dt)
        self.win = (v, w)                     # 마지막 창 평균 속도 (FAIL 측정값용)
        slow = v < BASE.still_v and w < BASE.still_w and not self.moving
        self.still_time = self.still_time + dt if slow else 0.0

    def window_speed(self, dt):
        """정지 판정 속도 = still_hold_s 동안의 순이동량 / 시간 (기준값 0.01 은 그대로).
        옴니휠 롤러 접촉 때문에 순간 각속도가 0.013~0.019 rad/s 로 떨려(방향 변화 0) 순간값으로는 정지가 성립하지 않음."""
        p, _ = self.robot.pose()
        self._hist.append((self.time, float(p[0]), float(p[1]), self.robot.yaw()))
        while len(self._hist) > 2 and self._hist[1][0] <= self.time - BASE.still_hold_s:
            self._hist.pop(0)
        t0, x0, y0, a0 = self._hist[0]
        T = self.time - t0
        if T < 0.5 * BASE.still_hold_s:
            return float("inf"), float("inf")
        da = math.atan2(math.sin(self._hist[-1][3] - a0), math.cos(self._hist[-1][3] - a0))
        return math.hypot(p[0] - x0, p[1] - y0) / T, abs(da) / T

    def _check_contact(self):
        f, link, partners = self.contacts.max_force()
        if f > GUARD.contact_force_n:
            self.events.append(BaseStopEvent(round(self.time, 3), link, round(f, 1), partners))
            self.log(f"[베이스 급정지] t={self.time:.2f}s {link} 접촉력 {f:.1f} N (상대 {partners}) "
                     f"-> 감속 {BASE.estop_lin_dec} m/s²")
            self._start_stop()

    def _start_stop(self):
        """지금 명령 속도에서 감속 정지 (접촉 급정지·문 구간 옆 오차 공통)"""
        self.stopping = (Decelerator(self.cmd_v[0], BASE.estop_lin_dec * abs(self._share(0))),
                         Decelerator(self.cmd_v[1], BASE.estop_lin_dec * abs(self._share(1))),
                         Decelerator(self.cmd_w, BASE.estop_ang_dec), [0.0])
        self.motion = None

    def _share(self, axis):
        """감속 벡터 크기가 estop_lin_dec 가 되도록 x·y 성분 비율"""
        n = float(np.linalg.norm(self.cmd_v))
        return self.cmd_v[axis] / n if n > 1e-9 else 0.0

    def _stop_command(self, dt):
        dx, dy, dw, t = self.stopping
        t[0] += dt
        vxy = np.array([dx.velocity(t[0]), dy.velocity(t[0])])
        wz = dw.velocity(t[0])
        if t[0] >= max(dx.duration, dy.duration, dw.duration):
            self.stopping = None
        return vxy, wz
