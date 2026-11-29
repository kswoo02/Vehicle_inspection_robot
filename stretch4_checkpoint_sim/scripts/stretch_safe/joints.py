"""팔·리프트·손목 램프 제어와 접촉 정지

규칙 3: 램프는 베이스가 멈춰 있을 때만 시작 (update 의 base_still 인자)
규칙 5: 목표를 한 번에 바꾸지 않고 사다리꼴 램프 (위치 + 목표 속도를 같이 줌)
규칙 6: 손가락 링크 접촉력 > 18 N 또는 관절 추종 오차 > 2 cm
        -> 움직이던 팔·리프트 목표를 현재 위치로 고정하고 팔 수축 (Guarded Contact)
        추종 오차는 관절마다 봄. (4단 팔은 정상 동작에서도 단마다 0.5~0.7 cm 뒤처지므로
        합계로 보면 2 cm 를 넘어 오작동함 - diag_arm.py 진단 결과)
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np
from .config import JOINTS, GUARD, NAMES, RampLimits
from .profile import TrapezoidProfile


@dataclass(frozen=True)
class JointGroup:
    name: str
    joints: Tuple[str, ...]
    limits: RampLimits
    split: bool = False      # True: 목표값을 여러 관절에 똑같이 나눔 (텔레스코픽 팔)
    guarded: bool = True     # 규칙 6 추종 오차 감시 대상

    def clamp(self, value):
        return min(max(value, self.limits.lo), self.limits.hi)

    def per_joint(self, value):
        n = len(self.joints)
        return np.full(n, value / n) if self.split else np.full(n, value)

    def value(self, q):
        return float(np.sum(q)) if self.split else float(q[0])


GROUPS = {
    "lift": JointGroup("lift", (NAMES.lift,), JOINTS.lift),
    "arm": JointGroup("arm", NAMES.arm, JOINTS.arm, split=True),
    "wrist_yaw": JointGroup("wrist_yaw", (NAMES.wrist_yaw,), JOINTS.wrist_yaw, guarded=False),
    "wrist_pitch": JointGroup("wrist_pitch", (NAMES.wrist_pitch,), JOINTS.wrist_pitch, guarded=False),
    # 손가락 두 관절 같은 값. 물체에 막히면 추종 오차가 커지는 것이 정상이라 추종 오차 감시 안 함
    "gripper": JointGroup("gripper", NAMES.fingers, JOINTS.gripper, guarded=False),
}
ALIASES = {NAMES.lift: "lift", NAMES.wrist_yaw: "wrist_yaw", NAMES.wrist_pitch: "wrist_pitch",
           **{j: "gripper" for j in NAMES.fingers},
           **{j: "arm" for j in NAMES.arm}}


@dataclass
class GuardEvent:
    time: float
    reason: str
    group: str


class _ActiveRamp:
    def __init__(self, profile):
        self.profile, self.t = profile, 0.0

    def advance(self, dt):
        self.t += dt
        return self.profile.position(self.t), self.profile.velocity(self.t)

    @property
    def done(self):
        return self.t >= self.profile.duration


class JointMotionController:
    def __init__(self, robot, contacts, log=print):
        self.robot, self.contacts, self.log = robot, contacts, log
        self.cmd = {}                 # 그룹 -> 현재 명령값
        self.ramps = {}               # 그룹 -> _ActiveRamp
        self.pending = {}             # 그룹 -> (목표, v, a)  베이스 정지 대기 (규칙 3)
        self.escaping = False         # 접촉 정지 후 팔 수축 중
        self.guard_enabled = True
        self.events = []              # GuardEvent 목록
        self.time = 0.0

    # ---------- 초기화 ----------
    def initialize(self):
        for name, g in GROUPS.items():
            self.cmd[name] = g.value(self.robot.joint_positions(g.joints))

    # ---------- 조회 ----------
    def actual(self, group):
        g = GROUPS[group]
        return g.value(self.robot.joint_positions(g.joints))

    def busy(self, groups=None):
        names = set(self.ramps) | set(self.pending)
        return bool(names if groups is None else names & set(groups))

    # ---------- 명령 ----------
    def ramp_to(self, joint, target, v=None, a=None):
        group = ALIASES.get(joint, joint)
        if group not in GROUPS:
            raise ValueError(f"램프 대상 아님: {joint} (lift / arm / wrist_yaw)")
        g = GROUPS[group]
        self.pending[group] = (g.clamp(target), v or g.limits.v, a or g.limits.a)

    def hold(self, group):
        """그룹 목표를 현재 위치로 고정"""
        cur = self.actual(group)
        self.cmd[group] = cur
        self.ramps.pop(group, None); self.pending.pop(group, None)
        self._send(group, cur, 0.0)

    def _send(self, group, value, velocity):
        g = GROUPS[group]
        self.robot.command(g.joints, g.per_joint(value), g.per_joint(velocity))

    # ---------- 매 물리 스텝 ----------
    def update(self, dt, base_still: bool):
        self.time += dt
        if self.pending and base_still:
            self._start_pending()
        for group, r in self.ramps.items():
            self.cmd[group], vel = r.advance(dt)
            self._send(group, self.cmd[group], vel)
        if self.guard_enabled:
            self._guard()
        for group in [k for k, r in self.ramps.items() if r.done]:
            del self.ramps[group]
        if self.escaping and "arm" not in self.ramps:
            self.escaping = False

    def _start_pending(self):
        for group, (target, v, a) in self.pending.items():
            start = self.cmd[group] if group in self.ramps else self.actual(group)   # 새 램프는 실제 위치에서
            self.ramps[group] = _ActiveRamp(TrapezoidProfile(start, target, v, a))
        self.pending.clear()

    # ---------- 규칙 6 ----------
    def _guard(self):
        err_joint, err = self._worst_tracking_error()
        if err > GUARD.track_err_m:
            if self.escaping:
                self.hold("arm")
                self.log(f"[접촉 정지] 수축 중 {err_joint} 추종 오차 {err*100:.1f} cm -> 그 자리 고정")
            else:
                self._guarded_stop(f"{err_joint} 추종 오차 {err*100:.1f} cm > {GUARD.track_err_m*100:.0f} cm")
            return
        f, link, others = self.contacts.max_force()     # [확정] 차량과의 접촉 (모든 링크)
        moving = [k for k in self.ramps if GROUPS[k].guarded]
        if moving and not self.escaping and f > GUARD.contact_force_n:
            self._guarded_stop(f"{link} 접촉력 {f:.1f} N > {GUARD.contact_force_n:.0f} N (상대 {others})")

    def _worst_tracking_error(self):
        worst, worst_joint = 0.0, None
        for group in self.ramps:
            g = GROUPS[group]
            if not g.guarded:
                continue
            errs = np.abs(g.per_joint(self.cmd[group]) - self.robot.joint_positions(g.joints))
            k = int(np.argmax(errs))
            if errs[k] > worst:
                worst, worst_joint = float(errs[k]), g.joints[k]
        return worst_joint, worst

    def _guarded_stop(self, reason):
        groups = ",".join(self.ramps) or "-"
        self.events.append(GuardEvent(round(self.time, 3), reason, groups))
        self.log(f"[접촉 정지] t={self.time:.2f}s {reason} ({groups}) -> 목표를 현재 위치로 고정, 팔 수축")
        for group in list(self.ramps):
            self.hold(group)
        self.pending.clear()
        self.escaping = True
        g = GROUPS["arm"]
        self.ramps["arm"] = _ActiveRamp(TrapezoidProfile(self.actual("arm"), 0.0, g.limits.v, g.limits.a))
