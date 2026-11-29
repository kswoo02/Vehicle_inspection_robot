"""Stretch 4 안전 동작 묶음: 관절 램프 + 접촉 감시 + 베이스 구동 + 동작 순서

move_base(dx, dy, dyaw, slow)  자동 순서 [확정 이동 자세: 팔 연장 0 만 지킴, 손목·리프트(0.6 m 이하)는 그대로]
    팔 수축 -> (리프트 > 0.6 이면 0.6 으로 내림) -> 정지 확인 -> 직선 -> 회전 -> 정지 확인
prepare_work(lift)             작업 준비: 정지 확인 -> 리프트 작업 높이 -> 손목 펴기
ramp_to(joint, target)         팔·리프트·손목 램프 (규칙 5·6)

사용 (독립 실행)
    s = SafeStretch(root); s.before_play()          # 센서·바퀴 설정 (재생 전)
    world.reset(); s.after_play()
    world.add_physics_callback("stretch", s.update)
"""
import math
import numpy as np
from .config import TRAVEL, BASE, LIFT_SETTLE
from .robot import RobotHandle
from .contact import ContactMonitor
from .joints import JointMotionController
from .base import BaseDriver
from .errors import SafetyError, TravelPoseError, MotionInterlockError

POS_TOL = 0.005      # [선정] 이동 자세 확인 허용 오차 [m]
SETTLE_V = 0.02      # [선정] 관절 정착 판정 속도 [m/s, rad/s] (램프가 끝나도 구동이 약한 손목은 잠시 출렁임)
SETTLE_HOLD_S = 0.25 # [선정] 정착 판정 연속 시간 [s]
SETTLE_MAX_S = 3.0   # [선정] 정착 대기 최대 시간 [s] (넘으면 그 상태로 도달 확인)
LIFT_TOL = 0.01      # [선정] 리프트 0.3 m 고정 확인 허용 오차 [m] (리프트 중력 처짐 1 mm 이하 [계산])
YAW_TOL = 0.05       # [선정] 손목 수납 확인 허용 오차 [rad]


# ===================== 동작 단계 =====================
class Phase:
    label = ""
    def start(self, s): pass
    def done(self, s): return True
    def finish(self, s): pass


class JointPhase(Phase):
    """관절 그룹을 목표로 램프하고 끝나면 도달 확인"""
    def __init__(self, group, target, check, label, only_if=None):
        self.group, self.target, self.check, self.label, self.only_if = group, target, check, label, only_if

    def start(self, s):
        self.settle_t = self.wait_t = 0.0
        if self.only_if is None or self.only_if(s.joints.actual(self.group)):
            s.joints.ramp_to(self.group, self.target)

    def done(self, s):
        """램프가 끝나고 관절이 정착(속도 < SETTLE_V 가 SETTLE_HOLD_S 동안)한 뒤 완료"""
        if s.joints.busy([self.group]) or s.joints.escaping:
            return False
        from .joints import GROUPS
        dt = s.base.last_dt
        self.wait_t += dt
        if self.group == "lift":
            # [확정] 리프트는 목표 오차 5 mm 이하가 될 때까지 기다림 (그 뒤에 팔)
            return abs(s.joints.actual("lift") - s.joints.cmd["lift"]) <= LIFT_SETTLE.tol or self.wait_t >= LIFT_SETTLE.timeout
        slow = float(np.max(np.abs(s.robot.joint_velocities(GROUPS[self.group].joints)))) < SETTLE_V
        self.settle_t = self.settle_t + dt if slow else 0.0
        return self.settle_t >= SETTLE_HOLD_S or self.wait_t >= SETTLE_MAX_S

    def finish(self, s):
        value = s.joints.actual(self.group)
        if not self.check(value):
            raise TravelPoseError(f"{self.label} 실패: {self.group} = {value:.3f}")


class WaitStill(Phase):
    label = "정지 확인"
    def done(self, s):
        return s.base.still


class BaseMotion(Phase):
    def __init__(self, kind, amount, vmax=None, yaw_tol=None):
        self.kind, self.amount, self.vmax, self.yaw_tol = kind, amount, vmax, yaw_tol
        self.label = {"line": "직선 이동", "path": "경로 이동"}.get(kind, "회전")

    def start(self, s):
        s.assert_travel_pose()
        if self.kind == "line":
            s.base.translate(self.amount[0], self.amount[1], self.vmax)
        elif self.kind == "path":
            s.base.follow(self.amount, self.vmax)          # amount: 경유점, vmax: 위치별 최고 속도 함수
        elif self.kind == "turnfb":
            s.base.turn_to(self.amount, self.yaw_tol)                    # amount: 목표 방향 (월드 rad), 되먹임
        else:
            s.base.rotate(self.amount)
        self.events_before = len(s.base.events)

    def done(self, s):
        if s.joints.busy():
            raise MotionInterlockError("베이스 이동 중 팔·리프트·손목 동작 (규칙 3)")
        return not s.base.moving

    def finish(self, s):
        if len(s.base.events) > self.events_before:
            raise SafetyError("이동 중 접촉으로 베이스 급정지: " + str(s.base.events[-1]))


def retract_arm():
    return JointPhase("arm", TRAVEL.arm, lambda v: v <= TRAVEL.arm + TRAVEL.arm_tol, "팔 수축",
                      only_if=lambda v: v > POS_TOL)

def lift_to_travel_max():
    return JointPhase("lift", TRAVEL.lift_max, lambda v: v <= TRAVEL.lift_max + LIFT_TOL, "리프트 0.6 m 이하로",
                      only_if=lambda v: v > TRAVEL.lift_max + LIFT_TOL)


# ===================== 묶음 =====================
class SafeStretch:
    def __init__(self, root_path, log=print):
        self.log = log
        self.robot = RobotHandle(root_path)
        self.contacts = ContactMonitor(self.robot)
        self.joints = JointMotionController(self.robot, self.contacts, log)
        self.base = BaseDriver(self.robot, self.contacts, log)
        self.queue, self.phase = [], None
        self.error = None

    # ---------- 준비 ----------
    def before_play(self):
        return self.contacts.create_sensors()

    def after_play(self):
        self.robot.initialize()
        self.contacts.initialize()
        self.joints.initialize()
        self.base.omni.initialize()

    # ---------- 명령 ----------
    def move_base(self, dx=0.0, dy=0.0, dyaw=0.0, slow=False):
        vmax = BASE.door_vmax if slow else BASE.lin_vmax
        self.queue += [retract_arm(), lift_to_travel_max()]
        # 이동마다 직전에 팔 수축·정지 확인 (감속 중 팔이 관성으로 밀려 나온 것을 되돌린 뒤 다음 이동)
        if math.hypot(dx, dy) > 1e-9:
            self.queue += [retract_arm(), WaitStill(), BaseMotion("line", (dx, dy), vmax)]
        if abs(dyaw) > 1e-9:
            self.queue += [retract_arm(), WaitStill(), BaseMotion("turn", dyaw)]
        self.queue += [WaitStill()]

    def move_path(self, waypoints, vmax_at):
        """[확정] 팔 수축을 확인하면 바로 출발, 경유점은 멈추지 않고 지남"""
        self.queue += [retract_arm(), lift_to_travel_max(), BaseMotion("path", list(waypoints), vmax_at)]

    def turn_in_place(self, yaw_world, yaw_tol=None):
        """[확정 4단계] 제자리 회전 (팔 수축·리프트 0.6 이하 확인 후, 되먹임)"""
        self.queue += [retract_arm(), lift_to_travel_max(), BaseMotion("turnfb", float(yaw_world), yaw_tol=yaw_tol)]

    def prepare_work(self, lift):
        """작업 자리에서: 리프트를 작업 높이로 올린 뒤 손목을 폄 (그리퍼가 창 높이에서 펴지도록)"""
        self.queue += [WaitStill(),
                       JointPhase("lift", lift, lambda v: abs(v - lift) < 2 * POS_TOL, "리프트 작업 높이"),
                       JointPhase("wrist_yaw", 0.0, lambda v: abs(v) < YAW_TOL, "손목 펴기")]

    def ramp_to(self, joint, target, v=None, a=None):
        self.joints.ramp_to(joint, target, v, a)

    def busy(self):
        if self.error:
            return False
        return bool(self.queue) or self.phase is not None or self.joints.busy() or self.base.moving

    # ---------- 상태 ----------
    def pose(self):
        return {"lift": round(self.joints.actual("lift"), 3), "arm": round(self.joints.actual("arm"), 3),
                "wrist_yaw": round(self.joints.actual("wrist_yaw"), 3), "wrist_pitch": round(self.joints.actual("wrist_pitch"), 3)}

    def travel_pose_ok(self):
        p = self.pose()
        return p["arm"] <= TRAVEL.arm + TRAVEL.arm_tol and p["lift"] <= TRAVEL.lift_max + LIFT_TOL

    def assert_travel_pose(self):
        if not self.travel_pose_ok():
            raise TravelPoseError(f"이동 자세 아님: {self.pose()} (규칙 3)")

    # ---------- 매 물리 스텝 ----------
    def update(self, dt):
        self.contacts.update(dt)
        self.base.update(dt)
        self.joints.update(dt, base_still=self.base.still)
        if self.base.hold_fault is not None and self.error is None:      # [확정 2026-11-29] 브레이크 건 뒤 방향 0.2° 넘게 변함
            self.error = self.base.hold_fault
        if self.error:
            return
        try:
            self._advance()
        except SafetyError as e:
            self.error = str(e)
            self.queue.clear(); self.phase = None
            self.log("[동작 중단]", self.error)

    def _advance(self):
        if self.phase is None:
            if not self.queue:
                return
            self.phase = self.queue.pop(0)
            self.phase.start(self)
        if self.phase.done(self):
            self.phase.finish(self)
            self.phase = None
