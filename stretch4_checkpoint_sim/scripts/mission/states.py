"""임무 상태와 실행 도우미

상태마다 진입 조건과 완료 조건을 둔다. 조건이 안 맞으면 즉시 멈추고 한 줄 출력:
  [FAIL] 단계 / 조건 / 측정값
자동 재시도·재계획 없음.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class State(Enum):
    IDLE = "idle"
    MOVE = "move"                 # 자리 사이 이동
    ARRIVE = "arrive"             # 도착, 완전 정지 확인
    PREPARE = "prepare"           # 리프트 작업 높이
    SCAN = "scan"                 # 시점별 촬영·검출
    RETRACT = "retract"           # 팔 수축
    HAZARD_PICK = "hazard_pick"
    HAZARD_CALL = "hazard_call"
    HAZARD_PLACE = "hazard_place"
    DONE = "done"
    FAILED = "failed"


class MissionFail(RuntimeError):
    def __init__(self, stage, condition, measured):
        super().__init__(f"[FAIL] {stage} / {condition} / {measured}")
        self.stage, self.condition, self.measured = stage, condition, measured


@dataclass
class Step:
    """한 상태: entry() 가 참이어야 시작, start() 로 명령, done() 이 참이면 완료. timeout 안에 끝나야 함"""
    stage: str
    state: State
    entry: Optional[Callable[[], bool]] = None
    entry_desc: str = ""
    start: Optional[Callable[[], None]] = None
    done: Callable[[], bool] = lambda: True
    done_desc: str = ""
    timeout: float = 60.0
    measure: Callable[[], object] = lambda: None


class Executor:
    """Step 을 시뮬레이션을 돌리며 하나씩 실행 (sim.run 을 씀)"""

    def __init__(self, sim, robot, log=print):
        self.sim, self.s, self.log = sim, robot, log
        self.state = State.IDLE
        self.trace = []

    def check(self, ok, stage, condition, measured):
        if not ok:
            self.state = State.FAILED
            raise MissionFail(stage, condition, measured)

    def run(self, step: Step):
        self.state = step.state
        self.cur_stage = step.stage
        type(self).last_stage = step.stage            # 멈춤 감시용 (main.start_stall_watch)
        if step.entry is not None:
            self.check(step.entry(), step.stage, "진입: " + step.entry_desc, step.measure())
        if step.start is not None:
            step.start()
        t0 = self.sim.t
        ok = self.sim.run(step.timeout, until=lambda: self.s.error is not None or step.done())
        if self.s.error:
            self.check(False, step.stage, "안전 정지 없음", self.s.error)
        self.check(ok, step.stage, "완료: %s (%.0f s 안)" % (step.done_desc, step.timeout), step.measure())
        self.trace.append((step.stage, round(self.sim.t - t0, 2)))
        return True
