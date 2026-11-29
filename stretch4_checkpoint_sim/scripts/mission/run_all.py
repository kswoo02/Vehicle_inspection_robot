"""검문 순서와 복귀

검문: P1 -> P2 -> (P3 경유) -> P4 -> P5.  자리 사이: 팔 수축 확인 후 바로 출발, 경유점(P3 포함)은 멈추지 않고 지남.
복귀: P5 -> P4 -> (P3 경유) -> P2 -> P1 이동만.
위험 물품이 검출되면 on_hazard(spot, view) 가 처리하고, 같은 자리의 그 시점부터 검사를 이어 감.
"""
import math

from . import frames as F
from .frames import Pose2
from .states import Step, State
from .arrival import check_arrival
from stretch_safe.config import PATH


def p3_hook(spot="P3"):
    """후방(트렁크) 자리: 검사 동작은 구현하지 않음 (자리만 남김)"""
    return None


class MissionRunner:
    def __init__(self, ex, s, inspector, vf, vmax_at, start_pose, log=print, on_hazard=None, trace=None, on_spot_done=None):
        """trace: RunTrace (자리 출발·도착 때 문 각도 기록). None 이면 기록 안 함"""
        self.ex, self.s, self.insp, self.vf, self.vmax_at = ex, s, inspector, vf, vmax_at
        self.trace = trace
        self.on_spot_done = on_spot_done      # 시험 모드: 자리 검사가 끝나면 호출 (미검출 [FAIL] 판정)
        self.start, self.log, self.on_hazard = start_pose, log, on_hazard
        self.done = []                 # (자리, 단계, 시뮬레이션 시각)

    def _move(self, label, waypoints, timeout=PATH.move_timeout):
        s = self.s
        if self.trace:
            self.trace.mark("출발", label)
        self.ex.run(Step(label, State.MOVE,
                         entry=lambda: s.travel_pose_ok() or True, entry_desc="",
                         start=lambda: s.move_path(waypoints, self.vmax_at),
                         done=lambda: not s.busy(), done_desc="경로 끝", timeout=timeout,
                         measure=lambda: s.robot.pose()[0][:2].round(3).tolist()))
        check_arrival(self.ex, s, label.replace(" 이동", " 도착"), log=self.log)
        if self.trace:
            self.trace.mark("도착", label)

    def move_to(self, a, b):
        if a == "S":
            st = self.start
            wps = [st.as_tuple()] + [p.as_tuple() for p in F.start_to_p1(st, self.vf)] + [self.vf.to_world(F.SPOTS["P1"]).as_tuple()]
        else:
            wps = [p.as_tuple() for p in F.route_world(a, b, self.vf)]
        via = F.VIA_SPOTS.get((a, b))
        self._move(f"{a}->{b} 이동" + (f" ({via} 경유)" if via else ""), wps)
        if via:
            p3_hook(via)
            self.done.append((via, "통과(경유)", round(self.ex.sim.t, 1)))

    def inspect(self, spot):
        if getattr(self, "on_spot_start", None):
            self.on_spot_start(spot)                   # [2026-11-29] 베이스 원인 기록 시작 (도착 판정 직후)
        start_view, regrasp = 1, None
        while True:
            recs = self.insp.inspect(spot, start_view=start_view)
            hit = [r for r in recs if r[3]]
            if not hit:
                # 마찰 집기가 미끄러져 SG 로 다시 하려는데 그 물품이 다시 보이지 않음 -> [FAIL] (재시도 없음)
                self.ex.check(regrasp is None, f"{spot} 집기 전환", "미끄러진 물품을 같은 시점부터 다시 검출", dict(view=regrasp))
                break
            view = hit[-1][0]
            self.log(f"[임무] 위험 물품 감지: {spot} 시점{view}")
            if self.on_hazard is None:
                raise RuntimeError("위험 물품 처리기가 없음")
            r = self.on_hazard(spot, view, hit[-1])
            regrasp = view if r == "regrasp" else None
            # 저장한 자리·시점부터 재개 (같은 시점에서 다시 촬영). 오검출(차량 밖)이면 다음 시점부터 [확정 2026-11-29]
            start_view = view + 1 if r == "false" else view
        if self.on_spot_done is not None:
            self.on_spot_done(spot)
        self.done.append((spot, "검사 완료", round(self.ex.sim.t, 1)))

    def run(self):
        prev = "S"
        for spot in F.INSPECT_ORDER:
            self.move_to(prev, spot)
            self.inspect(spot)
            prev = spot
        for a, b in zip(F.RETURN_ORDER[:-1], F.RETURN_ORDER[1:]):
            self.move_to(a, b)
            self.done.append((b, "복귀 통과", round(self.ex.sim.t, 1)))
        return self.done
