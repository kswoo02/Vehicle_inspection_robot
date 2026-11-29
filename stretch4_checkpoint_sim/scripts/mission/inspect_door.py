"""문 한 곳 검사 (P1, P2, P4, P5 같은 동작)

1 도착·완전 정지 확인  2 리프트 작업 높이
3 시점마다 [지시 순서]: 손목 수평(pitch 0)·정면(yaw 0) -> 팔 연장 -> 손목 yaw -> 손목 숙임 -> 정착 -> 손목 카메라 촬영
4 위험 물품이 없으면 역순으로 빼냄: 손목 수평 -> 정면 -> 팔 수축 -> 다음 자리
동작 목록은 view_moves() 하나에서 만들고, 실행(DoorInspector)과 정적 검사(static_route)가 같이 씀.
"""
from stretch_safe.config import INSPECTION, ScanView, LIFT_SETTLE, PATH
from .frames import IS_FRONT
from .states import Executor, State, Step

CAPTURE = "capture"


def views_for(spot, cfg=INSPECTION):
    """자리별 시점 목록 (번호 = 1부터, 재개용). cfg.views 에 자리가 있으면 그것 (위 -> 아래 대상 순서 [확정 2026-11-28]),
    없으면 옛 공통 + 자리별 시점"""
    if spot in getattr(cfg, "views", {}):
        return list(cfg.views[spot])
    return list(cfg.common) + list(cfg.extra.get(spot, ()))


def view_moves(spot, work_lift, cfg=INSPECTION, start_view=1, adjust=None):
    """[(설명, 목표 dict | CAPTURE, 시점번호, 시점)]  목표 키: lift / arm / wrist_yaw / wrist_pitch
    adjust(view) -> (arm, wrist_yaw): 도착 오차 보정값 (실행 때만. 정적 검사는 None = 계획값)"""
    vs = views_for(spot, cfg)
    first = next((v for i, v in enumerate(vs, start=1) if i >= start_view), None)
    lift0 = work_lift if first is None or first.lift is None else first.lift
    moves = [("리프트 작업 높이 %.2f" % lift0, {"lift": lift0}, 0, None)]
    cur = dict(arm=0.0, wrist_yaw=0.0, wrist_pitch=0.0, lift=lift0)

    def go(desc, key, val, i, v):
        if abs(cur[key] - val) > 1e-6:
            moves.append((desc, {key: val}, i, v))
            cur[key] = val
    for i, v in enumerate(vs, start=1):
        if i < start_view:
            continue
        go(f"시점{i} 손목 수평", "wrist_pitch", 0.0, i, v)
        go(f"시점{i} 손목 정면", "wrist_yaw", 0.0, i, v)
        vl = work_lift if v.lift is None else v.lift
        if abs(cur["lift"] - vl) > 1e-6:                 # 리프트를 바꾸는 시점: 팔을 먼저 접고 리프트 (차 안에서 리프트를 움직이지 않음)
            go(f"시점{i} 팔 수축 (리프트 변경 전)", "arm", 0.0, i, v)
            go(f"시점{i} 리프트 {vl:.2f}", "lift", vl, i, v)
        arm, wyaw = adjust(v) if adjust else (v.arm, v.wrist_yaw)
        go(f"시점{i} 팔 {arm:.3f}", "arm", arm, i, v)
        go(f"시점{i} 손목 yaw {wyaw:.3f}", "wrist_yaw", wyaw, i, v)
        go(f"시점{i} 손목 숙임 {v.wrist_pitch:.2f}", "wrist_pitch", v.wrist_pitch, i, v)
        moves.append((f"시점{i} {v.name} 촬영", CAPTURE, i, v))
    y, p, _ = cfg.travel_wrist
    go("빼냄 손목 수평", "wrist_pitch", p, 0, None)
    go("빼냄 손목 정면", "wrist_yaw", y, 0, None)
    go("빼냄 팔 수축", "arm", 0.0, 0, None)
    return moves


class DoorInspector:
    def __init__(self, ex: Executor, s, cams, out_dir, detector=None, work_lift=None, cfg=INSPECTION, comp=None):
        """work_lift: 자리 -> 작업 리프트 (정적 검사에서 정한 값)
        comp: ArrivalCompensator (도착 오차를 팔 연장량·손목 yaw 로 흡수). None 이면 계획값 그대로"""
        self.ex, self.s, self.cams, self.out, self.detector, self.cfg = ex, s, cams, out_dir, detector, cfg
        self.comp = comp
        self.last_frame = None      # 마지막 손목 영상 (위험 물품 위치 계산용)
        self.detections = []        # (자리, 시점 번호, 시점 이름, 위험 검출 수)
        self.probe = None           # 시험 모드: probe(spot, i) -> 그 자리 시험 물품의 영상 위치 (가장 가까웠던 시점 보고용)
        self.probes = []            # (자리, 시점 번호, probe 결과)
        self.work_lift = work_lift or {}
        self.records = []

    def _joint_step(self, stage, targets, timeout=40.0):
        s = self.s

        def start():
            for k, v in targets.items():
                s.ramp_to(k, v)
        desc = ", ".join("%s %.2f" % kv for kv in targets.items())

        def lift_settled():
            """[확정] 리프트를 움직였으면 목표 오차 5 mm 이하까지 기다린 뒤 다음 동작"""
            return "lift" not in targets or abs(s.joints.actual("lift") - targets["lift"]) <= LIFT_SETTLE.tol
        if "lift" in targets:
            desc += " (오차 <= %.0f mm)" % (LIFT_SETTLE.tol * 1000)
        return Step(stage, State.SCAN, entry=lambda: s.base.still, entry_desc="베이스 정지 (속도 < 0.01 m/s)",
                    start=start, done=lambda: not s.joints.busy() and not s.joints.escaping and lift_settled(), done_desc=desc,
                    timeout=timeout, measure=lambda: dict(joints=s.pose(), base=s.base.still_report()))

    def arrive(self, spot):
        s = self.s
        return Step(f"{spot} 도착", State.ARRIVE, done=lambda: s.base.still_time >= PATH.arrive_settle_s and not s.base.moving,
                    done_desc="완전 정지 (창 평균 < 0.01 m/s, < 0.01 rad/s 가 %.1f s 연속)" % PATH.arrive_settle_s, timeout=PATH.arrive_timeout,
                    measure=lambda: dict(base=s.base.still_report(), pose=s.robot.pose()[0][:2].round(3).tolist()))

    def inspect(self, spot, start_view=1):
        """반환: [(시점 번호, 시점 이름, 영상 경로, 검출 결과)]. 검출되면 그 시점에서 멈추고 반환 (호출 쪽이 처리 후 재개)"""
        self.ex.run(self.arrive(spot))
        lift = self.work_lift.get(spot, self.cfg.work_lift[spot])
        adjust = None
        if self.comp is not None:
            self.comp.set_arrival(spot, self.s.robot.pose()[0], self.s.robot.yaw())
            adjust = self.comp.adjust_for(spot, lift, self.ex)
        out = []
        for desc, tgt, i, v in view_moves(spot, lift, self.cfg, start_view, adjust):
            if tgt == CAPTURE:
                self.ex.sim.run(self.cfg.settle_s)
                frames = self.cams.capture(("wrist",))
                paths = self.cams.save(frames, self.out, f"{spot}_v{i}_{v.name}")
                self.last_frame = frames["wrist"]
                if self.probe is not None:
                    self.probes.append((spot, i, self.probe(spot, i)))
                det = self.detector(frames["wrist"], tag=f"{spot}_v{i}_{v.name}") if self.detector else None
                if self.detector:
                    self.detections.append((spot, i, v.name, len(det)))
                rec = (i, v.name, paths[0], det)
                out.append(rec)
                self.records.append((spot,) + rec)
                if det:
                    return out
                continue
            self.ex.run(self._joint_step(f"{spot} {desc}", tgt))
        return out
