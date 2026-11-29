"""도착 판정 확인 + 도착 오차 보정 (팔 연장량·손목 yaw)

check_arrival: 경로 이동 단계가 끝난 뒤, 도착 판정(위치 2 cm, 방향 0.57°)을 경로 시간 + 20 s 안에 맞췄는지 확인.
  못 맞췄으면 [FAIL] 로 멈춤. 맞췄으면 위치·방향 오차를 로그로 남김.
ArrivalCompensator: 실제 베이스 자세를 읽어, 시점마다 공구점(grasp_center_link) 수평 위치가
  목표 자세에서 계획한 위치와 같아지도록 팔 연장량(팔 방향)과 손목 yaw(옆 방향)를 다시 계산.
  계산은 Lula FK 만 씀 (시뮬레이션 시험 없음). 보정 후 정적 재검사는 하지 않음 [확정].
"""
import math

import numpy as np

from stretch_safe.config import PATH, ARRIVAL, JOINTS, TRACK_GUARD
from . import frames as F


def check_arrival(ex, s, stage, cfg=PATH, log=print, yaw_tol=None):
    """경로 이동 Step 다음에 호출. 반환: follower.result (위치·방향 오차)"""
    f = s.base.last_follower
    ex.check(f is not None and f.done, stage, "경로 이동 종료", None if f is None else dict(done=f.done))
    ex.check(f.fault is None, stage, "문 구간 옆 오차 <= %.0f cm" % (TRACK_GUARD.lat_fail * 100), f.fault)
    ex.check(not f.timed_out, stage,
             "도착 판정: 위치 < %.0f cm, 방향 < %.1f° (경로 끝 뒤 %.0f s 안)" % (cfg.arrive_tol * 100, math.degrees(cfg.arrive_yaw_tol if yaw_tol is None else yaw_tol), cfg.arrive_timeout),
             f.result)
    log(f"[도착] {stage}: {f.result}")
    return f.result


class ArrivalCompensator:
    def __init__(self, geo, vf, cfg=ARRIVAL, log=print):
        self.geo, self.vf, self.cfg, self.log = geo, vf, cfg, log
        self.target = None        # (xy, yaw) 목표 자세 (월드)
        self.actual = None        # (xy, yaw) 실제 자세 (월드)

    def set_arrival(self, spot, actual_xy, actual_yaw):
        """도착 직후 1회. 목표 자세 기준 앞(팔 방향)·옆·방향 오차를 기록하고 로그"""
        t = self.vf.to_world(F.SPOTS[spot])
        self.target = (np.array([t.x, t.y]), t.yaw)
        self.actual = (np.asarray(actual_xy, float)[:2], float(actual_yaw))
        d = self.actual[0] - self.target[0]
        c, sn = math.cos(t.yaw), math.sin(t.yaw)
        err = dict(fwd_m=round(c * d[0] + sn * d[1], 4), lat_m=round(-sn * d[0] + c * d[1], 4),
                   yaw_deg=round(math.degrees(F.wrap(self.actual[1] - t.yaw)), 3))
        self.log(f"[도착 보정] {spot} 베이스 오차 (목표 기준, 앞 = 팔 방향 / 옆 = 왼쪽): {err}")
        return err

    def _tool_xy(self, pose, lift, arm, wyaw, pitch):
        q = self.geo.q(lift, arm, wyaw, pitch)
        return np.asarray(self.geo.frame_world(pose[0], pose[1], q, self.cfg.tool_frame), float)[:2]

    def correct(self, lift, arm, wyaw, pitch):
        """계획 (arm, wyaw) -> 보정 (arm', wyaw', 잔차 m). 공구점 수평 위치를 목표 자세 기준 계획 위치에 맞춤"""
        goal = self._tool_xy(self.target, lift, arm, wyaw, pitch)
        x = np.array([arm, wyaw], float)
        lo = np.array([JOINTS.arm.lo, JOINTS.wrist_yaw.lo]); hi = np.array([JOINTS.arm.hi, JOINTS.wrist_yaw.hi])
        h = self.cfg.fd_step
        for _ in range(self.cfg.iters):
            r = self._tool_xy(self.actual, lift, x[0], x[1], pitch) - goal
            J = np.column_stack([(self._tool_xy(self.actual, lift, x[0] + h, x[1], pitch) - goal - r) / h,
                                 (self._tool_xy(self.actual, lift, x[0], x[1] + h, pitch) - goal - r) / h])
            x = np.clip(x - np.linalg.solve(J, r), lo, hi)
        res = float(np.linalg.norm(self._tool_xy(self.actual, lift, x[0], x[1], pitch) - goal))
        return float(x[0]), float(x[1]), res

    def adjust_for(self, spot, lift, ex):
        """view_moves 에 넘길 adjust(view) -> (arm, wrist_yaw). 잔차가 solve_tol 을 넘으면 [FAIL]"""
        def adjust(v):
            a, y, res = self.correct(lift if v.lift is None else v.lift, v.arm, v.wrist_yaw, v.wrist_pitch)
            self.log(f"[도착 보정] {spot} {v.name}: 팔 {v.arm:.3f} -> {a:.4f} m, 손목 yaw {v.wrist_yaw:.3f} -> {y:.4f} rad, 잔차 {res * 1000:.2f} mm")
            ex.check(res <= self.cfg.solve_tol, f"{spot} {v.name} 도착 보정",
                     "공구점 수평 잔차 <= %.0f mm" % (self.cfg.solve_tol * 1000), dict(residual_mm=round(res * 1000, 2), arm=a, wrist_yaw=y))
            return a, y
        return adjust
