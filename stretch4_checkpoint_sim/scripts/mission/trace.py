"""3단계 원인 추적 기록 (동작에는 관여하지 않음)

- 문 4개 각도: 자리 출발·도착 때 재생 직후 대비 변화 [deg] (문은 경첩 구동으로 잡힌 동적 강체)
- 경로 추종 오차: 경로 이동 중 0.25 s 간격, 옆 오차(경로에서 벗어남)·뒤처짐(경로 따라)·방향 -> CSV.
  구간별로 옆 오차 최대(문 구간 / 밖 따로)와 뒤처짐 최대를 따로 출력
"""
import csv
import math
import os

import numpy as np

from stretch_safe.config import RUN_TRACE, SCENE


def _yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class DoorWatch:
    def __init__(self, scene=SCENE):
        self.paths = {d: f"{scene.car_path}/{d}" for d in scene.doors_open_deg}
        self.prims = {}
        for d, p in self.paths.items():
            try:                                     # 물리 값 (재생 중 강체 자세)
                from isaacsim.core.prims import SingleRigidPrim
                prim = SingleRigidPrim(prim_path=p, name="watch_" + d)
                prim.initialize()
            except Exception:                        # noqa: BLE001  물리 뷰를 못 만들면 USD 자세 (물리 -> USD 갱신)
                from isaacsim.core.prims import SingleXFormPrim
                prim = SingleXFormPrim(prim_path=p, name="watch_" + d)
            self.prims[d] = prim
        self.yaw0 = self._yaws()

    def _yaws(self):
        return {d: _yaw_of(np.asarray(p.get_world_pose()[1], float)) for d, p in self.prims.items()}

    def delta_deg(self):
        y = self._yaws()
        return {d: round(math.degrees(math.atan2(math.sin(y[d] - self.yaw0[d]), math.cos(y[d] - self.yaw0[d]))), 3) for d in y}


class RunTrace:
    def __init__(self, sim, s, out_dir, cfg=RUN_TRACE, log=print):
        self.sim, self.s, self.cfg, self.log = sim, s, cfg, log
        self.csv = os.path.join(out_dir, cfg.csv_name)
        self.doors = DoorWatch()
        self.segment = "-"
        self.rows = []               # (t, 구간, 옆 오차 m, 뒤처짐 m, 방향 오차 deg, 명령 속도 m/s, 문 구간)
        self.door_rows = []          # (t, 사건, 구간, {문: deg})
        self._acc = 0.0
        sim.add(self._on_step)

    def _on_step(self, dt):
        self._acc += dt
        if self._acc < self.cfg.period:
            return
        self._acc = 0.0
        b = self.s.base
        f = b.last_follower
        if b.motion is None or f is None or f.done:
            return
        tr = f.track
        self.rows.append((round(self.sim.t, 2), self.segment, round(tr["lat"], 4), round(tr["lag"], 4),
                          round(math.degrees(f.err[1]), 3), round(float(np.linalg.norm(b.cmd_v)), 3), int(tr["door"])))

    def mark(self, event, segment):
        """event: 출발 / 도착. 문 각도 변화를 기록하고 한 줄 출력"""
        if event == "출발":
            self.segment = segment
        d = self.doors.delta_deg()
        self.door_rows.append((round(self.sim.t, 2), event, segment, d))
        self.log(f"[문 각도] {segment} {event} t={self.sim.t:.1f}s 재생 직후 대비 {d}")

    def report(self):
        with open(self.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "segment", "lat_err_m", "lag_m", "yaw_err_deg", "cmd_speed_mps", "door_zone"])
            w.writerows(self.rows)
            w.writerow([])
            w.writerow(["t", "door_event", "segment"] + list(self.doors.paths))
            for t, ev, seg, d in self.door_rows:
                w.writerow([t, ev, seg] + [d[k] for k in self.doors.paths])
        segs = {}
        for t, seg, lat, lag, ey, v, door in self.rows:
            m = segs.setdefault(seg, {"door": (0.0, None), "out": (0.0, None), "lag": (0.0, None), "yaw": 0.0})
            k = "door" if door else "out"
            if abs(lat) > m[k][0]:
                m[k] = (abs(lat), t)
            if lag > m["lag"][0]:
                m["lag"] = (lag, t)
            m["yaw"] = max(m["yaw"], abs(ey))
        for seg, m in segs.items():
            self.log(f"[추종] {seg}: 옆 오차 최대 문 구간 {m['door'][0] * 100:.1f} cm (t={m['door'][1]}) / 문 구간 밖 "
                     f"{m['out'][0] * 100:.1f} cm (t={m['out'][1]}), 뒤처짐 최대 {m['lag'][0] * 100:.1f} cm (t={m['lag'][1]}), 방향 최대 {m['yaw']:.2f}°")
        if self.door_rows:
            worst = {k: max(abs(r[3][k]) for r in self.door_rows) for k in self.doors.paths}
            self.log(f"[문 각도] 실행 중 최대 변화 {worst}")
        self.log("기록 파일:", self.csv)


class BaseDriftLog:
    """[확정 2026-11-29] 원인 기록 (동작 안 바꿈): 자리 도착 판정부터 집기 시작까지 0.25 s 마다
    베이스 위치·방향, 바퀴 3개 속도 명령과 실제 속도. CSV output/step4/base_drift_<자리>.csv + 요약 로그"""

    def __init__(self, sim, s, out_dir, period=0.25, log=print):
        import os
        self.sim, self.s, self.out, self.period, self.log = sim, s, out_dir, period, log
        os.makedirs(out_dir, exist_ok=True)
        self.spot, self.rows, self.acc, self.done = None, [], 0.0, set()
        sim.add(self._step)

    def start(self, spot):
        if spot in self.done or self.spot is not None:
            return
        self.spot, self.rows, self.acc = spot, [], self.period
        self.log(f"[베이스 기록] {spot}: 시작 (도착 판정 직후)")

    def _step(self, dt):
        if self.spot is None:
            return
        self.acc += dt
        if self.acc < self.period:
            return
        self.acc = 0.0
        import math
        import numpy as np
        p = self.s.robot.pose()[0]
        om = self.s.base.omni
        cmd = getattr(om, "last_cmd", np.zeros(len(om.wheels)))
        act = self.s.robot.joint_velocities(om.wheels)
        self.rows.append((round(self.sim.t, 2), round(float(p[0]), 4), round(float(p[1]), 4), round(math.degrees(self.s.robot.yaw()), 3),
                          *[round(float(c), 4) for c in cmd], *[round(float(a), 4) for a in act]))

    def stop(self, spot, why):
        if self.spot != spot:
            return
        import csv, os
        f = os.path.join(self.out, f"base_drift_{spot}.csv")
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "x", "y", "yaw_deg", "cmd_w0", "cmd_w1", "cmd_w2", "act_w0", "act_w1", "act_w2"])
            w.writerows(self.rows)
        if self.rows:
            y0, y1 = self.rows[0][3], self.rows[-1][3]
            mc = max(max(abs(v) for v in r[4:7]) for r in self.rows)
            ma = max(max(abs(v) for v in r[7:10]) for r in self.rows)
            jump = max(self.rows[1:], key=lambda r: 0) if len(self.rows) > 1 else None
            dy = [(self.rows[i][0], round(self.rows[i][3] - self.rows[i - 1][3], 3)) for i in range(1, len(self.rows))]
            big = sorted(dy, key=lambda t: -abs(t[1]))[:3]
            self.log(f"[베이스 기록] {spot} ({why}): {len(self.rows)} 행, 방향 {y0:+.3f}° -> {y1:+.3f}° (변화 {y1 - y0:+.3f}°), "
                     f"바퀴 명령 최대 {mc:.4f}, 실제 최대 {ma:.4f} rad/s, 방향 변화 큰 순간 {big} -> {f}")
        self.done.add(spot)
        self.spot = None
