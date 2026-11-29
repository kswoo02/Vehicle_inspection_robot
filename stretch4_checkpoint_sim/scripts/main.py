# 검문 시뮬레이션 진입점 (Isaac Sim 5.1): 장면 -> 로봇 -> 센서 -> 임무
#   <Isaac Sim>/python.sh main.py --step 1          (창 띄움)
#   <Isaac Sim>/python.sh main.py --step 1 --headless
# 단계: 1 장면+로봇+카메라 / 2 정적 검사 + P1 문별 검사 / 3 전체 순서 / 4 YOLO + 위험 물품 처리
import argparse
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--step", type=int, default=1)
ap.add_argument("--headless", action="store_true")
ap.add_argument("--finger-kin-test", action="store_true", help="--step 4 --grasp-test 와 함께: 손가락 기구 확인 (0, 0.25, 0.5 에서 손끝 위치) [2026-11-29]")
ap.add_argument("--box-test", action="store_true", help="--step 4 --grasp-test 와 함께: 생수 대신 고정 상자를 손가락으로 눌러 접촉 센서 확인 [2026-11-29]")
ap.add_argument("--grasp-test", action="store_true", help="--step 4 와 함께: 차 없이 받침대 위 생수 1개 물리 집기 단독 시험 [2026-11-29]")
ap.add_argument("--grasp-option", default="", help="inner | tip (비우면 config GRASP.grasp_option)")
ap.add_argument("--spots", default="", help="4단계: 검문할 자리만 (예: P1). 비우면 전체 [2026-11-29 P1 먼저 완성]")
args = ap.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": args.headless})

from isaacsim.core.utils.extensions import enable_extension
for _e in ("isaacsim.sensors.physics", "omni.replicator.core", "isaacsim.robot.wheeled_robots") + \
        (() if args.step == 4 else ()):
    enable_extension(_e)
app.update()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import omni.timeline
from omni.physx import get_physx_interface

from scene.build_scene import build_scene
from sensors.cameras import RgbdCameras
from stretch_safe import SafeStretch
from stretch_safe import drives
from stretch_safe.config import SCENE, ASSET


class Sim:
    """타임라인 재생 + 물리 스텝 구독 (맵에 물리 장면이 이미 있어 World 를 만들지 않음)"""

    def __init__(self, app, headless):
        self.app, self.headless = app, headless
        self.tl = omni.timeline.get_timeline_interface()
        self.t = 0.0
        self.callbacks = []
        self.after_update = []                         # app.update 뒤 호출 (녹화: 물리 콜백 안에서 렌더하지 않음)
        self._sub = None

    def add(self, fn):
        self.callbacks.append(fn)

    def _on_step(self, dt):
        self.t += dt
        for fn in self.callbacks:
            fn(dt)

    def play(self, warm=10):
        self.tl.play()
        for _ in range(warm):
            self.app.update()
        self._sub = get_physx_interface().subscribe_physics_step_events(self._on_step)

    def run(self, seconds, until=None):
        t_end = self.t + seconds
        while self.t < t_end and self.app.is_running():
            self.app.update()
            for fn in self.after_update:
                fn()
            if until and until():
                return True
        return until() if until else True


LAST = {"log_t": time.time(), "log": "", "stage": None}


def log(*a):
    LAST["log_t"], LAST["log"] = time.time(), " ".join(str(x) for x in a)[:160]
    print("[main]", *a, flush=True)


def start_stall_watch(sim, wall_s=60.0):
    """[확정 2026-11-29] 멈춤 감시: 시뮬레이션 시간이 실제 시간 wall_s 동안 늘지 않으면 [FAIL] '멈춤' 출력 후 프로세스 종료.
    Python 스레드가 GIL 때문에 못 돌 때를 대비해 faulthandler(C 스레드)가 wall_s + 30 s 뒤 스택을 쏟고 종료 (스레드가 살아 있으면 계속 미룸)"""
    import faulthandler, threading
    state = {"t": sim.t, "wall": time.time()}

    def loop():
        while True:
            time.sleep(5.0)
            faulthandler.dump_traceback_later(wall_s + 30.0, exit=True)
            if sim.t != state["t"]:
                state["t"], state["wall"] = sim.t, time.time()
                continue
            if time.time() - state["wall"] >= wall_s:
                try:
                    from mission.states import Executor as _E
                    LAST["stage"] = getattr(_E, "last_stage", None)
                except Exception:                      # noqa: BLE001
                    pass
                print("[FAIL] 멈춤 / 시뮬레이션 시간이 실제 %.0f s 동안 늘지 않음 / 마지막 단계 %s, 마지막 로그 %s (%s), sim t=%.2f" % (
                    wall_s, LAST["stage"], time.strftime("%H:%M:%S", time.localtime(LAST["log_t"])), LAST["log"], sim.t), flush=True)
                faulthandler.dump_traceback(all_threads=True)
                sys.stdout.flush(); sys.stderr.flush()
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


def fail(stage, cond, measured):
    print(f"[FAIL] {stage} / {cond} / {measured}", flush=True)


# ===================== 공통 준비 =====================
GT_SPOT = None
if args.grasp_test:
    # [2026-11-29] 단독 시험: 차는 끄고, 생수 1개를 로봇 시작 자세에서 팔이 뻗는 선 위(손목 정면, 팔 0.30 m)의 받침대(윗면 z 0.30 = 차 바닥 높이) 위에 둠.
    #   위치 = 시작 자세 + 회전(yaw) x (그리퍼 중심 오프셋 x + 0.30, 오프셋 y)  [config BasketRobots.grasp_offset_arm0, 팔은 베이스 +x 로 뻗음]
    from stretch_safe.config import BASKETS as _BK
    _x, _y, _yd = SCENE.robot_start
    _c, _s = math.cos(math.radians(_yd)), math.sin(math.radians(_yd))
    _fx, _fy = _BK.grasp_offset_arm0[0] + 0.30, _BK.grasp_offset_arm0[1]
    GT_SPOT = (_x + _c * _fx - _s * _fy, _y + _s * _fx + _c * _fy)
    _f = SCENE.items["WaterBottle"][0]
    SCENE.items.clear()
    SCENE.items["WaterBottle"] = (_f, GT_SPOT[0], GT_SPOT[1], 0.300 + 0.015, 0.0)   # 받침면 + 1.5 cm [확정]
    if args.box_test:                                    # 상자 시험: 생수는 시험 자리에서 멀리 (센서·흐름 코드는 그대로)
        SCENE.items["WaterBottle"] = (_f, GT_SPOT[0] - 2.0, GT_SPOT[1], 0.015, 0.0)
scene = build_scene()
if args.grasp_test:
    from pxr import Gf as _Gf, UsdGeom as _UG, UsdPhysics as _UP
    scene["stage"].GetPrimAtPath(SCENE.car_path).SetActive(False)
    _cube = _UG.Cube.Define(scene["stage"], "/World/GraspTest/platform")
    _cube.CreateSizeAttr(1.0)
    _xf = _UG.Xformable(_cube); _xf.AddTranslateOp().Set(_Gf.Vec3d(GT_SPOT[0], GT_SPOT[1], 0.15)); _xf.AddScaleOp().Set(_Gf.Vec3f(0.4, 0.4, 0.30))
    _UP.CollisionAPI.Apply(_cube.GetPrim())
    if args.box_test:                                    # 고정 상자 (생수 몸통 크기 65 x 65 x 148 mm), 물품 경로 아래라 손가락 물품 접촉으로 읽힘
        _bx = _UG.Cube.Define(scene["stage"], "/World/Items/TestBox")
        _bx.CreateSizeAttr(1.0)
        _bxf = _UG.Xformable(_bx); _bxf.AddTranslateOp().Set(_Gf.Vec3d(GT_SPOT[0], GT_SPOT[1], 0.30 + 0.074)); _bxf.AddScaleOp().Set(_Gf.Vec3f(0.065, 0.065, 0.148))
        _UP.CollisionAPI.Apply(_bx.GetPrim())
    print("[main] [단독 시험] 차 끔, 받침대 0.4 x 0.4 x 0.30 m, 생수", GT_SPOT, flush=True)
ROBOT = scene["robot"]
log("로봇 에셋:", ASSET.path(ASSET.usd), "->", ROBOT)
LAY = None
if args.step == 4:
    # 4단계만: 바구니 로봇(자리마다 1대, 정지) + Surface Gripper (마찰 실패 때만 씀). 메모리 스테이지에만 추가 (원본·로봇 USD 수정 없음)
    from mission.basket import layout, add_basket_robots
    from mission.frames import get_vehicle_frame as _gvf
    LAY = layout(_gvf())
    log("바구니 로봇:", add_basket_robots(scene["stage"], LAY))
    from mission.hazard import create_item_sensors as _cis
    ITEM_SENSORS = _cis(scene["stage"])                 # 원인 기록용 생수 접촉 센서 (Surface Gripper 는 쓰지 않음 [확정 2026-11-29])
    log("생수 접촉 센서:", list(ITEM_SENSORS))
    from stretch_safe.config import GROUND as _GR
    if not _GR.asphalt_collision_step4:
        from scene.build_scene import disable_collision as _dc
        log("[바닥] %s 충돌 끔 (실행 중 스테이지만, 보조 평면 %s 하나만): collisionEnabled =" % (_GR.asphalt_path, SCENE.ground_path),
            _dc(scene["stage"], _GR.asphalt_path))
    for _p in _GR.off_step4:
        log("[바닥] %s 충돌 끔 (실행 중 스테이지만, 연석은 남김): collisionEnabled =" % _p, _dc(scene["stage"], _p))
    from mission import floor_check as _fc
    from mission import frames as _F
    from stretch_safe.config import BASKETS as _BK
    _F.apply_spots({k: _F.Pose2(x, y, _F.SPOTS[k].yaw) for k, (x, y) in _BK.spots_ref.items()}, slow={}, extra_via={})
    FLOOR_LIST = _fc.survey(scene["stage"], _gvf(), LAY, ROBOT, log=log)
    Z0_BODIES = _fc.body_heights(scene["stage"], ("/World/BasketRobots", SCENE.car_path))
log("손가락 마찰 링크", drives.apply_finger_friction(ROBOT), "(게인은 USD 값 그대로, 쓰지 않음)")
from stretch_safe.config import GRASP as _GRP
for _k, _v in drives.set_finger_approximation(ROBOT, _GRP.finger_approximation).items():
    log("[충돌 근사] 손가락 충돌체 (실행 중 스테이지만) 다시 읽음 %s = %s" % (_k, _v))
log("[비틀림 마찰] 손가락·물품 충돌체 torsionalPatchRadius %.3f m (실행 중 스테이지만, 손가락 링크 인스턴스 해제):" % _GRP.torsional_patch_radius,
    drives.apply_torsional_patch(ROBOT, radius=_GRP.torsional_patch_radius), "개")
for _k, _v in drives.read_torsional_patch(ROBOT).items():
    log("[비틀림 마찰]     다시 읽음 %s = %s" % (_k, _v))

if _GRP.couple_mode == "mimic":                          # [확정 2026-11-29] 두 손가락 묶음 (PhysX 모방 관절, 실행 중 스테이지만)
    log("[손가락 묶음] 모방 관절 (다시 읽음):", drives.couple_fingers(ROBOT, _GRP.mimic_gearing))
s = SafeStretch(ROBOT, log=log)
n_sensors = s.before_play()
from stretch_safe.config import DETECTOR as _DET, GT_DETECT as _GTD
cams = RgbdCameras(ROBOT, instance=("wrist",) if (args.step >= 3 and (_DET == "ground_truth" or args.step == 3)) else (), instance_annotator=_GTD.annotator)   # [2026-11-29] 3단계도 정답 분할 저장 (YOLO 학습 데이터)
log("카메라", cams.create())
REC = None
if True:                                                 # [2026-11-29] 모든 실행 모드에서 녹화 (사용자: 매 작업마다 영상)
    from sensors.recorder import Recorder
    REC = Recorder(cams, os.path.join(SCENE.output_dir, "step%d" % args.step))
    log("[녹화] 위 카메라", REC.create(), "+ 손목 카메라, 10 fps (시뮬레이션 시간)")
log("접촉 센서", n_sensors, "링크 (바닥과 닿는 것은 롤러)")
sim = Sim(app, args.headless)
sim.play()
s.after_play()
start_stall_watch(sim)
if "WaterBottle" in SCENE.items:                         # [확정 2026-11-29] 접촉 기하: PhysX 가 만든 볼록 조각으로 계산 (재생 후, 시험 없음)
    from mission import grasp_geom as _GG
    from mission.hazard import item_max_diameter as _imd
    from mission.hazard import item_collider as _ic
    GRASP_OPTION = args.grasp_option or _GRP.grasp_option     # [확정 2026-11-29] tip -> (실패 시) neck
    _GG.TARGET = _GRP.grasp_collider.get(GRASP_OPTION, "")
    _gd, _gsrc = _ic("/World/Items/WaterBottle", _GG.TARGET)
    log("[잡는 자리] 선택", GRASP_OPTION, "/ 잡는 충돌체", _gsrc.split("/")[-1], "지름 %.1f mm" % (_gd * 1000))
    _r = _GG.compute(scene["stage"], ROBOT, _gd, approx=_GRP.finger_approximation, cooked=(_GRP.finger_approximation != "convexHull"),
                     chord_tol=_GRP.chord_tol, stable_mm=_GRP.chord_stable_mm, log=log)
    if GRASP_OPTION in _GRP.grasp_cx:
        _GG.RESULT = _GG.at(_GRP.grasp_cx[GRASP_OPTION], log=log)
    else:                                                # 목: 현 오프셋이 가장 작은 자리 (안정 구간이 있으면 그 가운데)
        _GG.RESULT = _GG.at(_r["cx"], log=log) if _r else None
if REC is not None:
    REC.attach(sim)
sim.add(s.update)
_m = drives.mass_report(s.robot.art)
log("질량: 총 %.3f kg (기준 %.2f), 리프트 아래 %.3f kg (기준 %.2f) ->" % (_m["total"], ASSET.total_mass, _m["below_lift"], ASSET.below_lift_mass),
    "일치" if _m["ok"] else "불일치")
_g = drives.compare_gains(s.robot.art)
log("게인 비교 (omni_gains.py): DOF %d, 롤러 %d ->" % (_g["dof"], _g["rollers"]), "일치" if not _g["mismatch"] else _g["mismatch"])
if not _m["ok"] or _g["mismatch"]:
    fail("0 에셋 확인", "질량·게인이 v6 기준과 같을 것", dict(mass=_m, gains=_g["mismatch"]))
OUT = os.path.join(SCENE.output_dir, "step%d" % args.step)
os.makedirs(OUT, exist_ok=True)


# ===================== 1단계 =====================
def step1():
    """장면 + 로봇 + 카메라: 머리·손목 RGB/깊이 1장씩 저장, 로봇이 5 초간 넘어지지 않고 정지"""
    p0, _ = s.robot.pose()
    tilt = {"roll": 0.0, "pitch": 0.0}

    def rec(dt):
        r, p = s.robot.roll_pitch_deg()
        tilt["roll"], tilt["pitch"] = max(tilt["roll"], abs(r)), max(tilt["pitch"], abs(p))
    sim.add(rec)
    sim.run(5.0)
    p1, _ = s.robot.pose()
    drift = float(np.linalg.norm(p1[:2] - p0[:2]))
    frames = cams.capture()
    paths = cams.save(frames, OUT, "step1")
    stats = {n: dict(rgb_mean=round(float(f["rgb"].mean()), 1),
                     depth_valid=round(float(np.isfinite(f["depth"]).mean() * (f["depth"] > 0).mean()), 3),
                     depth_med=round(float(np.nanmedian(np.where(np.isfinite(f["depth"]), f["depth"], np.nan))), 3))
             for n, f in frames.items()}
    log("영상 저장:", *paths)
    log("영상 확인:", stats)
    log("5 초 정지: roll 최대 %.2f°, pitch 최대 %.2f°, 수평 이동 %.4f m, 자세 %s" %
        (tilt["roll"], tilt["pitch"], drift, s.pose()))
    ok = measure_motion()
    for n, st in stats.items():
        if st["rgb_mean"] < 1.0 or st["depth_valid"] < 0.05:
            fail("1 카메라", f"{n} 영상이 비어 있지 않을 것", st); ok = False
    if max(tilt.values()) > 2.0:
        fail("1 정지", "roll/pitch 최대 2° 이하", tilt); ok = False
    if drift > 0.01:
        fail("1 정지", "5 초간 수평 이동 1 cm 이하", round(drift, 4)); ok = False
    print("[RESULT] 1단계", "통과" if ok else "실패", flush=True)
    return ok


def measure_motion():
    """에셋 교체 뒤 다시 잼: 리프트 0 -> 0.6 정착 시간, 팔 0.45 손목 처짐, 직선 0.5 m 이동량·속도, roll/pitch"""
    from stretch_safe.config import LIFT_SETTLE
    ok = True
    tilt = {"roll": 0.0, "pitch": 0.0, "vmax": 0.0}

    def rec(dt):
        r, p = s.robot.roll_pitch_deg()
        tilt["roll"], tilt["pitch"] = max(tilt["roll"], abs(r)), max(tilt["pitch"], abs(p))
        tilt["vmax"] = max(tilt["vmax"], s.robot.base_speed()[0])
    sim.add(rec)
    # 리프트
    t0 = sim.t
    s.ramp_to("lift", 0.6)
    sim.run(30.0, until=lambda: not s.joints.busy())
    t_ramp = sim.t - t0
    sim.run(5.0, until=lambda: abs(s.joints.actual("lift") - 0.6) <= LIFT_SETTLE.tol)
    t_lift = sim.t - t0
    e_lift = s.joints.actual("lift") - 0.6
    log("리프트 0 -> 0.6: 램프 끝 %.2f s, 오차 5 mm 이하 %.2f s, 최종 오차 %.1f mm" % (t_ramp, t_lift, e_lift * 1000))
    # 팔 0.45, 손목 수평 -> 손목 처짐
    s.ramp_to("arm", 0.45)
    sim.run(30.0, until=lambda: not s.joints.busy())
    sim.run(1.0)
    pitch = s.joints.actual("wrist_pitch")
    lift_err = s.joints.actual("lift") - 0.6
    log("팔 0.45 / 손목 pitch 목표 0: 실제 %+.4f rad (%.2f°), 리프트 처짐 %.1f mm, 손목 pitch 토크 %+.2f N·m" % (
        pitch, math.degrees(pitch), lift_err * 1000,
        float(s.robot.art.get_measured_joint_efforts()[s.robot.idx["wrist_pitch_joint"]])))
    s.ramp_to("arm", 0.0)
    sim.run(30.0, until=lambda: not s.joints.busy())
    # 직선 0.5 m (몸체 앞, 시작 위치 앞은 빈 땅)
    p0 = s.robot.pose()[0][:2].copy(); y0 = s.robot.yaw(); t0 = sim.t
    tilt.update(roll=0.0, pitch=0.0, vmax=0.0)
    goal = (p0[0] + 0.5 * math.cos(y0), p0[1] + 0.5 * math.sin(y0), y0)
    s.move_path([(float(p0[0]), float(p0[1]), y0), goal], lambda xy: 0.3)
    sim.run(30.0, until=lambda: not s.busy())
    p1 = s.robot.pose()[0][:2]
    along = float((p1 - p0) @ np.array([math.cos(y0), math.sin(y0)]))
    side = float((p1 - p0) @ np.array([-math.sin(y0), math.cos(y0)]))
    log("직선 경로 0.5 m (최고 0.3 m/s, 가속 0.25 m/s², 위치 되먹임): 실제 앞 %.3f m (%.0f%%), 옆 %.3f m, 방향 변화 %.2f°, 최고 속도 %.3f m/s, %.1f s, "
        "roll/pitch 최대 %.2f°/%.2f°, 급정지 %d" % (along, along / 0.5 * 100, side, math.degrees(s.robot.yaw() - y0),
                                                   tilt["vmax"], sim.t - t0, tilt["roll"], tilt["pitch"], len(s.base.events)))
    if s.error:
        fail("1 동작", "안전 정지 없음", s.error); ok = False
    if abs(along - 0.5) > 0.02 or abs(side) > 0.02:
        fail("1 이동", "0.5 m 경로 도착 오차 2 cm 이하", dict(along=round(along, 3), side=round(side, 3))); ok = False
    if abs(e_lift) > LIFT_SETTLE.tol:
        fail("1 리프트", "오차 5 mm 이하", round(e_lift * 1000, 1)); ok = False
    if max(tilt["roll"], tilt["pitch"]) > 2.0:
        fail("1 이동", "roll/pitch 최대 2° 이하", tilt); ok = False
    return ok


class Monitor:
    """roll/pitch 최대값과 차량 최대 접촉력 (매 물리 스텝)"""
    def __init__(self, tilt_log=False):
        from stretch_safe.config import PATH
        self.roll = self.pitch = 0.0
        self.where = {}
        self.tilt_log, self.tilt_lim, self.ex = tilt_log, PATH.tilt_log_deg, None
        self._over, self._acc = False, 0.0
        self.tilt_events = 0
        self.turns = {}                                # [확정 2026-11-29] 놓기용 180° 회전 중 최대 기울기, 롤러별 최대 접촉력
        sim.add(self.update)

    def turn_report(self):
        for st, tr in self.turns.items():
            top = sorted(tr["rollers"].items(), key=lambda kv: -kv[1][0])
            log("[회전 기록] %s: roll 최대 %.2f°, pitch 최대 %.2f°, 접촉 링크 %d 개, 롤러별 최대 접촉력 (상위 8): %s" % (
                st, tr["roll"], tr["pitch"], len(top), [(k, round(f, 1), o) for k, (f, o) in top[:8]]))
            log("[회전 기록]     접촉 상대별 최대: %s" % {o: round(max(f for _, (f, oo) in top if oo == o), 1) for o in {oo for _, (f, oo) in top}})


    def _tilt_record(self, r, p, dt, tag):
        """[확정 2026-11-29] 기울기 원인 기록 (동작 안 바꿈): 시각, 단계, 관절 값, 링크별 접촉 상대·접촉력"""
        j = s.pose()
        st = getattr(self.ex, "cur_stage", None) if self.ex is not None else None
        log("[기울기 기록] %s t=%.2f roll %.2f° pitch %.2f° 단계 %s 관절 %s" % (tag, sim.t, r, p, st,
            {k: round(float(v), 3) for k, v in j.items() if k in ("lift", "arm", "wrist_yaw", "wrist_pitch", "gripper")}))
        for link, row in sorted(s.contacts.all_contacts(dt).items()):
            log("[기울기 기록]     %s: %s" % (link, row))

    def update(self, dt):
        r, p = s.robot.roll_pitch_deg()
        st = getattr(self.ex, "cur_stage", None) if self.ex is not None else None
        if self.tilt_log and st and ("바구니 쪽 회전" in st or "자리 방향 회전" in st) and s.base.moving:
            tr = self.turns.setdefault(st, dict(roll=0.0, pitch=0.0, rollers={}))
            tr["roll"], tr["pitch"] = max(tr["roll"], abs(r)), max(tr["pitch"], abs(p))
            for link, row in s.contacts.all_contacts(dt).items():
                for other, f in row:
                    if f > tr["rollers"].get(link, (0.0, None))[0]:
                        tr["rollers"][link] = (f, other)
        if self.tilt_log:
            over = max(abs(r), abs(p)) > self.tilt_lim
            if over and not self._over:
                self.tilt_events += 1
                self._acc = 0.0
                self._tilt_record(r, p, dt, "넘음#%d" % self.tilt_events)
            elif over:
                self._acc += dt
                if self._acc >= 0.25:                  # 넘은 동안 0.25 s 마다 (원인 기록 간격과 같음)
                    self._acc = 0.0
                    self._tilt_record(r, p, dt, "계속#%d" % self.tilt_events)
            elif self._over:
                log("[기울기 기록] 돌아옴#%d t=%.2f roll %.2f° pitch %.2f°" % (self.tilt_events, sim.t, r, p))
            self._over = over
        if abs(r) > self.roll:
            self.roll, self.where["roll"] = abs(r), round(sim.t, 2)
        if abs(p) > self.pitch:
            self.pitch, self.where["pitch"] = abs(p), round(sim.t, 2)

    def report(self):
        f = s.contacts.peak_force()
        log("roll 최대 %.2f° (t=%s), pitch 최대 %.2f° (t=%s)" % (self.roll, self.where.get("roll"), self.pitch, self.where.get("pitch")))
        log("차량 최대 접촉력 %.1f N (링크 %s, 상대 %s, t=%s)" % (f[0], f[1], f[2], f[3]))
        log("접촉 정지:", [vars(e) for e in s.joints.events] or "없음", "/ 베이스 급정지:", [vars(e) for e in s.base.events] or "없음")



class GroundCheck:
    """[확정 2026-11-29] 바닥 평면 끈 뒤 떨어지거나 가라앉지 않는지: 로봇 base_link, 차 문짝, 바구니 로봇 강체 높이 (처음 / 끝 / 최저)"""
    def __init__(self, roots):
        import omni.usd
        from pxr import Usd, UsdPhysics
        from omni.physx import get_physx_interface
        self.px = get_physx_interface()
        st = omni.usd.get_context().get_stage()
        self.paths = {}
        for group, root in roots.items():
            for p in Usd.PrimRange(st.GetPrimAtPath(root)):
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    self.paths.setdefault(group, []).append(str(p.GetPath()))
        self.z0 = {k: self._z(k) for g in self.paths.values() for k in g}
        self.zmin = dict(self.z0)
        sim.add(self.update)
        self._acc = 0.0

    def _z(self, path):
        try:
            return float(self.px.get_rigidbody_transformation(path)["position"][2])
        except Exception:                              # noqa: BLE001
            return float("nan")

    def update(self, dt):
        self._acc += dt
        if self._acc < 0.25:
            return
        self._acc = 0.0
        for k in self.zmin:
            z = self._z(k)
            if z < self.zmin[k]:
                self.zmin[k] = z

    def report(self):
        for group, ps in self.paths.items():
            drops = sorted(((self.z0[k] - self._z(k), self.z0[k] - self.zmin[k], k) for k in ps), key=lambda t: -t[1])
            d_end, d_min, k = drops[0]
            log("[바닥 확인] %s: 강체 %d 개, 처음->끝 최대 내려감 %.4f m, 처음->최저 최대 %.4f m (%s, 처음 z %.4f)" % (
                group, len(ps), max(t[0] for t in drops), d_min, k.split("/")[-1], self.z0[k]))

def vmax_with_slow(vf):
    """문 구간 0.15 m/s + 2 cm 로 정한 자리의 진입·이탈 직선은 0.1 m/s [확정]"""
    from stretch_safe.path import door_zone_vmax
    from stretch_safe.config import SPOT_SEARCH
    from mission import frames as F
    base = door_zone_vmax(vf)

    def vmax_at(xy):
        v = base(xy)
        p = vf.to_vehicle_xy(xy)
        for spot in F.SLOW_SPOTS:
            q = F.SPOTS[spot]
            if abs(p[0] - q.x) < 0.05 and p[1] * q.y > 0 and abs(p[1]) <= F.OUTSIDE + 0.05:
                v = min(v, SPOT_SEARCH.fallback_vmax)
        return v
    return vmax_at


def find_spots_and_check():
    """자리 찾기 1회 + 전 구간 정적 검사 1회. 반환 (통과, 자리 결과, 링크 기하 (도착 보정 FK 에 씀))"""
    from stretch_safe.geometry import RobotGeometry, OverlapChecker
    from stretch_safe.config import STATIC
    from mission import frames as F
    from mission.frames import get_vehicle_frame
    from mission.spot_search import SpotSearcher
    from mission.static_route import StaticChecker
    vf = get_vehicle_frame()
    geo = RobotGeometry(s.robot, margin=STATIC.box_margin)
    ov = OverlapChecker(s.robot)
    log("정적 계산: 링크 상자 %d 개" % len(geo.boxes))
    t0 = time.time()
    res = SpotSearcher(geo, ov, vf, log=log).run()
    log("자리 찾기 %.0f s" % (time.time() - t0))
    undecided = [k for k, r in res.items() if r["status"] == "없음"]
    if undecided:
        for k in undecided:
            r = res[k]
            fail("2 자리 찾기", f"{k}: 2 cm 이상 후보", "가장 나은 후보 %s 최소 %.1f cm %s <-> %s (%s)" % (
                None if r["pose"] is None else (round(r["pose"].x, 3), round(r["pose"].y, 3)),
                r["clearance"] * 100, r["link"], r["other"], r["at"]))
        return False, res, geo
    slow = {k: 0.1 for k, r in res.items() if r["status"] == "2cm"}
    F.apply_spots({k: r["pose"] for k, r in res.items()}, slow=slow, extra_via={})
    ok, fails, new_via = StaticChecker(geo, ov, vf, log=log).run()
    res["_via"] = new_via
    log("전 구간 정적 검사:", "통과" if ok else f"{len(fails)} 곳 미만", "/ 추가 경유점", {k: (round(v.x, 3), round(v.y, 3)) for k, v in new_via.items()})
    return ok, res, geo


def step2():
    """자리 찾기 + 전 구간 정적 검사 1회 -> 통과하면 P1 문별 검사"""
    from mission import frames as F
    from mission.frames import get_vehicle_frame, start_to_p1, Pose2
    from mission.states import Executor, Step, State, MissionFail
    from mission.inspect_door import DoorInspector
    from mission.arrival import ArrivalCompensator, check_arrival
    from stretch_safe.config import PATH
    ok, res, geo = find_spots_and_check()
    if not ok:
        print("[RESULT] 2단계 실패 (자리 찾기 / 정적 검사)", flush=True)
        return False
    vf = get_vehicle_frame()
    x, y, yaw = SCENE.robot_start
    st = Pose2(x, y, math.radians(yaw))
    wps = [st.as_tuple()] + [p.as_tuple() for p in start_to_p1(st, vf)] + [vf.to_world(F.SPOTS["P1"]).as_tuple()]
    mon = Monitor()
    ex = Executor(sim, s, log=log)
    insp = DoorInspector(ex, s, cams, OUT, comp=ArrivalCompensator(geo, vf, log=log))
    t0 = sim.t
    try:
        ex.run(Step("시작->P1 이동", State.MOVE, start=lambda: s.move_path(wps, vmax_with_slow(vf)),
                    done=lambda: not s.busy(), done_desc="경로 끝", timeout=PATH.move_timeout,
                    measure=lambda: s.robot.pose()[0][:2].round(3).tolist()))
        check_arrival(ex, s, "시작->P1 도착", log=log)
        recs = insp.inspect("P1")
        ok = True
    except MissionFail as e:
        print(str(e), flush=True)
        recs, ok = insp.records, False
    log("P1 시점 촬영:", [(r[0], r[1], os.path.basename(r[2])) for r in recs])
    log("단계 시간:", ex.trace, "총 %.1f s" % (sim.t - t0))
    p = s.robot.pose()[0]
    target = vf.to_world(F.SPOTS["P1"])
    log("P1 도착 오차 %.3f m" % math.hypot(p[0] - target.x, p[1] - target.y))
    mon.report()
    print("[RESULT] 2단계", "통과" if ok else "실패", flush=True)
    return ok


def step3():
    """전체 순서 (P1 -> P5 검문, 역순 복귀), YOLO 없이 스캔 동작만"""
    from mission.frames import get_vehicle_frame, Pose2
    from mission.states import Executor, MissionFail
    from mission.inspect_door import DoorInspector
    from mission.run_all import MissionRunner
    from mission.arrival import ArrivalCompensator
    from mission.trace import RunTrace
    trace = RunTrace(sim, s, OUT, log=log)              # 재생 직후 문 각도를 기준으로 잡음
    ok, res, geo = find_spots_and_check()
    if not ok:
        print("[RESULT] 3단계 실패 (자리 찾기 / 정적 검사)", flush=True)
        return False
    vf = get_vehicle_frame()
    x, y, yaw = SCENE.robot_start
    mon = Monitor()
    ex = Executor(sim, s, log=log)
    insp = DoorInspector(ex, s, cams, OUT, comp=ArrivalCompensator(geo, vf, log=log))
    runner = MissionRunner(ex, s, insp, vf, vmax_with_slow(vf), Pose2(x, y, math.radians(yaw)), log=log, trace=trace)
    t0 = sim.t
    try:
        runner.run()
        ok = True
    except MissionFail as e:
        print(str(e), flush=True)
        trace.mark("실패 시점", trace.segment)
        ok = False
    trace.report()
    log("자리별 완료:")
    for spot, what, t in runner.done:
        log("   %s %s (t=%.1f s)" % (spot, what, t))
    log("총 시간 %.1f s (시뮬레이션)" % (sim.t - t0))
    log("단계 시간:", ex.trace)
    mon.report()
    print("[RESULT] 3단계", "통과" if ok else "실패", flush=True)
    return ok


def step4():
    """전체 순서 + YOLO 검출 + 위험 물품 처리 (집기 -> 바구니 로봇 호출 -> 놓기 -> 재개)"""
    from mission.frames import get_vehicle_frame, Pose2
    from mission import frames as F
    from mission.states import Executor, MissionFail
    from mission.inspect_door import DoorInspector
    from mission.run_all import MissionRunner
    from mission.arrival import ArrivalCompensator
    from mission.trace import RunTrace
    from mission.detector import make_detector, DetectorError
    from stretch_safe.config import CAMERAS as CAM_SPEC
    from mission.basket import BasketRobotLink
    from mission.hazard import HazardHandler, ToolSolver
    from mission import hazard_static
    from stretch_safe.geometry import OverlapChecker
    trace = RunTrace(sim, s, OUT, log=log)
    ok, res, geo = find_spots_and_check()
    if not ok:
        print("[RESULT] 4단계 실패 (자리 찾기 / 정적 검사)", flush=True)
        return False
    vf = get_vehicle_frame()
    link = BasketRobotLink(LAY, log=log)
    ok4, fails = hazard_static.run(geo, OverlapChecker(s.robot), vf, LAY, ToolSolver(geo), link, log=log, z0=Z0_BODIES)
    if not ok4:
        for f in fails:
            print("[FAIL] 4 사전 확인 / " + f, flush=True)
        print("[RESULT] 4단계 실패 (사전 확인)", flush=True)
        return False
    x, y, yaw = SCENE.robot_start
    mon = Monitor(tilt_log=True)
    ex = Executor(sim, s, log=log)
    mon.ex = ex
    gchk = GroundCheck({"로봇": ROBOT, "차 문짝": SCENE.car_path, "바구니 로봇": "/World/BasketRobots"})
    log("[바닥 확인] 처음 높이: 로봇 base %s, 바구니 로봇 강체 %d 개, 차 강체 %d 개" % (
        {k.split("/")[-1]: round(v, 4) for k, v in gchk.z0.items() if k.endswith("base_link")},
        len(gchk.paths.get("바구니 로봇", [])), len(gchk.paths.get("차 문짝", []))))
    detector = make_detector(OUT, log=log)              # [확정 2026-11-29] config.DETECTOR (지금 ground_truth)
    log("[검출기]", detector.name)

    from mission.detector import split_cut
    from stretch_safe.config import DETECT_QUALITY
    det_log = {"cut": [], "kept": []}                  # (자리, 태그, 클래스, px)

    def detect(frame, tag=None):
        try:
            dets = detector.detect(frame["rgb"], frame["depth"], frame, tag=tag)
        except DetectorError as e:                       # [확정] 실패·시간 초과 -> [FAIL], 재시도 없음
            ex.check(False, f"검출 {tag} ({detector.name})", "검출기 정상 동작", str(e))
        keep, cut = split_cut(dets, DETECT_QUALITY.edge_px)   # [확정 2026-11-29] 잘린 검출은 넘김
        sp = str(tag).split("_")[0]
        for d in cut:
            det_log["cut"].append((sp, tag, d["class"], int(np.asarray(d["mask"]).sum())))
            log(f"[잘림(화면 가장자리)] {tag} {d['class']} {int(np.asarray(d['mask']).sum())} px: 마스크가 가장자리 {DETECT_QUALITY.edge_px} px 안 -> 이 시점 검출 없음, 다음 시점")
        for d in keep:
            det_log["kept"].append((sp, tag, d["class"], int(np.asarray(d["mask"]).sum())))
        return keep
    insp = DoorInspector(ex, s, cams, OUT, detector=detect, comp=ArrivalCompensator(geo, vf, log=log))
    handler = HazardHandler(ex, s, insp, geo, vf, link, None, log=log, item_sensors=ITEM_SENSORS)
    # ---- 시험 판정 (검증 장면에서만) [확정 2026-11-28] ----
    from mission.hazard import WRIST_CAM
    from stretch_safe.geometry import _mat as _m4
    from stretch_safe.config import GRASP_INFEASIBLE
    bottles = [n for n, it in SCENE.items.items() if "water" in it[0]]
    bottle_of = {sp: n for n, sp in SCENE.item_spot.items()}       # [확정 2026-11-29] 집기 가능 영역에서 고른 자리별 시험 생수
    for sp, why in GRASP_INFEASIBLE.items():
        log(f"[집기 불가] {sp}: {why}")

    def probe(sp, i):
        """그 자리 시험 생수(실제 위치)가 이번 영상의 어디에 투영되는지 (가장 가까웠던 시점 보고용)"""
        j = s.pose()
        pp, R = geo.kin.compute_forward_kinematics(WRIST_CAM, geo.q(j["lift"], j["arm"], j["wrist_yaw"], j["wrist_pitch"]))
        T = geo.base_pose(s.robot.pose()[0][:2], s.robot.yaw()) @ _m4(np.asarray(pp), np.asarray(R))
        if sp not in bottle_of:
            return dict(no_bottle=True)
        b = handler.items.pos(bottle_of[sp]) + np.array([0.0, 0.0, 0.098])
        c = np.linalg.inv(T) @ np.append(b, 1.0)
        if c[2] <= 0:
            return dict(behind=True)
        fpx = (CAM_SPEC.width / 2) / math.tan(math.radians(CAM_SPEC.hfov_deg) / 2)
        u, v = CAM_SPEC.width / 2 + fpx * c[0] / c[2], CAM_SPEC.height / 2 + fpx * c[1] / c[2]
        return dict(u=round(u), v=round(v), z=round(float(c[2]), 2), off_center=round(math.hypot(u - CAM_SPEC.width / 2, v - CAM_SPEC.height / 2)))
    insp.probe = probe

    def spot_done(sp):
        cuts = [c for c in det_log["cut"] if c[0] == sp]
        kept = [c for c in det_log["kept"] if c[0] == sp]
        ex.check(not (cuts and not kept), f"{sp} 검사", "잘림만 검출 (온전한 검출 없이 잘린 검출만)", dict(spot=sp, cuts=cuts))
        if sp not in bottle_of:                          # 집기 불가로 생수를 뺀 자리: 미검출 판정 없음
            return
        if any(r.get("spot") == sp and r.get("result") in ("놓기 완료", "집기 보류(각도)") for r in handler.results):
            return                                       # [버그 수정 2026-11-29] 집기 보류(각도)는 검출된 것: 미검출 [FAIL] 아님 (끝의 처리 개수에서 판정)
        pr = [(i, d) for k, i, d in insp.probes if k == sp and "off_center" in d]
        near = min(pr, key=lambda t: t[1]["off_center"]) if pr else None
        ex.check(False, f"{sp} 검사", "그 자리 시험 생수 검출 (미검출)",
                 dict(spot=sp, bottle=bottle_of[sp], pos=np.round(handler.items.pos(bottle_of[sp]), 3).tolist(),
                      nearest_view=None if near is None else near[0], projection=None if near is None else near[1]))
    if args.spots:                                       # [2026-11-29] 자리 한정 실행 (나머지 자리 코드는 그대로)
        only = tuple(x for x in F.INSPECT_ORDER if x in args.spots.split(","))
        F.INSPECT_ORDER, F.RETURN_ORDER = only, tuple(reversed(only))
        log("[자리 한정] 검문", F.INSPECT_ORDER, "/ 복귀", F.RETURN_ORDER)
    from mission.trace import BaseDriftLog
    drift = BaseDriftLog(sim, s, OUT, log=log)
    handler.drift = drift
    _sd = spot_done

    def spot_done(sp):
        drift.stop(sp, "자리 끝")
        _sd(sp)
    runner = MissionRunner(ex, s, insp, vf, vmax_with_slow(vf), Pose2(x, y, math.radians(yaw)), log=log,
                           on_hazard=handler.handle, trace=trace, on_spot_done=spot_done)
    runner.on_spot_start = drift.start
    t0 = sim.t
    try:
        handler.settle_check()                           # [확정 2026-11-29] 생수 배치 떨림 확인 (2 s)
        runner.run()
        n_done = sum(1 for r in handler.results if r.get("result") == "놓기 완료")
        want = [b for b in bottles if SCENE.item_spot.get(b) in F.INSPECT_ORDER]     # 이번에 검문한 자리의 생수만
        ex.check(n_done == len(want), "4 결과", "처리 수 = 검문한 자리에 놓인 생수 수", dict(done=n_done, bottles=want))
        ok = True
    except MissionFail as e:
        if getattr(handler, "_cur", None):                # [2026-11-29] 실패 순간 기록 (손가락·접촉·상대 위치·손목 사진)
            handler.fail_dump(*handler._cur, "실패 시점")
        print(str(e), flush=True)
        trace.mark("실패 시점", trace.segment)
        ok = False
    trace.report()
    log("시점별 검출 (자리, 시점, 이름, 위험 수):", insp.detections)
    log("시점별 시험 생수 투영 (자리, 시점, 영상 위치):", insp.probes)
    log("위험 물품 처리:")
    for r in handler.results:
        log("   ", r)
    log("집기: kinematic 부착(시뮬레이션 처리) / 물리적 집기(마찰)는 미해결 과제 (2026-11-28 마찰 1회: 팔 수축 중 36 cm 미끄러짐)")
    log("바구니 호출:", link.calls)
    log("자리별 완료:")
    for spot, what, t in runner.done:
        log("   %s %s (t=%.1f s)" % (spot, what, t))
    log("총 시간 %.1f s (시뮬레이션)" % (sim.t - t0))
    log("오검출(차량 밖):", handler.false_dets or "없음")
    log("잘림(화면 가장자리):", det_log["cut"] or "없음")
    mon.turn_report()
    gchk.report()
    mon.report()
    print("[RESULT] 4단계", "통과" if ok else "실패", flush=True)
    return ok


def finger_kin_test():
    """[2026-11-29] 손가락 기구 확인: 각도 0 / 0.25 / 0.5 에서 손끝 링크 위치 (wrist_roll_link 기준) 를 URDF 표와 비교 (3 mm),
    손가락 링크 -> 손끝 링크 변환이 세 각도에서 같은지 (고정 관절), 손목 카메라·옆 카메라 사진"""
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom
    from omni.physx import get_physx_interface
    from PIL import Image
    from stretch_safe.config import NAMES
    from mission.inspect_door import DoorInspector
    from mission.states import Executor, MissionFail
    px = get_physx_interface()
    ex = Executor(sim, s, log=log)
    insp = DoorInspector(ex, s, cams, OUT)
    EXP = {0.0: ((247, 0), (247, 0), 0), 0.25: ((247, 48), (247, -48), 96), 0.5: ((235, 94), (235, -94), 188)}   # [사용자 URDF 정기구학 표] mm

    def T(name):
        r = px.get_rigidbody_transformation(s.robot.find(name))
        x, y, z, w = r["rotation"]
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        M_ = np.eye(4); M_[:3, :3] = R; M_[:3, 3] = r["position"]
        return M_
    ok = True
    rows = []
    try:
        ex.run(insp.arrive("손가락 기구 시작"))
        ex.run(insp._joint_step("손가락 기구 리프트 0.80", {"lift": 0.80}))
        # 옆 카메라: 손목 옆 0.6 m, 손가락 높이에서 손목 쪽을 봄
        W = T("wrist_roll_link")
        p0 = W[:3, 3]
        side = UsdGeom.Camera.Define(stage_ := __import__("omni.usd").usd.get_context().get_stage(), "/World/KinCam/side")
        xf = UsdGeom.Xformable(side); xf.ClearXformOpOrder()
        eye = p0 + W[:3, 2] * 0.6 + W[:3, 0] * 0.15
        xf.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*(p0 + W[:3, 0] * 0.15)), Gf.Vec3d(0, 0, 1)).GetInverse())
        side.CreateFocalLengthAttr(18.0); side.CreateHorizontalApertureAttr(20.955); side.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20))
        rp = rep.create.render_product("/World/KinCam/side", (640, 480)); an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach(rp)
        rel0 = None
        for ang in (0.0, 0.25, 0.5):
            ex.run(insp._joint_step(f"손가락 {ang}", {"gripper": ang}))
            sim.run(0.5)
            q = s.robot.joint_positions(list(NAMES.fingers))
            Wi = np.linalg.inv(T("wrist_roll_link"))
            tl = (Wi @ T("gripper_fingertip_left_link"))[:3, 3] * 1000
            tr = (Wi @ T("gripper_fingertip_right_link"))[:3, 3] * 1000
            rel = [np.linalg.inv(T(f"gripper_finger_{sd}_link")) @ T(f"gripper_fingertip_{sd}_link") for sd in ("left", "right")]
            if rel0 is None:
                rel0 = rel
            drift = max(float(np.linalg.norm(rel[i][:3, 3] - rel0[i][:3, 3])) * 1000 for i in range(2))
            dang = max(float(np.degrees(np.arccos(max(-1, min(1, (np.trace(rel0[i][:3, :3].T @ rel[i][:3, :3]) - 1) / 2))))) for i in range(2))
            el, er, sp = EXP[ang]
            err = max(abs(tl[0] - el[0]), abs(tl[1] - el[1]), abs(tr[0] - er[0]), abs(tr[1] - er[1]))
            spacing = float(np.linalg.norm(tl[:2] - tr[:2]))
            row = dict(angle=ang, actual=np.round(q, 4).tolist(), left_mm=np.round(tl[:2], 1).tolist(), right_mm=np.round(tr[:2], 1).tolist(),
                       spacing_mm=round(spacing, 1), expected=dict(left=el, right=er, spacing=sp), max_err_mm=round(err, 1),
                       finger_to_tip_drift_mm=round(drift, 2), finger_to_tip_rot_deg=round(dang, 3))
            rows.append(row)
            log("[손가락 기구]", row)
            ok = ok and err <= 3.0 and drift <= 1.0 and dang <= 0.5
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False)
            Image.fromarray(np.asarray(an.get_data())[..., :3].astype(np.uint8)).save(os.path.join(OUT, f"KIN_{ang:.2f}_side.png"))
            Image.fromarray(np.asarray(cams.cams["wrist"].read()["rgb"]).astype(np.uint8)).save(os.path.join(OUT, f"KIN_{ang:.2f}_wrist.png"))
            log("[손가락 기구] 사진", os.path.join(OUT, f"KIN_{ang:.2f}_side.png"), os.path.join(OUT, f"KIN_{ang:.2f}_wrist.png"))
        if not ok:
            print("[FAIL] 손가락 기구 / URDF 표와 3 mm 안 + 손가락-손끝 고정 / %s" % rows, flush=True)
    except MissionFail as e:
        print(str(e), flush=True); ok = False
    print("[RESULT] 손가락 기구 확인", "통과" if ok else "실패", flush=True)
    return ok


def box_test():
    """[2026-11-29] 접촉 센서 확인: 고정 상자를 두 손가락으로 눌러, 손가락 링크별 접촉력(센서)과 원시 접촉(충격량·점)을 출력"""
    from stretch_safe.config import NAMES
    from mission.inspect_door import DoorInspector
    from mission.states import Executor, MissionFail
    ex = Executor(sim, s, log=log)
    insp = DoorInspector(ex, s, cams, OUT)
    ok = False
    try:
        from stretch_safe.config import GRASP as G
        ex.run(insp.arrive("상자 시험 시작"))
        # a) 묶음 시험 (상자 밖, soft): 두 손가락 강성 0, 쥐는 토크 0 + 결합 토크만 둔 채 왼손가락에만 바깥 토크 +0.5 N·m 1 s
        #    -> 두 손가락이 함께 움직여야 함 (각도 차 < 0.01 rad)
        F = list(NAMES.fingers)
        ex.run(insp._joint_step("묶음 시험 손가락 0.20", {"gripper": 0.20}))
        kp0 = s.robot.joint_gains(F)
        s.robot.set_joint_gains(F, [0.0, 0.0], kp0[1])
        st_ = {"push": 0.0, "grip": 0.0}

        def soft(dt):
            q = s.robot.joint_positions(F)
            e = float(q[1] - q[0])
            s.robot.joint_efforts(F, [st_["grip"] + G.k_sym * e + st_["push"], st_["grip"] - G.k_sym * e])
        sim.add(soft)
        coupling = []
        for push, dur in ((0.0, 0.5), (0.5, 1.0), (-0.5, 1.0)):
            st_["push"] = push
            sim.run(dur)
            q = s.robot.joint_positions(F)
            coupling.append((push, np.round(q, 4).tolist(), round(abs(float(q[0] - q[1])), 4)))
        st_["push"] = 0.0
        log("[묶음 시험] (왼손가락 바깥 토크 N·m, 실제 [왼, 오], 차이):", coupling, "/ 방법 soft (소프트웨어 결합, k_sym %.0f)" % G.k_sym)
        if max(c[2] for c in coupling) >= 0.01:
            print("[FAIL] 묶음 시험 / 두 손가락 각도 차 < 0.01 rad / %s" % coupling, flush=True)
            raise MissionFail("묶음 시험", "각도 차 < 0.01 rad", coupling)
        for k, v in (("lift", 0.1938), ("arm", 0.30)):
            ex.run(insp._joint_step(f"상자 시험 {k} {v}", {k: v}))
        s.robot.set_joint_gains(F, [0.0, 0.0], kp0[1])
        log("[토크 확인] 강성 0 설정 뒤 다시 읽은 (kp, kd):", [np.round(x, 3).tolist() for x in s.robot.joint_gains(F)], "/ 원래", [np.round(x, 3).tolist() for x in kp0])
        st_["grip"] = -abs(G.grip_torque)
        idx = s.robot.dofs(F)
        for k in range(8):
            sim.run(0.25)
            ap = np.asarray(s.robot.art.get_applied_joint_efforts(), float)[idx]
            me = np.asarray(s.robot.art.get_measured_joint_efforts(), float)[idx]
            log("[토크 확인] t=%.2f 각도 %s 속도 %s 명령 토크(적용) %s 측정 토크 %s" % ((k + 1) * 0.25, np.round(s.robot.joint_positions(F), 4).tolist(),
                np.round(s.robot.joint_velocities(F), 4).tolist(), np.round(ap, 3).tolist(), np.round(me, 3).tolist()))
        tau = st_["grip"]
        # b) 힘 시험: 고정 상자를 토크 2.0 N·m 로 닫아 두 손가락 접촉력이 20 % 안에서 같은지 (soft 결합 유지)
        st_["grip"] = 0.0
        s.robot.set_joint_gains(F, kp0[0], kp0[1])           # 상자로 가는 동안은 위치 제어 (벌림 0.30)
        s.ramp_to("gripper", 0.30)
        sim.run(1.0)
        q = s.robot.joint_positions(list(NAMES.fingers))
        log("[상자 시험] 토크 %.1f N·m 로 닫음, 손가락 각도" % abs(tau), np.round(q, 4).tolist(), "차이 %.4f rad" % abs(float(q[0] - q[1])))
        f = {}
        for link in NAMES.finger_links:
            sn = s.contacts.sensors.get(link)
            fr = sn.get_current_frame() if sn else {}
            raw = [(str(c["body0"]).split("/")[-1], str(c["body1"]).split("/")[-1], np.round(np.asarray(c["impulse"], float), 5).tolist())
                   for c in (fr.get("contacts", []) if fr.get("in_contact", False) else [])][:3]
            f[link] = s.contacts.item_force.get(link, (0.0, []))[0]
            log(f"[상자 시험] {link}: 센서 물품 접촉력 {f[link]:.2f} N, in_contact {fr.get('in_contact')}, value {fr.get('value')}, 원시 접촉 {raw}")
        side = {sd: sum(v for k, v in f.items() if f"_{sd}_" in k) for sd in ("left", "right")}
        bal = abs(side["left"] - side["right"]) / max(side["left"], side["right"], 1e-9)
        log("[힘 시험] 손가락별 접촉력 합", {k: round(v, 2) for k, v in side.items()}, "차이 %.0f %% (기준 20 %%)" % (bal * 100))
        ok = side["left"] > 0 and side["right"] > 0 and bal <= 0.20
        if not ok:
            print("[FAIL] 힘 시험 / 두 손가락 접촉력 > 0 이고 20 %% 안에서 같음 / %s, 차이 %.0f %%" % ({k: round(v, 2) for k, v in side.items()}, bal * 100), flush=True)
        frames = cams.capture(("wrist",)); cams.save(frames, OUT, "BOXTEST")
    except MissionFail as e:
        print(str(e), flush=True)
    print("[RESULT] 상자 시험 (묶음·힘)", "통과" if ok else "실패", flush=True)
    return ok


def grasp_test():
    from stretch_safe.config import NAMES
    """[2026-11-29] 물리 집기 단독 시험: 배치 확인 -> 집기 -> 3 cm 띄우기 -> 팔 수축 (차 없음)"""
    from stretch_safe.geometry import RobotGeometry
    from stretch_safe.config import STATIC, GRASP as G, finger_open_for
    from mission.frames import get_vehicle_frame
    from mission.inspect_door import DoorInspector
    from mission.hazard import HazardHandler, item_max_diameter
    from mission.states import Executor, MissionFail
    geo = RobotGeometry(s.robot, margin=STATIC.box_margin)
    ex = Executor(sim, s, log=log)
    insp = DoorInspector(ex, s, cams, OUT)
    h = HazardHandler(ex, s, insp, geo, get_vehicle_frame(), None, log=log, item_sensors=ITEM_SENSORS)
    ok = False
    try:
        h.settle_check(["WaterBottle"])
        ex.run(insp.arrive("TEST 시작"))                  # [버그 수정] 실제 임무처럼 베이스 완전 정지(1 s) 확인 뒤 관절 동작
        xy, yaw = s.robot.pose()[0][:2], s.robot.yaw()
        tgt = h.items.pos("WaterBottle") + np.array([0.0, 0.0, h._body_offset("WaterBottle")])   # 잡는 충돌체(몸통 또는 목) 가운데 높이
        sol = h.solver.solve(xy, yaw, tgt)
        log("[단독 시험] 잡을 점", np.round(tgt, 3).tolist(), "->", sol)
        ex.check(sol["ok"] and abs(sol["wrist_yaw"]) <= G.yaw_hold, "단독 시험 도달", "도달 + 손목 yaw <= %.2f" % G.yaw_hold, sol)
        from mission import grasp_geom as _GG2
        from mission.hazard import item_collider
        dia, _ = item_collider("/World/Items/WaterBottle", getattr(_GG2, "TARGET", ""))
        dref, _ = item_max_diameter("/World/Items/" + G.contact_item_ref)
        h.open_rad = finger_open_for(dia, dref)
        h.physical_pick("TEST", "WaterBottle", sol, dia, dref)
        h._watch = None
        rel = h._rel_body("WaterBottle")
        log("[단독 시험] 팔 수축 뒤: 병 위치", np.round(h.items.pos("WaterBottle"), 3).tolist(), "/ 병-그리퍼 상대", np.round(rel, 4).tolist(),
            "/ 손가락", np.round(s.robot.joint_positions(list(NAMES.fingers)), 4).tolist())
        h._save_wrist("TEST", "after_retract")
        ok = True
    except MissionFail as e:
        if getattr(h, "_cur", None):
            h.fail_dump(*h._cur, "실패 시점")
        print(str(e), flush=True)
    print("[RESULT] 집기 단독 시험", "통과" if ok else "실패", flush=True)
    return ok


STEPS = {1: step1, 2: step2, 3: step3, 4: step4}
try:
    ok = finger_kin_test() if args.finger_kin_test else (box_test() if args.box_test else (grasp_test() if args.grasp_test else STEPS[args.step]()))
except Exception as e:                                   # noqa: BLE001
    import traceback
    traceback.print_exc()
    fail("%d 실행" % args.step, "예외 없이 끝날 것", repr(e))
    ok = False

if REC is not None:
    log("[녹화] 프레임 %d 장 ->" % REC.finish(), REC.dir)
while not args.headless and app.is_running():           # 창은 닫을 때까지 유지
    app.update()
if args.headless:
    # [버그 수정 2026-11-29] 결과 출력 뒤 app.close() 가 35 분 멈춤 (4단계 사전 확인 실패 실행). 헤드리스는 바로 종료
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0 if ok else 1)
app.close()
