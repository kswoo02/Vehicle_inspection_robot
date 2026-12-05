"""자율 회수 장면 (Isaac Sim 5.1, MCP execute_script 로 exec). setup_stretch.py 장면에 시작 위치만 바꾼다.

    exec(open('/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/world/setup_auto.py').read())
    import asyncio; AUTO_TASK = asyncio.ensure_future(mission())
    auto_status()

시작 위치는 '시나리오 초기 조건'이다 (로봇이 어디서 출발하는지). 제어 코드는 이 값을 읽지 않는다.
"""
import math
import os
import types
from pathlib import Path

import omni.usd
from pxr import Gf, Usd, UsdGeom

# 패키지 구조 (팀 Vehicle_inspection_robot 구조를 따름): pc1_simulation/{world, robots, sensors, control, navigation, ros2_bridge}
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
V7_ROOT = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/"
# [원본] V7_ROOT = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/"
SIM = V7_ROOT + "pc1_simulation/"
SCRIPTS = SIM + "ros2_bridge/"          # inspection_bridge.py / inspection_pose.py 위치 (auto_mission 이 씀)
# [수정] 멀리서 출발 (차 뒤쪽 약 6 m 차선): 차량 YOLO 로 차를 찾아 다가가는 단계부터 시험 (2026-11-30 사용자)
AUTO_START = dict(
    stretch=(-0.60, -15.50, 90.0),    # x, y, yaw(deg): 차 뒤쪽 빈 차선, 차를 바라봄 (팀 d8e22ff: 멀리서 출발)
    lynx=(-0.60, -17.00, 90.0),       # Stretch 뒤
)
# [원본] AUTO_START = dict(stretch=(-0.40, -9.60, 90.0), lynx=(-1.60, -9.60, 90.0))   # 차 옆 2 m (가까운 출발)
DRIVE_MODE = "wheel"                  # "wheel": cmd_vel -> 내장 HolonomicController -> 바퀴 속도 (v6 옴니휠 롤러, 실제 구동)
                                      # "pose": cmd_vel 을 적분해 자세로 순간이동 (디버그용, 물리 충돌 무시)
EXTRA_ITEMS = {                       # 문마다 물품 (시나리오 초기 조건). 이름: (파일, x, y, z, yaw)
    # [수정] 시나리오 1: 위험물(썬연료·도검류)과 정상 물품(생수·휴지)을 섞음. 위험물만 회수 대상.
    "WaterBottle": ("water_bottle.usda", 1.85, -8.70, 0.560 + 0.015, 0.0),     # 뒷좌석 (Stretch 쪽) - 정상
    "SunFuel_2": ("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/SunFuel(1).usdz", 2.60, -8.70, 0.560 + 0.015, 0.0),   # [수정 2026-12-02 사용자] 단검 제외: 단검 자리에 썬연료 (세움) - 위험
    # [이전 같은 날] "Dagger": (SIM + "assets/items/dagger.usd", 2.60, -8.70, 0.560 + 0.011, 180.0),   # [수정 2026-12-02] 뒷좌석 (반대편), 눕힘 일직선, 손잡이 문 쪽 - 위험
    # [원본] "Dagger": (SIM + "assets/items/dagger.usd", 2.60, -7.75, 0.581 + 0.011, 30.0),   # 조수석 (반대편), 눕힘 - 위험
    "WaterBottle_4": ("water_bottle.usda", 2.60, -7.75, 0.581 + 0.015, 0.0),   # [수정 2026-12-02] 조수석 (반대편) - 정상 (단검과 자리 바꿈)
    # [원본] "WaterBottle_4": ("water_bottle.usda", 2.55, -8.70, 0.560 + 0.015, 0.0),   # 뒷좌석 (반대편) - 정상
}
# [원본] EXTRA_ITEMS = {                       # 문마다 물품 (시나리오 초기 조건). 이름: (파일, x, y, z, yaw)
# [원본]     "WaterBottle_2": ("water_bottle.usda", 1.85, -8.70, 0.560 + 0.015, 0.0),   # 뒷좌석 (Stretch 쪽)
# [원본]     "WaterBottle_3": ("water_bottle.usda", 2.60, -7.75, 0.581 + 0.015, 0.0),   # 조수석 (반대편)
# [원본]     "WaterBottle_4": ("water_bottle.usda", 2.55, -8.70, 0.560 + 0.015, 0.0),   # 뒷좌석 (반대편)
# [원본] }

# [수정] 시나리오 초기 조건: 차를 오른쪽 연석에서 0.6 m 떨어뜨림 (B쪽 문 앞 통로 0.47 -> 약 1.35 m). 차 안 물품도 같이 이동.
CAR_SHIFT_X = -0.6
LYNX_DEMO_SCENE = None
# [수정 2026-12-04 사용자] Lynx 는 센서가 들어간 최신 에셋(lynx_cargo_v2.usd: RPLIDAR S2E OmniLidar, 전방 RGB-D 카메라, ROS2 그래프)이 기본.
#   예전 패키지 Lynx(test_picup_truck_package/.../lynx.usd)는 센서가 메시 껍데기뿐. 예전 것을 쓰려면 VINSP_LYNX_RGBD=0.
# [원본] if os.environ.get("VINSP_LYNX_RGBD") == "1":
if os.environ.get("VINSP_LYNX_RGBD", "1") == "1":
    demo_root = Path(V7_ROOT).resolve().parent / "mobile_vehicle_inspection_robot_system" / "pc1_simulation"
    LYNX_DEMO_SCENE = demo_root / "assets" / "lynx" / "lynx_cargo_v2.usd"
    if not LYNX_DEMO_SCENE.is_file():
        raise FileNotFoundError(LYNX_DEMO_SCENE)
exec(open(SIM + "world/setup_stretch.py").read())
# [수정] 물리 장면을 CPU 로: 맵 PhysicsScene 에 PhysxSceneAPI 가 없어 기본값(GPU dynamics)으로 돌았고,
#        61 DOF(롤러 48) articulation 에서 GPU 솔버가 CUDA error 700 으로 죽었다(실행 1회차 t=5.6 s).
#        에셋 검증(check_asset.py, PASS)은 CPU 파이프라인. 편집은 메모리 루트 레이어에만 (맵 파일 저장 안 함).
from pxr import PhysxSchema as _PxS, UsdPhysics as _UP
for _p in omni.usd.get_context().get_stage().Traverse():
    if _p.IsA(_UP.Scene):
        _psa = _PxS.PhysxSceneAPI.Apply(_p)
        _psa.CreateEnableGPUDynamicsAttr().Set(False)
        _psa.CreateBroadphaseTypeAttr().Set("MBP")
        print("[physx] %s: GPU dynamics off, broadphase MBP (CPU)" % _p.GetPath())
# [원본] (없음 - PhysicsScene 기본값 그대로 사용)
for _n, (_f, _x, _y, _z, _yaw) in EXTRA_ITEMS.items():
    _it = UsdGeom.Xform.Define(omni.usd.get_context().get_stage(), f"/World/Items/{_n}")
    # [수정 2026-12-02 사용자] 단검 제외: 단검 에셋 전용 처리(자식 참조, 강체·볼록 껍질 충돌체·질량 0.30 kg) 제거
    _it.GetPrim().GetReferences().AddReference(_f if _f.startswith("/") else ITEMS_DIR + _f)   # [수정] 절대 경로 허용
    _it.AddTranslateOp().Set(Gf.Vec3d(_x + CAR_SHIFT_X, _y, _z))   # [수정] 차와 같이 이동 ([원본] _x)
    _it.AddRotateZOp().Set(_yaw)

# 물리로 쥐기 (붙이지 않음): 그리퍼 클래스 GRIPPER - 재생 전, 실행 중 스테이지만 (구동 상한·재질·충돌체 근사·흡착컵 기준점)
exec(open(SIM + "robots/robot1/gripper.py").read())
print("[grip] 그리퍼 모델:", GRIPPER.setup(omni.usd.get_context().get_stage(), STRETCH_ROOT))
exec(open(SIM + "robots/robot1/reach_ik.py").read())
exec(open(SIM + "robots/robot1/item_measure.py").read())
# [수정 2026-12-02 사용자] 단검 제외: 위에서 잡기(reach_top.py) 불러오지 않음
# [원본] exec(open(SIM + "robots/robot1/reach_top.py").read())               # [bench 2026-12-01] 눕힌 물체 잡기 (손목 45°, 직선 접근)            # [변형 tip 2026-12-01] 집기 직전 측정 -> 모양 -> 잡는 규칙                 # [복사본] 접근 마지막 단계: 캔 재측정 + IK

# ---- 시작 위치 (정지 상태) ----
_st = omni.usd.get_context().get_stage()
_rx = UsdGeom.Xformable(_st.GetPrimAtPath(STRETCH_ROOT))
_ops = {o.GetOpName(): o for o in _rx.GetOrderedXformOps()}
sx, sy, syaw = AUTO_START["stretch"]
_ops["xformOp:translate"].Set(Gf.Vec3d(sx, sy, ROBOT_START[2]))
if "xformOp:orient" in _ops:
    _q = Gf.Quatd(math.cos(math.radians(syaw) / 2), Gf.Vec3d(0, 0, math.sin(math.radians(syaw) / 2)))
    _ops["xformOp:orient"].Set(_q if "quatd" in str(_ops["xformOp:orient"].GetTypeName()) else Gf.Quatf(_q))
else:
    _ops["xformOp:rotateZ"].Set(syaw)
# Lynx: 패키지 원점 기준 Lynx 위치(1.4422, 0)를 돌려서 맞춘다
lx, ly, lyaw = AUTO_START["lynx"]
_pkg = UsdGeom.Xformable(_st.GetPrimAtPath("/Pkg"))
_c, _s = math.cos(math.radians(lyaw)), math.sin(math.radians(lyaw))
_dx, _dy, _dz = LYNX_ASSET_OFFSET
_pkg.ClearXformOpOrder()
_pkg.AddTranslateOp().Set(Gf.Vec3d(lx - _c * _dx + _s * _dy, ly - _s * _dx - _c * _dy, LYNX_START[2] - _dz))
_pkg.AddRotateZOp().Set(lyaw)

# ---- 모듈 ----
PERC = {}
exec(open(SIM + "sensors/perception.py").read(), PERC)
_r2 = {}
exec(open(SIM + "robots/robot2/robot2.py").read(), _r2)
# [수정] 이전 스테이지의 Lynx articulation 핸들을 버린다: builtins.ROBOT2["art"] 가 남아 있으면 is_valid()=True 지만
#        물리 핸들은 죽어 있어(is_physics_handle_valid()=False) 바퀴 명령이 무시됨 (실행 3회차: Lynx 가 출발점에서 안 움직임).
for _k in ("art", "sub", "goal"):
    _r2["R2"].pop(_k, None)
if LYNX_DEMO_SCENE:
    _r2["WHEEL_R"], _r2["TRACK"] = 0.144186, 0.455
    if _st.GetPrimAtPath("/Pkg/lynx").HasAPI(_UP.ArticulationRootAPI):
        _r2["L_ART"] = "/Pkg/lynx"
# [원본] (없음 - ROBOT2 캐시를 그대로 사용)
robot2 = types.SimpleNamespace(**_r2)
__import__("builtins").__dict__.setdefault("VEH_APPROACH", {}).pop("_reloaded", None)   # 장면을 새로 만들 때마다 모듈 다시 불러옴
for _f in ("navigation/auto_core.py", "control/auto_sim.py", "navigation/auto_mission.py", "navigation/grasp_task.py",
           "navigation/top_look.py",          # [2026-12-03 사용자] 위에서 내려다보기 측정
           "navigation/vehicle_approach.py"):   # [수정 2026-12-03] grasp_task 분리   # [수정] vehicle_approach 추가
    exec(open(SIM + _f).read())
PRM["drive_mode"] = DRIVE_MODE
# [수정] 머리 라이다 = Isaac PhysX 회전 라이다 x2 (lidar_left_link / lidar_right_link, sensors/physx_lidar.py).
#        물리 스텝마다 열을 쏘고 한 바퀴(10 Hz)를 모은다. PhysX 라이다는 충돌체만 맞힌다.
import sys as _sys, os as _os
# 같은 이름(pc1_simulation)을 가진 다른 패키지(메인/서브/옛 v7)가 같은 Isaac 세션에 섞이지 않게 한다
_sys.path[:] = [_q for _q in _sys.path if _q.rstrip("/") == V7_ROOT.rstrip("/") or not _os.path.isdir(_os.path.join(_q or ".", "pc1_simulation"))]
for _k in [k for k in _sys.modules if k == "pc1_simulation" or k.startswith("pc1_simulation.")]:
    del _sys.modules[_k]
# Isaac(3.11) 바이트코드가 소스보다 낡아도 그대로 쓰인 적이 있다 (vehicle_perception, 2026-11-30) -> 시작할 때 지운다
import glob as _glob
for _pyc in _glob.glob(V7_ROOT + "pc1_simulation/**/__pycache__/*.cpython-311.pyc", recursive=True):
    try:
        _os.remove(_pyc)
    except OSError:
        pass
_sys.path.insert(0, V7_ROOT.rstrip("/"))
import importlib as _il
_il.invalidate_caches()                 # Kit 세션 중에 폴더가 새로 생겨도 찾도록 (import 경로 캐시 비움)
from isaacsim.core.utils.extensions import enable_extension as _enable_ext
_enable_ext("isaacsim.sensors.physx")
import pc1_simulation.sensors.physx_lidar as _px_lidar
_il.reload(_px_lidar)
_old_rig = getattr(__import__("builtins"), "PHYSX_LIDAR_RIG", None)
if _old_rig is not None:
    _old_rig.close()
_st = omni.usd.get_context().get_stage()
# 맵에서 화면에는 있는데 충돌체가 없는 연석: 메모리 스테이지에서만 충돌체를 붙인다 (맵 파일 저장 안 함).
#   없으면 PhysX 라이다도 못 보고 로봇도 통과한다 (v6 가 B쪽을 연석 위로 지나감).
from pxr import UsdPhysics as _UPh, Usd as _Usd, UsdGeom as _UGe
_n_curb = 0
for _p in _Usd.PrimRange(_st.GetPrimAtPath("/World")):
    if "Curb" in _p.GetName() and _p.IsA(_UGe.Gprim) and not _p.HasAPI(_UPh.CollisionAPI):
        _UPh.CollisionAPI.Apply(_p)
        _n_curb += 1
_px_paths = _px_lidar.attach(_st, {"left": STRETCH_ROOT + "/lidar_left_link", "right": STRETCH_ROOT + "/lidar_right_link"})
AUTO["lidar_rig"] = _px_lidar.LidarRig(_px_paths)
__import__("builtins").PHYSX_LIDAR_RIG = AUTO["lidar_rig"]
ITEM_PAD = 0.03 + PRM["lidar_voxel"] / 2      # 물품 자신 점 제외 여유 (PhysX 라이다는 거리 잡음 없음 -> voxel 만)
print("[lidar] PhysX 라이다 2개:", _px_paths, _px_lidar.PHYSX_LIDAR, "| 연석 충돌체 추가 %d" % _n_curb, "| 물품 제외 여유 %.3f m" % ITEM_PAD)
# [원본] JT128 RTX (sensors/jt128_lidar.py) - 서브 패키지 vehicle_inspection_sim2real 에 그대로 있음
for _k in ("sub", "drive", "lynx", "hold", "root_rel", "cams", "grid", "lynx_follow_cmd",
           "lynx_observation", "lynx_observation_scan", "lynx_visual", "cb_error", "kin"):
    AUTO.pop(_k, None)
measure_robots()
setup_cams()
drive_setup(DRIVE_MODE)
from isaacsim.core.simulation_manager import SimulationManager as _SM
_SM._on_stop(None)
print("auto scene ready: r_base=%.3f r_lynx=%.3f basket_off=%s rim_off=%.3f wheels=%s" % (
    AUTO["geo"]["r_base"], AUTO["geo"]["r_lynx"], AUTO["geo"]["basket_off"].round(3), AUTO["geo"]["rim_off_z"],
    "ok" if AUTO["geo"]["wheels"].get("pos") else AUTO["geo"]["wheels"].get("err")))
_chk = auto_selfcheck()
print("self-check:", "OK" if _chk["ok"] else "문제 있음", _chk["problems"])
print("run:  import asyncio; AUTO_TASK = asyncio.ensure_future(mission())")
