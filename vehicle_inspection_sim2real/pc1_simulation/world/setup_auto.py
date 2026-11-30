"""자율 회수 장면 (Isaac Sim 5.1, MCP execute_script 로 exec). setup_stretch.py 장면에 시작 위치만 바꾼다.

    exec(open('/home/rokey/vehicle_inspection_sim2real/pc1_simulation/world/setup_auto.py').read())
    import asyncio; AUTO_TASK = asyncio.ensure_future(mission())
    auto_status()

시작 위치는 '시나리오 초기 조건'이다 (로봇이 어디서 출발하는지). 제어 코드는 이 값을 읽지 않는다.
"""
import math
import types

import omni.usd
from pxr import Gf, UsdGeom

# 패키지 구조 (팀 Vehicle_inspection_robot 구조를 따름): pc1_simulation/{world, robots, sensors, control, navigation, ros2_bridge}
V7_ROOT = "/home/rokey/vehicle_inspection_sim2real/"
SIM = V7_ROOT + "pc1_simulation/"
SCRIPTS = SIM + "ros2_bridge/"          # inspection_bridge.py / inspection_pose.py 위치 (auto_mission 이 씀)
AUTO_START = dict(
    stretch=(-0.40, -9.60, 90.0),     # x, y, yaw(deg): 차 옆 빈 차선, 문에서 약 2 m 떨어진 곳
    lynx=(-1.60, -9.60, 90.0),        # 기존 Lynx 대기 위치 (빈 차선)
)
DRIVE_MODE = "wheel"                  # "wheel": cmd_vel -> 내장 HolonomicController -> 바퀴 속도 (v6 옴니휠 롤러, 실제 구동)
                                      # "pose": cmd_vel 을 적분해 자세로 순간이동 (디버그용, 물리 충돌 무시)
EXTRA_ITEMS = {                       # 문마다 물품 (시나리오 초기 조건). 이름: (파일, x, y, z, yaw)
    "WaterBottle_2": ("water_bottle.usda", 1.85, -8.70, 0.560 + 0.015, 0.0),   # 뒷좌석 (Stretch 쪽)
    "WaterBottle_3": ("water_bottle.usda", 2.60, -7.75, 0.581 + 0.015, 0.0),   # 조수석 (반대편)
    "WaterBottle_4": ("water_bottle.usda", 2.55, -8.70, 0.560 + 0.015, 0.0),   # 뒷좌석 (반대편)
}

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
    _it.GetPrim().GetReferences().AddReference(ITEMS_DIR + _f)
    _it.AddTranslateOp().Set(Gf.Vec3d(_x, _y, _z))
    _it.AddRotateZOp().Set(_yaw)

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
_off = 1.4422142825435929
_pkg.ClearXformOpOrder()
_pkg.AddTranslateOp().Set(Gf.Vec3d(lx - _c * _off, ly - _s * _off, LYNX_START[2]))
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
# [원본] (없음 - ROBOT2 캐시를 그대로 사용)
robot2 = types.SimpleNamespace(**_r2)
for _f in ("navigation/auto_core.py", "control/auto_sim.py", "navigation/auto_mission.py"):
    exec(open(SIM + _f).read())
PRM["drive_mode"] = DRIVE_MODE
# [수정] 머리 라이다 = Hesai JT128 x2 (RTX OmniLidar, lidar_left_link / lidar_right_link). 매 렌더 프레임마다 한 바퀴 완성 여부를 본다.
#        RTX 라이다는 Isaac 을 motion BVH 켜고 실행해야 점이 나온다 (tools/start_isaac_jt128.sh).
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
import pc1_simulation.sensors.jt128_config as _jt_cfg
import pc1_simulation.robots.robot1.robot_jt128 as _jt_mount
import pc1_simulation.sensors.jt128_lidar as _jt_lidar
for _m in (_jt_cfg, _jt_mount, _jt_lidar):
    _il.reload(_m)
_old_sub = getattr(__import__("builtins"), "JT128_POLL_SUB", None)
if _old_sub is not None:
    _old_sub.unsubscribe()
_jt_paths = _jt_mount.attach(omni.usd.get_context().get_stage(),
                          {"left": STRETCH_ROOT + "/lidar_left_link", "right": STRETCH_ROOT + "/lidar_right_link"})
AUTO["lidar_rig"] = _jt_lidar.LidarRig(_jt_paths)
import omni.kit.app as _kapp
def _jt_poll(_e, _rig=AUTO["lidar_rig"]):
    try:                                                              # 장면을 새로 만들면 예전 센서는 없어진다 -> 조용히 넘김
        _rig.poll()
    except Exception:
        pass
__import__("builtins").JT128_POLL_SUB = _kapp.get_app().get_update_event_stream().create_subscription_to_pop(
    _jt_poll, name="pc1_simulation.jt128.poll")
ITEM_PAD = 0.03 + _jt_cfg.RANGE_ACC_M + PRM["lidar_voxel"] / 2      # 물품 자신 점 제외 여유 (센서 불확실성)
print("[jt128] 머리 라이다 2개:", _jt_paths, "물품 제외 여유 %.3f m" % ITEM_PAD)
# [원본] (없음 - auto_sim.lidar_scan 이 물리 레이캐스트로 라이다를 흉내냄)
for _k in ("sub", "drive", "lynx", "hold", "root_rel", "cams", "grid", "follower", "cb_error", "kin"):   # [수정] kin 추가 ([원본] kin 없음)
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
