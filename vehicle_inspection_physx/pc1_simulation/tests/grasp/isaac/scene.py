# 그리퍼 함수 시험 장면 (실행 사본 vir_grasp_flex_run, 헤드리스). 미션은 시작하지 않는다.
import builtins, math, os
builtins.TG_DY = float(open(VINSP_TEST_DIR + "scene_dy.txt").read().strip()) if os.path.exists(VINSP_TEST_DIR + "scene_dy.txt") else 0.0   # Isaac 실행 환경변수가 장면 스크립트에 안 넘어옴 -> 파일로
_ROOT = VINSP_SIM[:-1]
builtins.AUTO_NS = {"__name__": "auto_ns"}
exec(open(_ROOT + "/world/setup_auto.py").read(), builtins.AUTO_NS)
# Stretch 를 운전석 썬연료 앞 진입 자리로 (지난 실행 계획의 pre_base 와 같은 상대 위치: 물품 x - 1.75, 같은 y, 차를 봄)
import omni.usd
from pxr import UsdGeom, Gf, Usd
_st = omni.usd.get_context().get_stage()
_M = UsdGeom.Xformable(_st.GetPrimAtPath("/World/Items/SunFuel")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
_ix, _iy = float(_M.ExtractTranslation()[0]), float(_M.ExtractTranslation()[1])
_ns = builtins.AUTO_NS
_rx = UsdGeom.Xformable(_st.GetPrimAtPath(_ns["STRETCH_ROOT"]))
_ops = {o.GetOpName(): o for o in _rx.GetOrderedXformOps()}
_ops["xformOp:translate"].Set(Gf.Vec3d(_ix - 1.75, _iy + getattr(builtins, "TG_DY", 0.0), _ns["ROBOT_START"][2]))
if "xformOp:orient" in _ops:
    _q = Gf.Quatd(1.0, Gf.Vec3d(0, 0, 0))
    _ops["xformOp:orient"].Set(_q if "quatd" in str(_ops["xformOp:orient"].GetTypeName()) else Gf.Quatf(_q))
else:
    _ops["xformOp:rotateZ"].Set(0.0)
builtins.TG_ITEM0 = (_ix, _iy)
print("[tg] 장면 준비 끝, 썬연료", round(_ix, 3), round(_iy, 3), "Stretch", round(_ix - 1.75, 3), round(_iy, 3))
