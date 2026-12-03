# [수정 2026-12-02 사용자] Lynx 시연 배치: 운전석 썬연료(원래) + 뒷좌석 썬연료 하나 더(도검류 자리), 도검류는 맵 밖으로. kit_inject.py 로 넣음.
import omni.usd
from pxr import Sdf, UsdGeom
st = omni.usd.get_context().get_stage()
src = st.GetPrimAtPath("/World/Items/SunFuel"); layer = src.GetPrimStack()[0].layer
if not st.GetPrimAtPath("/World/Items/SunFuel_2"):
    Sdf.CopySpec(layer, Sdf.Path("/World/Items/SunFuel"), layer, Sdf.Path("/World/Items/SunFuel_2"))
for path, xyz in (("/World/Items/SunFuel_2", (2.0, -8.70, None)), ("/World/Items/Dagger", (12.0, 12.0, 0.3))):
    for o in UsdGeom.Xformable(st.GetPrimAtPath(path)).GetOrderedXformOps():
        if o.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            v = o.Get(); o.Set(type(v)(xyz[0], xyz[1], v[2] + 0.01 if xyz[2] is None else xyz[2]))
print("배치 완료")
