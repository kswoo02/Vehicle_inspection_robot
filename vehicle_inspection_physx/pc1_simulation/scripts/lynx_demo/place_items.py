# [수정 2026-12-02 사용자] Lynx 시연 배치: 운전석 썬연료(원래) + 뒷좌석 썬연료 하나 더(도검류 자리), 도검류는 맵 밖으로. kit_inject.py 로 넣음.
import omni.usd
from pxr import Sdf, UsdGeom, Usd
st = omni.usd.get_context().get_stage()
src = st.GetPrimAtPath("/World/Items/SunFuel"); layer = src.GetPrimStack()[0].layer
if not st.GetPrimAtPath("/World/Items/SunFuel_2"):
    Sdf.CopySpec(layer, Sdf.Path("/World/Items/SunFuel"), layer, Sdf.Path("/World/Items/SunFuel_2"))
for path, xyz in (("/World/Items/SunFuel_2", (2.0, -8.70, None)), ("/World/Items/Dagger", (12.0, 12.0, 0.3))):
    if not st.GetPrimAtPath(path):          # [수정 2026-12-03] 단검 제외 장면: 없는 물품은 건너뜀 ([원본] 그대로 옮김)
        continue
    for o in UsdGeom.Xformable(st.GetPrimAtPath(path)).GetOrderedXformOps():
        if o.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            v = o.Get(); o.Set(type(v)(xyz[0], xyz[1], v[2] + 0.01 if xyz[2] is None else xyz[2]))
# [2026-12-03 사용자] Lynx 바구니를 자홍색으로 (Stretch 머리 카메라 OpenCV 마스킹용). 메모리 레이어만, 파일 저장 안 함.
from pxr import UsdShade, Sdf as _Sdf, Gf
_bk = st.GetPrimAtPath("/Pkg/lynx/body_link/cargo_basket")
if _bk:
    _mp = "/Pkg/lynx/Looks/basket_magenta"
    _mat = UsdShade.Material.Define(st, _mp)
    _sh = UsdShade.Shader.Define(st, _mp + "/shader")
    _sh.CreateIdAttr("UsdPreviewSurface")
    _sh.CreateInput("diffuseColor", _Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.0, 1.0))
    _sh.CreateInput("roughness", _Sdf.ValueTypeNames.Float).Set(0.6)
    _mat.CreateSurfaceOutput().ConnectToSource(_sh.ConnectableAPI(), "surface")
    for _p in Usd.PrimRange(_bk):
        if _p.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI.Apply(_p).Bind(_mat, UsdShade.Tokens.strongerThanDescendants)
            UsdGeom.Gprim(_p).CreateDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.0, 1.0)])
    print("바구니 자홍색")
print("배치 완료")
