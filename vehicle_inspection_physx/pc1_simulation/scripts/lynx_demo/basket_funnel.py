import numpy as np
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

st = omni.usd.get_context().get_stage()
BK = "/Pkg/lynx/body_link/cargo_basket"
root = st.GetPrimAtPath(BK)
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])


def rel(name):
    p = st.GetPrimAtPath("%s/%s" % (BK, name))
    return cache.ComputeRelativeBound(p, root).ComputeAlignedRange()


fl = rel("floor")
whole = cache.ComputeRelativeBound(root, root).ComputeAlignedRange()
x0, y0 = fl.GetMin()[0], fl.GetMin()[1]
x1, y1 = fl.GetMax()[0], fl.GetMax()[1]
zf = fl.GetMax()[2]
zr = whole.GetMax()[2]
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
ax, ay = 0.06, 0.05
zt, zb = zr - 0.03, zf + 0.004

old = st.GetPrimAtPath(BK + "/funnel")
if old:
    st.RemovePrim(old.GetPath())
UsdGeom.Xform.Define(st, BK + "/funnel")
mp = BK + "/funnel/look"
mat = UsdShade.Material.Define(st, mp)
sh = UsdShade.Shader.Define(st, mp + "/shader")
sh.CreateIdAttr("UsdPreviewSurface")
sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.55, 0.55, 0.58))
mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")


def panel(name, top, bot, along):
    v = np.asarray(bot, float) - np.asarray(top, float)
    L = float(np.linalg.norm(v))
    ex = v / L
    ey = np.asarray(along, float) / np.linalg.norm(along)
    ez = np.cross(ex, ey)
    span = float(abs(np.dot(np.array([x1 - x0, y1 - y0, 0.0]), ey)))
    R = np.c_[ex * L, ey * span, ez * 0.008]
    c = (np.asarray(top, float) + np.asarray(bot, float)) / 2
    M = Gf.Matrix4d(*[float(R[0, 0]), float(R[1, 0]), float(R[2, 0]), 0.0,
                      float(R[0, 1]), float(R[1, 1]), float(R[2, 1]), 0.0,
                      float(R[0, 2]), float(R[1, 2]), float(R[2, 2]), 0.0,
                      float(c[0]), float(c[1]), float(c[2]), 1.0])
    cube = UsdGeom.Cube.Define(st, "%s/funnel/%s" % (BK, name))
    cube.CreateSizeAttr(1.0)
    cube.AddTransformOp().Set(M)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


panel("px", (x1, cy, zt), (cx + ax, cy, zb), (0, 1, 0))
panel("nx", (x0, cy, zt), (cx - ax, cy, zb), (0, 1, 0))
panel("py", (cx, y1, zt), (cx, cy + ay, zb), (1, 0, 0))
panel("ny", (cx, y0, zt), (cx, cy - ay, zb), (1, 0, 0))
print("basket funnel: inner %.3f x %.3f, floor %.3f, rim %.3f, opening %.2f x %.2f" % (x1 - x0, y1 - y0, zf, zr, 2 * ax, 2 * ay))
