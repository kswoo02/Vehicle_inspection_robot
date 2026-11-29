"""바구니 자세 확인 (측정·촬영만): 4단계 장면(바구니 로봇) 재생 후 P1 바구니(scene)·body_link 의 물리 자세, 바구니 자기 축이 월드에서 가리키는 방향,
위·옆 사진 1장씩. argv[1] = 'fix' 이면 basket_fix.apply_upright() 를 적용한 뒤 같은 확인
실행: PYTHONUNBUFFERED=1 <Isaac Sim>/python.sh .../tools/survey_basket_view.py [fix] <출력 폴더>"""
import math, os, sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.core.utils.extensions import enable_extension
enable_extension("omni.replicator.core"); app.update()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import numpy as np
FIX = len(sys.argv) > 1 and sys.argv[1] == "fix"
OUT = sys.argv[-1]
os.makedirs(OUT, exist_ok=True)
from scene.build_scene import build_scene
sc = build_scene()
from mission.basket import layout, add_basket_robots
from mission.frames import get_vehicle_frame
LAY = layout(get_vehicle_frame())
add_basket_robots(sc["stage"], LAY)
if FIX:
    from mission.basket import apply_upright
    print("FIX", apply_upright(sc["stage"], LAY), flush=True)
import omni.replicator.core as rep, carb
from pxr import UsdGeom, Gf
carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
st = sc["stage"]
L = LAY["P1"]
bx, by = L["basket_world"]
cams = {}
for name, pos, look in (("top", (bx, by, 3.0), None), ("side", (bx, by - 2.2, 0.8), None), ("oblique", (bx + 1.3, by - 1.3, 1.9), (bx, by, 0.7))):
    cam = UsdGeom.Camera.Define(st, f"/World/SurveyCam/{name}")
    xf = UsdGeom.Xformable(cam); xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if name == "side":
        xf.AddRotateXOp().Set(90.0)        # -Z(시선) -> +Y 쪽을 봄
    if look is not None:                   # 비스듬히 위에서 내려다봄 (입구 확인용)
        xf.ClearXformOpOrder()
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        xf.AddTransformOp().Set(m)
    cam.CreateFocalLengthAttr(18.0); cam.CreateHorizontalApertureAttr(20.955); cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50))
    rp = rep.create.render_product(f"/World/SurveyCam/{name}", (640, 480))
    a = rep.AnnotatorRegistry.get_annotator("rgb"); a.attach(rp); cams[name] = a
import omni.timeline
omni.timeline.get_timeline_interface().play()
for _ in range(60):
    app.update()
from omni.physx import get_physx_interface
px = get_physx_interface()
def pose(path):
    r = px.get_rigidbody_transformation(path)
    q = r["rotation"]; p = r["position"]
    x, y, z, w = q[0], q[1], q[2], q[3]
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return np.array(p), R
for b in ("scene", "lynx/body_link"):
    p, R = pose(f"{L['prim']}/{b}")
    print(f"POSE {b}: pos {np.round(p, 4).tolist()} local X->{np.round(R[:,0],3).tolist()} Y->{np.round(R[:,1],3).tolist()} Z->{np.round(R[:,2],3).tolist()}", flush=True)
from omni.physx import get_physx_scene_query_interface
sq = get_physx_scene_query_interface()
for dx, dy in ((0, 0), (0.15, 0), (0, 0.15)):
    h = sq.raycast_closest((bx + dx, by + dy, 2.0), (0, 0, -1), 3.0)
    print("RAY down at", (round(dx, 2), round(dy, 2)), h["hit"] and (round(h["position"][2], 4), str(h["collision"]).split("/")[-1]), flush=True)
rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False)
from PIL import Image
for n, a in cams.items():
    img = np.asarray(a.get_data())[..., :3].astype(np.uint8)
    f = os.path.join(OUT, f"basket_{'fixed' if FIX else 'orig'}_{n}.png")
    Image.fromarray(img).save(f); print("IMG", f, flush=True)
os._exit(0)
