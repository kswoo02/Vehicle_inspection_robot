"""바닥 충돌체 이중 확인 (측정만, 저장 안 함): /World/Road 아래 충돌체와 /World/CollisionGround 의 충돌면 높이,
로봇 이동 영역(경로 경유점 범위) 겹침, 차량 바퀴·바구니 로봇이 무엇 위에 서 있는지 (아래로 레이캐스트)
실행: <Isaac Sim>/python.sh tools/survey_ground.py"""
import os, sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from scene.build_scene import build_scene
sc = build_scene()
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics
st = omni.usd.get_context().get_stage()
bc = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
print("SURVEY CollisionGround:", st.GetPrimAtPath("/World/CollisionGround").GetTypeName(),
      "z", UsdGeom.Xformable(st.GetPrimAtPath("/World/CollisionGround")).ComputeLocalToWorldTransform(0).ExtractTranslation()[2])
for p in Usd.PrimRange(st.GetPrimAtPath("/World/Road"), Usd.TraverseInstanceProxies()):
    if p.HasAPI(UsdPhysics.CollisionAPI):
        r = bc.ComputeWorldBound(p).ComputeAlignedRange()
        approx = p.GetAttribute("physics:approximation").Get() if p.GetAttribute("physics:approximation") else None
        print("SURVEY road collider", p.GetPath(), p.GetTypeName(), "approx", approx, "min", [round(v, 4) for v in r.GetMin()], "max", [round(v, 4) for v in r.GetMax()])
import omni.timeline
omni.timeline.get_timeline_interface().play()
for _ in range(10):
    app.update()
from omni.physx import get_physx_scene_query_interface
sq = get_physx_scene_query_interface()
def down(x, y):
    hits = []
    def cb(h):
        hits.append((str(h.collision), round(float(h.position[2]), 4)))
        return True
    sq.raycast_all((x, y, 3.0), (0, 0, -1), 4.0, cb)
    return [h for h in hits if h[0].startswith("/World/Road") or h[0].startswith("/World/CollisionGround")]
from stretch_safe.config import SCENE
from mission.frames import get_vehicle_frame, Pose2, SPOTS, route_world, start_to_p1, INSPECT_ORDER
vf = get_vehicle_frame()
pts = {"start": SCENE.robot_start[:2]}
for k, v in SPOTS.items():
    w = vf.to_world(v); pts[k] = (w.x, w.y)
for k, (x, y) in pts.items():
    print("SURVEY floor at", k, (round(x, 3), round(y, 3)), down(x, y))
for p in Usd.PrimRange(st.GetPrimAtPath("/World/Vehicles")):
    if "wheel" in p.GetName().lower() and p.IsA(UsdGeom.Xformable) and p.GetParent().GetName().lower().find("wheel") < 0:
        r = bc.ComputeWorldBound(p).ComputeAlignedRange()
        c = (r.GetMin() + r.GetMax()) / 2
        print("SURVEY car", p.GetPath(), "bottom z", round(r.GetMin()[2], 4), "floor", down(c[0], c[1]))
for p in Usd.PrimRange(st.GetPrimAtPath("/World/BasketRobots")) if st.GetPrimAtPath("/World/BasketRobots") else []:
    if p.GetParent().GetPath() == "/World/BasketRobots":
        r = bc.ComputeWorldBound(p).ComputeAlignedRange()
        c = (r.GetMin() + r.GetMax()) / 2
        print("SURVEY basket robot", p.GetPath(), "bottom z", round(r.GetMin()[2], 4), "floor", down(c[0], c[1]))
os._exit(0)
