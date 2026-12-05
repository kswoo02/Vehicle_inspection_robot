# [단위 시험 2026-12-05] can_watch 의 힘 계산식(법선 충격량/dt)이 맞는가: 서 있는 로봇의 롤러-바닥 법선 힘 합 ≈ 로봇 질량 × g
import builtins, asyncio, numpy as np, omni.kit.app, omni.usd
from omni.physx import get_physx_simulation_interface
from pxr import PhysicsSchemaTools, UsdPhysics, PhysxSchema, Usd
g = builtins.AUTO_NS; st = omni.usd.get_context().get_stage()
sc = [p for p in st.Traverse() if p.GetTypeName() == "PhysicsScene"][0]
dt = 1.0 / float(PhysxSchema.PhysxSceneAPI(sc).GetTimeStepsPerSecondAttr().Get() or 60.0)
M = 0.0
for p in Usd.PrimRange(st.GetPrimAtPath(g['ROOT']), Usd.TraverseInstanceProxies()):
    if p.HasAPI(UsdPhysics.MassAPI) and p.HasAPI(UsdPhysics.RigidBodyAPI):
        m = UsdPhysics.MassAPI(p).GetMassAttr().Get()
        M += float(m or 0.0)
R = dict(sums=[])
def on_c(headers, data):
    tot = 0.0; hit = False
    for h in headers:
        a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)); a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        if ("_roller_" in a0) == ("_roller_" in a1):
            continue
        other = a1 if "_roller_" in a0 else a0
        if other.startswith(g['ROOT']) or other.startswith("/World/Vehicles") or other.startswith("/World/Items"):
            continue
        pts = data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]
        for p in pts:
            im = np.array([p.impulse.x, p.impulse.y, p.impulse.z]); nn = np.array([p.normal.x, p.normal.y, p.normal.z])
            tot += abs(float(im @ nn)) / dt; hit = True
    if hit: R["sums"].append(tot)
sub = get_physx_simulation_interface().subscribe_contact_report_events(on_c)
async def run():
    app = omni.kit.app.get_app()
    for _ in range(90): await app.next_update_async()
    s = np.array(R["sums"][-40:]) if R["sums"] else np.array([0.0])
    builtins.GF_TEST = dict(dt=dt, mass=round(M, 2), mg=round(M * 9.81, 1), fn_mean=round(float(s.mean()), 1), fn_std=round(float(s.std()), 1), n=len(R["sums"]))
asyncio.ensure_future(run()); builtins.GF_TEST_SUB = sub
print("@@ started")
