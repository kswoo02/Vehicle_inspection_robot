# 지표용 120 Hz·캔 64/8 을 원래 값으로 (60 Hz, 캔 16/1). slip_diag 가 after_grasp 로 쥔 뒤에만 지표 설정을 켬 (ag_both 와 같은 방식)
import builtins, omni.usd
from pxr import PhysxSchema
st = omni.usd.get_context().get_stage(); sc = [p for p in st.Traverse() if p.GetTypeName() == "PhysicsScene"][0]
PhysxSchema.PhysxSceneAPI(sc).GetTimeStepsPerSecondAttr().Set(60)
c = PhysxSchema.PhysxRigidBodyAPI(st.GetPrimAtPath("/World/Items/SunFuel")); c.GetSolverPositionIterationCountAttr().Set(16); c.GetSolverVelocityIterationCountAttr().Set(1)
print("@@ phys orig 60 16 1")
