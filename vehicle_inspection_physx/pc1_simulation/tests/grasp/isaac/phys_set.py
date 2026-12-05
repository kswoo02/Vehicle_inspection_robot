# [시험 2026-12-05 사용자 "물리 설정 바꿔서 그 일정대로 진행해"] 지표용 물리 설정 (시험에서만, 팀 월드 설정 파일은 안 바꿈)
#   120 Hz + 캔 솔버 반복 64/8. 로봇 관절 묶음(32/4)은 그대로: 64/8 로 바꾸면 베이스 정지 위치가 달라져 문 근처 맞춤 이동이 막힘 (조합 진단 0/3).
#   근거 (쥔 직후 설정 변경 진단, 4 s 유지 끝 회전): 원래 17.1°, 반복 64/8 7.7°, 120 Hz 8.2°, 120 Hz + 64/8 3.4°.
#   PhysX 접촉 쌍의 반복 수는 두 물체 중 큰 값 -> 캔 64/8 이면 손가락-캔 접촉은 64/8 로 풀림.
import builtins, omni.usd
from pxr import Usd, PhysxSchema
st = omni.usd.get_context().get_stage()
sc = [p for p in st.Traverse() if p.GetTypeName() == "PhysicsScene"][0]
PhysxSchema.PhysxSceneAPI(sc).GetTimeStepsPerSecondAttr().Set(120)
can = PhysxSchema.PhysxRigidBodyAPI.Apply(st.GetPrimAtPath("/World/Items/SunFuel"))
can.CreateSolverPositionIterationCountAttr().Set(64); can.CreateSolverVelocityIterationCountAttr().Set(8)
print("@@ phys set", PhysxSchema.PhysxSceneAPI(sc).GetTimeStepsPerSecondAttr().Get(), can.GetSolverPositionIterationCountAttr().Get(), can.GetSolverVelocityIterationCountAttr().Get())
