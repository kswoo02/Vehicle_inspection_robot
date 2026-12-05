import builtins, omni.usd, numpy as np
from pxr import UsdGeom, Usd, Gf, Vt
# [시험 2026-12-04 사용자 "볼스터를 없애자", "시트 자체를 평평하게"] 시험 장면에서만 (차량 USD 파일은 그대로, 저장 안 함).
#   1) 앞좌석 볼스터 4개 끔. 2) 앞좌석 쿠션 메쉬의 윗면 점(월드 z > ZCUT)을 한 높이(ZTOP)로: 윗면이 0.576~0.580 m 로 가운데 볼록 + 뒤로 기울어
#      누운 캔이 볼스터·등받이·바닥까지 굴러감 (12-04: x 1.20 -> 1.453 / y -7.85 -> -8.089 / x 1.10 -> 바닥). [이전] 판을 올림 (사용자: 시트 자체를 평평하게)
ZCUT, ZTOP = 0.565, 0.580
st = omni.usd.get_context().get_stage()
pl = st.GetPrimAtPath("/World/TestFixtures/flat_seat_driver")
if pl.IsValid():
    st.RemovePrim(pl.GetPath())
off = []
for p in st.Traverse():
    if "bolster" in p.GetName() and "/Vehicles/" in str(p.GetPath()) and p.IsActive():
        off.append(str(p.GetPath()))
for s in off:
    st.GetPrimAtPath(s).SetActive(False)
res = []
# [2026-12-05 사용자 "그냥 차 시트 다 평평하게 만들자 눈에 안띄게 기존 텍스쳐는 유지한채로"] 뒷좌석 쿠션도 평평하게.
#   뒷좌석 윗면: 인서트 3장(0.555~0.565)이 x 1.08~2.12 에만 있고, 쿠션 본체 윗면은 0.56 이하 + 바깥 모서리가 둥글게 내려감 (x 2.17 에서 0.536)
#   -> 반대편 6' 캔이 바깥으로 굴러 차 바닥에 떨어짐. 쿠션 본체 윗면 점을 인서트 윗면(0.565)과 같은 높이로. 점 위치만 바꾸고 UV·재질은 그대로 (텍스처 유지).
SEATS = (("interior__seat_driver_cushion", ZCUT, ZTOP), ("interior__seat_passenger_cushion", ZCUT, ZTOP), ("interior__rear_cushion", 0.50, 0.565))
# [이전] for name in ("interior__seat_driver_cushion", "interior__seat_passenger_cushion"):  (앞좌석만, ZCUT/ZTOP 고정)
for name, ZCUT, ZTOP in SEATS:
    prims = [p for p in st.Traverse() if p.GetName() == name]
    for p in prims:
        targets = [p] if p.IsA(UsdGeom.Mesh) else [c for c in Usd.PrimRange(p) if c.IsA(UsdGeom.Mesh)]
        for mp in targets:
            m = UsdGeom.Mesh(mp)
            pts = np.array(m.GetPointsAttr().Get(), float)
            M = np.array(UsdGeom.Xformable(mp).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)   # 행벡터 규약: w = [p,1] @ M
            W = np.c_[pts, np.ones(len(pts))] @ M
            sel = W[:, 2] > ZCUT
            z_before = (round(float(W[sel, 2].min()), 4), round(float(W[sel, 2].max()), 4)) if sel.any() else None
            W[sel, 2] = ZTOP
            L = W @ np.linalg.inv(M)
            m.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, v[:3])) for v in L]))
            res.append((str(mp.GetPath())[-40:], int(sel.sum()), len(pts), z_before))
builtins.FLAT_SEAT = res
print("@@ bolsters off", len(off), "flattened", res)
