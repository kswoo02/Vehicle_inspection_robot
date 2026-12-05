# [2026-12-05 사용자 "반대편 앞 문은 불가능한 자리 같으니까 스킵하자"] 돌고 있는 통합 시험에서 B 앞문 항목을 뺌 (같은 리스트 객체에서 제거 -> 아직 안 간 항목이면 건너뜀)
import builtins
L = builtins.SG_DOORS
idx = [i for i, d in enumerate(L) if d.get("side") == "B" and d["name"] == "front"]
for i in reversed(idx):
    L.pop(i)
print("@@ removed", idx, "left", [(d.get("side", "A"), d["name"], len(d["cases"])) for d in L], "phase", builtins.SG.get("phase"))
