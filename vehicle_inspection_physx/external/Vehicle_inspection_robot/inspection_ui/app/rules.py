"""업무 규칙 순수 함수. web/js/zones.js의 zoneSummary·rules와 같은 결과·문구를 낸다."""
from typing import Iterable

from app.seed import ZONES

GRADE_RANK = {"정상": 0, "위험": 1}
FINISHED = ("완료", "중단")


def max_grade(grades: Iterable[str]) -> str:
    """여러 등급 중 가장 높은 등급(BR-15). 없으면 정상."""
    best = "정상"
    for g in grades:
        if GRADE_RANK[g] > GRADE_RANK[best]:
            best = g
    return best


def zone_summary(detail: dict) -> dict:
    """구역 코드 → {state, fail_reason}. 촬영 실패 구역은 절대 ok가 되지 않는다(BR-14)."""
    status = detail["inspection"]["status"]
    out = {}
    for z in ZONES:
        caps = [c for c in detail["captures"] if c["zone"] == z["code"]]
        ok_caps = [c for c in caps if c["ok"]]
        if ok_caps:
            g = max_grade(d["grade"] for d in detail["detections"] if d["zone"] == z["code"])
            state = "danger" if g == "위험" else "ok"
        elif caps:
            state = "fail"
        else:
            state = "skip" if status in FINISHED else "pending"
        out[z["code"]] = {"state": state, "fail_reason": caps[-1]["reason"] if state == "fail" else None}
    return out


def decision_rules(detail: dict, confirmed: bool) -> dict:
    """통과·차단 가능 여부와 막힌 이유. 위험은 모든 위험 물품 압류 완료 후 차단(BRD v3.4 5.5)."""
    insp = detail["inspection"]
    zs = zone_summary(detail)
    unverified = [code for code, s in zs.items() if s["state"] in ("fail", "skip")]
    seized = {s["detection_id"] for s in detail["seizures"]}
    unseized = [d["id"] for d in detail["detections"] if d["grade"] == "위험" and d["id"] not in seized]
    r = {"unverified": unverified, "unseized": unseized,
         "pass": {"ok": False, "reason": ""}, "block": {"ok": False, "reason": ""}}

    if insp.get("action"):
        r["pass"]["reason"] = r["block"]["reason"] = f"조치 완료: {insp['action']}"
        return r
    if insp["status"] not in FINISHED:
        r["pass"]["reason"] = r["block"]["reason"] = "검사가 끝나야 조치할 수 있습니다"
        return r

    if insp["grade"] == "위험":
        r["pass"]["reason"] = "위험 판정은 차단만 할 수 있습니다"
    elif unverified and not confirmed:
        r["pass"]["reason"] = f"확인하지 못한 구간 {len(unverified)}곳을 직접 확인해야 통과할 수 있습니다"
    else:
        r["pass"]["ok"] = True

    if unseized:
        r["block"]["reason"] = f"위험 물품 {len(unseized)}건을 압류 완료해야 차단할 수 있습니다"
    elif insp["grade"] == "위험" or insp["status"] == "중단":
        r["block"]["ok"] = True
    else:
        r["block"]["reason"] = "정상 판정은 통과만 할 수 있습니다"
    return r
