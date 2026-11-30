from app.rules import decision_rules, max_grade, zone_summary
from app.seed import ZONES


def cap(zone, ok=True, reason=None, cid=1):
    return {"id": cid, "zone": zone, "ok": ok, "reason": reason}


def all_caps(skip=()):
    return [cap(z["code"], cid=i + 1) for i, z in enumerate(ZONES) if z["code"] not in skip]


def det(did, zone, item, grade):
    return {"id": did, "zone": zone, "item": item, "grade": grade}


def mk(status, grade, captures=(), detections=(), seizures=(), action=None):
    return {"inspection": {"status": status, "grade": grade, "action": action},
            "captures": list(captures), "detections": list(detections), "seizures": list(seizures)}


def test_max_grade():
    assert max_grade([]) == "정상"
    assert max_grade(["정상", "위험"]) == "위험"


def test_zone_states():
    d = mk("완료", "위험", captures=all_caps(skip=("IN-RR",)) + [cap("IN-RR", ok=False, reason="촬영 실패")],
           detections=[det(1, "IN-RF", "위치추적기", "위험"), det(2, "IN-LF", "휴지 뭉치", "정상")])
    s = zone_summary(d)
    assert s["IN-RF"]["state"] == "danger" and s["IN-LF"]["state"] == "ok"
    assert s["IN-RR"] == {"state": "fail", "fail_reason": "촬영 실패"}
    assert zone_summary(mk("중단", "정상"))["IN-LF"]["state"] == "skip"
    assert zone_summary(mk("진행 중", None))["IN-LF"]["state"] == "pending"


def test_normal_pass_only():
    r = decision_rules(mk("완료", "정상", captures=all_caps()), confirmed=False)
    assert r["pass"]["ok"] is True
    assert r["block"] == {"ok": False, "reason": "정상 판정은 통과만 할 수 있습니다"}


def test_danger_needs_seizure_before_block():
    d = mk("완료", "위험", captures=all_caps(), detections=[det(1, "IN-RF", "위치추적기", "위험"), det(2, "IN-LR", "도청장치", "위험")],
           seizures=[{"detection_id": 1}])
    r = decision_rules(d, confirmed=True)
    assert r["pass"] == {"ok": False, "reason": "위험 판정은 차단만 할 수 있습니다"}
    assert r["block"] == {"ok": False, "reason": "위험 물품 1건을 압류 완료해야 차단할 수 있습니다"}
    assert r["unseized"] == [2]
    d["seizures"].append({"detection_id": 2})
    assert decision_rules(d, confirmed=False)["block"]["ok"] is True


def test_unverified_needs_confirm():
    d = mk("완료", "정상", captures=all_caps(skip=("IN-RR",)) + [cap("IN-RR", ok=False, reason="촬영 실패")])
    r = decision_rules(d, confirmed=False)
    assert r["pass"] == {"ok": False, "reason": "확인하지 못한 구간 1곳을 직접 확인해야 통과할 수 있습니다"}
    assert r["unverified"] == ["IN-RR"]
    assert decision_rules(d, confirmed=True)["pass"]["ok"] is True


def test_halted_normal_can_pass_or_block():
    r = decision_rules(mk("중단", "정상"), confirmed=True)
    assert r["pass"]["ok"] is True and r["block"]["ok"] is True


def test_not_finished_and_decided():
    r = decision_rules(mk("진행 중", None), confirmed=True)
    assert r["pass"] == r["block"] == {"ok": False, "reason": "검사가 끝나야 조치할 수 있습니다"}
    r = decision_rules(mk("완료", "정상", captures=all_caps(), action="통과"), confirmed=False)
    assert r["pass"] == r["block"] == {"ok": False, "reason": "조치 완료: 통과"}
