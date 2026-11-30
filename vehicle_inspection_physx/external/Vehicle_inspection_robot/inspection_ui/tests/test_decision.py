from conftest import create, ev, set_stopped, started
from app.seed import ZONES


def finished_with(client, items=None, retrieved=True, plate="12가 3456", status="완료", fail_zones=()):
    """모든 구간 수색 + 물품 감지(+위험 물품 회수) 후 done. (검문 id, 위험 감지 id 목록)."""
    iid = started(client, plate)
    danger = []
    for z in ZONES:
        code = z["code"]
        ev(client, iid, type="capture", zone=code, ok=code not in fail_zones, reason="촬영 실패" if code in fail_zones else None)
        for item in (items or {}).get(code, []):
            d = ev(client, iid, type="detection", zone=code, item=item)
            if item in ("위치추적기", "도청장치", "테이프 붙은 도검류"):
                danger.append(d["id"])
    for did in danger:
        ev(client, iid, type="retrieval", detection_id=did, ok=retrieved, reason=None if retrieved else "도달 불가")
    ev(client, iid, type="done", status=status, reason="차량 움직임 감지" if status == "중단" else None)
    return iid, danger


def seize(client, iid, did):
    return client.post(f"/api/inspections/{iid}/seize", json={"detection_id": did})


def decide(client, iid, action, confirmed=False):
    return client.post(f"/api/inspections/{iid}/decision", json={"action": action, "unverified_confirmed": confirmed})


def test_danger_flow_seize_then_block(client):
    iid, dets = finished_with(client, {"IN-RF": ["위치추적기"], "IN-LR": ["도청장치"]})
    r = decide(client, iid, "통과", confirmed=True)
    assert r.status_code == 409 and r.json()["detail"] == "위험 판정은 차단만 할 수 있습니다"
    assert decide(client, iid, "차단").json()["detail"] == "위험 물품 2건을 압류 완료해야 차단할 수 있습니다"
    assert seize(client, iid, dets[0]).status_code == 200
    assert decide(client, iid, "차단").json()["detail"] == "위험 물품 1건을 압류 완료해야 차단할 수 있습니다"
    seize(client, iid, dets[1])
    with client.websocket_connect("/ws") as ui:
        r = decide(client, iid, "차단")
        msgs = [ui.receive_json() for _ in range(2)]
    assert r.status_code == 200 and r.json()["inspection"]["action"] == "차단"
    assert r.json()["vehicle"]["danger_count"] == 1
    assert {m["type"] for m in msgs} == {"checkpoint", "decided"}
    assert decide(client, iid, "차단").status_code == 409
    assert client.get("/api/checkpoint").json()["stopped"] is False
    assert seize(client, iid, dets[0]).json()["detail"] == "이미 조치가 끝난 검문입니다"


def test_double_seize(client):
    iid, dets = finished_with(client, {"IN-RF": ["위치추적기"]})
    assert seize(client, iid, dets[0]).status_code == 200
    r = seize(client, iid, dets[0])
    assert r.status_code == 409 and r.json()["detail"] == "이미 압류한 물품입니다"
    assert len(client.get(f"/api/inspections/{iid}").json()["seizures"]) == 1


def test_seize_method_and_normal_item(client):
    iid, dets = finished_with(client, {"IN-RF": ["위치추적기", "생수"]})
    s = seize(client, iid, dets[0]).json()["seizures"][0]
    assert s["method"] == "로봇 회수" and s["retrieval_id"] is not None and s["item"] == "위치추적기"
    normal = [d for d in client.get(f"/api/inspections/{iid}").json()["detections"] if d["item"] == "생수"][0]
    assert seize(client, iid, normal["id"]).json()["detail"] == "위험 물품만 압류 처리합니다"


def test_failed_retrieval_direct_seize(client):
    iid, dets = finished_with(client, {"IN-LR": ["도청장치"]}, retrieved=False)
    s = seize(client, iid, dets[0]).json()["seizures"][0]
    assert s["method"] == "근무자 직접" and s["retrieval_id"] is None


def test_seize_before_done(client):
    iid = started(client)
    ev(client, iid, type="capture", zone="IN-LF", ok=True)
    d = ev(client, iid, type="detection", zone="IN-LF", item="위치추적기")
    assert seize(client, iid, d["id"]).json()["detail"] == "검사가 끝난 뒤 압류할 수 있습니다"


def test_normal_only_pass(client):
    iid, _ = finished_with(client, {"IN-LF": ["휴지 뭉치"]})
    r = decide(client, iid, "차단")
    assert r.status_code == 409 and r.json()["detail"] == "정상 판정은 통과만 할 수 있습니다"
    r = decide(client, iid, "통과")
    assert r.json()["inspection"]["action"] == "통과" and r.json()["vehicle"]["danger_count"] == 0


def test_gap_fail_needs_confirm(client):
    iid, _ = finished_with(client, fail_zones=("IN-RR",))
    assert decide(client, iid, "통과").json()["detail"] == "확인하지 못한 구간 1곳을 직접 확인해야 통과할 수 있습니다"
    r = decide(client, iid, "통과", confirmed=True)
    assert r.status_code == 200 and r.json()["inspection"]["unverified_confirmed"] is True


def test_bad_action(client):
    iid, _ = finished_with(client)
    r = decide(client, iid, "보류")
    assert r.status_code == 422 and r.json()["detail"] == "조치는 통과 또는 차단입니다"


def test_history_after_danger(client):
    iid, dets = finished_with(client, {"IN-RF": ["위치추적기"]}, plate="34나 5678")
    seize(client, iid, dets[0])
    decide(client, iid, "차단")
    h = client.get("/api/vehicles/34나5678/history").json()
    assert h["precise_mode"] is True and len(h["history"]) == 1
    assert h["history"][0]["items"] == ["위치추적기"] and h["history"][0]["zones"] == ["IN-RF"]
    nxt = create(client, "34나 5678")
    assert nxt["precise_mode"] is True
    set_stopped(True)
    with client.websocket_connect("/ws/robot") as robot:
        client.post(f"/api/inspections/{nxt['id']}/start", json={})
        assert robot.receive_json()["focus_zones"] == ["IN-RF"]
