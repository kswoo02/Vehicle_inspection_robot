from conftest import ev, raw_ev, started


def test_vehicle_event_sets_checkpoint(client):
    with client.websocket_connect("/ws") as ui:
        assert client.post("/api/events", json={"type": "vehicle", "stopped": True}).status_code == 200
        assert ui.receive_json() == {"type": "checkpoint", "stopped": True, "at": client.get("/api/checkpoint").json()["at"]}


def test_capture_detection_danger_alert(client):
    iid = started(client)
    with client.websocket_connect("/ws") as ui, client.websocket_connect("/ws/robot") as robot:
        cap = ev(client, iid, type="capture", zone="IN-RF", ok=True, image="images/x.svg", kind="확인 촬영")
        ev(client, iid, type="detection", zone="IN-RF", item="위치추적기", confidence=0.94, box=[0.2, 0.6, 0.8, 0.8])
        msgs = [ui.receive_json() for _ in range(3)]
        assert [m["type"] for m in msgs] == ["capture", "detection", "alert"]
        assert msgs[0]["capture"]["zone_name"] == "조수석 (우측 앞좌석)" and msgs[0]["capture"]["kind"] == "확인 촬영"
        assert msgs[1]["detection"]["capture_id"] == cap["id"] and msgs[1]["detection"]["grade"] == "위험"
        alert = msgs[2]["alert"]
        assert alert["kind"] == "위험 감지" and alert["message"] == "위험: 조수석 (우측 앞좌석)(위치추적기)"
        stop = robot.receive_json()
        assert stop["cmd"] == "stop" and stop["inspection_id"] == iid
        r = client.post(f"/api/alerts/{alert['id']}/ack")
        assert r.status_code == 200 and r.json()["acked_at"]
        assert ui.receive_json() == {"type": "alert_ack", "id": alert["id"]}


def test_done_sets_max_grade(client):
    iid = started(client)
    ev(client, iid, type="capture", zone="IN-LR", ok=True, image="images/t.svg")
    ev(client, iid, type="detection", zone="IN-LR", item="생수")
    ev(client, iid, type="detection", zone="IN-LR", item="도청장치")
    ev(client, iid, type="done", status="완료")
    i = client.get(f"/api/inspections/{iid}").json()["inspection"]
    assert (i["status"], i["grade"]) == ("완료", "위험") and i["ended_at"]


def test_capture_kind_default_and_invalid(client):
    iid = started(client)
    ev(client, iid, type="capture", zone="IN-LF", ok=True)
    assert client.get(f"/api/inspections/{iid}").json()["captures"][0]["kind"] == "수색"
    r = raw_ev(client, iid, type="capture", zone="IN-LF", ok=True, kind="셀카")
    assert r.status_code == 422 and r.json()["detail"] == "촬영 종류는 수색 또는 확인 촬영이어야 합니다"


def test_retrieval_by_zone_item_and_reason_check(client):
    iid = started(client)
    ev(client, iid, type="capture", zone="IN-LR", ok=True)
    d = ev(client, iid, type="detection", zone="IN-LR", item="도청장치")
    r = ev(client, iid, type="retrieval", zone="IN-LR", item="도청장치", ok=False, reason="도달 불가")
    got = client.get(f"/api/inspections/{iid}").json()["retrievals"][0]
    assert got["id"] == r["id"] and got["detection_id"] == d["id"] and got["ok"] is False and got["reason"] == "도달 불가"
    assert raw_ev(client, iid, type="retrieval", zone="IN-LR", item="도청장치", ok=False, reason="몰라").status_code == 422


def test_event_after_done_or_unknown(client):
    iid = started(client)
    ev(client, iid, type="done", status="중단", reason="차량 움직임 감지")
    r = raw_ev(client, iid, type="capture", zone="IN-RR", ok=True)
    assert r.status_code == 409 and r.json()["detail"] == "진행 중인 검문이 아닙니다"
    r = raw_ev(client, 9999, type="capture", zone="IN-RR", ok=True)
    assert r.status_code == 404


def test_event_validation(client):
    iid = started(client)
    r = raw_ev(client, iid, type="capture", zone="X-1", ok=True)
    assert r.status_code == 422 and r.json()["detail"] == "알 수 없는 구역: X-1"
    assert raw_ev(client, iid, type="detection", zone="IN-LF", item="생수", box=[0.1, 0.2]).status_code == 422
    assert raw_ev(client, iid, type="state", robot="robot9", state="대기").status_code == 422
    assert raw_ev(client, iid, type="teleport").status_code == 422


def test_image_upload_and_traversal(client, tmp_data):
    iid = started(client)
    r = client.post("/api/images", params={"inspection_id": iid, "zone": "IN-LR", "ext": "svg"}, content=b"<svg/>")
    assert r.status_code == 200
    path = r.json()["path"]
    assert path.startswith("images/INS-") and path.endswith("/IN-LR_1.svg")
    assert (tmp_data / path).read_bytes() == b"<svg/>"
    assert client.get("/" + path).status_code == 200
    r2 = client.post("/api/images", params={"inspection_id": iid, "zone": "IN-LR", "ext": "svg"}, content=b"<svg/>")
    assert r2.json()["path"].endswith("/IN-LR_2.svg")
    for bad in [{"zone": "../../etc"}, {"ext": "exe"}, {"ext": "svg/../../x"}]:
        params = {"inspection_id": iid, "zone": "IN-LR", "ext": "svg", **bad}
        assert client.post("/api/images", params=params, content=b"x").status_code == 422
    assert not any(p.suffix == ".exe" for p in tmp_data.rglob("*"))


def test_pose_broadcast_always_logged_throttled(client):
    iid = started(client)
    with client.websocket_connect("/ws") as ui:
        for i in range(10):
            ev(client, iid, type="pose", robot="robot1", x=i * 0.1, y=0.0, yaw=0.0)
        assert all(ui.receive_json()["type"] == "pose" for _ in range(10))
    logs = client.get(f"/api/inspections/{iid}").json()["robot_logs"]
    assert 1 <= sum(1 for l in logs if l["event"] == "pose") <= 2


def test_state_logged_with_zone_name(client):
    iid = started(client)
    with client.websocket_connect("/ws") as ui:
        ev(client, iid, type="state", robot="robot1", state="실내 탐색", zone="IN-LF", event="손목 카메라 탐색")
        m = ui.receive_json()
    assert m["type"] == "state" and m["zone_name"] == "운전석 (좌측 앞좌석)" and m["inspection_id"] == iid
    log = client.get(f"/api/inspections/{iid}").json()["robot_logs"][-1]
    assert (log["robot"], log["state"], log["event"]) == ("robot1", "실내 탐색", "손목 카메라 탐색")
