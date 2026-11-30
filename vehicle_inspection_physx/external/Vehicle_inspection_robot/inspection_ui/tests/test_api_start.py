from conftest import create, set_stopped, started


def test_create_and_start_rules(client):
    r = client.post("/api/inspections", json={"plate": "12가 3456", "vehicle_type": "세단", "color": "흰색",
                                               "identity_ok": True, "alighted_ok": False})
    body = r.json()
    assert r.status_code == 200 and body["inspection_no"].startswith("INS-") and body["status"] == "준비"
    iid = body["id"]
    r = client.post(f"/api/inspections/{iid}/start", json={})
    assert r.status_code == 409
    assert r.json()["detail"] == "검사를 시작할 수 없습니다. 미완료: 하차 확인, 차량 정차"
    set_stopped(True)
    r = client.post(f"/api/inspections/{iid}/start", json={"alighted_ok": True})
    assert r.status_code == 200 and r.json()["status"] == "진행 중"
    r = client.post(f"/api/inspections/{iid}/start", json={})   # 두 번 누르기
    assert r.status_code == 409 and r.json()["detail"] == "이미 시작했거나 끝난 검문입니다"


def test_start_sends_robot_command(client):
    with client.websocket_connect("/ws/robot") as robot, client.websocket_connect("/ws") as ui:
        iid = started(client)
        cmd = robot.receive_json()
        assert cmd["cmd"] == "start" and cmd["inspection_id"] == iid and cmd["precise_mode"] is False
        assert ui.receive_json()["type"] == "inspection"


def test_plate_spacing_same_vehicle(client):
    a = create(client, "12가 3456")
    b = create(client, "12가3456")
    assert a["vehicle_id"] == b["vehicle_id"]
    assert len(client.get("/api/inspections", params={"plate": "3456"}).json()) == 2
    assert len(client.get("/api/inspections", params={"plate": "12가 34"}).json()) == 2


def test_history_empty_for_new_vehicle(client):
    h = client.get("/api/vehicles/99가 9999/history").json()
    assert h == {"plate": "99가 9999", "vehicle": None, "history": [], "precise_mode": False}


def test_validation_error_korean(client):
    r = client.post("/api/inspections", json={"vehicle_type": "세단"})
    assert r.status_code == 422 and r.json()["detail"] == "요청 값이 올바르지 않습니다: plate"
    r = client.post("/api/inspections", json={"plate": "  "})
    assert r.status_code == 422 and r.json()["detail"] == "차량번호를 입력하세요"


def test_static_and_404(client):
    assert "검문 시작" in client.get("/").text
    assert client.get("/records.html").status_code == 200
    r = client.get("/api/inspections/999")
    assert r.status_code == 404 and r.json()["detail"] == "검문을 찾을 수 없습니다"


def test_inspection_no_sequence(client):
    a, b = create(client, "1가1111"), create(client, "2가2222")
    assert a["inspection_no"][:12] == b["inspection_no"][:12]
    assert int(b["inspection_no"][-4:]) == int(a["inspection_no"][-4:]) + 1


def test_detail_and_list_shape(client):
    iid = started(client)
    d = client.get(f"/api/inspections/{iid}").json()
    assert set(d) == {"inspection", "vehicle", "captures", "detections", "retrievals", "seizures", "alerts", "robot_logs"}
    assert d["inspection"]["plate"] == "12가 3456" and d["inspection"]["vehicle_type"] == "세단"
    row = client.get("/api/inspections").json()[0]
    assert set(row) >= {"id", "inspection_no", "created_at", "started_at", "ended_at", "plate", "vehicle_type",
                        "grade", "action", "status", "duration_s"}
    assert client.get("/api/checkpoint").json()["stopped"] is True
