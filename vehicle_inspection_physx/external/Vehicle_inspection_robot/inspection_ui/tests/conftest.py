import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    """서버 데이터 폴더를 임시 폴더로 바꾼다."""
    monkeypatch.setenv("INSPECTION_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def client(tmp_data):
    from app.main import create_app
    with TestClient(create_app()) as c:
        yield c


def set_stopped(stopped: bool) -> None:
    """정차 상태를 DB에 직접 기록 (로봇 이벤트 없이 테스트할 때)."""
    from contextlib import closing
    from app.db import connect
    with closing(connect()) as conn, conn:
        conn.execute("UPDATE checkpoint SET stopped = ? WHERE id = 1", (int(stopped),))


def create(client, plate="12가 3456", **kw):
    body = {"plate": plate, "vehicle_type": "세단", "color": "흰색", "driver_name": "홍길동", "affiliation": "납품",
            "identity_ok": True, "alighted_ok": True, **kw}
    r = client.post("/api/inspections", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def started(client, plate="12가 3456"):
    insp = create(client, plate)
    set_stopped(True)
    r = client.post(f"/api/inspections/{insp['id']}/start", json={})
    assert r.status_code == 200, r.text
    return insp["id"]


def raw_ev(client, iid, **e):
    return client.post("/api/events", json={"inspection_id": iid, **e})


def ev(client, iid, **e):
    r = raw_ev(client, iid, **e)
    assert r.status_code == 200, r.text
    return r.json()
