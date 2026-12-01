import re

from app.db import ROOT, connect, init_db, norm_plate
from app import service
from app.seed import ITEMS, ZONES


def zones_from_js():
    """web/js/zones.js의 구간 코드 순서를 읽는다."""
    src = (ROOT / "web" / "js" / "zones.js").read_text(encoding="utf-8")
    return re.findall(r"code: '(IN-[LR][FR])'", src)


def test_init_creates_dirs_and_seed(tmp_data):
    init_db()
    assert (tmp_data / "inspection.db").exists() and (tmp_data / "images").is_dir()
    with connect() as c:
        rows = c.execute("SELECT code, side, offset_in, offset_out FROM zones ORDER BY seq").fetchall()
        assert [tuple(r) for r in rows] == [("IN-LF", "L", 1, 1), ("IN-LR", "L", 2, 2), ("IN-RF", "R", 3, 3), ("IN-RR", "R", 4, 4)]
        grades = dict(c.execute("SELECT name, grade FROM item_catalog").fetchall())
        assert grades == {"휴지 뭉치": "정상", "생수": "정상", "썬연료": "위험", "도검류": "위험",
                          "위치추적기": "위험", "도청장치": "위험", "테이프 붙은 도검류": "위험"}


def test_no_caution_grade(tmp_data):
    init_db()
    with connect() as c:
        sql = c.execute("SELECT sql FROM sqlite_master WHERE name='inspections'").fetchone()[0]
        assert "주의" not in sql and "caution_count" not in c.execute("SELECT sql FROM sqlite_master WHERE name='vehicles'").fetchone()[0]


def test_init_twice_no_duplicate(tmp_data):
    init_db()
    init_db()
    with connect() as c:
        assert c.execute("SELECT COUNT(*) FROM zones").fetchone()[0] == 4


def test_seed_matches_web_zones_js():
    assert [z["code"] for z in ZONES] == zones_from_js() == ["IN-LF", "IN-LR", "IN-RF", "IN-RR"]
    assert all(i["grade"] in ("정상", "위험") for i in ITEMS)


def test_norm_plate():
    assert norm_plate(" 12가 3456 ") == norm_plate("12가3456") == "12가3456"


def test_old_underbody_db_is_replaced_when_empty(tmp_data):
    """예전 하부 구역으로 만든 빈 DB 는 실내 구역으로 바뀐다. 기록이 있으면 data/ 를 옮기라고 알린다."""
    import sqlite3
    import pytest
    init_db()
    with connect() as c:
        c.execute("DELETE FROM zones")
        c.execute("INSERT INTO zones (code, seq, name, side, offset_in, offset_out) VALUES ('UB-12', 1, '하부 1→2 우측면', 'R', 1, 2)")
    init_db()
    with connect() as c:
        assert [r[0] for r in c.execute("SELECT code FROM zones ORDER BY seq")] == ["IN-LF", "IN-LR", "IN-RF", "IN-RR"]
        c.execute("DELETE FROM zones")
        c.execute("INSERT INTO zones (code, seq, name, side, offset_in, offset_out) VALUES ('UB-12', 1, 'x', 'R', 1, 2)")
        c.execute("INSERT INTO vehicles (plate, plate_norm) VALUES ('1', '1')")
        c.execute("INSERT INTO inspections (inspection_no, vehicle_id, created_at) VALUES ('INS-1', 1, 'now')")
        c.execute("INSERT INTO captures (inspection_id, zone, ok, at) VALUES (1, 'UB-12', 1, 'now')")
    with pytest.raises(RuntimeError, match="data/"):
        init_db()


def test_playback_retries_and_rejects_stale_confirmation(tmp_data):
    init_db()
    with connect() as conn:
        service.handle_event(conn, {"type": "vehicle", "stopped": True})
        inspection = service.create_inspection(conn, {"plate": "12가 3456", "identity_ok": True, "alighted_ok": True})
        iid = inspection["id"]
        service.start(conn, iid, {})
        paused = service.request_playback(conn, iid, True)
        assert paused == {"paused": True, "confirmed": False, "revision": 1}
        assert service.request_playback(conn, iid, True) == paused
        assert service.pending_playback_commands(conn) == [{"cmd": "pause", "inspection_id": iid, "revision": 1}]
        resumed = service.request_playback(conn, iid, False)
        assert resumed == {"paused": False, "confirmed": False, "revision": 2}
        _, messages, _ = service.handle_event(conn, {
            "type": "playback", "inspection_id": iid, "paused": True, "revision": 1,
        })
        assert messages == [] and service.get_playback(conn, iid) == resumed
        service.handle_event(conn, {"type": "playback", "inspection_id": iid, "paused": False, "revision": 2})
        assert service.pending_playback_commands(conn) == []
    init_db()
    with connect() as conn:
        detail = service.detail(conn, iid)
        assert detail["playback"] == {**resumed, "confirmed": True}
        assert detail["inspection"]["status"] == "진행 중"
