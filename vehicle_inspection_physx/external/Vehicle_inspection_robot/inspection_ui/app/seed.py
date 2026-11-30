"""기준 데이터: 실내 좌석 4곳, 물품. web/js/zones.js와 같은 값을 유지한다.

현재 Isaac Sim 에 구현된 범위: 실내 물품 회수 (Stretch 가 열린 문으로 좌석의 생수를 집어 Lynx 바구니에 넣음).
하부·외관·트렁크는 구현되지 않아 구역 목록에서 뺐다. (구역 목록을 따르는 일반 구조는 그대로)
좌·우는 차량 앞을 볼 때 기준 (좌측 = 운전석 쪽).
"""

# side: L/R (좌측/우측), offset_in/offset_out: 이전 하부 스키마 호환용 (실내에서는 순서 번호와 같음, 화면에 쓰지 않음)
ZONES: list[dict] = [
    dict(code="IN-LF", seq=1, name="운전석 (좌측 앞좌석)", side="L", offset_in=1, offset_out=1),
    dict(code="IN-LR", seq=2, name="좌측 뒷좌석", side="L", offset_in=2, offset_out=2),
    dict(code="IN-RF", seq=3, name="조수석 (우측 앞좌석)", side="R", offset_in=3, offset_out=3),
    dict(code="IN-RR", seq=4, name="우측 뒷좌석", side="R", offset_in=4, offset_out=4),
]

# 인식: Roboflow 워크플로(팀 학습 YOLO11n) = 썬연료·도검류(위험), 생수·티슈(정상). 꺼져 있으면 로컬 YOLO(생수만).
# 위치추적기·도청장치·테이프 붙은 도검류는 BRD 기준 값(현재 인식 모델 없음, 규칙 검사용).
ITEMS: list[dict] = [
    dict(name="생수", grade="정상", retrievable=True),
    dict(name="휴지 뭉치", grade="정상", retrievable=False),
    dict(name="썬연료", grade="위험", retrievable=True),
    dict(name="도검류", grade="위험", retrievable=True),
    dict(name="위치추적기", grade="위험", retrievable=True),
    dict(name="도청장치", grade="위험", retrievable=True),
    dict(name="테이프 붙은 도검류", grade="위험", retrievable=True),
]

ZONE_BY_CODE = {z["code"]: z for z in ZONES}
ITEM_BY_NAME = {i["name"]: i for i in ITEMS}


def seed(conn) -> None:
    """기준 테이블을 이 파일 값으로 맞춘다 (구역이 바뀐 예전 DB 도 그대로 쓸 수 있게)."""
    have = [tuple(r) for r in conn.execute("SELECT code, seq, name, side FROM zones ORDER BY seq").fetchall()]
    want = [(z["code"], z["seq"], z["name"], z["side"]) for z in ZONES]
    if have != want:
        used = conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0] + conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        if used:
            raise RuntimeError("data/inspection.db 가 예전 구역(하부 등)으로 만든 기록을 갖고 있습니다. "
                               "서버를 끄고 data/ 폴더를 다른 이름으로 옮긴 뒤 다시 실행하세요.")
        conn.execute("DELETE FROM zones")
        conn.executemany(
            "INSERT INTO zones (code, seq, name, side, offset_in, offset_out) VALUES (?, ?, ?, ?, ?, ?)",
            [(z["code"], z["seq"], z["name"], z["side"], z["offset_in"], z["offset_out"]) for z in ZONES],
        )
    conn.executemany(
        "INSERT OR REPLACE INTO item_catalog (name, grade, retrievable) VALUES (?, ?, ?)",
        [(i["name"], i["grade"], int(i["retrievable"])) for i in ITEMS],
    )
    conn.execute("INSERT OR IGNORE INTO checkpoint (id, stopped, at) VALUES (1, 0, NULL)")
