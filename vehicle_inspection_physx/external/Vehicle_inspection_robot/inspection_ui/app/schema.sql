-- 차량 검문 DB 스키마 (SQLite). 시각은 'YYYY-MM-DD HH:MM:SS' 로컬 시각 문자열.

-- 검사 구역 (현재: 실내 좌석 4곳 IN-LF/LR/RF/RR. offset_in/out 은 예전 하부 스키마 호환용)
CREATE TABLE IF NOT EXISTS zones (
    code       TEXT PRIMARY KEY,         -- IN-LF ...
    seq        INTEGER NOT NULL UNIQUE,  -- 검사 순서
    name       TEXT NOT NULL,
    side       TEXT NOT NULL,            -- L/R (좌측/우측)
    offset_in  INTEGER NOT NULL,
    offset_out INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS item_catalog (
    name        TEXT PRIMARY KEY,
    grade       TEXT NOT NULL CHECK (grade IN ('정상', '위험')),
    retrievable INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS vehicles (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    plate         TEXT NOT NULL UNIQUE,
    plate_norm    TEXT NOT NULL UNIQUE,  -- 공백 제거한 차량번호
    vehicle_type  TEXT,
    color         TEXT,
    first_seen    TEXT,
    last_seen     TEXT,
    danger_count  INTEGER NOT NULL DEFAULT 0   -- 위험 판정 누적 (BR-18)
);

CREATE TABLE IF NOT EXISTS inspections (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_no        TEXT NOT NULL UNIQUE,    -- INS-YYYYMMDD-0001
    vehicle_id           INTEGER NOT NULL REFERENCES vehicles(id),
    driver_name          TEXT,
    affiliation          TEXT,
    identity_ok          INTEGER NOT NULL DEFAULT 0,
    alighted_ok          INTEGER NOT NULL DEFAULT 0,
    vehicle_stopped      INTEGER NOT NULL DEFAULT 0,
    precise_mode         INTEGER NOT NULL DEFAULT 0,
    status               TEXT NOT NULL DEFAULT '준비' CHECK (status IN ('준비', '진행 중', '완료', '중단')),
    grade                TEXT CHECK (grade IN ('정상', '위험')),
    action               TEXT CHECK (action IN ('통과', '차단')),
    abort_reason         TEXT,
    unverified_confirmed INTEGER NOT NULL DEFAULT 0,
    plate_image          TEXT,
    exterior_image       TEXT,
    created_at           TEXT NOT NULL,
    started_at           TEXT,
    ended_at             TEXT,
    decided_at           TEXT
);
CREATE INDEX IF NOT EXISTS idx_inspections_vehicle ON inspections(vehicle_id);
CREATE INDEX IF NOT EXISTS idx_inspections_status ON inspections(status);

CREATE TABLE IF NOT EXISTS inspection_playback (
    inspection_id INTEGER PRIMARY KEY REFERENCES inspections(id) ON DELETE CASCADE,
    paused        INTEGER NOT NULL CHECK (paused IN (0, 1)),
    confirmed     INTEGER NOT NULL DEFAULT 0 CHECK (confirmed IN (0, 1)),
    revision      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS captures (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL REFERENCES inspections(id),
    zone          TEXT NOT NULL REFERENCES zones(code),
    kind          TEXT NOT NULL DEFAULT '수색' CHECK (kind IN ('수색', '확인 촬영')),
    image         TEXT,                  -- data/ 기준 상대 경로
    ok            INTEGER NOT NULL,
    reason        TEXT,
    retries       INTEGER NOT NULL DEFAULT 0,
    at            TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_captures_insp ON captures(inspection_id);

CREATE TABLE IF NOT EXISTS detections (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL REFERENCES inspections(id),
    capture_id    INTEGER REFERENCES captures(id),
    zone          TEXT NOT NULL REFERENCES zones(code),
    item          TEXT NOT NULL,
    grade         TEXT NOT NULL CHECK (grade IN ('정상', '위험')),
    confidence    REAL,
    box           TEXT,                  -- JSON [x1, y1, x2, y2] 0~1 정규화
    pos           TEXT,                  -- JSON [x, y, z] 3D 위치
    at            TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detections_insp ON detections(inspection_id);

CREATE TABLE IF NOT EXISTS retrievals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL REFERENCES inspections(id),
    detection_id  INTEGER REFERENCES detections(id),
    ok            INTEGER NOT NULL,
    reason        TEXT CHECK (reason IS NULL OR reason IN ('기준 초과', '도달 불가', '파지 실패', '낙하')),
    at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS seizures (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL REFERENCES inspections(id),
    retrieval_id  INTEGER REFERENCES retrievals(id),   -- 근무자 직접 압류면 NULL
    detection_id  INTEGER NOT NULL UNIQUE REFERENCES detections(id),
    item          TEXT NOT NULL,
    method        TEXT NOT NULL CHECK (method IN ('로봇 회수', '근무자 직접')),
    at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER REFERENCES inspections(id),
    kind          TEXT NOT NULL CHECK (kind IN ('위험 감지', '차량 움직임', '사람 접근', '로봇 간 거리', '차체 접촉', '통신 두절')),
    zone          TEXT,
    message       TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    acked_at      TEXT
);

CREATE TABLE IF NOT EXISTS robot_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER REFERENCES inspections(id),
    robot         TEXT NOT NULL CHECK (robot IN ('robot1', 'robot2')),
    at            TEXT NOT NULL,
    x             REAL,
    y             REAL,
    yaw           REAL,
    state         TEXT,
    event         TEXT,
    zone          TEXT
);
CREATE INDEX IF NOT EXISTS idx_robot_logs_insp ON robot_logs(inspection_id);

-- 검문소 정차 상태 (1행)
CREATE TABLE IF NOT EXISTS checkpoint (
    id      INTEGER PRIMARY KEY CHECK (id = 1),
    stopped INTEGER NOT NULL DEFAULT 0,
    at      TEXT
);
