"""업무 로직. 모든 함수는 sqlite3 연결을 첫 인자로 받고, 실패 시 ApiError를 던진다.
응답 모양은 web/js/api.js 가 그대로 쓴다. 로봇 이벤트는 Isaac Sim 브리지(~/door_opening/ui/isaac_ui_bridge.py)가 보낸다."""
import json
import sqlite3
import time
from datetime import datetime

from app.db import images_dir, norm_plate, now
from app.rules import decision_rules, max_grade
from app.seed import ITEM_BY_NAME, ZONE_BY_CODE


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


BOOL_FIELDS = ("identity_ok", "alighted_ok", "vehicle_stopped", "precise_mode", "unverified_confirmed", "ok")


def to_dict(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for k in BOOL_FIELDS:
        if k in d and d[k] is not None:
            d[k] = bool(d[k])
    return d


def zone_name(code: str | None) -> str:
    return ZONE_BY_CODE[code]["name"] if code in ZONE_BY_CODE else (code or "")


def get_inspection(conn, iid: int) -> dict:
    row = conn.execute("SELECT * FROM inspections WHERE id = ?", (iid,)).fetchone()
    if row is None:
        raise ApiError(404, "검문을 찾을 수 없습니다")
    return to_dict(row)


def get_vehicle(conn, vid: int) -> dict:
    return to_dict(conn.execute("SELECT * FROM vehicles WHERE id = ?", (vid,)).fetchone())


def find_vehicle(conn, plate: str) -> dict | None:
    return to_dict(conn.execute("SELECT * FROM vehicles WHERE plate_norm = ?", (norm_plate(plate),)).fetchone())


def with_vehicle(conn, insp: dict) -> dict:
    v = get_vehicle(conn, insp["vehicle_id"])
    return {**insp, "plate": v["plate"], "vehicle_type": v["vehicle_type"], "color": v["color"]}


# ---------- 조회 ----------
def history(conn, plate: str) -> dict:
    """이전 위험 이력(조치 완료 건). 있으면 정밀 검사 모드(BR-20)."""
    v = find_vehicle(conn, plate)
    hist = []
    if v:
        rows = conn.execute(
            "SELECT * FROM inspections WHERE vehicle_id = ? AND grade = '위험' AND action IS NOT NULL ORDER BY id DESC",
            (v["id"],),
        ).fetchall()
        for i in rows:
            dets = conn.execute(
                "SELECT item, zone FROM detections WHERE inspection_id = ? AND grade != '정상' ORDER BY id", (i["id"],)
            ).fetchall()
            hist.append({
                "id": i["id"], "inspection_no": i["inspection_no"], "date": i["started_at"] or i["created_at"],
                "grade": i["grade"], "action": i["action"],
                "items": [d["item"] for d in dets], "zones": list(dict.fromkeys(d["zone"] for d in dets)),
            })
    return {"plate": plate, "vehicle": v, "history": hist, "precise_mode": bool(hist)}


def get_checkpoint(conn) -> dict:
    r = conn.execute("SELECT stopped, at FROM checkpoint WHERE id = 1").fetchone()
    return {"stopped": bool(r["stopped"]), "at": r["at"]}


def detail(conn, iid: int) -> dict:
    insp = get_inspection(conn, iid)

    def rows(sql: str) -> list[dict]:
        return [to_dict(r) for r in conn.execute(sql, (iid,)).fetchall()]

    captures = rows("SELECT * FROM captures WHERE inspection_id = ? ORDER BY id")
    for c in captures:
        c["zone_name"] = zone_name(c["zone"])
    detections = rows("SELECT * FROM detections WHERE inspection_id = ? ORDER BY id")
    for d in detections:
        d["zone_name"] = zone_name(d["zone"])
        d["box"] = json.loads(d["box"]) if d["box"] else None
        d["pos"] = json.loads(d["pos"]) if d["pos"] else None
    alerts = rows("SELECT * FROM alerts WHERE inspection_id = ? ORDER BY id")
    for a in alerts:
        a["zone_name"] = zone_name(a["zone"]) if a["zone"] else ""
    return {
        "inspection": with_vehicle(conn, insp),
        "playback": get_playback(conn, iid),
        "vehicle": get_vehicle(conn, insp["vehicle_id"]),
        "captures": captures,
        "detections": detections,
        "retrievals": rows("SELECT * FROM retrievals WHERE inspection_id = ? ORDER BY id"),
        "seizures": rows("SELECT * FROM seizures WHERE inspection_id = ? ORDER BY id"),
        "alerts": alerts,
        "robot_logs": rows("SELECT * FROM robot_logs WHERE inspection_id = ? ORDER BY id"),
    }


def _seconds(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    f = "%Y-%m-%d %H:%M:%S"
    return (datetime.strptime(b, f) - datetime.strptime(a, f)).total_seconds()


def list_inspections(conn, plate: str = "", grade: str = "", date_from: str = "", date_to: str = "") -> list[dict]:
    sql = ("SELECT i.*, v.plate, v.vehicle_type FROM inspections i JOIN vehicles v ON v.id = i.vehicle_id WHERE 1=1")
    args: list = []
    if plate:
        sql += " AND v.plate_norm LIKE ?"
        args.append(f"%{norm_plate(plate)}%")
    if grade:
        sql += " AND i.grade = ?"
        args.append(grade)
    if date_from:
        sql += " AND substr(i.created_at, 1, 10) >= ?"
        args.append(date_from)
    if date_to:
        sql += " AND substr(i.created_at, 1, 10) <= ?"
        args.append(date_to)
    sql += " ORDER BY i.id DESC"
    out = []
    for r in conn.execute(sql, args).fetchall():
        out.append({
            "id": r["id"], "inspection_no": r["inspection_no"], "created_at": r["created_at"],
            "started_at": r["started_at"], "ended_at": r["ended_at"], "plate": r["plate"],
            "vehicle_type": r["vehicle_type"], "grade": r["grade"], "action": r["action"], "status": r["status"],
            "duration_s": _seconds(r["started_at"], r["ended_at"]),
        })
    return out


# ---------- 검문 생성·시작 ----------
def create_inspection(conn, body: dict) -> dict:
    plate = (body.get("plate") or "").strip()
    if not norm_plate(plate):
        raise ApiError(422, "차량번호를 입력하세요")
    v = find_vehicle(conn, plate)
    vtype, color = body.get("vehicle_type") or "세단", body.get("color") or ""
    if v is None:
        cur = conn.execute(
            "INSERT INTO vehicles (plate, plate_norm, vehicle_type, color) VALUES (?, ?, ?, ?)",
            (plate, norm_plate(plate), vtype, color),
        )
        vid = cur.lastrowid
    else:
        vid = v["id"]
        conn.execute("UPDATE vehicles SET vehicle_type = ?, color = COALESCE(NULLIF(?, ''), color) WHERE id = ?",
                     (vtype, color, vid))
    h = history(conn, plate)
    t = now()
    ymd = t[:10].replace("-", "")
    last = conn.execute(
        "SELECT MAX(CAST(substr(inspection_no, 14) AS INTEGER)) FROM inspections WHERE inspection_no LIKE ?",
        (f"INS-{ymd}-%",),
    ).fetchone()[0]
    no = f"INS-{ymd}-{(last or 0) + 1:04d}"
    cur = conn.execute(
        """INSERT INTO inspections (inspection_no, vehicle_id, driver_name, affiliation, identity_ok, alighted_ok,
               vehicle_stopped, precise_mode, status, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, '준비', ?)""",
        (no, vid, body.get("driver_name") or "", body.get("affiliation") or "", int(bool(body.get("identity_ok"))),
         int(bool(body.get("alighted_ok"))), int(get_checkpoint(conn)["stopped"]), int(h["precise_mode"]), t),
    )
    insp = with_vehicle(conn, get_inspection(conn, cur.lastrowid))
    return {**insp, "history": h["history"]}


def start(conn, iid: int, body: dict) -> tuple[dict, dict]:
    """규칙 확인 후 시작(BR-01, 19, 23). (검문, 로봇 명령) 반환."""
    insp = get_inspection(conn, iid)
    if insp["status"] != "준비":
        raise ApiError(409, "이미 시작했거나 끝난 검문입니다")
    identity = insp["identity_ok"] if body.get("identity_ok") is None else bool(body["identity_ok"])
    alighted = insp["alighted_ok"] if body.get("alighted_ok") is None else bool(body["alighted_ok"])
    stopped = get_checkpoint(conn)["stopped"]
    conn.execute("UPDATE inspections SET identity_ok = ?, alighted_ok = ?, vehicle_stopped = ? WHERE id = ?",
                 (int(identity), int(alighted), int(stopped), iid))
    missing = [name for name, ok in (("신원 확인", identity), ("하차 확인", alighted), ("차량 정차", stopped)) if not ok]
    if missing:
        raise ApiError(409, f"검사를 시작할 수 없습니다. 미완료: {', '.join(missing)}")
    t = now()
    conn.execute("UPDATE inspections SET status = '진행 중', started_at = ? WHERE id = ?", (t, iid))
    conn.execute("UPDATE vehicles SET first_seen = COALESCE(first_seen, ?), last_seen = ? WHERE id = ?",
                 (t, t, insp["vehicle_id"]))
    insp = with_vehicle(conn, get_inspection(conn, iid))
    focus = list(dict.fromkeys(z for h in history(conn, insp["plate"])["history"] for z in h["zones"])) if insp["precise_mode"] else []
    cmd = {"cmd": "start", "inspection_id": iid, "precise_mode": insp["precise_mode"], "focus_zones": focus,
           "vehicle_type": insp["vehicle_type"]}
    return insp, cmd


# ---------- 로봇 이벤트 ----------
EVENT_TYPES = ("vehicle", "state", "pose", "capture", "detection", "retrieval", "alert", "done", "playback")
ROBOTS = ("robot1", "robot2")
GRADES = ("정상", "위험")
CAPTURE_KINDS = ("수색", "확인 촬영")
RETRIEVAL_REASONS = ("기준 초과", "도달 불가", "파지 실패", "낙하")
ALERT_KINDS = ("위험 감지", "차량 움직임", "사람 접근", "로봇 간 거리", "차체 접촉", "통신 두절")
IMAGE_EXTS = ("svg", "png", "jpg", "jpeg")
POSE_LOG_SECONDS = 1.0
_last_pose_log: dict[tuple[int, str], float] = {}


def _zone(e: dict, required: bool = True) -> str | None:
    z = e.get("zone")
    if z is None and not required:
        return None
    if z not in ZONE_BY_CODE:
        raise ApiError(422, f"알 수 없는 구역: {z}")
    return z


def _robot(e: dict) -> str:
    if e.get("robot") not in ROBOTS:
        raise ApiError(422, f"알 수 없는 로봇: {e.get('robot')}")
    return e["robot"]


def _num(v, name: str) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ApiError(422, f"{name}는 숫자여야 합니다")
    return float(v)


def _box(v):
    if v is None:
        return None
    if not (isinstance(v, list) and len(v) == 4 and all(isinstance(n, (int, float)) and 0 <= n <= 1 for n in v)):
        raise ApiError(422, "box는 0~1 사이 숫자 4개여야 합니다")
    return json.dumps(v)


def _pos(v):
    if v is None:
        return None
    if not (isinstance(v, list) and len(v) == 3 and all(isinstance(n, (int, float)) for n in v)):
        raise ApiError(422, "pos는 숫자 3개여야 합니다")
    return json.dumps(v)


def _running(conn, e: dict, optional: bool = False) -> int | None:
    iid = e.get("inspection_id")
    if iid is None and optional:
        return None
    if not isinstance(iid, int):
        raise ApiError(422, "inspection_id가 필요합니다")
    insp = get_inspection(conn, iid)
    if insp["status"] != "진행 중":
        raise ApiError(409, "진행 중인 검문이 아닙니다")
    return iid


def get_playback(conn, iid: int) -> dict:
    row = conn.execute(
        "SELECT paused, confirmed, revision FROM inspection_playback WHERE inspection_id = ?", (iid,)
    ).fetchone()
    if row is None:
        return {"paused": False, "confirmed": True, "revision": 0}
    return {"paused": bool(row["paused"]), "confirmed": bool(row["confirmed"]), "revision": row["revision"]}


def request_playback(conn, iid: int, paused: bool) -> dict:
    _running(conn, {"inspection_id": iid})
    playback = get_playback(conn, iid)
    if not paused and not playback["revision"]:
        raise ApiError(409, "일시정지한 검사가 없습니다")
    conn.execute(
        """INSERT INTO inspection_playback (inspection_id, paused, revision) VALUES (?, ?, 1)
           ON CONFLICT (inspection_id) DO UPDATE SET
               paused = excluded.paused,
               confirmed = 0,
               revision = inspection_playback.revision + 1
           WHERE inspection_playback.paused <> excluded.paused""",
        (iid, int(paused)),
    )
    return get_playback(conn, iid)


def playback_command(iid: int, playback) -> dict:
    return {
        "cmd": "pause" if playback["paused"] else "resume",
        "inspection_id": iid,
        "revision": playback["revision"],
    }


def pending_playback_commands(conn) -> list[dict]:
    rows = conn.execute(
        """SELECT p.inspection_id, p.paused, p.revision FROM inspection_playback AS p
           JOIN inspections AS i ON i.id = p.inspection_id
           WHERE i.status = '진행 중' AND p.confirmed = 0"""
    )
    return [playback_command(row["inspection_id"], row) for row in rows]


def _alert(conn, iid, kind, zone, message) -> dict:
    t = now()
    cur = conn.execute("INSERT INTO alerts (inspection_id, kind, zone, message, created_at) VALUES (?, ?, ?, ?, ?)",
                       (iid, kind, zone, message, t))
    return {"id": cur.lastrowid, "inspection_id": iid, "kind": kind, "zone": zone, "zone_name": zone_name(zone) if zone else "",
            "message": message, "created_at": t, "acked_at": None}


def handle_event(conn, e: dict) -> tuple[dict, list[dict], list[dict]]:
    """로봇 이벤트 처리. (응답, 브라우저 방송 목록, 로봇 명령 목록) 반환."""
    kind = e.get("type")
    if kind not in EVENT_TYPES:
        raise ApiError(422, f"알 수 없는 이벤트 종류: {kind}")
    t = now()

    if kind == "vehicle":
        stopped = bool(e.get("stopped"))
        conn.execute("UPDATE checkpoint SET stopped = ?, at = ? WHERE id = 1", (int(stopped), t))
        return {"ok": True}, [{"type": "checkpoint", "stopped": stopped, "at": t}], []

    if kind == "alert":
        iid = _running(conn, e, optional=True)
        if e.get("kind") not in ALERT_KINDS:
            raise ApiError(422, f"알 수 없는 알림 종류: {e.get('kind')}")
        a = _alert(conn, iid, e["kind"], _zone(e, required=False), str(e.get("message") or e["kind"]))
        return {"id": a["id"]}, [{"type": "alert", "alert": a}], []

    iid = _running(conn, e)

    if kind == "playback":
        paused, revision = e.get("paused"), e.get("revision")
        if type(paused) is not bool or type(revision) is not int:
            raise ApiError(422, "일시정지 상태와 요청 번호가 필요합니다")
        result = conn.execute(
            """UPDATE inspection_playback SET confirmed = 1
               WHERE inspection_id = ? AND revision = ? AND paused = ? AND confirmed = 0""",
            (iid, revision, int(paused)),
        )
        messages = [{"type": "playback", "inspection_id": iid, **get_playback(conn, iid)}] if result.rowcount else []
        return {"ok": True}, messages, []

    if kind == "state":
        robot = _robot(e)
        zone = _zone(e, required=False)
        conn.execute(
            "INSERT INTO robot_logs (inspection_id, robot, at, x, y, yaw, state, event, zone) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (iid, robot, t, _num(e.get("x"), "x"), _num(e.get("y"), "y"), _num(e.get("yaw"), "yaw"),
             str(e.get("state") or ""), str(e.get("event") or ""), zone),
        )
        return {"ok": True}, [{"type": "state", "inspection_id": iid, "robot": robot, "state": e.get("state"), "zone": zone,
                               "zone_name": zone_name(zone) if zone else "", "event": e.get("event") or "", "at": t}], []

    if kind == "pose":
        robot = _robot(e)
        x, y, yaw = _num(e.get("x"), "x"), _num(e.get("y"), "y"), _num(e.get("yaw"), "yaw")
        if x is None or y is None:
            raise ApiError(422, "pose에는 x, y가 필요합니다")
        key, mono = (iid, robot), time.monotonic()
        if mono - _last_pose_log.get(key, -1e9) >= POSE_LOG_SECONDS:  # DB에는 1초에 한 번만
            _last_pose_log[key] = mono
            conn.execute("INSERT INTO robot_logs (inspection_id, robot, at, x, y, yaw, state, event) VALUES (?, ?, ?, ?, ?, ?, NULL, 'pose')",
                         (iid, robot, t, x, y, yaw))
        msg = {"type": "pose", "inspection_id": iid, "robot": robot, "x": x, "y": y, "yaw": yaw}
        sim_t = _num(e.get("sim_t"), "sim_t") if e.get("sim_t") is not None else None   # [2026-12-03 사용자] 화면 시계용 시뮬 시간
        if sim_t is not None:
            msg["sim_t"] = sim_t
        return {"ok": True}, [msg], []
        # [원본] return {"ok": True}, [{"type": "pose", "inspection_id": iid, "robot": robot, "x": x, "y": y, "yaw": yaw}], []

    if kind == "capture":
        zone = _zone(e)
        ok = bool(e.get("ok"))
        kind_ = e.get("kind") or "수색"
        if kind_ not in CAPTURE_KINDS:
            raise ApiError(422, "촬영 종류는 수색 또는 확인 촬영이어야 합니다")
        cur = conn.execute(
            "INSERT INTO captures (inspection_id, zone, kind, image, ok, reason, retries, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (iid, zone, kind_, e.get("image"), int(ok), None if ok else str(e.get("reason") or "촬영 실패"), int(e.get("retries") or 0), t),
        )
        c = to_dict(conn.execute("SELECT * FROM captures WHERE id = ?", (cur.lastrowid,)).fetchone())
        return {"id": c["id"]}, [{"type": "capture", "inspection_id": iid, "capture": {**c, "zone_name": zone_name(zone)}}], []

    if kind == "detection":
        zone = _zone(e)
        item = str(e.get("item") or "")
        grade = e.get("grade") or (ITEM_BY_NAME[item]["grade"] if item in ITEM_BY_NAME else None)
        if grade not in GRADES:
            raise ApiError(422, f"알 수 없는 물품: {item}")
        cap_id = e.get("capture_id")
        if cap_id is None:
            r = conn.execute("SELECT id FROM captures WHERE inspection_id = ? AND zone = ? AND ok = 1 ORDER BY id DESC LIMIT 1",
                             (iid, zone)).fetchone()
            cap_id = r["id"] if r else None
        cur = conn.execute(
            "INSERT INTO detections (inspection_id, capture_id, zone, item, grade, confidence, box, pos, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (iid, cap_id, zone, item, grade, _num(e.get("confidence"), "confidence"), _box(e.get("box")), _pos(e.get("pos")), t),
        )
        d = {"id": cur.lastrowid, "inspection_id": iid, "capture_id": cap_id, "zone": zone, "zone_name": zone_name(zone),
             "item": item, "grade": grade, "confidence": e.get("confidence"), "box": e.get("box"), "pos": e.get("pos"), "at": t}
        out = [{"type": "detection", "inspection_id": iid, "detection": d}]
        cmds = []
        if grade == "위험":  # BR-16: 위험 감지 즉시 알림, 로봇 정지 명령
            a = _alert(conn, iid, "위험 감지", zone, f"위험: {zone_name(zone)}({item})")
            out.append({"type": "alert", "alert": a})
            cmds.append({"cmd": "stop", "inspection_id": iid, "reason": a["message"]})
        return {"id": d["id"]}, out, cmds

    if kind == "retrieval":
        ok = bool(e.get("ok"))
        reason = None if ok else e.get("reason") or "파지 실패"
        if reason is not None and reason not in RETRIEVAL_REASONS:
            raise ApiError(422, f"회수 실패 사유는 {', '.join(RETRIEVAL_REASONS)} 중 하나여야 합니다")
        if e.get("detection_id") is not None:
            det = conn.execute("SELECT * FROM detections WHERE id = ? AND inspection_id = ?", (e["detection_id"], iid)).fetchone()
        else:
            det = conn.execute("SELECT * FROM detections WHERE inspection_id = ? AND zone = ? AND item = ? ORDER BY id DESC LIMIT 1",
                               (iid, _zone(e), e.get("item"))).fetchone()
        if det is None:
            raise ApiError(404, "회수할 감지 물품을 찾을 수 없습니다")
        cur = conn.execute("INSERT INTO retrievals (inspection_id, detection_id, ok, reason, at) VALUES (?, ?, ?, ?, ?)",
                           (iid, det["id"], int(ok), reason, t))
        r = {"id": cur.lastrowid, "inspection_id": iid, "detection_id": det["id"], "ok": ok, "reason": reason, "at": t,
             "item": det["item"], "zone": det["zone"], "zone_name": zone_name(det["zone"])}
        return {"id": r["id"]}, [{"type": "retrieval", "inspection_id": iid, "retrieval": r}], []

    # done
    status = e.get("status")
    if status not in ("완료", "중단"):
        raise ApiError(422, "done의 status는 완료 또는 중단이어야 합니다")
    grade = max_grade(r["grade"] for r in conn.execute("SELECT grade FROM detections WHERE inspection_id = ?", (iid,)))
    reason = (e.get("reason") or "중단") if status == "중단" else None
    # plate_image·exterior_image는 외관 촬영이 구현되면 채운다(현재 실내 물품 회수만)
    conn.execute("UPDATE inspections SET status = ?, abort_reason = ?, ended_at = ?, grade = ? WHERE id = ?",
                 (status, reason, t, grade, iid))
    return {"ok": True}, [{"type": "done", "inspection_id": iid, "status": status, "grade": grade, "reason": reason}], []


def upload_image(conn, iid: int, zone: str, ext: str, data: bytes) -> dict:
    """구역 이미지를 data/images/<검문번호>/<구역>_<n>.<ext>로 저장하고 상대 경로 반환."""
    ext = (ext or "").lower()
    if ext not in IMAGE_EXTS:
        raise ApiError(422, f"이미지 형식은 {', '.join(IMAGE_EXTS)} 중 하나여야 합니다")
    if zone not in ZONE_BY_CODE:
        raise ApiError(422, f"알 수 없는 구역: {zone}")
    if len(data) > 10 * 1024 * 1024:
        raise ApiError(422, "이미지는 10MB 이하여야 합니다")
    insp = get_inspection(conn, iid)
    base = images_dir().resolve()
    folder = (base / insp["inspection_no"]).resolve()
    if not folder.is_relative_to(base):
        raise ApiError(422, "잘못된 이미지 경로입니다")
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob(f"{zone}_*"))) + 1
    target = folder / f"{zone}_{n}.{ext}"
    target.write_bytes(data)
    return {"path": f"images/{insp['inspection_no']}/{target.name}"}


def ack_alert(conn, alert_id: int) -> dict:
    row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    if row is None:
        raise ApiError(404, "알림을 찾을 수 없습니다")
    if row["acked_at"] is None:
        conn.execute("UPDATE alerts SET acked_at = ? WHERE id = ?", (now(), alert_id))
    return to_dict(conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone())


# ---------- 근무자 조치 ----------
def seize(conn, iid: int, detection_id: int) -> dict:
    """위험 물품 압류 완료. 회수 성공 물품은 '로봇 회수', 아니면 '근무자 직접'."""
    insp = get_inspection(conn, iid)
    if insp["status"] not in ("완료", "중단"):
        raise ApiError(409, "검사가 끝난 뒤 압류할 수 있습니다")
    if insp["action"]:
        raise ApiError(409, "이미 조치가 끝난 검문입니다")
    det = conn.execute("SELECT * FROM detections WHERE id = ? AND inspection_id = ?", (detection_id, iid)).fetchone()
    if det is None:
        raise ApiError(404, "감지 물품을 찾을 수 없습니다")
    if det["grade"] != "위험":
        raise ApiError(409, "위험 물품만 압류 처리합니다")
    if conn.execute("SELECT 1 FROM seizures WHERE detection_id = ?", (detection_id,)).fetchone():
        raise ApiError(409, "이미 압류한 물품입니다")
    r = conn.execute("SELECT * FROM retrievals WHERE detection_id = ? ORDER BY id DESC LIMIT 1", (detection_id,)).fetchone()
    robot = bool(r and r["ok"])
    conn.execute("INSERT INTO seizures (inspection_id, retrieval_id, detection_id, item, method, at) VALUES (?, ?, ?, ?, ?, ?)",
                 (iid, r["id"] if robot else None, detection_id, det["item"], "로봇 회수" if robot else "근무자 직접", now()))
    return detail(conn, iid)


def decide(conn, iid: int, action: str, confirmed: bool) -> tuple[dict, list[dict]]:
    """통과·차단 확정. 위험이면 차량 누적 횟수 갱신(BR-18). (상세, 방송 목록)."""
    d = detail(conn, iid)
    rule = decision_rules(d, confirmed)
    insp = d["inspection"]
    if action == "통과":
        if not rule["pass"]["ok"]:
            raise ApiError(409, rule["pass"]["reason"])
        saved = "통과"
    elif action == "차단":
        if not rule["block"]["ok"]:
            raise ApiError(409, rule["block"]["reason"])
        saved = "차단"
    else:
        raise ApiError(422, "조치는 통과 또는 차단입니다")
    t = now()
    conn.execute("UPDATE inspections SET action = ?, unverified_confirmed = ?, decided_at = ? WHERE id = ?",
                 (saved, int(confirmed), t, iid))
    if insp["grade"] == "위험":
        conn.execute("UPDATE vehicles SET danger_count = danger_count + 1 WHERE id = ?", (insp["vehicle_id"],))
    conn.execute("UPDATE checkpoint SET stopped = 0, at = ? WHERE id = 1", (t,))  # 조치 후 차량이 정차 위치를 떠남
    msgs = [{"type": "checkpoint", "stopped": False, "at": t}, {"type": "decided", "inspection_id": iid, "action": saved}]
    return detail(conn, iid), msgs
