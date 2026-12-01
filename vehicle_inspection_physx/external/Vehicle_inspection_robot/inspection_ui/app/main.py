"""FastAPI 앱: API, WebSocket, 화면(web/)·이미지 정적 파일.
실행: uvicorn app.main:app --host 0.0.0.0 --port 8000  (inspection_ui/ 에서)"""
from contextlib import asynccontextmanager, closing

from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
# [수정] 라이다 탐지 화면 PNG 응답용 Response 추가
from fastapi.responses import JSONResponse, Response
# [원본] from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import service
from app.db import ROOT, connect, images_dir, init_db
from app.hub import Hub
from app.service import ApiError


class CreateBody(BaseModel):
    plate: str
    vehicle_type: str = "세단"
    color: str = ""
    driver_name: str = ""
    affiliation: str = ""
    identity_ok: bool = False
    alighted_ok: bool = False


class SeizeBody(BaseModel):
    detection_id: int


class DecisionBody(BaseModel):
    action: str
    unverified_confirmed: bool = False


class StartBody(BaseModel):
    identity_ok: bool | None = None
    alighted_ok: bool | None = None


class PlaybackBody(BaseModel):
    paused: bool


def run(fn, *args):
    """요청마다 연결 하나, 성공하면 커밋·실패하면 롤백."""
    with closing(connect()) as conn:
        with conn:
            return fn(conn, *args)


def create_app() -> FastAPI:
    init_db()
    hub = Hub()

    @asynccontextmanager
    async def lifespan(_app):
        init_db()
        yield

    app = FastAPI(title="차량 검문 관리", lifespan=lifespan)
    app.state.hub = hub

    @app.exception_handler(ApiError)
    async def api_error(_req: Request, e: ApiError):
        return JSONResponse({"detail": e.detail}, status_code=e.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_req: Request, e: RequestValidationError):
        err = e.errors()[0] if e.errors() else {}
        field = str(err.get("loc", ["?"])[-1])
        return JSONResponse({"detail": f"요청 값이 올바르지 않습니다: {field}"}, status_code=422)

    # ---------- 조회 ----------
    @app.get("/api/vehicles/{plate}/history")
    async def get_history(plate: str):
        return run(service.history, plate)

    @app.get("/api/checkpoint")
    async def get_checkpoint():
        return run(service.get_checkpoint)

    @app.get("/api/inspections")
    async def list_inspections(plate: str = "", grade: str = "",
                               date_from: str = Query("", alias="from"), date_to: str = Query("", alias="to")):
        return run(service.list_inspections, plate, grade, date_from, date_to)

    @app.get("/api/inspections/{iid}")
    async def get_detail(iid: int):
        return run(service.detail, iid)

    # ---------- 검문 생성·시작 ----------
    @app.post("/api/inspections")
    async def create_inspection(body: CreateBody):
        return run(service.create_inspection, body.model_dump())

    @app.post("/api/inspections/{iid}/start")
    async def start(iid: int, body: StartBody | None = None):
        insp, cmd = run(service.start, iid, (body or StartBody()).model_dump())
        await hub.broadcast({"type": "inspection", "inspection": insp})
        await hub.send_robot(cmd)
        return insp

    @app.post("/api/inspections/{iid}/playback")
    async def playback(iid: int, body: PlaybackBody):
        state = run(service.request_playback, iid, body.paused)
        await hub.broadcast({"type": "playback", "inspection_id": iid, **state})
        await hub.send_robot(service.playback_command(iid, state))
        return state

    # ---------- 근무자 조치 ----------
    @app.post("/api/inspections/{iid}/seize")
    async def seize(iid: int, body: SeizeBody):
        return run(service.seize, iid, body.detection_id)

    @app.post("/api/inspections/{iid}/decision")
    async def decision(iid: int, body: DecisionBody):
        d, msgs = run(service.decide, iid, body.action, body.unverified_confirmed)
        for m in msgs:
            await hub.broadcast(m)
        # [수정] 조치(통과/차단) 끝 -> 로봇에 알림 (다음 차량 준비: 장면 재구성·정차 재확인)
        await hub.send_robot({"cmd": "released", "inspection_id": iid, "action": body.action})
        # [원본] (없음)
        return d

    # ---------- 로봇 → 서버 ----------
    @app.post("/api/events")
    async def post_event(e: dict):
        resp, msgs, cmds = run(service.handle_event, e)
        for m in msgs:
            await hub.broadcast(m)
        for c in cmds:
            await hub.send_robot(c)
        # [수정] 검사가 '중단'으로 끝나면(근무자 [검사 중단] 포함) 로봇에도 stop 명령 (ROS 2 연결 로봇은 서버를 조회하지 않음)
        if e.get("type") == "done" and e.get("status") == "중단":
            # abort=True: 검사 자체를 끝내는 stop (위험 감지 BR-16 의 stop 과 구분 - 로봇은 이것만 미션 중단으로 처리)
            await hub.send_robot({"cmd": "stop", "inspection_id": e.get("inspection_id"), "reason": e.get("reason"), "abort": True})
        # [원본] (없음)
        return resp

    @app.post("/api/images")
    async def post_image(request: Request, inspection_id: int, zone: str, ext: str = "svg"):
        data = await request.body()
        return run(service.upload_image, inspection_id, zone, ext, data)

    # [수정] 라이다 탐지 화면 (Isaac 브리지가 PNG 를 보냄). DB 에 저장하지 않고 최신 1장만 메모리에 둔다.
    #        lidar = 실시간 라이다 지도, plan = 마지막 민코프스키 경로 계획
    views: dict = {}

    @app.post("/api/view/{name}")
    async def post_view(name: str, request: Request, caption: str = ""):
        if name not in ("lidar", "plan"):
            return JSONResponse({"detail": "알 수 없는 화면: " + name}, status_code=400)
        data = await request.body()
        v = views.get(name, {}).get("v", 0) + 1
        views[name] = {"data": data, "v": v, "caption": caption}
        await hub.broadcast({"type": "view", "name": name, "v": v, "caption": caption})
        return {"ok": True, "v": v}

    @app.get("/api/view/{name}.png")
    async def get_view(name: str):
        d = views.get(name)
        if not d:
            return Response(status_code=404)
        return Response(d["data"], media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/view/{name}")
    async def get_view_meta(name: str):
        d = views.get(name)
        return {"v": d["v"], "caption": d["caption"]} if d else {"v": 0, "caption": ""}
    # [원본] (없음)

    @app.post("/api/alerts/{alert_id}/ack")
    async def ack(alert_id: int):
        a = run(service.ack_alert, alert_id)
        await hub.broadcast({"type": "alert_ack", "id": a["id"]})
        return a

    # ---------- WebSocket ----------
    async def keep(ws: WebSocket, group: set, initial_messages=()):
        await ws.accept()
        group.add(ws)
        try:
            for message in initial_messages:
                await ws.send_json(message)
            while True:
                await ws.receive_text()  # 클라이언트가 보내는 내용은 쓰지 않음(연결 유지용)
        except WebSocketDisconnect:
            pass
        finally:
            group.discard(ws)

    @app.websocket("/ws")
    async def ws_browser(ws: WebSocket):
        await keep(ws, hub.browsers)

    @app.websocket("/ws/robot")
    async def ws_robot(ws: WebSocket):
        await keep(ws, hub.robots, run(service.pending_playback_commands))

    # ---------- 정적 파일 (API 뒤에) ----------
    app.mount("/images", StaticFiles(directory=images_dir()), name="images")
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app


app = create_app()
