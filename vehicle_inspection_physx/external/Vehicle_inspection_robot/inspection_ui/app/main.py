"""FastAPI 앱: API, WebSocket, 화면(web/)·이미지 정적 파일.
실행: uvicorn app.main:app --host 0.0.0.0 --port 8000  (inspection_ui/ 에서)"""
from contextlib import asynccontextmanager, closing

from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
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

    # ---------- 근무자 조치 ----------
    @app.post("/api/inspections/{iid}/seize")
    async def seize(iid: int, body: SeizeBody):
        return run(service.seize, iid, body.detection_id)

    @app.post("/api/inspections/{iid}/decision")
    async def decision(iid: int, body: DecisionBody):
        d, msgs = run(service.decide, iid, body.action, body.unverified_confirmed)
        for m in msgs:
            await hub.broadcast(m)
        return d

    # ---------- 로봇 → 서버 ----------
    @app.post("/api/events")
    async def post_event(e: dict):
        resp, msgs, cmds = run(service.handle_event, e)
        for m in msgs:
            await hub.broadcast(m)
        for c in cmds:
            await hub.send_robot(c)
        return resp

    @app.post("/api/images")
    async def post_image(request: Request, inspection_id: int, zone: str, ext: str = "svg"):
        data = await request.body()
        return run(service.upload_image, inspection_id, zone, ext, data)

    @app.post("/api/alerts/{alert_id}/ack")
    async def ack(alert_id: int):
        a = run(service.ack_alert, alert_id)
        await hub.broadcast({"type": "alert_ack", "id": a["id"]})
        return a

    # ---------- WebSocket ----------
    async def keep(ws: WebSocket, group: set):
        await ws.accept()
        group.add(ws)
        try:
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
        await keep(ws, hub.robots)

    # ---------- 정적 파일 (API 뒤에) ----------
    app.mount("/images", StaticFiles(directory=images_dir()), name="images")
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app


app = create_app()
