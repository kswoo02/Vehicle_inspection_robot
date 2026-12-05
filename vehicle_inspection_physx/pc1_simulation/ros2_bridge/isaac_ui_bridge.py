"""Isaac Sim <-> 차량 검문 관리 UI 브리지 (Isaac Sim 5.1, Kit 안에서 실행).

    exec(open('/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/ros2_bridge/isaac_ui_bridge.py').read())      # Script Editor 또는 MCP execute_script
    UI_BRIDGE["status"]                                                     # 상태 확인
    UI_BRIDGE["stop"]()                                                     # 끄기

하는 일
  1. 장면 만들기: vehicle_inspection_physx/pc1_simulation/world/setup_auto.py (맵 + 차 + Stretch + Lynx + 생수). Isaac 화면 카메라를 차 위쪽으로.
  2. 차량 정차 확인: 재생 후 Stretch 머리 라이다(레이캐스트)로 차 옆면·열린 문을 찾으면 서버에 vehicle stopped 전송.
  3. 서버 검문 목록을 1 s 마다 보고, UI 에서 [검사 시작]을 누른 검문(진행 중)이 생기면 같은 Isaac 에서 mission() 실행.
  4. 실행 중: 로봇 위치(5 Hz, 차량 기준 좌표), 상태, 손목 카메라 사진, YOLO 생수 감지, 바구니 회수 결과, 차체 접촉, 완료를 서버로.
  5. 근무자가 조치(통과/차단)를 끝내 정차 상태가 꺼지면 장면을 새로 만들고 다시 정차 확인 -> 다음 검문 대기.

차량 기준 좌표(화면 표시용): 차 중심 원점, y = 차 앞, x = 오른쪽. 차 중심·앞 방향은 차 USD(경첩 위치, bbox)에서 읽는다.
화면에 그리는 데만 쓰고, 로봇 제어에는 쓰지 않는다 (제어는 mission() 이 센서로 계산).
HTTP 는 별도 스레드에서 보낸다 (Kit 메인 루프를 막지 않음). 서버 주소: UI_SERVER 환경 변수, 기본 http://127.0.0.1:8000
"""
import json
import math
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
DOOR_SCRIPTS = os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/world/")
# [원본] DOOR_SCRIPTS = os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/world/")
SERVER = os.environ.get("UI_SERVER", "http://127.0.0.1:8000").rstrip("/")
ITEM_KO = {"water_bottle": "생수", "tissue_roll": "휴지 뭉치"}
# Roboflow 검사 서비스 (vehicle_inspection_physx/pc2_control/web/backend/inspection_rf/server.py, 팀 학습 YOLO11n 워크플로). 켜져 있으면 위험/안전 판정을 여기서 받는다.
RF_PORT = int(os.environ.get("INSPECTION_RF_PORT", "8767"))
RF_ITEM = {"sunfuel": ("썬연료", "위험"), "dagger": ("도검류", "위험"),
           "water_bottle": ("생수", "정상"), "tissue_roll": ("휴지 뭉치", "정상")}
ZONE_CODES = {("L", "F"): "IN-LF", ("L", "R"): "IN-LR", ("R", "F"): "IN-RF", ("R", "R"): "IN-RR"}

# mission() 의 AUTO["state"] -> 화면 상태 문구 (Stretch)
STATE_KO = {
    "init": "준비", "wait_car": "정차 확인 중", "scan": "주변 스캔", "goto_door": "문 앞으로 이동", "look": "실내 탐색",
    "plan": "집기 계획", "approach": "접근", "reach": "팔 뻗기", "close": "잡기", "lift_out": "꺼내기",
    "back_out": "물러나기", "face_lynx": "넘겨주기 준비", "call_lynx": "Lynx 호출", "measure_basket": "바구니 측정",
    "place": "바구니에 넣기", "rendezvous": "회수 지점 이동", "put_back": "제자리에 돌려놓기", "go_around": "반대편으로 이동",
    "done": "완료", "error": "오류",
    "approach_car": "차량 YOLO 로 접근", "return_home": "복귀",   # [수정] 새 미션 상태 이름 ([원본] 없음)
}
LYNX_KO = {"follow": "추종", "hold": "대기", "goto": "회수 위치로 이동", "back": "물러나기"}


# ----------------------------------------------------------------------------------------------
# 순수 계산 (omni 없이 테스트 가능)
# ----------------------------------------------------------------------------------------------
class VehicleFrame:
    """월드 xy <-> 차량 기준 (x 오른쪽, y 앞). center: 차 중심 xy, fwd: 차 앞 방향 단위 벡터."""

    def __init__(self, center, fwd):
        self.c = np.asarray(center, float)[:2]
        f = np.asarray(fwd, float)[:2]
        self.f = f / max(np.linalg.norm(f), 1e-9)
        self.r = np.array([self.f[1], -self.f[0]])          # z 위쪽 기준 오른쪽

    def xy(self, p):
        d = np.asarray(p, float)[:2] - self.c
        return float(d @ self.r), float(d @ self.f)

    def yaw_deg(self, yaw_world):
        """월드 yaw(rad) -> 차량 기준 yaw(도, 0 = 차 앞, 시계 방향 +)."""
        a = math.atan2(math.sin(yaw_world), math.cos(yaw_world)) - math.atan2(self.f[1], self.f[0])
        return round(-math.degrees(math.atan2(math.sin(a), math.cos(a))), 1)


class EstVehicleFrame:
    """[2026-12-03 사용자] 위치 추정(est) 모드에서 미션이 주는 자세·물품 위치는 추정 좌표인데, 차량 기준틀은 정답(USD) 차로 만든다.
    둘을 섞으면 추정 오차(실측 약 45 cm)만큼 좌석이 틀어짐 (B1 오른쪽 뒷좌석 썬연료가 UI 2번 구역에 위험으로 뜸).
    -> 들어오는 추정 좌표를 지금 이 순간의 정답<->추정 변환(LOC _C2)으로 정답 좌표로 바꾼 뒤 차량 기준으로. est 가 아니면 그대로."""

    def __init__(self, vf, NS):
        self.vf, self.NS = vf, NS
        self.c, self.f, self.r = vf.c, vf.f, vf.r

    def _C(self):
        L = self.NS.get("LOC") or {}
        if L.get("overrides") and "_C2" in self.NS:
            try:
                return np.asarray(self.NS["_C2"](), float)
            except Exception:
                return None
        return None

    def to_gt(self, p):
        p = np.asarray(p, float)[:2]
        C = self._C()
        return p if C is None else np.linalg.solve(C, np.r_[p, 1.0])[:2]

    def xy(self, p):
        return self.vf.xy(self.to_gt(p))

    def yaw_deg(self, yaw_est):
        C = self._C()
        th = yaw_est if C is None else yaw_est - math.atan2(C[1, 0], C[0, 0])
        return self.vf.yaw_deg(th)


# [수정] UI '라이다 탐지' 화면: 차량 기준 좌표(x 오른쪽, y 앞)로 위에서 본 그림 -> PNG bytes (omni 없음, PIL)
VIEW_X, VIEW_Y = (-5.0, 5.0), (-10.0, 5.0)              # [수정] 라이다 화면 범위 (차량 기준 m, x 오른쪽 / y 앞) ([원본] 없음)


# [수정] 민코프스키 합 확장 장애물 (차량 기준 격자): 높이 층마다 그 높이의 라이다 점 ⊕ (-그 높이 로봇 모양), 마지막에 ⊕ 여유 원.
#        미션의 raster_minkowski 와 같은 계산 (방향 = 지금 로봇 방향). 반환 (mask[ny, nx] bool, res) 또는 (None, res)
def cobs_vehicle(vf, pts_w, layers, yaw_w, margin=0.08, res=0.05, x_rng=VIEW_X, y_rng=VIEW_Y):
    from pc1_simulation.navigation import raster_minkowski as RM
    P = np.asarray(pts_w, float).reshape(-1, 3) if pts_w is not None and len(pts_w) else np.zeros((0, 3))
    cs = RM.RasterCSpace(x_rng[0], x_rng[1], y_rng[0], y_rng[1], res)
    if len(P):
        d = P[:, :2] - vf.c
        P = np.c_[d @ vf.r, d @ vf.f, P[:, 2]]
    h = np.array([math.cos(yaw_w), math.sin(yaw_w)])
    yaw_v = math.atan2(h @ vf.f, h @ vf.r)                     # 로봇 방향 (차량 기준)
    for z0, z1, circles in layers:
        sel = P[(P[:, 2] >= z0) & (P[:, 2] < z1)] if len(P) else P
        if len(sel):
            cs.add_layer(sel[:, :2], RM.part_shape(circles, yaw_v))
    cs.add_margin(margin)
    return cs.cobs, res
# [원본] (없음)


def render_lidar_view(vf, pts_w, robots=(), path_w=None, polys_w=(), x_rng=VIEW_X, y_rng=VIEW_Y, ppm=40, cobs=None):
    """pts_w (N,2|3) 월드 라이다 점, robots [(xy, yaw, 반지름, 색)], path_w (K,2) 경로, polys_w [다각형 (M,2)] 차 모델,
    cobs [수정] 민코프스키 확장 장애물 격자 mask (cobs_vehicle 결과, 주황으로 칠함)."""
    import io
    from PIL import Image, ImageDraw
    W, H = int((x_rng[1] - x_rng[0]) * ppm), int((y_rng[1] - y_rng[0]) * ppm)

    def to_px(P):
        d = np.asarray(P, float).reshape(-1, 2) - vf.c
        return np.c_[((d @ vf.r) - x_rng[0]) * ppm, (y_rng[1] - (d @ vf.f)) * ppm]
    pim = Image.new("RGB", (W, H), (250, 250, 248))
    dr = ImageDraw.Draw(pim)
    for gx in range(int(math.ceil(x_rng[0])), int(x_rng[1]) + 1):          # 1 m 격자
        u = (gx - x_rng[0]) * ppm
        dr.line([u, 0, u, H], fill=(228, 230, 226) if gx else (205, 208, 200))
    for gy in range(int(math.ceil(y_rng[0])), int(y_rng[1]) + 1):
        v = (y_rng[1] - gy) * ppm
        dr.line([0, v, W, v], fill=(228, 230, 226) if gy else (205, 208, 200))
    img = np.asarray(pim).copy()
    # [수정] 민코프스키 확장 장애물 (연한 주황) - 라이다 점보다 먼저 칠함
    if cobs is not None and cobs.any():
        m = Image.fromarray(np.flipud(cobs).astype(np.uint8) * 255).resize((W, H), Image.NEAREST)
        img[np.asarray(m) > 0] = (250, 205, 160)
    # [원본] (없음)
    if pts_w is not None and len(pts_w):
        uv = to_px(np.asarray(pts_w, float)[:, :2]).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        uv = uv[ok]
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):                       # 점 2x2 픽셀
            img[uv[:, 1] + dv, uv[:, 0] + du] = (115, 118, 122)
    pim = Image.fromarray(img)
    dr = ImageDraw.Draw(pim)
    for poly in polys_w or ():
        q = [tuple(p) for p in to_px(poly)]
        if len(q) >= 2:
            dr.line(q + [q[0]], fill=(40, 60, 160), width=2)
    if path_w is not None and len(path_w) > 1:
        dr.line([tuple(p) for p in to_px(path_w)], fill=(20, 170, 40), width=4)
    for xy, yaw, r, col in robots:
        u, v = to_px(xy)[0]
        rr = r * ppm
        dr.ellipse([u - rr, v - rr, u + rr, v + rr], outline=col, width=3)
        h = np.array([math.cos(yaw), math.sin(yaw)])
        dr.line([u, v, u + (h @ vf.r) * rr * 1.6, v - (h @ vf.f) * rr * 1.6], fill=col, width=3)
    buf = io.BytesIO()
    pim.save(buf, "PNG")
    return buf.getvalue()
# [원본] (없음)


def door_zone(vf, hinge, other_hinges=()):
    """열린 문(경첩 위치) -> 좌석 구역 코드. 좌우: 차량 x 부호. 앞뒤: 같은 쪽 다른 문과 비교, 없으면 차 중심 기준."""
    x, y = vf.xy(hinge)
    side = "L" if x < 0 else "R"
    same = [vf.xy(h) for h in other_hinges if (vf.xy(h)[0] < 0) == (x < 0) and np.linalg.norm(np.subtract(h, hinge)) > 0.3]
    if same:
        front = all(y > oy for _, oy in same)
    else:
        front = y > 0.2                          # 앞문 경첩은 차 중심보다 앞, 뒷문 경첩은 B필러(중심 근처)
    return ZONE_CODES[(side, "F" if front else "R")]


def seat_zone(xy_v, row_split=-0.22):
    """차량 기준 물품 위치 -> 좌석 구역. 문으로 들여다본 좌석과 물품 좌석이 다를 수 있어(대각선으로 보임) 물품 위치로 정한다.
    row_split: 앞좌석(y > -0.15)과 뒷좌석(y < -0.30) 사이 (web/js/zones.js SEATS 와 같은 기준)."""
    x, y = xy_v
    return ZONE_CODES[("L" if x < 0 else "R", "F" if y > row_split else "R")]


def yolo_confs(text, cls="water_bottle"):
    """'2 instances: water_bottle:0.86, water_bottle:0.77' -> [0.86, 0.77] (높은 순)."""
    return sorted((float(v) for v in re.findall(r"%s:([0-9.]+)" % re.escape(cls), text or "")), reverse=True)


def retrieval_reason(why):
    """건너뛴 이유 문구 -> 서버 회수 실패 사유 (기준 초과/도달 불가/파지 실패/낙하)."""
    w = why or ""
    if "잡기 확인 실패" in w:
        return "파지 실패"
    if "떨어" in w or "낙하" in w:
        return "낙하"
    return "도달 불가"                              # 집기 자세 없음, 넘겨줄 자리 없음, 이동 실패, 넣기 실패 등


def rf_events(detections, observations, vf, door_zone_code, seen, tol=0.10):
    """Roboflow 한 프레임 결과 -> 서버 감지 이벤트 목록 (중복 제외). seen 을 갱신한다.
    detections: [{class, level, confidence}], observations: [{item_class, position_world_m}] (깊이로 위치를 찾은 것만).
    위치가 있으면 물품이 놓인 좌석(seat_zone)과 위치로 중복을 거르고, 없으면 지금 보는 문의 좌석 + 물품 이름으로 거른다.
    반환: [dict(item, grade, confidence, zone, pos(xy_v 또는 None), world(xy 또는 None), key)]"""
    obs = {}
    for o in observations or []:
        obs.setdefault(o.get("item_class"), []).append(o)
    out = []
    for d in detections or []:
        if d.get("class") not in RF_ITEM:
            continue
        name, grade = RF_ITEM[d["class"]]
        o = obs.get(d["class"], [None]).pop(0) if obs.get(d["class"]) else None
        if o is not None:
            w = np.asarray(o["position_world_m"], float)[:2]
            xy = vf.xy(w)
            zone = seat_zone(xy)
            if any(n == name and p is not None and np.linalg.norm(np.subtract(p, xy)) < tol for n, _, p in seen):
                continue
            key = "%s#%d" % (zone, len(seen))
            seen.append((name, zone, xy))
            out.append(dict(item=name, grade=grade, confidence=d.get("confidence"), zone=zone,
                            pos=[round(xy[0], 3), round(xy[1], 3), round(float(o["position_world_m"][2]), 3)],
                            world=w, key=key))
        else:
            if door_zone_code is None or any(n == name and z == door_zone_code for n, z, _ in seen):
                continue
            key = "%s#%d" % (door_zone_code, len(seen))
            seen.append((name, door_zone_code, None))
            out.append(dict(item=name, grade=grade, confidence=d.get("confidence"), zone=door_zone_code,
                            pos=None, world=None, key=key))
    return out


def nearest(items, p, tol=0.10):
    """[(id, xy)] 중 p 에 가장 가까운 것 (tol 안)."""
    best, bd = None, tol
    for i, q in items:
        d = float(np.linalg.norm(np.subtract(q, p)))
        if d <= bd:
            best, bd = i, d
    return best


# ----------------------------------------------------------------------------------------------
# HTTP (별도 스레드, 순서대로)
# ----------------------------------------------------------------------------------------------
def _http(method, path, body=None, raw=None, timeout=5.0):
    url = SERVER + path
    data, headers = None, {}
    if raw is not None:
        data, headers = raw, {"Content-Type": "application/octet-stream"}
    elif body is not None:
        data, headers = json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8") or "null")
        except Exception:
            return e.code, None
    except Exception as e:                               # 서버 꺼짐 등
        return 0, str(e)


def _http_rf(path, timeout=2.0):
    """Roboflow 검사 서비스 상태 확인 (127.0.0.1 전용)."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (RF_PORT, path), timeout=timeout) as r:
            return r.status, None
    except Exception:
        return 0, None


class Poster:
    """이벤트·사진 업로드를 순서대로 보내는 작업 스레드. 실패는 기록만 하고 넘어간다 (시뮬레이션은 계속)."""

    def __init__(self, B):
        self.B = B
        self.q = queue.Queue()
        self.views = {}                                   # [수정] 라이다 탐지 화면 최신 그림 ([원본] 없음)
        self.views_lock = threading.Lock()
        self.alive = True
        self.t = threading.Thread(target=self._run, name="isaac-ui-poster", daemon=True)
        self.t.start()

    def event(self, ev):
        self.q.put(("event", ev, None))

    def capture(self, iid, zone, kind, png_path):
        self.q.put(("capture", dict(iid=iid, zone=zone, kind=kind), png_path))

    # [수정] 라이다 탐지 화면: 최신 그림 1장만 보냄 (밀린 그림은 버림)
    def view(self, name, data, caption=""):
        with self.views_lock:
            pending = name in self.views
            self.views[name] = (data, caption)
            if not pending:
                self.q.put(("view", name, None))
    # [원본] (없음)

    def stop(self):
        self.alive = False
        self.q.put(None)

    def _run(self):
        while self.alive:
            job = self.q.get()
            if job is None:
                break
            kind, a, b = job
            try:
                # [수정] 라이다 탐지 화면 PNG
                if kind == "view":
                    with self.views_lock:
                        data, cap = self.views.pop(a, (None, ""))
                    if data:
                        st, resp = _http("POST", "/api/view/%s?%s" % (a, urllib.parse.urlencode(dict(caption=cap))), raw=data)
                        if st != 200:
                            self.B["errors"].append(("view", a, st, resp))
                    continue
                # [원본] (없음)
                if kind == "event":
                    st, resp = _http("POST", "/api/events", a)
                    if st != 200:
                        self.B["errors"].append(("event", a.get("type"), st, resp))
                    elif a.get("type") == "detection" and isinstance(resp, dict):
                        self.B["det_ids"][a["_key"]] = resp.get("id")
                else:
                    with open(b, "rb") as f:
                        img = f.read()
                    q = urllib.parse.urlencode(dict(inspection_id=a["iid"], zone=a["zone"], ext="png"))
                    st, resp = _http("POST", "/api/images?" + q, raw=img, timeout=15.0)
                    ok = st == 200 and isinstance(resp, dict)
                    ev = dict(type="capture", inspection_id=a["iid"], zone=a["zone"], kind=a["kind"], ok=ok,
                              image=resp["path"] if ok else None, reason=None if ok else "사진 업로드 실패")
                    st2, resp2 = _http("POST", "/api/events", ev)
                    if st2 != 200:
                        self.B["errors"].append(("capture", a["zone"], st2, resp2))
            except Exception as e:
                self.B["errors"].append((kind, "exception", str(e)))
            self.B["sent"] += 1
            if len(self.B["errors"]) > 50:
                del self.B["errors"][:25]


# ----------------------------------------------------------------------------------------------
# Isaac 쪽 (Kit 안에서만)
# ----------------------------------------------------------------------------------------------
class InspectionPlayback:
    """미션의 기존 물리 대기 지점에서 일시정지하고 같은 코루틴을 재개한다."""

    def __init__(self, timeline, next_frame, sim_wait, sim_time, report):
        self.timeline = timeline
        self.next_frame = next_frame
        self.sim_wait = sim_wait
        self.sim_time = sim_time
        self.report = report
        self.paused = False
        self.revision = 0
        self.requested = (False, 0)

    def request(self, paused, revision):
        if type(paused) is not bool or type(revision) is not int or revision < self.requested[1]:
            return
        if revision > self.revision:
            self.requested = (paused, revision)
        elif revision and paused == self.paused:
            self.report(type="playback", paused=paused, revision=revision)

    async def wait(self, pred, timeout=60.0, poll=1):
        deadline = self.sim_time() + timeout
        while True:
            paused, revision = self.requested
            if revision > self.revision:
                if paused != self.paused:
                    if paused:
                        self.timeline.pause()
                    else:
                        self.timeline.play()
                    while self.timeline.is_playing() == paused:
                        await self.next_frame()
                    self.paused = paused
                self.revision = revision
                self.report(type="playback", paused=paused, revision=revision)
            if self.paused:
                await self.next_frame()
                continue
            # 기존 sim_wait를 빠져나와 정지 요청을 처리한 뒤 남은 물리 시간으로 이어간다.
            reached = await self.sim_wait(
                lambda: self.requested[1] > self.revision or pred(),
                timeout=max(0.0, deadline - self.sim_time()), poll=poll,
            )
            if not reached or self.requested[1] <= self.revision:
                return reached


def _install(B):
    import asyncio
    import builtins
    import glob

    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    app = omni.kit.app.get_app()
    tl = omni.timeline.get_timeline_interface()

    def ev(**e):
        if B.get("iid") is not None and e.get("type") not in ("vehicle",):
            e.setdefault("inspection_id", B["iid"])
        B["poster"].event(e)

    async def frames(n):
        for _ in range(n):
            await app.next_update_async()

    # ---------- 장면 ----------
    def vehicle_frame(NS):
        st = omni.usd.get_context().get_stage()
        carp = NS.get("CARP", "/World/Vehicles/Sonata")
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())

        def hinge(d):
            j = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(f"{carp}/joints/{d}_hinge"))
            b0 = st.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
            return np.array(xc.GetLocalToWorldTransform(b0).Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get())))[:2]
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(st.GetPrimAtPath(carp))
        rng = bb.ComputeAlignedRange()
        center = (np.array(rng.GetMin()) + np.array(rng.GetMax()))[:2] / 2
        fwd = (hinge("door_fr") + hinge("door_fl")) / 2 - (hinge("door_rr") + hinge("door_rl")) / 2
        return VehicleFrame(center, fwd)

    def set_view(vf):
        from isaacsim.core.utils.viewports import set_camera_view
        c = np.r_[vf.c - vf.r * 0.6 - vf.f * 0.6, 0.4]                                    # 차와 왼쪽 뒤 로봇들 사이
        eye = c - np.r_[vf.f, 0] * 5.0 - np.r_[vf.r, 0] * 3.5 + np.array([0, 0, 9.0])     # 차 뒤 왼쪽 위에서 내려다봄 (나무에 안 가림)
        try:
            set_camera_view(eye=eye, target=c)
        except Exception as e:
            B["errors"].append(("viewport", str(e)))

    def hook(NS):
        """mission() 이 부르는 log / serve_door / save_image 를 감싸 UI 이벤트를 만든다 (exec 할 때마다 다시)."""
        orig_log, orig_serve, orig_save = NS["log"], NS["serve_door"], NS["save_image"]

        def log(msg, **kw):
            orig_log(msg, **kw)
            try:
                on_log(NS, msg, kw)
            except Exception as e:
                B["errors"].append(("on_log", msg, str(e)))

        async def serve_door(car, door, tag, *a, **kw):
            others = [d["hinge"] for d in car["doors"]] + [h for h in B["seen_hinges"]]
            B["zone"] = door_zone(B["vf"], door["hinge"], others)
            B["seen_hinges"].append(np.asarray(door["hinge"], float))
            ev(type="state", robot="robot1", state="문 앞으로 이동", zone=B["zone"],
               event="%s 문 (라이다로 찾은 열린 문, %d°)" % (NS["REF_ZONE_NAME"].get(B["zone"], B["zone"]), round(door["open_deg"])))
            return await orig_serve(car, door, tag, *a, **kw)

        def save_image(name, rgb, mask_list=()):
            orig_save(name, rgb, mask_list)
            try:
                kind = "수색" if (name.startswith("look_") and "_wrist_" in name) else ("확인 촬영" if name == "grasp_wrist" else None)
                if kind and B.get("iid") is not None and B.get("zone"):
                    k = NS["AUTO"].get("_img_k", 0)
                    hits = glob.glob(os.path.join(NS["AUTO"]["dbg_dir"], "%03d_*_%s.png" % (k, name)))
                    if hits:
                        B["poster"].capture(B["iid"], B["zone"], kind, hits[0])
            except Exception as e:
                B["errors"].append(("save_image", name, str(e)))

        NS["log"], NS["serve_door"], NS["save_image"] = log, serve_door, save_image
        NS["REF_ZONE_NAME"] = {"IN-LF": "운전석", "IN-LR": "좌측 뒷좌석", "IN-RF": "조수석", "IN-RR": "우측 뒷좌석"}

    def on_log(NS, msg, kw):
        if B.get("iid") is None:
            return
        vf, zone = B["vf"], B.get("zone")
        if msg == "car stopped, doors open":
            ev(type="state", robot="robot1", state="정차 확인", event="라이다: 차 정차·열린 문 %d개" % len(kw.get("doors", [])))
        elif msg.startswith("car side") and msg != "car side A":
            ev(type="state", robot="robot1", state="반대편 스캔", event="라이다: 반대편 옆면·열린 문 %d개" % len(kw.get("doors", [])))
        elif msg == "inspection result":
            B["rf_last_ok"] = bool(kw.get("ok"))
            if not kw.get("ok"):
                ev(type="state", robot="robot1", state="실내 탐색", zone=zone, event="Roboflow 응답 없음 → 로컬 YOLO(생수)로 판정")
                return
            dets = kw.get("detections") or []
            evs = rf_events(dets, kw.get("observations"), vf, zone, B["rf_seen"])
            for e in evs:
                ev(type="detection", zone=e["zone"], item=e["item"], grade=e["grade"], confidence=e["confidence"],
                   pos=e["pos"], _key=e["key"])
                if e["world"] is not None:
                    B["dets"].setdefault(e["zone"], []).append((e["key"], vf.xy(e["world"])))
                    B["det_world"][e["key"]] = e["world"]
                    B.setdefault("det_item", {})[e["key"]] = e["item"]
            txt = ", ".join("%s %s %d%%" % (RF_ITEM.get(d["class"], (d.get("class"), ""))[0],
                                            "위험" if d.get("level") == "danger" else "안전",
                                            round(100 * (d.get("confidence") or 0))) for d in dets) or "감지 없음"
            ev(type="state", robot="robot1", state="실내 탐색", zone=zone,
               event="%s 판정: %s%s" % ("팀 YOLO" if kw.get("source") == "team_yolo" else "Roboflow", txt,
                                       " (새로 %d)" % len(evs) if evs else ""))   # [수정] 판정 출처 ([원본] "Roboflow 판정")
        elif msg == "look" and zone:
            found = kw.get("found") or []
            if B.pop("rf_last_ok", False):                          # [수정] Roboflow 또는 팀 YOLO 가 판정한 프레임: 감지는 위에서 보냄 (중복 방지)
                # [원본] if B.get("rf") and B.pop("rf_last_ok", False):
                ev(type="state", robot="robot1", state="실내 탐색", zone=zone,
                   event="집기 후보 %d개 (%s)" % (len(found), "Roboflow 외곽선+깊이" if kw.get("yolo") == "roboflow" else "로컬 YOLO 마스크"))
                return
            confs = yolo_confs(kw.get("yolo"))
            new = 0
            for i, c in enumerate(found):
                cx, cy = vf.xy(c)
                if nearest([kq for kqs in B["dets"].values() for kq in kqs], (cx, cy)) is not None:
                    continue                                          # 다시 둘러보다(또는 다른 문에서) 같은 물품을 또 본 경우
                iz = seat_zone((cx, cy))                              # 물품이 놓인 좌석
                key = "%s#%d" % (iz, len(B["dets"].get(iz, [])))
                B["dets"].setdefault(iz, []).append((key, (cx, cy)))
                B["det_world"][key] = np.asarray(c, float)[:2]
                B.setdefault("det_item", {})[key] = ITEM_KO.get(B["item_cls"], "생수")
                ev(type="detection", zone=iz, item=ITEM_KO.get(B["item_cls"], "생수"),
                   confidence=confs[i] if i < len(confs) else None, pos=[round(cx, 3), round(cy, 3), 0.0], _key=key)
                new += 1
            ev(type="state", robot="robot1", state="실내 탐색", zone=zone,
               event="손목 카메라 YOLO: %s → 차 안 물품 %d개%s" % (kw.get("yolo") or "-", len(found), " (새로 %d)" % new if new else ""))
        elif msg == "grasp plan" and zone:
            ev(type="state", robot="robot1", state="집기 계획", zone=zone,
               event="팔 %.2f m, 리프트 %.2f m, 여유 베이스 %.3f / 손가락 %.3f m" % (
                   kw["ext"], kw["lift"], kw["clear"]["base"], kw["clear"]["grip"]))
        elif msg == "handover":
            ok = bool(kw.get("success"))
            det = _ensure_det(kw.get("item"), zone, kw.get("cls"))      # [수정 2026-12-03] 같은 이름 감지에 붙임
            det_ev = dict(type="retrieval", ok=ok, reason=None if ok else "낙하", zone=det[1] if det else zone,
                          item=RF_ITEM.get(kw.get("cls"), ("생수",))[0])   # [수정] 물품 이름 ([원본] item="생수")
            if det and B["det_ids"].get(det[0]):
                det_ev["detection_id"] = B["det_ids"][det[0]]
            ev(**det_ev)
            d = kw.get("detail") or {}
            ev(type="state", robot="robot2", state="대기", event="바구니 %s (바구니 중심에서 %s mm)" % (
                "안에 들어감" if ok else "밖으로 떨어짐", d.get("item_to_basket_center_mm", "-")))
        elif msg.endswith("물품 건너뜀"):
            det = _ensure_det(kw.get("item"), zone, kw.get("cls"))   # [병합 2026-12-03] 팀 변경: 클래스 전달
            # [수정 2026-12-03 사용자] 물품 이름을 실제 클래스로 ([이전] item="생수" 고정 -> 썬연료를 못 집어도 '생수'로 나감)
            item_ko = RF_ITEM.get(kw.get("cls"), (ITEM_KO.get(kw.get("cls"), "생수"),))[0]
            reason = retrieval_reason(kw.get("why"))
            det_ev = dict(type="retrieval", ok=False, reason=reason, zone=det[1] if det else zone, item=item_ko)
            if det and B["det_ids"].get(det[0]):
                det_ev["detection_id"] = B["det_ids"][det[0]]
            ev(**det_ev)
            ev(type="state", robot="robot1", state="건너뜀", zone=det[1] if det else zone,
               event="못 집음: %s" % str(kw.get("why", ""))[:80])
            # [수정 2026-12-03 사용자] 로봇이 못 집는 자리(도달 불가: 집기 자세 없음, 팔이 안 닿음 등)는 물품이 차에 남으므로 관리자에게 알림.
            #   UI 서버 회수 사유는 4개로 고정(service.RETRIEVAL_REASONS)이라 사유는 '도달 불가' 그대로, 알림(alert)은 종류·문구가 자유.
            #   낙하·파지 실패는 기존 사유로만 보냄. [이전] 알림 없음
            if reason == "도달 불가":
                z_ = det[1] if det else zone
                ev(type="alert", kind="관리자 확인 필요", zone=z_,
                   message="집기 불가: %s %s (%s)" % (NS["REF_ZONE_NAME"].get(z_, z_ or "-"), item_ko, str(kw.get("why", ""))[:60]))
        elif msg in ("nav blocked", "no path", "lynx blocked on its path") or msg.startswith("tilt"):
            ev(type="state", robot="robot1", state=STATE_KO.get(NS["AUTO"].get("state"), "-"), zone=zone, event=msg)

    def _ensure_det(item_world, zone, cls=None):
        """회수/건너뜀 대상 물품의 감지 기록이 없으면 먼저 만든다 (Roboflow 가 못 보고 로컬 YOLO 만 본 생수 등).
        반환 (detection key, zone). cls: 물품 종류 (같은 이름 감지 우선, 새로 만들 때 이름·등급)"""
        name, grade = RF_ITEM.get(cls, ("생수", "정상"))
        det = _det_for(item_world, name if cls in RF_ITEM else None)
        if det is not None or item_world is None:
            return det
        xy = B["vf"].xy(item_world)
        iz = seat_zone(xy)
        key = "%s#local%d" % (iz, len(B["det_world"]))
        B["det_world"][key] = np.asarray(item_world, float)[:2]
        B["dets"].setdefault(iz, []).append((key, xy))
        B.setdefault("det_item", {})[key] = name
        ev(type="detection", zone=iz, item=name, grade=grade, confidence=None,
           pos=[round(xy[0], 3), round(xy[1], 3), 0.0], _key=key)
        ev(type="state", robot="robot1", state="실내 탐색", zone=iz, event="로컬 YOLO 로 찾은 %s 기록 (Roboflow 미감지)" % name)
        # [원본] item="생수", grade="정상", event="로컬 YOLO 로 찾은 생수 기록 (Roboflow 미감지)"
        return key, iz

    def _det_for(item_world, name=None):
        """세계 좌표 물품 -> (detection key, zone). name 이 있으면 같은 이름 감지만 (없으면 이름 무관 가장 가까운 것).
        [수정 2026-12-03] 이름 무관이면 썬연료 회수가 같은 자리 도검류 오검출 기록에 붙음"""
        if item_world is None:
            return None
        best, bd = None, 0.12
        names = B.get("det_item", {})
        for key, w in B["det_world"].items():
            if name is not None and names.get(key) not in (None, name):
                continue
            d = float(np.linalg.norm(w - np.asarray(item_world, float)[:2]))
            if d < bd:
                best, bd = key, d
        return (best, best.split("#")[0]) if best else None

    async def build_scene():
        B["status"] = "장면 만드는 중"
        old_link = B.pop("lynx_handover", None)
        if old_link is not None:
            old_link.close()
        NS = {"__name__": "auto_ns"}
        builtins.AUTO_NS = NS
        exec(open(DOOR_SCRIPTS + "setup_auto.py").read(), NS)
        if B.get("ros"):
            from pc1_simulation.ros2_bridge.lynx_handover import LynxHandover

            NS["lynx_handover"] = B["lynx_handover"] = LynxHandover(NS, app)
        builtins.__dict__.get("VEH_APPROACH", {}).pop("path_world", None)   # [수정] 지난 검사의 경로가 라이다 화면에 남지 않게 ([원본] 없음)
        hook(NS)
        B["NS"] = NS
        B["vf"] = EstVehicleFrame(vehicle_frame(NS), NS)   # [수정 2026-12-03 사용자] est 좌표 입력을 정답 차량 기준으로
        B["seen_hinges"] = []
        await frames(30)                       # 새 스테이지가 화면 카메라를 다시 잡은 뒤에 옮긴다 (먼저 옮기면 되돌아감)
        set_view(B["vf"])
        B["scene_used"] = False

    async def announce_vehicle():
        """재생 -> Stretch 머리 라이다로 차·열린 문 확인 -> 정차 신호."""
        NS = B["NS"]
        B["status"] = "차량 정차 확인 중 (라이다)"
        tl.play()
        await frames(90)
        for _ in range(20):
            P = NS["lidar_scan"]()
            x, y, _ = NS["base_pose2d"]()
            car = NS["fit_car_and_doors"](P - [0, 0, NS["AUTO"].get("ground_z", 0.0)], (x, y), exclude_discs=NS["lynx_discs"](0.15))
            if car is not None and car["doors"]:
                B["vehicle_doors"] = len(car["doors"])
                ev(type="vehicle", stopped=True)
                B["status"] = "대기: UI 에서 검사 시작 (라이다 점 %d, 열린 문 %d)" % (len(P), len(car["doors"]))
                return True
            # [수정] 멀리서(차 뒤) 출발하면 옆면이 안 보여 위 방식이 실패함 -> 미션과 같은 차량 YOLO + 라이다 차 모델로 확인
            if "sense_vehicle" in NS:
                try:
                    m = await NS["sense_vehicle"](face_xy=None, tag="ui_announce")
                except Exception as e:
                    m = None
                    B["errors"].append(("announce sense_vehicle", str(e)))
                if m is not None:
                    B["vehicle_doors"] = len(getattr(m, "doors", []) or [])
                    ev(type="vehicle", stopped=True)
                    B["status"] = "대기: UI 에서 검사 시작 (차량 YOLO + 라이다, 열린 문 %d)" % B["vehicle_doors"]
                    return True
            # [원본] (없음 - 옆면 라이다 맞추기만)
            await frames(30)
        B["status"] = "차를 찾지 못함 (라이다)"
        return False

    async def run_inspection(iid):
        if B.get("scene_used"):
            await build_scene()
            await announce_vehicle()
        NS = B["NS"]
        B.update(iid=iid, zone=None, dets={}, det_world={}, det_ids={}, touches=set(), scene_used=True, rf_seen=[], rf_last_ok=False)
        original_wait = NS["sim_wait"]
        playback = B["playback"] = InspectionPlayback(
            tl, app.next_update_async, original_wait, lambda: NS["AUTO"].get("t", 0.0), ev,
        )
        pending = B.pop("pending_playback", None)
        if pending and pending[0] == iid:
            playback.request(pending[1], pending[2])
        # Roboflow 검사 서비스가 켜져 있으면 mission() 이 손목 프레임을 보내게 한다 (auto_mission.py 훅이 INSPECTION_UI_PORT 를 봄)
        st, _ = await asyncio.get_event_loop().run_in_executor(None, _http_rf, "/api/inspection")
        B["rf"] = st == 200
        if B["rf"]:
            os.environ["INSPECTION_UI_PORT"] = str(RF_PORT)
        else:
            os.environ.pop("INSPECTION_UI_PORT", None)
        B["item_cls"] = "water_bottle"
        B["status"] = "검사 중 #%d" % iid
        set_view(B["vf"])
        ev(type="state", robot="robot1", state="검사 시작", event="Isaac Sim mission() 시작 · 물품 판정: %s" % (
            "Roboflow (썬연료·도검류=위험, 생수·티슈=안전)" if B["rf"] else "로컬 YOLO (생수만, Roboflow 검사 서비스 꺼짐)"))
        # [수정] 정차는 announce_vehicle 이 이미 확인함 -> 차 기다리기 끄고 시작 (멀리서 출발하면 wait_for_car 의 옆면 맞추기가 실패), 양쪽 검사
        NS["sim_wait"] = playback.wait
        task = B["mission_task"] = asyncio.ensure_future(NS["mission"](wait_car=False, both_sides=True))

        def restore_wait(_task):
            NS["sim_wait"] = original_wait
            B.pop("playback", None)
            B.pop("mission_task", None)
            if B.get("lynx_handover") and B["alive"] and NS["AUTO"].get("lynx"):
                B["lynx_handover"].stop_motion()

        task.add_done_callback(restore_wait)
        # [원본] task = asyncio.ensure_future(NS["mission"]())
        last = {"s": None, "l": None, "zone": None}
        t_pose = 0.0
        t_chk = 0.0                                                    # [수정] UI [검사 중단] 확인 시각 ([원본] 없음)
        while not task.done():
            await frames(3)
            A = NS["AUTO"]
            now = time.monotonic()
            # [수정] UI 에서 [검사 중단]을 누르면 서버 상태가 '중단'이 됨 -> 1 s 마다 확인해서 미션을 멈춘다
            if now - t_chk >= 1.0:
                t_chk = now
                # [수정] ROS 2 연결이면 서버를 조회하지 않고 /inspection/command 의 stop 으로 판단
                if B.get("ros"):
                    aborted = B.get("abort_req") == iid
                else:
                    st_i, d_i = await asyncio.get_event_loop().run_in_executor(None, _http, "GET", "/api/inspections/%d" % iid)
                    insp = (d_i or {}).get("inspection", d_i) if isinstance(d_i, dict) else {}
                    aborted = st_i == 200 and isinstance(insp, dict) and insp.get("status") not in (None, "진행 중")
                    if st_i == 200 and isinstance(d_i, dict) and not aborted:
                        desired = d_i.get("playback") or {}
                        if not desired.get("confirmed"):
                            playback.request(desired.get("paused"), desired.get("revision"))
                # [원본] st_i, d_i = ... GET /api/inspections/<iid> ... if st_i == 200 and ... status not in (None, "진행 중"):
                if aborted:
                    task.cancel()
                    try:
                        A["drive"] = None
                        NS["lynx_hold"](backoff=False)
                        NS["move"](vlin=0.1, **NS["arm_targets"](ext=0.0))
                    except Exception as e:
                        B["errors"].append(("abort stop", str(e)))
                    B["aborted_by_ui"] = True
                    break
            # [원본] (없음)
            if playback.paused:
                continue
            if now - t_pose >= 0.2:                                   # 위치 5 Hz (실제 시간)
                t_pose = now
                try:
                    vf = B["vf"]
                    x, y, th = NS["base_pose2d"]()
                    lx, ly, lth = NS["lynx_pose"]()
                    rx, ry = vf.xy((x, y))
                    qx, qy = vf.xy((lx, ly))
                    st_ = round(float(A.get("t", 0.0)), 1)                  # [2026-12-03 사용자] 화면 시계용 시뮬 시간
                    ev(type="pose", robot="robot1", x=round(rx, 3), y=round(ry, 3), yaw=vf.yaw_deg(th), sim_t=st_)
                    ev(type="pose", robot="robot2", x=round(qx, 3), y=round(qy, 3), yaw=vf.yaw_deg(lth), sim_t=st_)
                except Exception as e:
                    B["errors"].append(("pose", str(e)))
            s = A.get("state")
            if s != last["s"] or B.get("zone") != last["zone"]:
                last["s"], last["zone"] = s, B.get("zone")
                ev(type="state", robot="robot1", state=STATE_KO.get(s, s or "-"), zone=B.get("zone"))
            lm = (A.get("lynx") or {}).get("mode")
            if lm != last["l"]:
                last["l"] = lm
                ev(type="state", robot="robot2", state=LYNX_KO.get(lm, lm or "대기"))
            try:
                ct = NS["contacts"]()
                for kind, d in (("car_touch", ct.get("car_touch") or {}), ("lynx_touch", ct.get("lynx_touch") or {})):
                    for pair in d:
                        if (kind, str(pair)) not in B["touches"]:
                            B["touches"].add((kind, str(pair)))
                            ev(type="alert", kind="차체 접촉", zone=B.get("zone"),
                               message="%s 접촉: %s" % ("차" if kind == "car_touch" else "Lynx", str(pair)[:80]))
            except Exception as e:
                B["errors"].append(("contacts", str(e)))
        # [수정] UI 에서 중단: 서버는 이미 '중단'. 미션이 멈출 때까지 잠깐 기다리고 끝 (done 은 다시 보내지 않음)
        if B.pop("aborted_by_ui", False):
            for _ in range(60):
                if task.done():
                    break
                await frames(2)
            ev(type="state", robot="robot1", state="중단", event="근무자가 검사를 중단함")
            B["last_result"] = {"error": "UI 에서 중단"}
            B["status"] = "검사 중단 #%d — UI 에서 조치(통과/차단)하면 다음 차량 준비" % iid
            B["iid"] = None
            return
        # [원본] (없음)
        res = task.result() if not task.cancelled() else {"error": "cancelled"}
        A = NS["AUTO"]
        if A.get("state") == "done":
            ev(type="state", robot="robot1", state="완료", event="넣음 %d개 / 건너뜀 %d개" % (
                (res or {}).get("picked_ok", 0), len((res or {}).get("skipped", []))))
            ev(type="done", status="완료")
        else:
            reason = (res or {}).get("error") or (A.get("error") or "오류").strip().splitlines()[-1]
            ev(type="done", status="중단", reason=str(reason)[:200])
        B["last_result"] = res
        B["status"] = "검사 끝 #%d — UI 에서 조치(통과/차단)하면 다음 차량 준비" % iid
        B["iid"] = None

    # [수정] ROS 2 연결 (UI_TRANSPORT=ros2): 서버를 조회하지 않고 /inspection/command 로 시작·조치를 받는다.
    #        start -> 검사 실행, released(조치 끝) -> 다음 차량 준비, stop -> run_inspection 이 abort_req 로 멈춤
    async def main_ros():
        B["t0"] = time.strftime("%Y-%m-%d %H:%M:%S")
        await build_scene()
        await announce_vehicle()
        while B["alive"]:
            await asyncio.sleep(0.2)
            try:
                cmd = B["poster"].cmds.get_nowait()
            except queue.Empty:
                continue
            c = cmd.get("cmd")
            if c == "start" and cmd.get("inspection_id") is not None and B.get("iid") is None:
                iid = int(cmd["inspection_id"])
                B["abort_req"] = None
                try:
                    await run_inspection(iid)
                except Exception:
                    import traceback
                    B["errors"].append(("run_inspection", traceback.format_exc()))
                    ev(type="done", inspection_id=iid, status="중단", reason="브리지 오류: 로그 확인")
                    B["iid"] = None
            elif c == "released" and B.get("iid") is None:
                if B.get("scene_used"):
                    await build_scene()
                    await announce_vehicle()
                else:
                    ev(type="vehicle", stopped=True)
    # [원본] (없음)

    async def main():
        B["t0"] = time.strftime("%Y-%m-%d %H:%M:%S")
        # [수정] 이전 브리지/Isaac 이 끊기며 남긴 '진행 중' 검사는 중단으로 닫는다 (UI 가 그 검사를 복구하며 입력 칸을 잠그는 문제)
        st, rows = await asyncio.get_event_loop().run_in_executor(None, _http, "GET", "/api/inspections")
        if st == 200 and isinstance(rows, list):
            for r in rows:
                if r.get("status") == "진행 중":
                    B["poster"].event(dict(type="done", inspection_id=r["id"], status="중단", reason="Isaac 브리지 재시작으로 끊김"))
                    B["handled"].add(r["id"])
        # [원본] (없음)
        await build_scene()
        st, _ = await asyncio.get_event_loop().run_in_executor(None, _http, "GET", "/api/checkpoint")
        if st != 200:
            B["status"] = "서버(%s)에 연결 못 함 — 서버를 켜면 계속" % SERVER
        await announce_vehicle()
        while B["alive"]:
            await asyncio.sleep(1.0)
            st, rows = await asyncio.get_event_loop().run_in_executor(None, _http, "GET", "/api/inspections")
            if st != 200 or not isinstance(rows, list):
                B["status"] = "서버(%s) 응답 없음 — 다시 시도 중" % SERVER
                continue
            todo = [r for r in rows if r["status"] == "진행 중" and r["id"] not in B["handled"]
                    and (r.get("started_at") or "") >= B["t0"]]
            if todo:
                r = min(todo, key=lambda r: r["id"])
                B["handled"].add(r["id"])
                try:
                    await run_inspection(r["id"])
                except Exception:
                    import traceback
                    B["errors"].append(("run_inspection", traceback.format_exc()))
                    ev(type="done", inspection_id=r["id"], status="중단", reason="브리지 오류: 로그 확인")
                    B["iid"] = None
                continue
            if B.get("scene_used"):                                    # 조치 끝 -> 정차 해제되면 다음 차량 준비
                st, cp = await asyncio.get_event_loop().run_in_executor(None, _http, "GET", "/api/checkpoint")
                if st == 200 and not cp.get("stopped"):
                    await build_scene()
                    await announce_vehicle()
            elif "대기" not in B["status"] and "검사" not in B["status"]:
                await announce_vehicle()
            # [수정] 검사 없이 조치(통과/차단)만 해서 정차가 꺼졌는데 장면(차)은 그대로면 정차를 다시 알린다
            else:
                st, cp = await asyncio.get_event_loop().run_in_executor(None, _http, "GET", "/api/checkpoint")
                if st == 200 and not cp.get("stopped") and "대기" in B["status"]:
                    ev(type="vehicle", stopped=True)
            # [원본] (없음)

    # 재생 중 1초마다 차량 기준 라이다 지도와 경로를 한 그림으로 보냅니다.
    async def view_loop():
        while B["alive"]:
            await asyncio.sleep(1.0)
            NS = B.get("NS")
            if NS is None or B.get("vf") is None or not tl.is_playing():
                continue
            try:
                A = NS["AUTO"]
                g = A.get("ground_z", 0.0)
                P = np.asarray(NS["lidar_scan"]())
                if len(P):
                    P = P[(P[:, 2] > g + 0.05) & (P[:, 2] < g + 2.0)]
                x, y, th = NS["base_pose2d"]()
                lx, ly, lth = NS["lynx_pose"]()
                rb = (A.get("kin") or {}).get("r_base", 0.21)
                pw = builtins.__dict__.get("VEH_APPROACH", {}).get("path_world")
                # [수정] 차 모델 윤곽선(파란 줄) 대신 민코프스키 확장 장애물을 실시간으로 (경로 계획과 같은 높이 층·여유),
                #        '마지막 경로 계획' 그림은 따로 보내지 않음. Lynx 는 주황 장애물과 구분되게 보라색.
                g3 = getattr(A.get("grid"), "pts3", None)
                Pc = np.asarray(g3) if g3 is not None and len(g3) else P
                if len(Pc):
                    Pc = Pc[Pc[:, 2] > g + 0.05]
                cobs = None
                if "_robot_layers" in NS and A.get("grid") is not None:     # [수정] 미션 시작 전(격자 없음)엔 건너뜀 ([원본] if "_robot_layers" in NS:)
                    cobs, _ = cobs_vehicle(B["vf"], Pc, NS["_robot_layers"](), th, margin=NS["PRM"].get("mk_margin", 0.08))
                png = render_lidar_view(B["vf"], P, robots=[((x, y), th, rb, (30, 80, 230)), ((lx, ly), lth, 0.42, (140, 60, 190))],
                                        path_w=pw, cobs=cobs)
                st_ko = STATE_KO.get(A.get("state"), A.get("state") or "대기") if B.get("iid") is not None else "검사 대기"
                cap = "%s · 라이다 점 %d" % (st_ko, len(P))
                B["poster"].view("lidar", png, cap)
                # [원본] vm = A.get("vehicle_model"); polys = [vm.frame.to_world(o) for o in vm.obstacles()] ...
                # [원본] png = render_lidar_view(..., ((lx, ly), lth, 0.42, (240, 140, 20))], path_w=pw, polys_w=polys)
                # [원본] (minkowski_*.png 가 새로 생기면 B["poster"].view("plan", ...) 로 보냄)
            except Exception as e:
                B["errors"].append(("view_loop", str(e)))

    B["view_task"] = asyncio.ensure_future(view_loop())
    # [원본] (없음)
    B["task"] = asyncio.ensure_future(main_ros() if B.get("ros") else main())   # [수정] ([원본] main())


# [수정] ROS 2 전송 (UI_TRANSPORT=ros2). Poster 와 같은 모양(event/capture/view/stop) 이라 나머지 코드는 그대로.
#   로봇 -> UI: std_msgs/String JSON  /inspection/{state,pose,detection,retrieval,alerts,done,vehicle,capture}
#               sensor_msgs/CompressedImage(png, frame_id=JSON 메타)  /inspection/capture_image, /inspection/view_image
#   UI -> 로봇: /inspection/command (String JSON: start / pause / resume / stop / released), /inspection/start (std_srvs/Trigger)
#   Isaac Sim 5.1 Kit 안 rclpy (isaacsim.ros2.bridge). ROS_DOMAIN_ID 가 없으면 115.
class RosPoster:
    TOPIC = {"state": "/inspection/state", "pose": "/inspection/pose", "detection": "/inspection/detection",
             "retrieval": "/inspection/retrieval", "alert": "/inspection/alerts", "done": "/inspection/done",
             "vehicle": "/inspection/vehicle", "capture": "/inspection/capture", "playback": "/inspection/playback"}

    def __init__(self, B):
        os.environ.setdefault("ROS_DOMAIN_ID", "115")
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.ros2.bridge")
        import omni.kit.app
        import rclpy
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        self.B, self.String, self.Img = B, String, CompressedImage
        self.views = {}
        self.cmds = queue.Queue()
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("isaac_inspection_robot")
        self.pub = {k: self.node.create_publisher(String, t, 10) for k, t in self.TOPIC.items()}
        self.img_pub = self.node.create_publisher(CompressedImage, "/inspection/capture_image", 5)
        self.view_pub = self.node.create_publisher(CompressedImage, "/inspection/view_image", 2)
        self.node.create_subscription(String, "/inspection/command", self._on_cmd, 10)
        self.node.create_service(Trigger, "/inspection/start", self._on_start_srv)
        self._sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            lambda _e: rclpy.spin_once(self.node, timeout_sec=0.0), name="vinsp.ui_ros2")
        B["ros"] = True

    def _on_cmd(self, msg):
        try:
            cmd = json.loads(msg.data)
        except ValueError:
            return
        action = cmd.get("cmd")
        if action == "stop":
            # 검사 중단(abort=True, 근무자 [검사 중단]·검사 종료)만 미션을 멈춘다. 위험 감지 때 서버가 보내는 stop(BR-16)은
            # 무시하고 끝까지 돈다 (시나리오 1: 위험물은 회수하고 나머지 문도 검사)
            if cmd.get("abort"):
                self.B["abort_req"] = cmd.get("inspection_id")         # run_inspection 이 1 s 안에 미션을 멈춤
            else:
                self.B.setdefault("ignored_stops", []).append(cmd.get("reason"))
            # [원본] self.B["abort_req"] = cmd.get("inspection_id")   (모든 stop 을 중단으로 처리 -> 위험물 발견 즉시 멈춤)
        elif action in ("pause", "resume"):
            iid, revision = cmd.get("inspection_id"), cmd.get("revision")
            if type(iid) is not int or type(revision) is not int:
                return
            playback = self.B.get("playback")
            if playback is not None and iid == self.B.get("iid"):
                playback.request(action == "pause", revision)
            elif self.B.get("iid") is None:
                pending = self.B.get("pending_playback")
                if pending is None or pending[0] != iid or pending[2] < revision:
                    self.B["pending_playback"] = (iid, action == "pause", revision)
        else:
            self.cmds.put(cmd)

    def _on_start_srv(self, req, resp):
        resp.success = self.B.get("iid") is None and "대기" in str(self.B.get("status"))
        resp.message = str(self.B.get("status"))
        return resp

    def event(self, ev):
        t = ev.get("type")
        if t not in self.pub:
            return
        body = {k: v for k, v in ev.items() if k not in ("type", "_key")}
        self.pub[t].publish(self.String(data=json.dumps(body, ensure_ascii=False, default=str)))
        self.B["sent"] += 1

    def _img(self, pub, data, meta):
        m = self.Img()
        m.header.frame_id = json.dumps(meta, ensure_ascii=False)
        m.format = "png"
        m.data = bytes(data)
        pub.publish(m)

    def capture(self, iid, zone, kind, png_path):
        with open(png_path, "rb") as f:
            self._img(self.img_pub, f.read(), {"inspection_id": iid, "zone": zone, "kind": kind})

    def view(self, name, data, caption=""):
        self._img(self.view_pub, data, {"name": name, "caption": caption})

    def stop(self):
        self._sub = None
        try:
            self.node.destroy_node()
        except Exception:
            pass
# [원본] (없음)


def start():
    import builtins
    old = builtins.__dict__.get("UI_BRIDGE")
    if old:
        old["stop"]()
    B = dict(alive=True, status="시작", errors=[], sent=0, handled=set(), iid=None, zone=None, dets={}, det_world={},
             det_ids={}, touches=set(), seen_hinges=[], server=SERVER)
    # [수정] UI_TRANSPORT=ros2 면 ROS 2, 아니면 HTTP ([원본] B["poster"] = Poster(B))
    B["poster"] = RosPoster(B) if os.environ.get("UI_TRANSPORT", "http").lower() == "ros2" else Poster(B)

    def stop():
        B["alive"] = False
        for key in ("task", "view_task", "mission_task"):
            task = B.get(key)
            if task and not task.done():
                task.cancel()
        link = B.pop("lynx_handover", None)
        try:
            if link is not None:
                link.close()
        finally:
            B["poster"].stop()
            B["status"] = "꺼짐"
    B["stop"] = stop
    builtins.UI_BRIDGE = B
    _install(B)
    # [수정] 연결 방식 표시 ([원본] print("[ui-bridge] 시작: 서버 %s, 상태 UI_BRIDGE['status']" % SERVER))
    print("[ui-bridge] 시작: %s, 상태 UI_BRIDGE['status']" % (
        "ROS 2 (ROS_DOMAIN_ID=%s, /inspection/*)" % os.environ.get("ROS_DOMAIN_ID") if B.get("ros") else "HTTP 서버 %s" % SERVER))
    return B


if __name__ != "isaac_ui_bridge_test":
    try:
        import omni.kit.app  # noqa: F401  (Kit 안에서만 자동 시작)
        UI_BRIDGE = start()
    except ImportError:
        pass
