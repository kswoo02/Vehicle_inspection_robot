"""자율 회수 임무 (상태 머신). setup_auto.py 가 exec 한 뒤 실행:

    import asyncio; AUTO_TASK = asyncio.ensure_future(mission())
    auto_status()          # 진행 상황
    AUTO["abort_req"] = True   # 중단

흐름 (고정 좌표 없음 - 모두 센서에서 계산):
  1 SCAN      머리 라이다 360도 -> 점유 격자, 로봇 쪽 차 옆면/열린 문/개구부 추정
  2 문마다    가까운 문부터: 개구부 앞으로 이동 -> 손목 카메라로 안을 봄 -> 보이는 물품을 하나씩 집어 Lynx 에 넣음
              -> 다시 봄 -> 더 없으면(또는 못 집는 것만 남으면) 다음 문
  3 반대편    로봇 쪽 문을 다 돌면 차 끝을 돌아 반대편으로: 차 끝에서 다시 스캔해 차 폭을 재고,
              반대편 옆면/문을 새로 추정해 같은 방식으로 반복
  집기       yaw x 팔 길이 탐색(베이스/팔/손가락 여유 최대 + 문 밖 직선 진입 + 진입점에서 돌 수 있는지)
              -> 진입점까지 리프트 최저로 이동(코가 열린 문 아래로 지나감) -> 돌아서 리프트 올림 -> 직선 진입 -> 잡기 확인
  넣기       들어온 직선으로 후진 -> 리프트 낮춤 -> (좁으면 Lynx 쪽 넓은 곳까지 이동) -> Lynx 쪽으로 회전
              -> 물품을 테두리 위로 -> Lynx 호출(몸체 간격 유지) -> 머리 카메라로 바구니 측정 -> 정렬 -> 놓기
Lynx: 이동 구간은 RGB-D 추종(좁은 곳은 들어가지 않고 대기), 작업 중에는 작업 반경 밖에서 대기,
      Stretch 경로를 막으면 비켜 줌.
"""
import builtins
import math
from contextlib import asynccontextmanager

import numpy as np

CLASS_TO_PRIM = {"water_bottle": "WaterBottle", "tissue_roll": "TissueRoll", "sunfuel": "SunFuel", "dagger": "Dagger"}
# [원본] CLASS_TO_PRIM = {"water_bottle": "WaterBottle", "tissue_roll": "TissueRoll"}


# ----------------------------------------------------------------------------------------------
# 공통
# ----------------------------------------------------------------------------------------------
def auto_status():
    D = AUTO.get("drive") or {}
    L = AUTO.get("lynx") or {}
    fl = AUTO.get("follow_log", [])
    moving = [r[1] for r in fl if r[4] > 0.05 and r[2] == "follow"]
    R_ = AUTO.get("report") or {}
    return dict(state=AUTO.get("state"), t=round(AUTO.get("t", 0.0), 1), mode=AUTO.get("mode"),
                door=AUTO.get("door_tag"), drive=D.get("status"), drive_tag=D.get("tag"), lynx=L.get("mode"),
                lynx_why=L.get("why"), picked=len(R_.get("picked", [])), skipped=len(R_.get("skipped", [])),
                follow_range_moving=(round(min(moving), 2), round(max(moving), 2)) if moving else None,
                work_violation=AUTO.get("work_violation", 0), max_tilt=round(AUTO.get("max_tilt", 0.0), 2),
                car_touch=contacts().get("car_touch"), lynx_touch=contacts().get("lynx_touch"), result=AUTO.get("result"),
                last=[(r["t"], r["msg"]) for r in AUTO.get("log", [])[-6:]], error=AUTO.get("error"))


def _car_touch_count():
    return sum(v["n"] for v in contacts()["car_touch"].values())


def body_profile(K, pad=0.03):
    """지면 기준 높이 띠별 반지름: 베이스(r_base) / 마스트 / 머리. 띠 사이 틈 없이 잇는다."""
    off = K["base_z"] - AUTO.get("ground_z", 0.0)
    (b_lo, b_hi, _), (m_lo, m_hi, r_m), (h_lo, h_hi, r_h) = AUTO["geo"]["body_profile"]
    c_lo, c_hi, r_c = (AUTO["geo"].get("carriage") or (b_hi, b_hi, r_m))[:3]
    c_top = c_hi + off + 0.12 + pad                                  # 이동 리프트(최대 약 0.12 m)일 때 캐리지 윗면
    out = [(0.0, b_hi + off + pad, K["r_base"]),
           (b_hi + off + pad, c_top, max(r_c, r_m)),                  # 이동 중 캐리지 높이
           (c_top, h_lo + off - pad, r_m),
           (h_lo + off - pad, h_hi + off + 0.05, r_h)]
    log("body profile", bands=[(round(a, 2), round(b, 2), round(c, 3)) for a, b, c in out])
    return out


async def set_lynx_mode(kind):
    """Stretch에서 Lynx의 추종, 정지, 작업 대기를 요청한다."""
    link = globals().get("lynx_handover")
    if link is None:
        if kind == "follow":
            lynx_follow()
        else:
            lynx_hold(backoff=(kind == "hold"))
        return
    if kind == "hold" and link.visual:
        status = await link.request("hold", timeout=5)
        refresh_lynx_observation()
        measured = lynx_observation(max_age=1.0)   # [수정 2026-12-03] 지금 관측만 (25 s 전 인계 때 카메라 값으로 "작업 범위 안" 오판 -> 미션 중단)
        if (status == "done" and measured is not None
                and math.dist(measured["center"], base_pose2d()[:2]) < AUTO["r_work"]):
            raise RuntimeError("Lynx가 팔 작업 범위 안에서 정지함")
    else:
        fields = {"backoff": True} if kind == "hold" else {}
        status = await link.request(kind, timeout=5, **fields)
    log("lynx command", command=kind, status=status)
    if status != "done":
        raise RuntimeError(f"Lynx {kind} 명령 실패 ({status})")


@asynccontextmanager
async def pause_lynx_for_scan():
    """제자리에서 스캔하는 동안 추종을 멈추고 스캔이 끝나면 재개한다."""
    pause = ((AUTO.get("lynx") or {}).get("mode") == "follow"
             and (AUTO.get("drive") or {}).get("status") != "run")
    if pause:
        await set_lynx_mode("stop")
    yield
    if pause:
        await set_lynx_mode("follow")


# [수정] JT128: 새 한 바퀴를 기다린 뒤 읽는다 (full/half 해상도 구분 없음 - 실제 센서는 항상 같은 해상도)
@pause_lynx_for_scan()
async def scan_update(full=False):
    await lidar_fresh()
    P = lidar_scan()
# [원본]
# async def scan_update(full=False):
#     az = PRM["lidar_az"]
#     if not full:
#         PRM["lidar_az"] = max(120, az // 2)
#     try:
#         P = lidar_scan()
#     finally:
#         PRM["lidar_az"] = az
    AUTO["grid"].add_points(P)
    AUTO.setdefault("scan_pts", []).append(P)
    return P


def travel_lift():
    """이동 높이 (팔 접음): 팔이 베이스를 뚫지 않는 최저 리프트 (calibrate_lift_floor 실측, 약 0.09 m).
    물품을 들고 있으면 물품 바닥이 바닥에서 4 cm 이상 뜨게 (둘 중 큰 값).
    [2026-12-01 정리] [원본] 빈손 0.0 / 들고 있으면 max(0, 바닥 + 4 cm + hang - ...) -> 손목이 베이스 윗면 아래로 6.8 cm 관통"""
    K = AUTO["kin"]
    floor = (T_.get("lift_floor") or {}).get("lift_min", 0.0)
    held = AUTO.get("held")
    if not held:
        return floor
    hang = held["plan"]["z"] - held["item"]["z_bot"]
    return max(floor, AUTO["grid"].ground + 0.04 + hang - K["base_z"] - K["PAD_DZ"])


async def to_travel():
    await fold_arm()
    q = q_named()
    tl = travel_lift()
    if abs(q["lift_joint"] - tl) > 0.01:
        await joints(vlin=0.12, **arm_targets(lift=tl))


async def fold_arm():
    q = q_named()
    if sum(q[j] for j in ARM_J) > 0.01:
        await joints(vlin=0.08, **arm_targets(ext=0.0))


# ----------------------------------------------------------------------------------------------
# 주행
# ----------------------------------------------------------------------------------------------
async def lynx_yield(path):
    """Lynx 가 Stretch 경로를 막고 있으면, 경로에서 충분히 떨어진 가까운 빈 곳으로 비켜 준다."""
    if AUTO.get("lynx_visual") or lynx_follow_command() is None:
        return False
    G = AUTO["geo"]
    K = AUTO["kin"]
    g = AUTO["grid"]
    lp = lynx_pose()
    half_w = (G["lynx_hi"][1] - G["lynx_lo"][1]) / 2
    P = np.array(path)
    best = None
    for r in np.arange(0.5, 3.01, 0.25):
        for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            q = np.array(lp[:2]) + r * np.array([math.cos(a), math.sin(a)])
            if not g.inside(q) or g.clearance(q) < G["r_lynx"] + 0.05:
                continue
            d = np.min(np.linalg.norm(P - q, axis=1))
            if d < K["r_base"] + G["r_lynx"] + 0.25:
                continue
            best = q
            break
        if best is not None:
            break
    if best is None:
        return False
    lpath = plan_path(g, lp[:2], best, half_w, margin=0.05,
                      discs=[((base_pose2d()[0], base_pose2d()[1]), K["r_base"] + G["r_lynx"])])
    if lpath is None:
        return False
    log("lynx yields", to=np.round(best, 2).tolist())
    yaw = math.atan2(lpath[-1][1] - lpath[-2][1], lpath[-1][0] - lpath[-2][0]) if len(lpath) > 1 else lp[2]
    lynx_goto(lpath, yaw, require_follow=True)
    await sim_wait(lambda: AUTO["lynx"]["status"] != "run", timeout=60)
    reached = AUTO["lynx"]["status"] == "done"
    lynx_hold(backoff=False)
    return reached


async def nav(goal_xy, goal_yaw, r_plan=None, vmax=None, timeout=120.0, tag="", tries=4, face_path=True, margin=None):
    """경로 계획 -> 주행. 주행 중 라이다 갱신, 막히면 다시 계획. Lynx 가 막으면 비키게 한다.
    face_path=False: 처음부터 목표 방향을 보고 옆걸음 (문 사이 좁은 곳에서 코를 돌리지 않으려고)."""
    K = AUTO["kin"]
    r_plan = r_plan or K["r_base"]
    if margin is None:                                              # 목표가 좁은 곳이면 그 자리 여유만큼만 요구
        # [복사본 2026-12-01 레거시 잔재 수정 A] 하한 3 cm (레거시, 느린 명령도 기어가던 시절 값) -> 주행이 실제로 달릴 수 있는 여유.
        #   주행: 여유 c 에서 명령 = (c - 정지선)/(감속띠) x vmax, 바퀴 최소 속도 v_min 아래면 막힘 -> c_drive = 정지선 + v_min/vmax x 감속띠 (+1 cm)
        #   [원본] margin = float(np.clip(AUTO["grid"].clearance(goal_xy) - r_plan - 0.01, 0.03, PRM["nav_margin"]))
        _vtop = vmax or PRM["vmax"]
        c_drive = PRM["stop_clear"] + PRM["v_min"] / _vtop * (PRM["slow_clear"] - PRM["stop_clear"]) + 0.01
        margin = float(np.clip(AUTO["grid"].clearance(goal_xy) - r_plan - 0.01, min(c_drive, PRM["nav_margin"]), PRM["nav_margin"]))
    await to_travel()
    for k in range(tries):
        # [수정] 정지선 안쪽에서 출발하면 바로 막힌다 -> 먼저 빠져나오기 ([원본] 없음)
        x, y, th = base_pose2d()
        if footprint_clear(AUTO["grid"], (x, y, th), K["r_base"], nose=nose_now()) < PRM["stop_clear"] + 0.02 and escape_start():
            await sim_wait(lambda: AUTO.get("escape") is None, timeout=5.0)
        x, y, th = base_pose2d()
        path = plan_path(AUTO["grid"], (x, y), goal_xy, r_plan, margin=margin, discs=lynx_discs(0.05))
        if path is None:
            free = plan_path(AUTO["grid"], (x, y), goal_xy, r_plan, margin=margin)
            if free is not None and await lynx_yield(free):
                continue
            log("no path", tag=tag, goal=np.round(goal_xy, 3).tolist())
            return False
        log("path", tag=tag, n=len(path), length=round(path_length(path), 2), attempt=k)
        D = nav_start(path, goal_yaw, vmax=vmax, tag=tag, face_path=face_path,
                      stop=(0.012 if margin < PRM["nav_margin"] else None))      # 좁은 목표: 아주 천천히, 1.2 cm 에서 정지
        t_end = AUTO["t"] + timeout
        replan = False
        while True:
            t_next = AUTO["t"] + PRM["rescan_period"]
            await sim_wait(lambda: D["status"] != "run" or AUTO["t"] >= t_next, timeout=PRM["rescan_period"] + 1)
            if D["status"] == "done":
                return True
            if D["status"] == "lynx_wait_timeout":
                log("lynx close follow timeout", tag=tag)
                raise RuntimeError(f"Lynx 추종이 끊겨 반대편 이동을 중단함 ({tag})")
            if D["status"] in ("blocked", "tilt") or AUTO["t"] > t_end:
                replan = True
                break
            await scan_update()
            g = AUTO["grid"]
            xx, yy, _ = base_pose2d()
            rem = [np.array([xx, yy])] + D["path"]
            for a, b in zip(rem[:-1], rem[1:]):
                n = max(2, int(np.linalg.norm(b - a) / g.res))
                if any(g.clearance(a + (b - a) * t) < r_plan + margin * 0.5 for t in np.linspace(0, 1, n)[1:-1]):
                    replan = True
                    break
            if replan:
                log("path blocked by new scan -> replan", tag=tag)
                AUTO["drive"]["status"] = "stop"
                break
        if D["status"] == "tilt":
            await sim_sleep(1.0)
        await scan_update(full=True)
    return False


async def back_off_after_skip(tag, need=0.10, max_back=0.50):
    """[수정 2026-12-02 사용자] 물품을 건너뛸 때 집기 자리(문턱에 바짝)에서 보고 있던 방향 반대로 똑바로 뒤로 빠진다.
    실측: 눕힌 도검류 집기 자세 실패 후 몸 앞(팔 기둥 아래, 높이 0.31~0.44 m)이 문턱 선 안 4.4 cm 인 채로 복귀 출발
    -> 여유 -0.05 로 경로 막힘, escape 4회(16방향 8 cm, 옆으로만 고름) 실패 -> 복귀 실패.
    몸+코 여유(footprint_clear)가 need 이상 되는 곳까지 5 cm 씩 (최대 max_back). 이미 충분하면 아무것도 안 함."""
    K, g = AUTO["kin"], AUTO["grid"]
    x, y, th = base_pose2d()
    nose = nose_now()
    here = np.array([x, y])
    c0 = float(footprint_clear(g, (x, y, th), K["r_base"], nose=nose))
    if c0 >= need:
        return
    await to_travel()
    back = -np.array([math.cos(th), math.sin(th)])
    target, best = None, (c0, here)
    for d in np.arange(0.05, max_back + 1e-6, 0.05):
        p = here + d * back
        c = float(footprint_clear(g, (p[0], p[1], th), K["r_base"], nose=nose))
        if c > best[0]:
            best = (c, p)
        if c >= need:
            target = p
            break
    target = best[1] if target is None else target
    log("skip back_off", tag=tag, clear_before=round(c0, 3), back=round(float(np.linalg.norm(target - here)), 3))
    if np.linalg.norm(target - here) > 0.01:
        await straight(target, th, 0.08, nose=None, final=True, tag="skip_back_off")
    x, y, th = base_pose2d()
    log("skip back_off done", tag=tag, clear_after=round(float(footprint_clear(g, (x, y, th), K["r_base"], nose=nose_now())), 3))


async def straight(goal_xy, goal_yaw, vmax, nose="auto", final=False, tag=""):
    """짧은 직선 이동 (집기 진입/빠짐, 제자리 회전). 방향은 목표 yaw 유지."""
    D = nav_start([np.array(base_pose2d()[:2]), np.asarray(goal_xy, float)], goal_yaw, vmax=vmax, nose=nose,
                  final=final, tag=tag, face_path=False)
    await sim_wait(lambda: D["status"] != "run", timeout=60)
    if D["status"] != "done":
        x, y, th = base_pose2d()
        log("straight not done", tag=tag, status=D["status"], min_clear=round(D.get("min_clear", 9), 3),
            err_xy=round(math.hypot(goal_xy[0] - x, goal_xy[1] - y), 3), err_yaw_deg=round(math.degrees(wrap(goal_yaw - th)), 2))
        D["status"] = "stop"
    return D["status"] == "done"


# ----------------------------------------------------------------------------------------------
# 보기 / 집기
# ----------------------------------------------------------------------------------------------
def look_pose(car, door):
    """개구부 앞 둘러보기 자세: 손목 카메라 화각이 개구부 폭을 덮는 거리 (YOLO 학습 시점과 비슷하게 최소 1.1 m).
    벽 등으로 자리가 없으면 가까운 빈 곳."""
    K = AUTO["kin"]
    hfov = PERC["hfov"]("wrist")                                  # [2026-12-01] 손목 카메라 사양 ([원본] PERC FOCAL = 레거시 D415)
    d_cam = max(door["opening_width"] / 2 / math.tan(hfov / 2) + 0.1, 1.1)
    p = door["opening_center"] + car["n"] * (d_cam + K["PAD_X0"])
    yaw = math.atan2(-car["n"][1], -car["n"][0])
    need = K["r_base"] + PRM["nav_margin"]
    g = AUTO["grid"]
    if not g.inside(p) or g.clearance(p) < need:
        p = nearest_free(g, p, need, search=1.0, prefer_dir=yaw)
    return p, yaw


def inside_car(car, xy, margin=0.02):
    """차 안이고, 이 옆면에서 팔이 닿을 수 있는 깊이인지 (더 깊으면 반대편 문 담당)."""
    K = AUTO["kin"]
    v = (np.asarray(xy) - car["side_c"]) @ car["n"]
    reach = K["PAD_X0"] + K["ext_max"] - K["r_base"] - PRM["m_base"] + 0.10
    return -reach < v < -margin


async def raise_safely(lift, tag="raise"):
    """리프트를 올리고 내리는 동안 코가 지나는 높이 전체가 비어 있는 자리를 찾아 (뒤/옆으로 조금) 옮긴 뒤 움직인다.
    그런 자리가 없으면 움직이지 않고 False."""
    K = AUTO["kin"]
    g = AUTO["grid"]
    x, y, th = base_pose2d()
    z_now = float(pad_world()[0][2])
    z_to = K["base_z"] + K["PAD_DZ"] + lift
    fwd = np.array([math.cos(th), math.sin(th)])
    left = np.array([-fwd[1], fwd[0]])
    cands = sorted(((b, l) for b in np.arange(0.0, 0.61, 0.05) for l in (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3)),
                   key=lambda t: math.hypot(*t))
    for bk, lt in cands:
        p = np.array([x, y]) - fwd * bk + left * lt
        if sweep_clear(g, p, th, K, z_now, z_to) < 0.05 or g.clearance(p) - K["r_base"] < 0.05:   # 문 유리 충돌체(볼록 껍질)가 센서 점보다 두꺼움
            continue
        line_ok = all(footprint_clear(g, (q[0], q[1], th), K["r_base"], nose=nose_now()) >= 0.03
                      for q in (np.array([x, y]) + (p - np.array([x, y])) * t for t in np.linspace(0, 1, 8)))
        if not line_ok:
            continue
        if bk > 0 or lt != 0:
            log("move before lift change", tag=tag, back=round(float(bk), 2), side=round(float(lt), 2))
            if not await straight(p, th, 0.08, tag="lift_spot"):
                continue
        await joints(vlin=0.12, **arm_targets(lift=lift, ext=0.0, yaw=0.0, pitch=0.0, roll=0.0))
        return True
    log("리프트를 움직일 자리 없음", tag=tag, lift=round(lift, 2))
    return False


async def look_items(item_cls, car, shift=True):
    """손목 카메라 YOLO -> 물품 원통들(차 안에 있는 것만). 못 찾으면 옆으로 조금씩 옮겨 다시 본다
    (문 위치 추정이 20~30 cm 틀리면 열린 문짝이 시야를 가릴 수 있음 - 검증에서 확인)."""
    items = await _look_here(item_cls, car)
    if items or not shift:
        return items
    K = AUTO["kin"]
    x0, y0, th = base_pose2d()
    for side in (0.3, -0.3, 0.55, -0.55):
        p = np.array([x0, y0]) + car["u"] * side
        if AUTO["grid"].clearance(p) - K["r_base"] < 0.08:
            continue
        await to_travel()
        if not await straight(p, th, 0.10, tag="look_shift"):
            continue
        items = await _look_here(item_cls, car)
        if items:
            return items
    return []


TOP_LOOK_PITCH = 0.52   # [2026-12-02] 대검(눕힌 물체) 찾기용 손목 30° (잡을 때는 reach_top 45°)


async def _look_here(item_cls, car):
    # [2026-12-02] 손목 수평(0°)으로 세 높이를 봐도 못 찾으면, 리프트를 올리고 손목을 30° 숙여 한 번 더 본다.
    #   눕힌 대검은 수평 시야에서 끝 쪽에서 보여 작게 찍히거나 화면 아래로 빠져 YOLO 가 거의 못 잡음 (시험: 0° 6회 0, 30° 에서 검출).
    #   이 단계에서 찾은 것은 대검(잡는 방식 top)만 돌려준다 -> 썬연료 등 다른 물품 동작은 그대로.
    #   [이전] for dl in (0.0, 0.20, -0.20):
    from pc1_simulation.navigation import item_policy as _IPl
    # [수정 2026-12-02 사용자] 문당 3번만 본다: 기본 높이 수평, 낮은 높이 수평, 높은 높이 + 손목 30° 숙임(눕힌 물체용 유지).
    #   (높은 높이 수평 보기 1번을 뺌 - 숙인 보기가 같은 높이에서 아래쪽까지 같이 봄)
    # [원본] for dl, wp in ((0.0, 0.0), (0.20, 0.0), (-0.20, 0.0), (0.20, TOP_LOOK_PITCH)):
    for dl, wp in ((0.0, 0.0), (-0.20, 0.0), (0.20, TOP_LOOK_PITCH)):
        if not await raise_safely(PRM["look_lift"] + dl, tag="look"):
            continue
        if wp:
            grip_off(); command(**{j: GRIP_MAX for j in GRIP_J})        # 그리퍼 활짝: 오므린 손가락이 손목 카메라에서 대검을 가림 (점 69 vs 459)
            await joints(vrot=0.5, **arm_targets(pitch=wp))
            await sim_sleep(0.5)
        await sim_sleep(0.5)
        fr = await capture(("wrist", "head"))
        # [수정] Roboflow 위험/안전 판정: 손목 RGB 를 검사 서비스(inspection_rf/server.py)로 보낸다 (팀 패키지 연동)
        # [수정] 팀 YOLO 를 로컬 서버로 쓰므로 Roboflow 클라우드는 기본으로 끔 (PRM["use_roboflow"]=True 로 켬)
        inspection = AUTO.get("inspection_bridge") if PRM.get("use_roboflow", False) else None
        # [원본] inspection = AUTO.get("inspection_bridge")
        ticket = inspection.submit(fr["wrist"]["rgb"], AUTO.get("door_tag")) if inspection else None
        # [원본] (없음)
        valid = float(np.isfinite(fr["wrist"]["depth"]).mean())
        if valid < 0.2:
            log("warning: 손목 깊이 영상이 대부분 비어 있음", valid=round(valid, 2))
        for n in ("wrist", "head"):
            AUTO["grid"].add_points(depth_points(fr[n]))
        masks = PERC["item_masks_yolo"](fr["wrist"])
        save_image("look_%s_wrist_lift%.2f" % (AUTO.get("door_tag"), PRM["look_lift"] + dl), fr["wrist"]["rgb"],
                   [m for ms in masks.values() for m in ms])
        save_image("look_%s_head" % AUTO.get("door_tag"), fr["head"]["rgb"])
        # [수정] Roboflow 결과: 모든 감지(위험·안전)를 "inspection result" 로 기록 -> UI 브리지가 감지 이벤트로 보냄.
        #        집기 대상 클래스(item_cls)는 Roboflow 외곽선/박스 + 손목 깊이로 3D 후보를 만들고(inspection_pose.localize),
        #        차 안이면 그것을 쓴다. 응답이 없거나 후보가 없으면 아래 로컬 YOLO 경로를 그대로 쓴다.
        if ticket is not None:
            inference = await inspection.result(ticket)
            observations, candidates = AUTO["inspection_localize"](fr["wrist"], inference, masks, PERC, item_cls)
            AUTO["inspection_observations"] = observations
            log("inspection result", ok=inference is not None,
                detections=[{k: d.get(k) for k in ("class", "label_ko", "level", "confidence")}
                            for d in (inference or {}).get("detections", [])],
                observations=observations)
            cloud_items = [it for it in candidates if inside_car(car, it["center"])]
            if cloud_items:
                log("look", lift=round(PRM["look_lift"] + dl, 2), yolo="roboflow",
                    found=[np.round(i["center"], 3).tolist() for i in cloud_items])
                return cloud_items
        # [원본] (없음)
        # [수정] 팀 YOLO 4 클래스 -> 물품마다 위치(손목 깊이) + 판정(item_policy). 감지는 모두 UI 로 보내고(inspection result),
        #        회수 대상(시나리오 1: 위험물)만 돌려준다. 안전 물품은 보고만 한다.
        from pc1_simulation.navigation import item_policy as IP
        seen = []
        for c, conf, m in PERC["S"].get("yolo_items_dets", []):
            geo = PERC["item_geometry"]({c: [m]}, fr["wrist"])
            if c not in geo:                                           # [bench 2026-12-01] 얇은 물체(칼날)는 가장자리 깎기 뒤 점이 모자라 빠짐
                _me = measure_item(fr["wrist"], m)                     #   -> 넓힌 마스크 + 깊이 띠 측정(item_measure)으로 위치만
                if _me is None and IP.grasp_mode(c) == "top":
                    # [2026-12-02] 대검은 YOLO 로 검출되면 일단 진입: 정밀 측정이 실패해도 검출 영역 깊이 점 중앙값으로 대략 위치만.
                    #   가드·손잡이·방향은 진입 뒤 가까이서 다시 잰다. [이전] continue (dagger 0.40~0.48 검출됐는데 버려짐)
                    _d = fr["wrist"]["depth"]; _mm = np.asarray(m, bool) & np.isfinite(_d)
                    if _mm.sum() >= 3:
                        _P, _ = PERC["_backproject"](_mm, _d, fr["wrist"]["T_wc"], cam=fr["wrist"].get("cam"))
                        _P = np.asarray(_P, float).reshape(-1, 3)
                        if len(_P) >= 3:
                            _c = np.median(_P, axis=0)
                            _me = dict(center=_c[:2], width=0.04, z_bot=float(_c[2]) - 0.01, z_top=float(_c[2]) + 0.01, n=int(len(_P)), axis=None, P=_P)
                            log("눕힌 물체: YOLO 만으로 대략 위치", cls=c, conf=round(conf, 2), n=int(len(_P)), center=np.round(_c, 3).tolist())
                if _me is None:
                    continue
                geo = {c: dict(center=_me["center"], radius=_me["width"] / 2, z_bot=_me["z_bot"], z_top=_me["z_top"], n=_me["n"],
                               axis=_me.get("axis"))}                  # axis: 눕힌 물체의 긴 축 (자세 계획에서 베이스 방향)
            it = geo[c]
            it["center"] = np.asarray(it["center"], float)
            if not inside_car(car, it["center"]):
                continue
            it.update(cls=c, conf=round(conf, 3), level=IP.level(c), label=IP.label_ko(c))
            it["radius_measured"] = it["radius"]
            # [변형 tip 2026-12-01] 물품별 사전 치수(IP.dims) 쓰지 않음: 멀리서는 대략 위치만, 크기·잡는 높이는 집기 직전 측정(item_measure)
            #   [복사본] if IP.dims(c): it["radius"] = IP.dims(c)[0] / 2; it["com_h"] = IP.dims(c)[1]
            #   [팀 d8e22ff, 이 복사본에서는 쓰지 않음] it["radius"] = IP.radius(c, it["radius"])  (물품 사양 지름 표: 물품별 사전값 없이 집기 직전 측정으로 대체)
            if any(o["cls"] == c and np.linalg.norm(o["center"] - it["center"]) < 0.06 for o in seen):
                continue                                               # 같은 물품 마스크 중복
            # [수정 2026-12-03 사용자] 다른 종류인데 같은 자리(6 cm 안)면 한 물품을 두 이름으로 본 것 -> 신뢰도 높은 것만
            #   (썬연료 0.90 자리에 도검류 0.61 이 같이 잡혀 UI 에 도검류로 올라가고, 회수 기록도 도검류에 붙음)
            dup = [o for o in seen if o["cls"] != c and np.linalg.norm(o["center"] - it["center"]) < 0.06]
            if dup:
                if max(o["conf"] for o in dup) >= it["conf"]:
                    continue
                seen = [o for o in seen if o not in dup]
            seen.append(it)
        log("inspection result", ok=True, source="team_yolo",
            detections=[dict(**{"class": i["cls"]}, label_ko=i["label"], level=i["level"], confidence=i["conf"]) for i in seen],
            observations=[dict(item_class=i["cls"], position_world_m=[float(i["center"][0]), float(i["center"][1]),
                                                                       float(i["z_top"])]) for i in seen])
        items, rest = IP.split(seen, PRM.get("pick_policy", "danger_only"))
        hook = AUTO.get("on_yolo")                                   # 녹화/표시용 (ros2_bridge/ros2_record.py)
        if hook:
            try:
                hook("items", fr["wrist"]["rgb"], PERC["S"].get("yolo_items_dets", []), None)
            except Exception:
                pass
        if rest:
            log("정상 물품 (회수 안 함)", items=[(i["label"], np.round(i["center"], 3).tolist()) for i in rest])
        if wp:
            # [수정 2026-12-02 사용자] 30° 숙여 본 단계에서도 도검류뿐 아니라 모든 위험물을 집기 대상으로 넘긴다
            # [원본] items = [i for i in items if _IPl.grasp_mode(i["cls"]) == "top"]
            await joints(vrot=0.5, **arm_targets(pitch=0.0))
        log("look", lift=round(PRM["look_lift"] + dl, 2), pitch=round(wp, 2), yolo=PERC["S"].get("yolo_items_log"),
            found=[np.round(i["center"], 3).tolist() for i in items], targets=[i["label"] for i in items])
        if items:
            return items
        # [원본] items = [] / for m in masks.get(item_cls, []): ... (한 클래스만, 판정 없음)
    return []


def _attach_prim(item_cls):
    """물리 보조 부착 대상: 같은 종류 물품 프림 중 패드에 가장 가까운 것 (인식이 아니라 '잡힌 것을 붙이는' 시뮬 장치)."""
    import omni.usd
    base = CLASS_TO_PRIM.get(item_cls, item_cls)
    st = omni.usd.get_context().get_stage()
    # [수정 2026-12-03] 평가용 이름 찾기는 정답끼리 비교: est 모드에서 pad_world 는 추정 좌표, item_pose 는 정답 좌표
    #   -> 위치 오차(20~30 cm)만큼 멀어져 15 cm 기준에 걸려 prim=None ("평가용 물품 이름 없음", 실제로는 바구니 안)
    gp = globals().get("_loc_gt_pose")
    if gp is not None and globals().get("pose") is not gp:
        saved = globals()["pose"]
        globals()["pose"] = gp
        try:
            pad = pad_world()[0]
        finally:
            globals()["pose"] = saved
    else:
        pad = pad_world()[0]
    # [원본] pad = pad_world()[0]
    best, bd = None, 9.0
    for p in st.GetPrimAtPath("/World/Items").GetChildren():
        n = p.GetName()
        if n == base or n.startswith(base + "_"):
            d = float(np.linalg.norm(item_pose(n)[:3] - pad))
            if d < bd:
                best, bd = n, d
    return best, bd


TRACK_PRM = dict(
    max_jump=0.35,        # [2026-12-01 사용자] 다시 잴 때 이 거리 안이면 옮겨진 같은 물체로 봄 [m] ([이전] 0.12, 넘으면 옛 위치로 그냥 진행 - 버그)
    move_tol=0.012,       # 이보다 많이 옮겨졌으면 베이스·팔을 다시 맞춤 [m]
    max_rounds=4,         # 최종 진입 뒤 다시 재고 맞추는 최대 횟수
    base_step_max=0.25,   # 한 번에 베이스를 옮길 최대 거리 [m] (넘으면 진입 시작점으로 물러나 다시 계획)
)


async def track_item(item, item_cls, tag=""):
    """[2026-12-01 사용자] 물체 위치를 손목 카메라로 지금 다시 잰다 (상대 좌표 -> 월드). 반환 (새 item 또는 None, 이동 벡터 xy 또는 None, 측정 info)."""
    me, info = await measure_best(item_cls, near_xy=item["center"], max_d=TRACK_PRM["max_jump"])
    if me is None:
        log("물체 다시 재기 실패", tag=tag, **info)
        return None, None, info
    d = np.asarray(me["center"], float) - np.asarray(item["center"], float)
    new = dict(item, center=np.asarray(me["center"], float), radius=me["width"] / 2, z_bot=me["z_bot"], z_top=me["z_top"])
    log("물체 다시 재기", tag=tag, moved_mm=np.round(d * 1000, 1).tolist(), new=np.round(new["center"], 3).tolist(), src=info.get("src"))
    return new, d, info


async def wait_base_still(tag="", tmax=3.0, still_s=0.5, d_tol=0.0005, a_tol=0.0005):
    """[2026-12-01 사용자 승인] straight() 가 도착을 알린 뒤에도 베이스가 약 13 mm·1.7° 더 움직임 (시험대 측정).
    팔 IK 를 풀기 전에 베이스가 멈출 때까지 기다린다: still_s 동안 위치 변화 < d_tol [m], 방향 변화 < a_tol [rad]. 반환: 정지 확인 여부.
    근거: 순차 모바일 조작은 베이스가 멈춘 뒤 팔을 움직인다 (Burgess-Limerick et al., arXiv:2212.06991)."""
    # [수정 2026-12-03] est 모드: 자세가 잡음 섞인 자이로 적분이라 0.1 s 마다 방향이 조금씩 흔들림 -> 허용을 3배로
    #   (mask_v2: "차량 반대편 이동 전 Stretch 정지를 확인하지 못함" 으로 미션 중단). 가장 큰 변화도 기록.
    if (globals().get("LOC") or {}).get("mode") == "est":
        d_tol, a_tol = d_tol * 3, a_tol * 3
    t = 0.0; still = 0.0; dmax = amax = 0.0
    b0 = np.array(base_pose2d())
    while t < tmax:
        await sim_sleep(0.1); t += 0.1
        b1 = np.array(base_pose2d())
        dd, da = math.hypot(*(b1[:2] - b0[:2])), abs(wrap(b1[2] - b0[2]))
        dmax, amax = max(dmax, dd), max(amax, da)
        if dd < d_tol and da < a_tol:
            still += 0.1
            if still >= still_s:
                break
        else:
            still = 0.0
        b0 = b1
    log("베이스 정지 대기", tag=tag, waited_s=round(t, 1), still=still >= still_s, d_max_mm=round(dmax * 1000, 2),
        a_max_mrad=round(amax * 1000, 2))
    return still >= still_s


async def grasp(item, item_cls, plan, up):
    """집기 실행. 반환 (성공, 이유)."""
    K = AUTO["kin"]
    bx, by, yaw = plan["base"]
    px, py, _ = plan["pre_base"]
    AUTO["state"] = "approach"
    # [수정] 차 모델이 있으면 진입 앞 자리까지 민코프스키 경로 (계획을 차 좌표로 저장 -> 재인식 뒤 다시 월드로). 실패하면 격자 경로.
    vm = AUTO.get("vehicle_model")
    ok = False
    if vm is not None and PRM.get("approach") == "minkowski":
        rel = plan_to_car(vm, plan, item)
        ok, AUTO["vehicle_model"], pre_w, base_w = await approach_grasp(vm, rel)
        if ok:
            d_base = float(np.hypot(base_w[0] - plan["base"][0], base_w[1] - plan["base"][1]))
            if d_base > REACH_PRM["car_jump_max"]:                     # [복사본 접근 1번] 차 모델이 튀어 목표가 크게 바뀜 -> 그 갱신은 버리고 계획(월드)대로
                log("집기 목표 갱신 버림 (차 모델 흔들림)", d_base=round(d_base, 3), limit=REACH_PRM["car_jump_max"])
                ok = False
            else:
                px, py, _ = pre_w                                      # 진입 앞 자리 = 차 기준 (민코프스키 이동)
                # [팀 d8e22ff 되살림] 최종 진입 목표·방향은 물품 기준(손목 YOLO + 깊이로 잰 계획) 그대로. 차 기준으로 다시 바꾸면 인식 잡음(5 cm, 1.5°)이
                #        팔 끝에 그대로 실려 캔을 밀어 떨어뜨림 (18회차). ([원본] bx, by, yaw = base_w - 차 기준 갱신)
                log("집기 목표", pre_car=np.round([px, py], 3).tolist(), base_item=np.round([bx, by], 3).tolist(), d_base_if_car=round(d_base, 3))
    if not ok:
        ok = await nav((px, py), yaw, tag="pre_grasp", face_path=False)     # 리프트 최저, 차 쪽을 보며 이동
    # [원본] ok = await nav((px, py), yaw, tag="pre_grasp", face_path=False)
    if not ok:
        return False, "진입 시작점 이동 실패"
    if not await raise_safely(plan["lift"], tag="grasp_lift"):
        return False, "진입점에서 리프트를 올릴 수 없음"
    if math.hypot(*(np.array(base_pose2d()[:2]) - [px, py])) > 0.01:
        await straight((px, py), yaw, 0.08, tag="pre_return")
    # [변형 tip 2026-12-01] 진입점에서 손목 카메라로 재서(item_measure) 모양·폭·높이·중심 -> 공통 규칙으로 잡는 점과 벌림
    #   [복사본] new_c = relocate_item(item, item_cls) (중심만, 지름은 클래스 사전값)
    me, minfo = await measure_best(item_cls, near_xy=item["center"], max_d=TRACK_PRM["max_jump"])
    gr = grasp_from_measure(me) if me is not None else None
    if me is None:                                                   # [2026-12-01] 못 찾으면 옛 위치로 팔을 뻗지 않음 -> 물러나 다시 보기
        log("집기 전 측정 실패 -> 다시 보기", **minfo)
        await fold_arm()
        return False, "물체를 다시 찾지 못함 (옮겨졌을 수 있음)"
    log("집기 전 측정", found=me is not None, old=np.round(item["center"], 3).tolist(),
        new=None if me is None else np.round(me["center"], 3).tolist(), mode=None if gr is None else gr["mode"], **minfo)
    from pc1_simulation.navigation import item_policy as _IPt
    if me is not None and (gr is not None and gr["mode"] == "top" or _IPt.grasp_mode(item_cls) == "top"):
        # [bench 2026-12-01] 눕힌 물체: 손목 45° + 직선 접근 (reach_top.py). 클래스의 잡는 방식이 top 이면 모양 판정과 상관없이
        #   [이전] return False, "위에서 잡기(눕힌 물체)는 미션에 아직 없음"
        return await grasp_lying(item, item_cls, plan, me, px, py, yaw, bx, by)
    if gr is not None and gr["mode"] == "side":
        dlt = np.asarray(me["center"], float) - np.asarray(item["center"], float)
        bx, by = bx + dlt[0], by + dlt[1]
        item = dict(item, center=np.asarray(me["center"], float), radius=me["width"] / 2, z_bot=me["z_bot"], z_top=me["z_top"])
        plan = dict(plan, z=float(gr["point"][2]))
        log("잡는 깊이 (측정 폭 기준)", **apply_grasp_depth(me["width"]))   # [official] 고정 거리 대신 컵 중심선 + depth_off
    q_open = open_for(2 * item["radius"])
    grip_off()
    move(vrot=1.0, **{j: q_open for j in GRIP_J})
    try:                                                              # [수정] 평가 기록 (정답 위치는 판단에 안 씀)
        _ip = _attach_prim(item_cls)[0]
        log("eval before reach", base=np.round(base_pose2d(), 3).tolist(), item_est=np.round(item["center"], 3).tolist(),
            item_truth=np.round(item_pose(_ip)[:2], 3).tolist() if _ip else None)
    except Exception:
        pass
    await sim_wait(lambda: T_.get("traj_done"), timeout=10)
    ok = await straight((bx, by), yaw, PRM["v_final"], nose=None, final=True, tag="final")
    if not ok:
        return False, "최종 진입 정지 (거리 감시)"
    await wait_base_still(tag="grasp")                                # [2026-12-01] 베이스가 멈춘 뒤 IK ([이전] 도착 직후 바로 IK)
    # [2026-12-01 사용자] 물체가 움직여도 따라가서 잡기: 최종 진입 뒤 손목 카메라로 다시 재고, 옮겨졌으면 베이스를 그만큼 옮겨 다시 잼
    if item_cls not in ("dagger",):
        for _rnd in range(TRACK_PRM["max_rounds"]):
            new, dmv, _ti = await track_item(item, item_cls, tag="final_%d" % _rnd)
            if new is None:
                await fold_arm()
                await straight((px, py), yaw, 0.10, nose=None, final=True, tag="back_track_lost")
                return False, "물체를 다시 찾지 못함 (최종 진입 뒤)"
            item = new
            if float(np.hypot(*dmv)) <= TRACK_PRM["move_tol"]:
                break
            if float(np.hypot(*dmv)) > TRACK_PRM["base_step_max"]:
                await straight((px, py), yaw, 0.10, nose=None, final=True, tag="back_track_far")
                return False, "물체 이동 %.2f m (다시 계획)" % float(np.hypot(*dmv))
            bx_, by_, _ = base_pose2d()
            if not await straight((bx_ + dmv[0], by_ + dmv[1]), yaw, PRM["v_final"], nose=None, final=True, tag="track_follow"):
                await straight((px, py), yaw, 0.10, nose=None, final=True, tag="back_track_block")
                return False, "물체 이동: 따라가는 중 정지 (거리 감시)"
            await wait_base_still(tag="track_follow")
    # [복사본 접근 2번] 실제 도착한 베이스 자세에서 IK (checkpoint ToolSolver 방식): 리프트·팔·손목 yaw 로 남은 오차를 메움
    tz = plan.get("z", item["z_bot"] + item.get("com_h", 0.6 * (item["z_top"] - item["z_bot"])))
    sol = reach_solve([float(item["center"][0]), float(item["center"][1]), float(tz)])
    log("IK", **sol, ext_plan=round(plan["ext"], 4))
    if sol["ok"]:
        plan = dict(plan, ext=sol["arm"], ext_pre=max(K["ext_min"], sol["arm"] - item["radius"] - 0.07), lift=sol["lift"])
        await joints(**arm_targets(lift=sol["lift"], yaw=sol["wrist_yaw"]))
    n0 = _car_touch_count()
    AUTO["state"] = "reach"
    # [수정] 실제 베이스 자세로 팔 길이 다시 계산 (최종 진입의 위치 오차가 팔 끝에 그대로 실리지 않게).
    #        계획 패드 위치(실제 베이스 + 계획 팔 길이) 와 물품 중심의 차이 -> 팔 방향 = 뻗는 길이 보정, 옆 방향 = 손가락 여유 확인
    K = AUTO["kin"]
    rx, ry, rth = base_pose2d()
    Rb = rot2(rth)
    pad_pred = np.array([rx, ry]) + Rb @ np.array([K["PAD_X0"] + plan["ext"], K["PAD_Y"]])
    dv = np.asarray(item["center"], float) - pad_pred
    d_along, d_side = float(dv @ Rb[:, 0]), float(dv @ Rb[:, 1])
    _, half = grip_for(item)
    side_ok = abs(d_side) < max(0.005, half - item["radius"] - 0.012)
    need = plan["ext"] + d_along
    if need > K["ext_max"] - 0.01:                                   # [bench 2026-12-01] 팔이 끝까지 가도 모자라면 자르지 말고 베이스를 앞으로
        mv = need - (K["ext_max"] - 0.04)                            #   (잘라서 쥐면 캔 중심을 비껴 쥐어 운반 중 빠짐: 미션 1회)
        log("팔 길이 부족 -> 베이스 앞으로", need=round(need, 3), ext_max=round(K["ext_max"], 3), move=round(mv, 3))
        if mv < 0.08 and await straight((rx + math.cos(rth) * mv, ry + math.sin(rth) * mv), rth, 0.05, nose=None, final=True, tag="reach_fix"):
            await wait_base_still(tag="reach_fix")
            rx, ry, rth = base_pose2d(); Rb = rot2(rth)
            pad_pred = np.array([rx, ry]) + Rb @ np.array([K["PAD_X0"] + plan["ext"], K["PAD_Y"]])
            dv = np.asarray(item["center"], float) - pad_pred
            d_along, d_side = float(dv @ Rb[:, 0]), float(dv @ Rb[:, 1])
            side_ok = abs(d_side) < max(0.005, half - item["radius"] - 0.012)
            need = plan["ext"] + d_along
        if need > K["ext_max"] + 0.003:
            await straight((px, py), yaw, 0.10, nose=None, final=True, tag="back_reach_short")
            return False, "팔 길이 부족 %.3f m (베이스를 더 붙일 수 없음)" % need
    ext_new = float(np.clip(need, K["ext_min"], K["ext_max"]))
    log("reach check", base=np.round([rx, ry, rth], 3).tolist(), d_along=round(d_along, 3), d_side=round(d_side, 3),
        ext_plan=round(plan["ext"], 3), ext_new=round(ext_new, 3), side_ok=bool(side_ok))
    if not side_ok:
        await straight((px, py), yaw, 0.10, nose=None, final=True, tag="back_side_err")
        return False, "옆 방향 어긋남 %.3f m (진입 정지)" % d_side
    await joints(**arm_targets(ext=max(K["ext_min"], ext_new - item["radius"] - 0.07)))
    if item_cls not in ("dagger",):                                  # [2026-12-01 사용자] 뻗기 직전 한 번 더 재기 (손끝 앞 7 cm + 반지름)
        new, dmv, _ti = await track_item(item, item_cls, tag="pre_close")
        if new is not None and float(np.hypot(*dmv)) > TRACK_PRM["move_tol"]:
            item = new
            rx, ry, rth = base_pose2d(); Rb = rot2(rth)
            pad_pred = np.array([rx, ry]) + Rb @ np.array([K["PAD_X0"] + plan["ext"], K["PAD_Y"]])
            dv = np.asarray(item["center"], float) - pad_pred
            d_along, d_side = float(dv @ Rb[:, 0]), float(dv @ Rb[:, 1])
            if abs(d_side) >= max(0.005, half - item["radius"] - 0.012) or not (K["ext_min"] <= plan["ext"] + d_along <= K["ext_max"]):
                await joints(**arm_targets(ext=0.0))
                await straight((px, py), yaw, 0.10, nose=None, final=True, tag="back_track_reach")
                return False, "물체 이동: 뻗는 중 (다시 계획)"
            ext_new = float(plan["ext"] + d_along)
            log("뻗기 직전 다시 맞춤", d_along=round(d_along, 3), d_side=round(d_side, 3), ext_new=round(ext_new, 3))
    await joints(vlin=0.05, **arm_targets(ext=ext_new))
    # [원본] await joints(**arm_targets(ext=plan["ext_pre"])); await joints(vlin=0.05, **arm_targets(ext=plan["ext"]))
    if _car_touch_count() > n0:
        return False, "뻗는 중 차 접촉"
    # [복사본] 물리로 쥐기: 접촉 찾기(0.3 N·m) -> 스프링형(강성 25, 접촉 - 0.10 rad) + 대칭 결합 50. 멈춤은 시뮬레이션 시간·양쪽 손가락
    #   [원본] move(vrot=0.3, ...0.0) + 프레임 기준 stalled() (왼손가락만) + 추정 지름 기준 간격 판정
    AUTO["state"] = "close"
    gc = await grip_close_physical()
    AUTO["grip_check"] = dict(gc, expect_dia=round(2 * item["radius"], 4), open=round(q_open, 3))
    log("grip close", **AUTO["grip_check"])
    if not gc["held"]:                                                # [S5] 휨(실제 - 명령 목표) < 0.5 δ: 사이에 물체 없음
        grip_off()
        command(**{j: GRIP_MAX for j in GRIP_J})
        await fold_arm()
        await straight((px, py), yaw, 0.10, nose=None, final=True, tag="back_after_fail")
        return False, "잡기 확인 실패 %s" % AUTO["grip_check"]
    try:
        frg = await capture(("wrist",))
        save_image("grasp_wrist", frg["wrist"]["rgb"])
    except Exception:
        pass
    # [복사본, 사용자 결정 2026-11-30] kin_attach 쓰지 않음: 물리 공간의 실제 물체를 마찰·손가락 힘으로만 쥔다.
    #   prim 은 평가 기록(바구니 안 판정 등)용 이름일 뿐, 붙이지 않음. 패드에서 5 cm 넘게 떨어진 물품은 기록에서도 뺌.
    #   [원본] prim, dpad = _attach_prim(item_cls); kin_attach(prim)
    prim, dpad = _attach_prim(item_cls)
    if prim is not None and dpad > 0.15:       # [버그 수정] 거리는 물품 원점(바닥 중심)까지라 무게중심 높이에서 잡으면 늘 5 cm 를 넘음 -> 15 cm (물품 높이 안)
        prim = None
    AUTO["held"] = dict(prim=prim, cls=item_cls, item=item, plan=plan, q_hold=gc["q"])
    AUTO["state"] = "lift_out"
    # [복사본 2026-11-30] 접기 전에 더 올림: 최소 7 cm (차 안 실행: 3.5 cm 에서 팔 접는 중 좌석·문턱에 걸려 미끄러짐), 위쪽 여유(retract_lift headroom) 안에서
    _u0, _uok, _udg = retract_lift(item, plan, AUTO["grid"], K)
    up = float(min(max(up, GRIP_PRM["lift_out_min"]), max(_udg.get("headroom", up), up)))
    log("lift out", up=round(up, 3), need=_udg.get("need"), headroom=_udg.get("headroom"))
    await joints(vlin=0.05, **arm_targets(lift=plan["lift"] + up))
    hs = hand_state(gc["q"])                                          # [2026-12-01] 손 상태 (빔 / 미끄러짐 / 잡고 있음)
    if hs["state"] != "held":                                         # [원본 복사본] grip_slipped(gc["q"]) 만 봄
        log("grip slip while lifting", hand=hs, q_hold=gc["q"])
        return await _grasp_slip_fail(item_cls, px, py, yaw, "들기 중 %s" % ("놓침" if hs["state"] == "empty" else "미끄러짐"))
    # [복사본 2026-11-30] 팔 접는 속도: 팔 4단 관절 각각 vlin -> 전체 4 x vlin. 원본 0.08 (전체 약 0.2~0.3 m/s) 은
    #   시험대 검증값(전체 0.05 m/s)의 약 5배라 걸릴 때 충격이 큼 -> 관절당 retract_v / 4   [원본] vlin=0.08
    await joints(vlin=GRIP_PRM["retract_v"] / 4, **arm_targets(ext=0.0))
    await joints(**arm_targets(yaw=0.0))                              # [복사본] IK 로 돌린 손목 yaw 되돌림
    hs = hand_state(gc["q"])
    if hs["state"] != "held":
        log("grip slip while retracting", hand=hs, q_hold=gc["q"])
        return await _grasp_slip_fail(item_cls, px, py, yaw, "수축 중 %s" % ("놓침" if hs["state"] == "empty" else "미끄러짐"))
    if _car_touch_count() > n0:
        log("contact while pulling out", touches=_car_touch_count() - n0)
    return True, "ok"


async def _grasp_slip_fail(item_cls, px, py, yaw, why):
    """[복사본] 미끄러짐 판정: 손가락을 열고 팔을 접고 물러남 (물품은 놓인 자리에서 다시 보고 다시 시도)."""
    AUTO["held"] = None
    grip_off()
    command(**{j: GRIP_MAX for j in GRIP_J})
    await sim_sleep(0.5)
    await fold_arm()
    return False, why


def release_item(held):
    """[복사본] 놓기: 손가락 제어(스프링·결합)를 끈다. 그 다음 손가락을 열면 물품이 물리로 떨어진다 (붙임 없음)."""
    grip_off()


async def calibrate_gripper():
    """손가락 관절값 -> 끝 간격 표 (실측). 물품에 맞춰 덜 벌릴 때 쓴다."""
    tab = []
    ptab = []                                                         # [복사본] 패드 면 간격 표 (벌림 계산용)
    AUTO.pop("_cup_x_tmp", None)
    for q in np.linspace(0.0, GRIP_MAX, 11):
        q = float(q)
        move(vrot=1.0, **{j: q for j in GRIP_J})
        await sim_wait(lambda: T_.get("traj_done"), timeout=10)
        await sim_sleep(0.3)
        tab.append((q, gripper_width()))
        if T_.get("pad_local"):
            ptab.append((q, pad_gap_now()))
            AUTO.setdefault("_cup_x_tmp", []).append((q, cup_x_now()))   # [official] 각도별 컵 중심선 위치 (잡는 깊이 계산용)
    AUTO["grip_tab"] = tab
    AUTO["pad_gap_tab"] = ptab
    AUTO["cup_x_tab"] = AUTO.pop("_cup_x_tmp", [])
    log("pad gap table", tab=[(round(a, 3), round(b, 4)) for a, b in ptab])
    T_.pop("q_meet", None)
    await calibrate_q_meet()                                          # [변형 tip] 두 패드가 닿는 각도
    log("gripper table", tab=[(round(a, 3), round(b, 4)) for a, b in tab])


def grip_for(item):
    """물품 지름 + 양쪽 2.5 cm 만 벌린다 (지름 추정이 약 2 cm 작게 나오는 것 보정). 반환 (관절값, 바깥 반폭)."""
    tab = AUTO.get("grip_tab")
    inner = 2 * (item["radius"] + 0.012) + 0.05
    if not tab:
        return GRIP_MAX, GRIP_HALF_W
    qs, ws = np.array([t[0] for t in tab]), np.array([t[1] for t in tab])
    o = np.argsort(ws)
    q = float(np.interp(inner, ws[o], qs[o]))
    w_full = ws.max()
    half = float(np.clip(GRIP_HALF_W - (w_full - inner) / 2, 0.04, GRIP_HALF_W))
    return min(q, GRIP_MAX), half


async def put_back():
    """넘겨주지 못한 물품을 잡았던 자리에 다시 놓는다 (집기 계획을 거꾸로)."""
    held = AUTO["held"]
    plan, item = held["plan"], held["item"]
    bx, by, yaw = plan["base"]
    px, py, _ = plan["pre_base"]
    AUTO["state"] = "put_back"
    if not await nav((px, py), yaw, tag="put_back_pre", face_path=False):
        return False
    if not await raise_safely(plan["lift"] + 0.03, tag="put_back"):
        return False
    if not await straight((bx, by), yaw, PRM["v_final"], nose=None, final=True, tag="put_back_in"):
        return False
    await joints(vlin=0.05, **arm_targets(ext=plan["ext"]))
    await joints(vlin=0.03, **arm_targets(lift=plan["lift"] + 0.01))
    release_item(held)                                                # [복사본] [원본] kin_release(held["prim"])
    move(vrot=0.3, **{j: open_for(2 * item["radius"]) for j in GRIP_J})
    await sim_sleep(1.0)
    AUTO["held"] = None
    await joints(vlin=0.08, **arm_targets(ext=0.0))
    await straight((px, py), yaw, 0.10, nose=None, final=True, tag="put_back_out")
    await to_travel()
    return True


# ----------------------------------------------------------------------------------------------
# 넣기
# ----------------------------------------------------------------------------------------------
def handover_spot(S=None):
    """Stretch 가 S 에 서 있을 때 Lynx 가 와서 설 곳. 조건: S 에서 이동 높이로 한 바퀴 돌 수 있음,
    Lynx 자리/정렬점이 비어 있음, Lynx 경로 있음, 몸체 간격 >= gap_min, 팔 길이 [0.12, 0.50]."""
    K = AUTO["kin"]
    G = AUTO["geo"]
    g = AUTO["grid"]
    S = np.array(base_pose2d()[:2]) if S is None else np.asarray(S, float)
    tz = K["base_z"] + K["PAD_DZ"] + travel_lift()
    if turn_clear(g, S, 0.0, K, tz, turn_deg=180, step_deg=15) < 0.02 or g.clearance(S) - K["r_base"] < 0.05:
        return None
    visual = AUTO.get("lynx_visual")
    if visual:
        measured = lynx_observation()
        if measured is None:
            return None
        center = measured["center"]
        to_lynx = math.atan2(center[1] - S[1], center[0] - S[0])
        lp = center - rot2(to_lynx + math.pi) @ G["basket_off"]
    else:
        lp = lynx_pose()
    front = G["lynx_hi"][0] - G["basket_off"][0]                   # 바구니 중심 -> Lynx 앞 끝 (Lynx 가 Stretch 를 봄)
    D = max(K["r_base"] + PRM["gap_min"] + front, K["PAD_X0"] + 0.12)
    if D - K["PAD_X0"] > 0.50:
        return None
    to_l = math.atan2(lp[1] - S[1], lp[0] - S[0])
    half_w = (G["lynx_hi"][1] - G["lynx_lo"][1]) / 2
    best = None
    held = AUTO.get("held")
    z_place = None
    if held:
        rim = measured["rim_z"] if visual else lynx_pose_z() + G["rim_off_z"]
        z_place = rim + PRM["place_clear"] + (held["plan"]["z"] - held["item"]["z_bot"])
    angles = (0.0,) if visual else sorted(np.radians(np.arange(-180, 180, 15)), key=abs)
    for da in angles:
        a = to_l + da
        u = np.array([math.cos(a), math.sin(a)])
        H = S + u * D
        if z_place is not None and sweep_clear(g, S, a, K, tz, z_place) < 0.03:
            continue
        th = a + math.pi                                           # Lynx 가 Stretch 를 바라봄
        L = H - rot2(th) @ G["basket_off"]
        A = L + u * 0.6                                            # 정렬 지점: 여기서 Stretch 를 보고 곧게 들어온다
        if not g.inside(A) or g.clearance(A) < G["r_lynx"] + 0.05:
            continue
        # 마지막 직선 A->L: Lynx 앞쪽 끝이 지나는 자리도 주행 중 감시 기준(반폭 + 3 cm)보다 넉넉해야 한다
        seg_ok = True
        approach_start = np.asarray(lp[:2]) if visual else A
        checks = max(13, math.ceil(np.linalg.norm(approach_start - L) / 0.08) + 1)
        for t in np.linspace(0, 1, checks):
            q = approach_start + (L - approach_start) * t
            front_pt = q - u * (G["lynx_hi"][0] + 0.15)
            if g.clearance(q) < half_w + 0.10 or g.clearance(front_pt) < half_w + 0.08:
                seg_ok = False
                break
        if not seg_ok:
            continue
        if visual:
            return dict(yaw=a)
        path = plan_path(g, lp[:2], A, half_w, margin=0.05, discs=[((S[0], S[1]), K["r_base"] + G["r_lynx"])])
        if path is None:
            continue
        path = path + [L]
        cost = path_length(path) + 0.3 * abs(da)
        if best is None or cost < best["cost"]:
            best = dict(S=S, u=u, H=H, lynx_goal=L, lynx_yaw=wrap(th), path=path, D=D, cost=cost, yaw=a)
        if best and abs(da) > math.radians(60):
            break
    return best


def rendezvous(S=None):
    """지금 자리에서 넘겨줄 수 없으면(좁은 곳), 가까운 빈 곳들 중 넘겨줄 수 있는 곳 (경로 길이 순)."""
    if AUTO.get("lynx_visual") and lynx_observation() is None:
        return None, None
    K = AUTO["kin"]
    g = AUTO["grid"]
    S = np.array(base_pose2d()[:2]) if S is None else np.asarray(S, float)
    cands = []
    for r in np.arange(0.3, 3.51, 0.2):
        for a in np.linspace(0, 2 * math.pi, max(8, int(2 * math.pi * r / 0.25)), endpoint=False):
            p = S + r * np.array([math.cos(a), math.sin(a)])
            if g.inside(p) and g.clearance_with(p, lynx_discs(0.1)) - K["r_base"] >= 0.15:
                cands.append(p)
    tested = 0
    for p in cands:                                                 # 가까운 것부터
        # [수정 2026-12-02 사용자] 60 -> 400: 가까운 순 60개는 반경 ~0.9 m 뿐이라 문 끝 밖(1 m 넘게)의 자리를 못 봄.
        #   실측: B쪽 뒷문에서 집은 뒤 Lynx(앞문 벽 뒤에 막힘)와 직선이 트인 자리를 못 찾아 "Lynx 회수 위치 없음" -> 도로 내려놓음.
        # [원본] if tested > 60:
        if tested > 400:
            break
        tested += 1
        sp = handover_spot(p)
        if sp is None:
            continue
        path = plan_path(g, S, p, K["r_base"], margin=PRM["nav_margin"], discs=lynx_discs(0.05))
        if path is not None:
            plen = float(sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(path[:-1], path[1:])))
            if plen > max(3.0, 3.0 * float(np.linalg.norm(p - S))):        # 차/벽을 크게 돌아가는 자리는 버림 (가짜 시뮬 v6: 16 m 경로)
                continue
            # 도착 자리를 주행 중 거리 감시와 같은 기준(코 + 들고 있는 물품 포함, 방향 유지)으로 미리 본다.
            # 베이스만 보고 고른 자리에서 코가 낮은 턱에 걸려 정지선 위에 머문 경우가 있었다 (가짜 시뮬 v6)
            th0 = base_pose2d()[2]
            # 회수 위치로 갈 때는 이동 높이(to_travel). 미리 확인(serve_door)할 때는 아직 높은 리프트라 이동 높이 코로 본다
            nose = nose_now() if AUTO.get("held") else nose_circles(K, K.get("travel_pad_z", K["base_z"] + K["PAD_DZ"]), 0.0)
            pts = [np.asarray(path[0], float)]
            for a_, b_ in zip(path[:-1], path[1:]):
                a_, b_ = np.asarray(a_, float), np.asarray(b_, float)
                n_ = max(1, int(np.linalg.norm(b_ - a_) / 0.1))
                pts += [a_ + (b_ - a_) * (k / n_) for k in range(1, n_ + 1)]
            end = [q for q in pts if np.linalg.norm(q - p) <= 0.3] or pts[-1:]     # 도착 자리 근처: 정적 장애물 + 코
            if min(footprint_clear(g, (q[0], q[1], th0), K["r_base"], nose=nose) for q in end) < 0.05:
                continue
            # 길 전체: 기다리는 Lynx 와 코/물품 (주행 감시와 같은 사각형 기준). 경로 계획은 베이스 원만 보므로
            # 코가 Lynx 쪽을 향한 채 다가가다 정지선 위에서 멈춘 경우가 있었다 (가짜 시뮬 v6)
            R0 = rot2(th0)
            lyn_ok = True
            for q in pts[1:]:
                c = lynx_rect_clear(q, K["r_base"]) - 0.03
                for nx, ny, nr, zl, zh in nose:
                    if zl < AUTO["geo"]["rim_off_z"] + 0.15:
                        c = min(c, lynx_rect_clear(q + R0 @ np.array([nx, ny]), nr) - 0.03)
                if c < 0.05:
                    lyn_ok = False
                    break
            if not lyn_ok:
                continue
            return p, sp
    return None, None


def _carry_lost():
    """[2026-12-01] 운반 중 손이 비었으면 이유 문자열 (언제·어느 단계·어디서), 아니면 None. 감시는 grip_physical._hand_watch."""
    H = AUTO.get("held") or {}
    L = H.get("lost")
    if not L:
        return None
    return "운반 중 떨어뜨림 (%s 단계, t=%.1f, 패드 위치 %s)" % (L["phase"], L["t"], L["pad"])


async def call_lynx_for_basket(link, rim_z, hang):
    """Stretch calls Lynx and checks the basket at rest before allowing placement."""
    from pc1_simulation.control.lynx_basket import reachable_basket

    kin, geo = AUTO["kin"], AUTO["geo"]

    async def measure(frames):
        frame = (await capture(("head",), frames=frames))["head"]
        base = pose(ROOT + "/base_link")
        held_bottom = pad_world()[0][2] - hang - 0.05 - base[2, 3]
        # [수정 2026-12-03 사용자] 자홍색 마스크 점만 쓴다 (차·문·Lynx 몸통 점 제외). 모자라면 예전처럼 깊이 전체
        P = basket_points_magenta(frame)
        bk, src = None, "magenta"
        if len(P) >= 150:
            bk = reachable_basket(P, base, kin, geo["basket_half"], rim_z - base[2, 3], held_bottom)
        if bk is None:                                           # 마스크로 못 찾으면 예전처럼 깊이 전체
            src = "depth"
            bk = reachable_basket(depth_points(frame, stride=2, mask_self=False), base, kin,
                                  geo["basket_half"], rim_z - base[2, 3], held_bottom)
        if bk is not None:
            bk["src"] = src
        AUTO.setdefault("basket_src", []).append(src if bk is not None else "none")
        # [원본] bk = reachable_basket(depth_points(frame, stride=2, mask_self=False), base, kin,
        # [원본]                       geo["basket_half"], rim_z - base[2, 3], held_bottom)
        return frame, bk

    if not await wait_base_still(tag="visual_call"):
        return None
    confirmed = False
    previous = None
    try:
        status = await link.request("call", timeout=5)
        if status != "done":
            log("visual call rejected", status=status)
            return None
        deadline = AUTO["t"] + 40.0
        while AUTO["t"] < deadline and not _carry_lost():
            _, bk = await measure(frames=3)
            # [수정 2026-12-02 사용자] 연속 두 측정 일치 허용 살짝 넓힘 0.05 -> 0.08 m
            # [원본] if bk is not None and previous is not None and np.linalg.norm(bk["center"] - previous) < 0.05:
            if bk is not None and previous is not None and np.linalg.norm(bk["center"] - previous) < 0.08:
                confirmed = True
                break
            previous = None if bk is None else bk["center"]
            await sim_sleep(0.15)
    finally:
        stopped = False
        try:
            stopped = await link.request("stop", timeout=5, at_basket=confirmed) == "done"
        finally:
            if not stopped:
                link.stop_motion()  # local interlock if the simulated ROS endpoint did not acknowledge
        if not stopped:
            raise RuntimeError("Lynx 바퀴 정지를 확인하지 못함")
    if not confirmed:
        return None
    frame, bk = await measure(frames=6)
    save_image("basket_head", frame["rgb"])
    if bk is None:
        await link.request("stop", timeout=5)
    return bk


async def handover(item, retry=False):
    K = AUTO["kin"]
    G = AUTO["geo"]
    held = AUTO["held"]
    plan = held["plan"]
    link = globals().get("lynx_handover")
    visual = link is not None and link.visual
    hang = plan["z"] - item["z_bot"]                               # 패드 아래로 물품 바닥까지
    AUTO["work"] = False                                           # 넘겨주기: Lynx 가 가까이 오는 것이 정상
    if not retry:
        AUTO["state"] = "back_out"
        px, py, pyaw = plan["pre_base"]                             # 들어온 직선 그대로 뒤로
        if not await straight((px, py), pyaw, 0.10, nose=None, final=True, tag="back_out"):
            return False, "진입 직선으로 물러나지 못함"
        # [수정 2026-12-02 사용자] 진입 지점이 열린 문 사이 깊숙이 잡히면 거기서 멈춰 몸통 여유 4.6 cm -> 주행이 출발을 거부해
        #   회수 위치 이동·제자리 돌려놓기 모두 실패하고 error (실측 pre_base x=-0.137). 몸통 여유가 BACK_OUT_CLEAR 이상 되는 곳까지
        #   같은 직선으로 더 물러난다 (최대 BACK_OUT_EXTRA). [원본] (pre_base 에서 멈춤)
        BACK_OUT_CLEAR, BACK_OUT_EXTRA = 0.10, 0.50
        g = AUTO["grid"]
        here = np.array(base_pose2d()[:2])
        back = -np.array([math.cos(pyaw), math.sin(pyaw)])
        clear_here = float(g.clearance(here)) - K["r_base"]
        if clear_here < BACK_OUT_CLEAR:
            target, best = None, (clear_here, here)
            for d in np.arange(0.05, BACK_OUT_EXTRA + 1e-6, 0.05):
                p = here + d * back
                c = float(g.clearance(p)) - K["r_base"]
                if c > best[0]:
                    best = (c, p)
                if c >= BACK_OUT_CLEAR:
                    target = p
                    break
            target = best[1] if target is None else target
            log("back_out extra", clear_before=round(clear_here, 3), extra=round(float(np.linalg.norm(target - here)), 3))
            if np.linalg.norm(target - here) > 0.01:
                await straight(target, pyaw, 0.08, nose=None, final=True, tag="back_out_extra")
            log("back_out extra done", clear_after=round(float(g.clearance(np.array(base_pose2d()[:2]))) - K["r_base"], 3))
    if _carry_lost():                                              # [2026-12-01] 운반 중 떨어뜨림 확인
        return False, _carry_lost()
    await to_travel()                                              # 물품을 바닥 가까이 (문 아래로 지나갈 높이)
    await scan_update(full=True)
    spot = None if retry else handover_spot()
    if spot is None:
        AUTO["state"] = "rendezvous"
        p, spot = rendezvous()
        if spot is None:
            return False, "Lynx 회수 위치 없음"
        log("move to rendezvous", to=np.round(p, 2).tolist())
        if not await nav(p, base_pose2d()[2], tag="rendezvous", face_path=False):
            return False, _carry_lost() or "회수 위치 이동 실패"
        if _carry_lost():
            return False, _carry_lost()
        spot = handover_spot()
        if spot is None:
            return False, "회수 위치 다시 계산 실패"
    AUTO["state"] = "face_lynx"
    if held.get("top_pitch"):                                          # [bench 2026-12-01 사용자] 눕힌 물체: 45° 로 꺾은 손목을 다시 세움
        await joints(vrot=0.3, **arm_targets(pitch=0.0))               #   (45° 로 오래 들고 있으면 Lynx 를 기다리는 동안 미끄러져 떨어짐)
        await sim_sleep(0.5)
        hang = float(held.get("hang_upright", hang))                   #   손잡이 끝이 내려간 만큼 넘겨줄 높이를 올림
        log("손목 세움 (눕힌 물체)", hang=round(hang, 3), hand=hand_state(held.get("q_hold")))
        if _carry_lost():
            return False, _carry_lost()
    if not await straight(np.array(base_pose2d()[:2]), spot["yaw"], 0.05, tag="turn"):
        return False, "회전 실패"
    # 바구니 테두리 사전값 (Lynx 적재물 사양) -> 물품을 그 위로 올린 뒤 Lynx 를 부른다
    lz = G["lynx_base_z"] if visual else lynx_pose_z()
    measured = lynx_observation() if visual else None
    rim0 = measured["rim_z"] if measured is not None else lz + G["rim_off_z"]
    await joints(vlin=0.05 if held.get("top_pitch") else 0.10, **arm_targets(lift=rim0 + PRM["place_clear"] + hang - K["base_z"] - K["PAD_DZ"]))
    if _carry_lost():                                              # [2026-12-01] Lynx 부르기 전 확인
        return False, _carry_lost()
    AUTO["state"] = "call_lynx"
    if visual:
        bk = await call_lynx_for_basket(link, rim0, hang)
        AUTO["state"] = "measure_basket"
    else:
        if link is None:
            lynx_goto(spot["path"], spot["lynx_yaw"])
            await sim_wait(lambda: AUTO["lynx"]["status"] != "run", timeout=90)
            st = AUTO["lynx"]["status"]
            lynx_hold(backoff=False)
        else:
            st = await link.request("call", timeout=90, path=np.asarray(spot["path"]).tolist(), yaw=float(spot["lynx_yaw"]))
        log("lynx arrived", status=st)
        if st not in ("done", "gap_stop"):
            return False, "Lynx 가 회수 위치에 오지 못함 (%s)" % st
        # 바구니 측정 (머리 카메라)
        AUTO["state"] = "measure_basket"
        await sim_sleep(0.5)
        fr = await capture(("head",))
        save_image("basket_head", fr["head"]["rgb"])
        P = depth_points(fr["head"], stride=2)
        B = pose(ROOT + "/base_link")
        pz = pad_world()[0][2]

        def own(Pw):                                                   # 접은 팔/들고 있는 물품 점 제외
            L = (np.linalg.inv(B) @ np.c_[Pw, np.ones(len(Pw))].T).T
            return (np.abs(L[:, 1] - K["PAD_Y"]) < 0.12) & (L[:, 0] < K["PAD_X0"] + 0.12) & (Pw[:, 2] > pz - hang - 0.05)
        lp = lynx_pose()
        prior = np.array(lp[:2]) + rot2(lp[2]) @ G["basket_off"]
        bk = fit_basket(P, prior, z_min=AUTO["grid"].ground + 0.30, exclude=own)
    if bk is None:
        return False, "바구니를 찾지 못함"
    AUTO["basket"] = bk
    log("basket", center=np.round(bk["center"], 3).tolist(), rim_z=round(bk["rim_z"], 3), half=np.round(bk["half"], 3).tolist())
    # 정렬: 패드 직선(옆 오프셋 PAD_Y)이 바구니 중심을 지나게 yaw, 팔 길이 = 거리
    S = np.array(base_pose2d()[:2])
    # [수정 2026-12-02 사용자 1번] 조준은 '바구니 안쪽 중 팔이 닿는 점'(place, 없으면 가운데). 채점은 아래에서 가운데 그대로.
    v = np.asarray(bk.get("place", bk["center"])) - S
    if "place" in bk:
        log("basket place", place=np.round(bk["place"], 3).tolist(), shift=round(float(np.linalg.norm(np.asarray(bk["place"]) - bk["center"])), 3))
        # [수정 2026-12-03 사용자] 바구니 가운데가 팔 끝보다 멀어 가장자리 쪽(place)에 놓던 것을, 베이스를 그만큼 앞으로 옮겨 가운데에 놓는다.
        #   원격 관제 실행 B1: 가운데에서 6 cm 옮긴 자리에 놓았다가 바구니 끝 벽에 걸림 (판정 236 mm)
        sh = np.asarray(bk["center"]) - np.asarray(bk["place"])
        d_sh = float(np.linalg.norm(sh))
        if 0.015 < d_sh <= 0.10:
            th0 = base_pose2d()[2]
            if await straight(S + sh, th0, 0.03, nose=None, final=True, tag="basket_closer"):
                await wait_base_still(tag="basket_closer")
                S = np.array(base_pose2d()[:2])
                v = np.asarray(bk["center"]) - S
                log("basket place -> 가운데", moved=round(d_sh, 3))
            else:
                log("basket place: 베이스 이동 실패 -> 원래 자리", moved=0.0)
    # [원본] v = bk["center"] - S
    a = math.sqrt(max(v @ v - K["PAD_Y"] ** 2, 0.0))
    yaw = math.atan2(v[1], v[0]) - math.atan2(K["PAD_Y"], a)
    ext = a - K["PAD_X0"]
    if not (0.05 <= ext <= 0.52):
        return False, "바구니까지 팔 길이 범위 밖 (%.2f m)" % ext
    if abs(wrap(yaw - base_pose2d()[2])) > math.radians(0.5):
        if not await straight(S, yaw, 0.05, tag="align") and visual:
            return False, "바구니 방향 정렬 실패"
    await joints(vlin=0.06, **arm_targets(lift=bk["rim_z"] + PRM["place_clear"] + hang - K["base_z"] - K["PAD_DZ"]))
    if _carry_lost():                                              # [2026-12-01] 놓기 전 확인
        return False, _carry_lost()
    AUTO["state"] = "place"
    await joints(vlin=0.06, **arm_targets(ext=ext))
    await sim_sleep(0.5)
    release_item(held)                                                # [복사본] [원본] kin_release(held["prim"])
    move(vrot=0.3, **{j: GRIP_MAX for j in GRIP_J})
    await sim_sleep(1.5)
    rel = hand_state()                                             # [2026-12-01] 놓기 확인: 손가락이 끝까지 열렸는가 (걸리면 덜 열림)
    log("손 상태: 놓은 뒤", hand=rel, released=rel["state"] == "open")
    AUTO["held"] = None
    retracted = await joints(vlin=0.08, **arm_targets(ext=0.0))
    if link is not None:
        def arm_clear():
            positions = q_named()
            return sum(abs(positions[joint]) for joint in ARM_J) < 0.02

        if rel["state"] != "open" or not retracted or not await sim_wait(arm_clear, timeout=5):
            raise RuntimeError("그리퍼 열림과 팔 회수를 확인하지 못해 Lynx 출발을 중단함")
    await sim_sleep(1.0)
    # [수정] 측정한 바구니 중심을 Lynx 좌표계로 저장 (Lynx 가 물러난 뒤 평가할 때 현재 자세로 다시 계산)
    lp0 = lynx_pose()
    # Scoring still uses simulator truth. Put the measured rim in that chart for comparison only.
    rim = np.r_[bk["center"], bk["rim_z"], 1.0]
    bk_local = rot2(-lp0[2]) @ (rim[:2] - np.array(lp0[:2]))
    # [원본] (없음)
    # Lynx 가 먼저 뒤로 빠진다 (팔을 바구니 높이에서 내리면 Lynx 에 닿음)
    if link is None:
        lynx_back(0.8)
        await sim_wait(lambda: AUTO["lynx"]["status"] != "run", timeout=30)
        lynx_hold(backoff=False)
    else:
        st = await link.request("go", timeout=30, distance=0.8)
        log("lynx departed", status=st)
        if st != "done":
            raise RuntimeError("물품을 담은 Lynx가 인계 지점에서 벗어나지 못함 (%s)" % st)
    # 평가 (정답 위치는 결과 기록에만)
    if not held.get("prim"):                                          # [복사본] 평가용 이름이 없으면 바구니 판정 생략
        return False, dict(prim=None, why="평가용 물품 이름 없음")
    ip = item_pose(held["prim"])
    # [수정] 바구니 중심 = 지금 Lynx 자세 + 저장한 상대 위치 (실행 3회차: 물러나기 전 중심과 비교해 822 mm 로 실패 판정, 실제는 안에 있음)
    # [수정 2026-12-03] est 모드에서 lynx_pose 는 추정 좌표, item_pose 는 정답 좌표 -> 섞여서 안에 든 물품을 496 mm 밖으로 판정.
    #   평가는 정답끼리: 정답 Lynx 자세 + 바구니 상대 위치 (상대 위치는 좌표계와 무관)
    lp1 = globals().get("_loc_gt_lynx", lynx_pose)()
    # [원본] lp1 = lynx_pose()
    bc_now = np.array(lp1[:2]) + rot2(lp1[2]) @ bk_local
    d = float(np.linalg.norm(ip[:2] - bc_now))
    # [원본] d = float(np.linalg.norm(ip[:2] - bk["center"]))
    # [수정 2026-12-03 사용자] 바구니를 반지름 min(half) 원이 아니라 Lynx 방향 직사각형(half[0] 앞뒤, half[1] 좌우)으로 판정.
    #   원격 관제 실행 B1: 화면상 바구니 안(긴 쪽 끝)인데 중심에서 236 mm > 173 mm 로 실패 판정
    loc_ = rot2(-lp1[2]) @ (ip[:2] - bc_now)
    hb = np.asarray(bk["half"], float)
    inside = abs(loc_[0]) < max(hb) and abs(loc_[1]) < min(hb) and ip[2] < rim[2]
    # [원본] inside = d < min(bk["half"]) and ip[2] < rim[2]
    return bool(inside), dict(prim=held["prim"], item_to_basket_center_mm=round(d * 1000, 1), item_z=round(float(ip[2]), 3),
                              inside=bool(inside), item_in_basket_mm=[round(float(loc_[0]) * 1000, 1), round(float(loc_[1]) * 1000, 1)])


# ----------------------------------------------------------------------------------------------
# 문 하나 처리
# ----------------------------------------------------------------------------------------------
def _same(a, b, tol=0.08):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b))) < tol


async def serve_door(car, door, tag, item_cls, max_tries=3, max_rounds=6):
    """한 문: 둘러보기 자리로 가서 보이는 물품을 하나씩 집어 넣고, 다시 본다. 더 없거나 못 집는 것만 남으면 끝."""
    K = AUTO["kin"]
    R_ = AUTO["report"]
    AUTO["door_tag"] = tag
    into = math.atan2(-car["n"][1], -car["n"][0])
    for rnd in range(max_rounds):
        AUTO["state"] = "goto_door"
        AUTO["work"] = False
        await set_lynx_mode("follow")
        # [수정] 차 모델이 있으면 민코프스키 합 경로(차 기준 상대 좌표)로 접근. 실패하면 기존 격자 경로로.
        mk_ok = False
        vm = AUTO.get("vehicle_model")
        if vm is not None and PRM.get("approach") == "minkowski":
            vd = _match_door(vm, door["hinge"])
            if vd is not None:
                mk_ok, AUTO["vehicle_model"] = await approach_door(vm, vd, tag)
            else:
                log("%s: 차 모델에서 이 문을 찾지 못함 -> 격자 경로" % tag)
        if not mk_ok:
            goal, yaw = look_pose(car, door)
            if goal is None:
                log("%s: 둘러볼 자리 없음" % tag)
                return
            if not await nav(goal, yaw, tag=tag, face_path=False):
                log("%s: 이동 실패" % tag)
                return
        # [원본] goal, yaw = look_pose(car, door) -> nav(goal, yaw) (격자 A* 만)
        AUTO["work"] = True
        await set_lynx_mode("hold")
        if AUTO.get("lynx_visual"):
            await scan_update()
        AUTO["state"] = "look"
        # [수정 2026-12-02 사용자] 옆으로 옮겨 다시 보기(최대 4자리 x 보기) 끔 -> 문당 3번. 위험물 없는 문에서 200 s 넘게 걸렸음.
        # [원본] items = await look_items(item_cls, car, shift=(rnd == 0))   # 옆으로 옮겨 보기는 문마다 처음 한 번만
        items = await look_items(item_cls, car, shift=False)
        # [수정] 건너뜀은 그 문에서만 유효 ("집기 자세 없음"은 문 위치에 따라 다름). JT128 2회차: A0 에서 앞좌석 생수까지 보여
        #        건너뜀 -> A1(앞문)에서 다시 보였는데(0.85) 같은 쪽이라 빼 버림.
        items = [i for i in items if not any(_same(i["center"], s["center"]) and s["door"] == tag for s in R_["skipped"])]
        # [원본] items = [i for i in items if not any(_same(i["center"], s["center"]) and s["door"][0] == tag[0] for s in R_["skipped"])]
        items = [i for i in items if not any(_same(i["center"], p["item"]) and p["success"] for p in R_["picked"])]
        if not items:
            log("%s: 남은 물품 없음" % tag, round=rnd)
            return
        items.sort(key=lambda i: np.linalg.norm(i["center"] - door["opening_center"]))
        done = False
        for item in items:
            item_cls = item.get("cls", item_cls)                       # [수정] 물품마다 클래스 ([원본] 미션 인자 하나)
            m_b, m_a = PRM["m_base"], PRM["m_arm"]
            from pc1_simulation.navigation import item_policy as IP
            if not IP.can_grasp(item_cls):                              # [수정] 아직 없는 잡기 방식 (도검류: 위에서 잡기)
                why = "%s: '%s' 잡기 미구현" % (IP.label_ko(item_cls), IP.grasp_mode(item_cls))
                R_["skipped"].append(dict(door=tag, center=item["center"], why=why))
                log("%s: 물품 건너뜀" % tag, item=np.round(item["center"], 3).tolist(), why=why, cls=item_cls)
                continue
            why = "plan 없음"
            avoid = []
            for attempt in range(max_tries):
                AUTO["state"] = "plan"
                gh = grip_for(item)[1]
                # [bench 2026-12-01] 눕힌 물체(손목 45°): 팔은 물체보다 약 15 cm 위로 들어감 (시험대 IK: 받침면 위 2 cm 를 잡을 때 리프트가
                #   옆 잡기보다 0.20 m 높음). 옆 잡기 높이로 자세를 찾으면 팔이 문턱·좌석에 걸려 '집기 자세 없음' -> 찾을 때만 높여서 찾는다
                sitem = item
                if IP.grasp_mode(item_cls) == "top":
                    _dz = TOP_PRM.get("search_dz", 0.15)
                    sitem = dict(item, z_bot=item["z_bot"] + _dz, z_top=item["z_top"] + _dz)
                if IP.grasp_mode(item_cls) == "top":                    # [bench 2026-12-01] 시험대 대검 잡기 자세 그대로 (손목 45°)
                    plan = plan_top(item, AUTO["grid"], K, into, discs=lynx_discs(0.1), m_base=m_b)
                    tried = []
                else:
                    plan, tried = grasp_search(sitem, AUTO["grid"], K, into, m_base=m_b, m_arm=m_a, discs=lynx_discs(0.1),
                                               grip_half=gh, avoid=avoid)
                if plan is None and IP.grasp_mode(item_cls) != "top":
                    plan, tried = grasp_search(sitem, AUTO["grid"], K, into, yaw_span_deg=55, m_base=m_b, m_arm=m_a,
                                               discs=lynx_discs(0.1), grip_half=gh, avoid=avoid)
                if plan is None and IP.grasp_mode(item_cls) == "top":
                    why = "눕힌 물체 집기 자세 없음 (손목 45°, 베이스 여유 부족)"
                    break
                if plan is None:
                    worst = sorted(tried, key=lambda r: -min(r[2] - m_b, r[3] - m_a, r[4] - m_a))[:3]
                    why = "집기 자세 없음 %s" % [tuple(round(float(v), 3) if not isinstance(v, str) else v for v in w) for w in worst]
                    break
                # [수정 2026-12-02 사용자] 넘겨줄 자리는 집고 나온 다음에 찾는다 (집기 전 확인으로 건너뛰지 않음).
                #   넘길 자리를 못 찾으면 handover() 가 재시도 -> 제자리에 돌려놓기로 처리한다.
                # [원본] # 잡은 뒤 Lynx 에 넘겨줄 곳이 있는지 먼저 본다 (없으면 잡지 않음 - 들고 갇히지 않게)
                # [원본] AUTO["held"] = dict(prim=None, cls=item_cls, item=item, plan=plan)   # 넘겨줄 높이 계산용 (가상)
                # [원본] pre = plan["pre_base"][:2]
                # [원본] hand_ok = handover_spot(pre) is not None or rendezvous(pre)[1] is not None
                # [원본] AUTO["held"] = None
                # [원본] if not hand_ok:
                # [원본]     why = "잡은 뒤 Lynx 에 넘겨줄 자리 없음"
                # [원본]     break
                up, up_ok, diag = retract_lift(item, plan, AUTO["grid"], K)
                log("grasp plan", item=np.round(item["center"], 3).tolist(), base=np.round(plan["base"], 3).tolist(),
                    yaw_off=plan["yaw_off_deg"], ext=round(plan["ext"], 3), lift=round(plan["lift"], 3), clear=plan["clear"],
                    up=round(up, 3))
                AUTO["plan"] = plan
                ok, why = await grasp(item, item_cls, plan, up)
                if ok:
                    break
                if "이동 실패" in why or "정지" in why:                # 가지 못한 자세: 그 근처를 빼고 다른 자세로
                    avoid.append(plan["pre_base"][:2])
                    avoid.append(plan["base"][:2])
                    log("grasp failed: %s -> try another pose" % why, attempt=attempt)
                else:                                                   # 닿음/잡기 실패: 여유를 키워서
                    log("grasp failed: %s -> retry with bigger margins" % why, attempt=attempt)
                    m_b, m_a = m_b + 0.03, m_a + 0.02
                    # [수정] 잡기 실패 뒤에는 물품을 다시 본다 (밀렸을 수 있음 - 8회차: 첫 시도에 13 cm 밀린 뒤 옛 위치로 2번 더 실패)
                    if "잡기 확인 실패" in why or "접촉" in why or "다시 찾지" in why or "물체 이동" in why:   # [2026-12-01] 옮겨진 물체도 다시 보기
                        await fold_arm()
                        again = await look_items(item_cls, car, shift=False)
                        same = [i for i in again if i.get("cls", item_cls) == item_cls]
                        if same:
                            new = min(same, key=lambda i: float(np.linalg.norm(i["center"] - item["center"])))
                            log("잡기 실패 뒤 다시 봄", moved=round(float(np.linalg.norm(new["center"] - item["center"])), 3),
                                item=np.round(new["center"], 3).tolist())
                            item = new
                        else:
                            why = "잡기 실패 뒤 물품이 안 보임"
                            break
                    # [원본] (없음 - 처음 본 위치로 다시 시도)
            if AUTO.get("held"):
                ok, res = await handover(AUTO["held"]["item"])
                if isinstance(res, str) and res.startswith("운반 중 떨어뜨림"):   # [2026-12-01] 손이 빔: 넣기 재시도·돌려놓기 대신 기록
                    log("handover: 운반 중 떨어뜨림", why=res)
                    grip_off()
                    AUTO["held"] = None
                    command(**{j: GRIP_MAX for j in GRIP_J})
                    await fold_arm()
                    R_["skipped"].append(dict(door=tag, center=item["center"], why=res))
                    AUTO["work"] = False
                    done = True
                    break
                if AUTO.get("held"):                                   # 넣기 실패 -> 팔 접고 넓은 곳에서 한 번 더
                    log("handover retry", why=res)
                    await joints(vlin=0.08, **arm_targets(ext=0.0))
                    ok, res = await handover(AUTO["held"]["item"], retry=True)
                if AUTO.get("held"):                                   # 그래도 실패: 원래 자리에 다시 놓고 건너뜀
                    log("handover failed -> put back", why=res)
                    back_ok = await put_back()
                    R_["skipped"].append(dict(door=tag, center=item["center"], why="넣기 실패(%s), 제자리에 돌려놓음=%s" % (res, back_ok)))
                    AUTO["work"] = False
                    if AUTO.get("held"):
                        raise RuntimeError("넣기도 돌려놓기도 실패, 물품을 들고 있음: %s" % res)
                    done = True
                    break
                rec = dict(door=tag, item=np.round(item["center"], 3).tolist(), success=bool(ok), detail=res,
                           cls=item_cls)                               # [수정] 클래스 기록 ([원본] cls 없음)
                R_["picked"].append(rec)
                log("handover", **rec)
                AUTO["work"] = False
                done = True
                break
            R_["skipped"].append(dict(door=tag, center=item["center"], why=why))
            log("%s: 물품 건너뜀" % tag, item=np.round(item["center"], 3).tolist(), why=why, cls=item.get("cls"))   # [수정 2026-12-03] UI 물품 이름용
            await back_off_after_skip(tag)   # [수정 2026-12-02 사용자] 집기 자리에서 뒤로 빠진 뒤 다음으로 ([원본] 없음)
        if not done:
            return                                                      # 보이는 것 모두 못 집음 -> 다음 문


# ----------------------------------------------------------------------------------------------
# 반대편으로
# ----------------------------------------------------------------------------------------------
def _car_points():
    P = np.vstack(AUTO["scan_pts"])
    g = AUTO["grid"]
    return P[(P[:, 2] > g.ground + 0.2) & (P[:, 2] < g.ground + 1.5)]


def close_follow_motion_ready():
    from pc1_simulation.control.lynx_controller import CLOSE_MAX_DEPTH

    return lynx_handover.close_follow_ready(CLOSE_MAX_DEPTH)


async def wait_for_close_follow(tag):
    from pc1_simulation.control.lynx_controller import CLOSE_START_DEPTH

    if not await sim_wait(lambda: lynx_handover.close_follow_ready(CLOSE_START_DEPTH), timeout=20):
        log("lynx close follow timeout", tag=tag)
        raise RuntimeError(f"Lynx가 따라붙지 못해 반대편 이동을 중단함 ({tag})")


async def lynx_yield_visual(path, tag="", distance=0.70):
    """[수정 2026-12-02 사용자] 카메라 추종 Lynx 비키기: Stretch 경로에서 멀어지는 옆 방향(±90°)으로 돌아 distance 만큼 가고 다시 돌아본다.
    방향은 Lynx 자세(시뮬 자세, 경로 계획의 lynx_discs 와 같은 출처) 기준, 경로에서 더 멀어지고 빈 쪽을 고른다."""
    link = globals().get("lynx_handover")
    if link is None or not getattr(link, "visual", False):
        return False
    lx, ly, lyaw = lynx_pose()
    lp = np.array([lx, ly])
    P = np.asarray(path, float)
    i = int(np.argmin(np.linalg.norm(P - lp, axis=1)))
    a, b = P[max(0, i - 1)], P[min(len(P) - 1, i + 1)]
    d = b - a
    if np.linalg.norm(d) < 1e-6:
        d = P[-1] - P[0]
    d = d / max(1e-6, np.linalg.norm(d))
    g, G = AUTO["grid"], AUTO["geo"]
    best = None
    for n in (np.array([-d[1], d[0]]), np.array([d[1], -d[0]])):
        q = lp + distance * n
        gain = float(np.min(np.linalg.norm(P - q, axis=1)))
        ok = g.inside(q) and g.clearance(q) >= G["r_lynx"] + 0.05
        if ok and (best is None or gain > best[0]):
            best = (gain, n)
    if best is None:
        log("lynx yield 자리 없음", tag=tag)
        return False
    heading = math.atan2(best[1][1], best[1][0])
    angle = float(wrap(heading - lyaw))
    if abs(angle) < 0.2:
        angle = math.copysign(0.2, angle or 1.0)
    st = await link.request("yield", timeout=45, angle=round(angle, 3), distance=distance)
    nx, ny, _ = lynx_pose()
    log("lynx yields (visual)", tag=tag, status=st, turn_deg=round(math.degrees(angle), 1),
        moved=round(float(np.hypot(nx - lx, ny - ly)), 3), clear_path=round(float(np.min(np.linalg.norm(P - np.array([nx, ny]), axis=1))), 3))
    return st == "done"


async def nav_close_follow(goal, yaw, tag, tries=4):
    if not AUTO.get("close_follow_guard"):
        return await nav(goal, yaw, tag=tag, tries=tries)

    yields, skip_wait = 0, False
    for segment in range(24):
        segment_tag = f"{tag}_{segment}"
        if not skip_wait:                                      # [수정 2026-12-02] 비킨 직후 한 구간은 붙기를 기다리지 않음
            await wait_for_close_follow(segment_tag)
        skip_wait = False
        x, y, heading = base_pose2d()
        position = np.array([x, y])
        path = plan_path(AUTO["grid"], position, goal, AUTO["kin"]["r_base"],
                         margin=PRM["nav_margin"], discs=lynx_discs(0.05))
        # [수정 2026-12-02 사용자] 경로가 Lynx 때문에만 막히면 Lynx 에게 비키라고 하고 다시 계획 (최대 2번).
        #   실측: 차 뒤 모서리 경유점 (0.05,-11.28) 바로 앞 (-0.26,-10.70) 에 근접 추종 중인 Lynx -> no path -> 반대편 포기.
        #   [원본] if path is None: log("no path"...); return False
        if path is None and yields < 2:
            free = plan_path(AUTO["grid"], position, goal, AUTO["kin"]["r_base"], margin=PRM["nav_margin"])
            if free is not None:
                yields += 1
                if await lynx_yield_visual(free, tag=segment_tag):
                    skip_wait = True
                    await set_lynx_mode("follow_close")
                    continue
        if path is None:
            log("no path", tag=tag, goal=np.round(goal, 3).tolist())
            return False
        target, remaining, _ = lookahead_point(path, position, 0.50)
        last = remaining <= 0.50
        # [수정 2026-12-02 사용자] 구간마다 가는 방향으로 몸을 돌리고 이동 (face_path=True), 재시도는 받은 tries 그대로.
        #   실측: 차 쪽을 본 채 옆걸음(face_path=False)하다 팔 쪽이 열린 앞문 끝(로봇 앞 0.51 m, 높이 33 cm)에
        #   여유 4 cm 로 막혀 3번 만에 반대편 포기 (원래 _go_other_side 는 face_path 기본값 True, tries=10).
        # [원본] if not await nav(goal if last else target, yaw if last else heading, vmax=0.12, timeout=30,
        # [원본]                  tag=segment_tag, tries=min(tries, 3), face_path=False):
        step = np.asarray(target) - position
        segment_yaw = float(np.arctan2(step[1], step[0])) if np.linalg.norm(step) > 1e-6 else heading
        if not await nav(goal if last else target, yaw if last else segment_yaw, vmax=0.12, timeout=30,
                         tag=segment_tag, tries=tries, face_path=True):
            return False
        if last:
            return True
    log("lynx close follow segment limit", tag=tag)
    return False


async def go_other_side(car):
    """차량 반대편으로 이동하기 전에 Lynx의 근접 추종을 준비한다."""
    AUTO["state"] = "go_around"
    AUTO["work"] = False
    if not AUTO.get("lynx_visual"):
        await set_lynx_mode("follow")
        return await _go_other_side(car)

    drive = AUTO.get("drive")
    if drive is not None and drive["status"] == "run":
        drive["status"] = "stop"
    AUTO["escape"] = None
    AUTO["hold"] = base_pose2d()
    await set_lynx_mode("follow_close")
    AUTO["close_follow_guard"] = True
    try:
        if not await wait_base_still(tag="close_follow") and not await wait_base_still(tag="close_follow_retry", tmax=5.0):
            raise RuntimeError("차량 반대편 이동 전 Stretch 정지를 확인하지 못함")
        # [원본] if not await wait_base_still(tag="close_follow"): raise ...
        result = await _go_other_side(car)
        if result is not None:
            await wait_for_close_follow("around_arrived")
        return result
    finally:
        AUTO.pop("close_follow_guard", None)
        AUTO.pop("close_follow_paused_at", None)
        AUTO["escape"] = None
        drive = AUTO.get("drive")
        if drive is not None and drive["status"] == "run":
            drive["status"] = "stop"
            AUTO["hold"] = base_pose2d()
        if AUTO.get("abort_req") or AUTO.get("cb_error"):
            lynx_handover.stop_motion()
        else:
            await set_lynx_mode("stop")


HOME_MEET_DIST = 1.15   # [수정 2026-12-02 사용자] 복귀 전 Stretch 가 Lynx 앞으로 다가가는 거리 (= 근접 추종 간격)


HOME_DOOR_OUT = 0.9     # [수정 2026-12-02 사용자] 열린 문이 차 옆면에서 튀어나온 길이
HOME_LANE_GAP = 1.0     # [수정 2026-12-02 사용자] 문 끝에서 더 떨어져 지나가는 거리 (Lynx 가 문 모서리에 안 걸리게)


def home_wide_route(frame, model, goal):
    """[수정 2026-12-02 사용자] 복귀 경유점: 차 옆이면 먼저 문 끝보다 바깥 차선으로 나간 뒤 그 차선으로 차 끝까지, 그다음 출발점.
    실측: 바로 출발점으로 가면 Stretch 가 문 끝 0.4 m 옆을 지나고, 직선으로 따라오는 Lynx 가 문 모서리 앞에서 안전 정지."""
    S = np.asarray(base_pose2d()[:2])
    sx, sy = frame.to_local([S])[0] if hasattr(frame, "to_local") else (frame.R.T @ (S - frame.c))
    gx, gy = frame.R.T @ (np.asarray(goal) - frame.c)
    half_l = float(model.length) / 2.0
    half_w = float(model.width) / 2.0
    lane = half_w + HOME_DOOR_OUT + HOME_LANE_GAP
    if abs(sx) > half_l + 0.5 or abs(sy) > lane:      # 이미 차 옆이 아님 (앞뒤로 벗어남 / 차선 바깥)
        return []
    side = 1.0 if sy >= 0 else -1.0
    end_x = (half_l + AROUND_END) * (1.0 if gx >= 0 else -1.0)
    route = []
    for x, y in ((sx, side * lane), (end_x, side * lane)):
        w = frame.c + frame.R @ np.array([x, y])
        w = nearest_free(AUTO["grid"], w, AUTO["kin"]["r_base"] + PRM["nav_margin"], search=0.8)
        if w is not None:
            route.append(np.asarray(w, float))
    return route


async def return_home_with_lynx(goal, yaw, frame=None, model=None):
    """[수정 2026-12-02 사용자] 복귀를 Lynx 근접 추종으로 (go_other_side 와 같은 틀). Lynx 가 20 s 안에 못 붙으면 예전처럼 혼자 nav."""
    if not AUTO.get("lynx_visual"):
        await set_lynx_mode("follow")
        return await nav(goal, yaw, tag="home")
    # [수정 2026-12-02 사용자] 출발 전에 Stretch 가 먼저 Lynx 쪽으로 다가가 거리를 줄인다 (Lynx 는 거의 안 움직여도 되게).
    #   실측: 복귀 시작 때 2.3 m, Lynx 가 옆 0.5 m 열린 문 때문에 라이다 검사에 걸려 20 s 동안 0.3 m 만 와서 근접 추종 실패 -> 혼자 복귀.
    lx, ly, _ = lynx_pose()
    S = np.array(base_pose2d()[:2])
    d = S - np.array([lx, ly])
    dist = float(np.linalg.norm(d))
    if dist > HOME_MEET_DIST + 0.15:
        meet = np.array([lx, ly]) + d / dist * HOME_MEET_DIST
        meet = nearest_free(AUTO["grid"], meet, AUTO["kin"]["r_base"] + PRM["nav_margin"], search=0.6)
        if meet is not None:
            await set_lynx_mode("hold")
            ok_meet = await nav(meet, math.atan2(goal[1] - meet[1], goal[0] - meet[0]), tag="home_meet", tries=3)
            log("복귀 전 Lynx 쪽으로 다가감", ok=bool(ok_meet), dist_before=round(dist, 2),
                dist_after=round(float(np.linalg.norm(np.array(base_pose2d()[:2]) - np.array(lynx_pose()[:2]))), 2))
    drive = AUTO.get("drive")
    if drive is not None and drive["status"] == "run":
        drive["status"] = "stop"
    AUTO["escape"] = None
    AUTO["hold"] = base_pose2d()
    await set_lynx_mode("follow_close")
    AUTO["close_follow_guard"] = True
    try:
        await wait_base_still(tag="home_close_follow")
        try:
            # [수정 2026-12-02 사용자] 문 바깥 차선으로 돌아서 복귀 (경유점마다 Lynx 붙기 확인)
            route = home_wide_route(frame, model, goal) if frame is not None and model is not None else []
            log("복귀 경로 (문 바깥 차선)", route=[np.round(w, 2).tolist() for w in route])
            ok = True
            for i, w in enumerate(route):
                nxt = route[i + 1] if i + 1 < len(route) else np.asarray(goal)
                ok = await nav_close_follow(w, math.atan2(nxt[1] - w[1], nxt[0] - w[0]), tag="home_w%d" % (i + 1), tries=10)
                if not ok:
                    break
            if ok:
                ok = await nav_close_follow(goal, yaw, tag="home", tries=10)
            # [원본] ok = await nav_close_follow(goal, yaw, tag="home", tries=10)
        except RuntimeError as e:
            log("복귀 근접 추종 중단 -> 혼자 복귀", why=str(e))
            ok = None
    finally:
        AUTO.pop("close_follow_guard", None)
        AUTO.pop("close_follow_paused_at", None)
        AUTO["escape"] = None
        drive = AUTO.get("drive")
        if drive is not None and drive["status"] == "run":
            drive["status"] = "stop"
            AUTO["hold"] = base_pose2d()
    if ok is None or not ok:
        await set_lynx_mode("follow")
        if ok is None or np.linalg.norm(np.array(base_pose2d()[:2]) - np.asarray(goal)) > 0.3:
            ok = await nav(goal, yaw, tag="home")
    return ok


AROUND_END = 1.8    # [수정 2026-12-02 사용자] 차 끝에서 떨어져 도는 거리 ([원본] 1.0)
AROUND_SIDE = 1.0   # [수정 2026-12-02 사용자] 차 옆면에서 떨어져 도는 거리 ([원본] 0.6)


async def _go_other_side(car):
    """차 끝을 돌아 반대편 앞에 도착하고 차 폭과 열린 문을 확인한다."""
    u, n, c = car["u"], car["n"], car["side_c"]
    x, y, _ = base_pose2d()
    s0, s1 = car["s_range"]
    s_robot = (np.array([x, y]) - c) @ u
    end, sgn = (s0, -1.0) if abs(s_robot - s0) < abs(s_robot - s1) else (s1, 1.0)
    # [수정 2026-12-02 사용자] 차 끝을 크게 돈다: 끝에서 1.0 -> AROUND_END, 옆에서 0.6 -> AROUND_SIDE.
    #   실측: 끝 1.0 m 로 돌면 1.15 m 뒤따르는 Lynx 가 앞범퍼 0.4 m 앞에 끼어 (라이다 회전 검사 거부) 둘 다 멈춤.
    # [원본] W1 = c + u * (end + sgn * 1.0) + n * 0.6
    W1 = c + u * (end + sgn * AROUND_END) + n * AROUND_SIDE
    W1 = nearest_free(AUTO["grid"], W1, AUTO["kin"]["r_base"] + PRM["nav_margin"], search=1.0)
    if W1 is None or not await nav_close_follow(W1, math.atan2(-sgn * u[1], -sgn * u[0]), tag="around1", tries=10):
        return None
    await scan_update(full=True)
    # 차 폭: 차 끝 0.8 m 안 점들의 옆 방향 범위
    P = _car_points()[:, :2]
    s = (P - c) @ u
    v = (P - c) @ n
    m = (sgn * (s - end) > -0.8) & (sgn * (s - end) < 0.3) & (v < 0.3) & (v > -3.0)
    width = float(-np.percentile(v[m], 2)) if m.sum() > 20 else 1.9
    # [수정] 하한 1.5 -> 1.8 m (2026-12-01: 끝 스캔 폭이 1.5 로 나와 반대편 목표가 차 모서리에 붙음 -> around2 막힘 -> B쪽 건너뜀.
    #        실제 차 폭 1.86 m, 일반 승용차 1.75~1.9 m)
    width = float(np.clip(width, 1.8, 2.3))
    # [원본] width = float(np.clip(width, 1.5, 2.3))
    log("car width from end scan", width=round(width, 2), n=int(m.sum()))
    # [원본] W2 = c + u * (end + sgn * 1.0) - n * (width + 0.6)
    W2 = c + u * (end + sgn * AROUND_END) - n * (width + AROUND_SIDE)
    W2 = nearest_free(AUTO["grid"], W2, AUTO["kin"]["r_base"] + PRM["nav_margin"], search=1.0)
    if W2 is None or not await nav_close_follow(W2, math.atan2(-sgn * u[1], -sgn * u[0]), tag="around2", tries=10):
        return None
    await scan_update(full=True)
    # 반대편 옆면 쪽으로 조금 들어가 한 번 더 스캔 (문이 잘 보이게)
    # [원본] W3 = c + u * (end - sgn * 0.6) - n * (width + 0.7)
    W3 = c + u * (end - sgn * 0.6) - n * (width + AROUND_SIDE + 0.1)
    W3 = nearest_free(AUTO["grid"], W3, AUTO["kin"]["r_base"] + PRM["nav_margin"], search=0.8)
    if W3 is not None:
        arrived = await nav_close_follow(W3, math.atan2(-sgn * u[1], -sgn * u[0]), tag="around3")
        if AUTO.get("close_follow_guard") and not arrived:
            return None
        await scan_update(full=True)
    x, y, _ = base_pose2d()
    car2 = fit_car_and_doors(np.vstack(AUTO["scan_pts"]) - [0, 0, AUTO["grid"].ground], (x, y),
                             exclude_discs=lynx_discs(0.15), axis=u)          # 차 방향은 이미 앎
    if car2 is None or car2["n"] @ car["n"] > -0.5:
        log("반대편 옆면을 찾지 못함")
        return None
    return car2


def _log_car(car, side):
    AUTO.setdefault("car_hist", []).append(dict(t=round(AUTO.get("t", 0.0), 2), side=side, side_c=car["side_c"], u=car["u"],
                                               n=car["n"], s_range=car["s_range"],
                                               doors=[{k: v for k, v in d.items()} for d in car["doors"]]))
    log("car side %s" % side, side=np.round(car["side_c"], 3).tolist(), n=np.round(car["n"], 3).tolist(),
        doors=[dict(hinge=np.round(d["hinge"], 2).tolist(), open_deg=round(d["open_deg"]), width=round(d["length"], 2))
               for d in car["doors"]])


# ----------------------------------------------------------------------------------------------
# 점검 / 기록
# ----------------------------------------------------------------------------------------------
def auto_selfcheck():
    """정지 상태에서 장면/로봇 측정값이 말이 되는지 본다 (setup_auto 끝에서 자동 실행)."""
    G = AUTO.get("geo", {})
    probs = []
    if not (0.18 < G.get("r_base", 0) < 0.26):
        probs.append("베이스 반지름 이상 %.3f" % G.get("r_base", 0))
    if not G.get("basket_path"):
        probs.append("Lynx 바구니(고정 관절) 못 찾음 -> 바구니 높이 사전값 0.81 사용")
    elif not (0.6 < G.get("rim_off_z", 0) < 1.0):
        probs.append("바구니 높이 이상 %.3f" % G.get("rim_off_z", 0))
    if len(G.get("body_profile", [])) != 3:
        probs.append("몸체 높이 띠 측정 실패")
    if not G.get("carriage"):
        probs.append("리프트 캐리지 측정 실패")
    for n in ("head", "wrist"):
        if n not in AUTO.get("cams", {}):
            probs.append("%s 카메라 없음" % n)
    import omni.usd
    st = omni.usd.get_context().get_stage()
    items = [p.GetName() for p in st.GetPrimAtPath("/World/Items").GetChildren()] if st.GetPrimAtPath("/World/Items") else []
    if not items:
        probs.append("/World/Items 비어 있음")
    # v6 로봇 에셋 (정지 상태에서 볼 수 있는 것: 경로, 관절 수, 게인)
    from pxr import UsdPhysics
    if not st.GetPrimAtPath(ROOT + "/base_footprint").HasAPI(UsdPhysics.ArticulationRootAPI):
        probs.append("articulation root 가 %s/base_footprint 가 아님" % ROOT)
    js = [p for p in st.GetPrimAtPath(ROOT + "/joints").GetChildren()
          if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)]
    nroll = sum("_roller_" in p.GetName() for p in js)
    if len(js) != 61 or nroll != 48:
        probs.append("움직이는 관절 %d개(롤러 %d) - v6 옴니 USD 는 61(48)" % (len(js), nroll))
    gb = check_gains_usd()
    if gb:
        probs.append("USD 게인이 omni_gains.py 와 다름: %s" % gb)
    if AUTO.get("mode") == "wheel" and not T_.get("holo"):
        probs.append("HolonomicController 준비 안 됨")
    return dict(ok=not probs, problems=probs, items=items, drive_mode=AUTO.get("mode"),
                asset=dict(usd=(builtins.__dict__.get("STRETCH_ASSET") or {}).get("usd"), joints=len(js), rollers=nroll))


def _dbg_dir():
    """이번 실행의 디버그 폴더: output/auto_debug_<시각>/ (없으면 만든다)."""
    import os
    import time
    if AUTO.get("dbg_dir"):
        return AUTO["dbg_dir"]
    base = os.path.join(V7_ROOT, "output") if "V7_ROOT" in globals() else "."   # [수정] 패키지 구조 변경 ([원본] dirname(SCRIPTS)/output)
    d = os.path.join(base if os.path.isdir(base) else ".", "auto_debug_%s" % time.strftime("%m%d_%H%M%S"))
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        d = "."
    AUTO["dbg_dir"] = d
    return d


def save_image(name, rgb, mask_list=()):
    """디버그 이미지 (손목/머리 카메라, YOLO 마스크는 빨간색으로 겹침)."""
    try:
        import os
        from PIL import Image
        im = np.asarray(rgb)[..., :3].astype(np.uint8).copy()
        for m in mask_list:
            im[m] = (0.5 * im[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        k = AUTO["_img_k"] = AUTO.get("_img_k", 0) + 1
        Image.fromarray(im).save(os.path.join(_dbg_dir(), "%03d_t%05.1f_%s.png" % (k, AUTO.get("t", 0.0), name)))
    except Exception as e:
        log("image save failed", err=str(e))


def save_log(tag="auto", final=True):
    """실행 기록 저장 (문제 생기면 output/auto_debug_* 폴더를 통째로 보내 주세요).
    log.json: 결과/이벤트/상태/접촉/측정값, traj.json: 0.25 s 궤적, grid.npz: 지도와 라이다 점."""
    import json
    import os
    d = _dbg_dir()
    fl = AUTO.get("follow_log", [])
    try:
        cts = {"%s|%s" % k if isinstance(k, tuple) else str(k): v for k, v in (T_.get("contacts") or {}).items()}
    except Exception:
        cts = {}
    data = dict(final=final, result=AUTO.get("result"), log=AUTO.get("log"), error=AUTO.get("error"),
                cb_error=AUTO.get("cb_error"), status=auto_status(), follow=fl[::5], grip_check=AUTO.get("grip_check"),
                contacts_all=cts, kin=AUTO.get("kin"), prm=PRM, plan=AUTO.get("plan"),
                cars=AUTO.get("car_hist"), basket=AUTO.get("basket"), grip_tab=AUTO.get("grip_tab"),
                geo={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in AUTO.get("geo", {}).items()
                     if k not in ("head_rel", "hcam_rel", "wcam_rel")})
    try:
        with open(os.path.join(d, "log.json"), "w") as f:
            json.dump(data, f, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o), indent=1)
        with open(os.path.join(d, "traj.json"), "w") as f:
            json.dump(AUTO.get("traj", []), f, ensure_ascii=False, default=str)
        if final and AUTO.get("grid") is not None:
            g = AUTO["grid"]
            P = g.pts3[:: max(1, len(g.pts3) // 80000)]
            np.savez_compressed(os.path.join(d, "grid.npz"), pts3=P, origin=g.origin, res=g.res, ground=g.ground,
                                occ=g.occ, profile=np.array(g.profile),
                                last_scan=AUTO.get("last_scan", np.zeros((0, 3))))
        if final:
            print("[auto] debug saved:", d)
        return d
    except Exception as e:
        print("[auto] log save failed:", e)
        return None


async def _autosave(period=30.0):
    """30 초(실제 시간)마다 중간 저장 - 멈추거나 Isaac 이 죽어도 기록이 남게."""
    import asyncio
    while AUTO.get("state") not in ("done", "error"):
        await asyncio.sleep(period)
        save_log(final=False)


# ----------------------------------------------------------------------------------------------
# 차 도착 기다리기
# ----------------------------------------------------------------------------------------------
async def wait_for_car(timeout=900.0, period=1.0, settle=3, tol_xy=0.03, tol_deg=1.0, tol_door_deg=3.0):
    """로봇은 제자리에서 기다리고, 라이다로 차가 들어와 멈추고 문이 열릴 때까지 본다.
    정차 판단: 차 옆면 직선(방향/위치)과 차 길이 방향 끝, 열린 문 개수/각도가 settle 번 연속 거의 같음.
    정차 뒤에는 움직이던 차의 흔적이 남지 않게 지도를 새로 만든다."""
    AUTO["state"] = "wait_car"
    x, y, _ = base_pose2d()
    t_end = AUTO["t"] + timeout
    prev, stable = None, 0
    n_seen = 0
    while AUTO["t"] < t_end:
        await lidar_fresh()                                            # [수정] JT128 새 한 바퀴 기다림 ([원본] 없음)
        P = lidar_scan()
        car = fit_car_and_doors(P - [0, 0, AUTO.get("ground_z", 0.0)], (x, y), exclude_discs=lynx_discs(0.15))
        if car is not None:
            n_seen += 1
            ends = [car["side_c"] + car["u"] * car["s_range"][0], car["side_c"] + car["u"] * car["s_range"][1]]
            sig = dict(u=car["u"], ends=ends, side=car["side_c"], n=car["n"],
                       doors=sorted(round(d["open_deg"]) for d in car["doors"]))
            if prev is not None:
                ang = math.degrees(math.acos(float(np.clip(abs(sig["u"] @ prev["u"]), -1, 1))))
                off = abs(float((sig["side"] - prev["side"]) @ sig["n"]))          # 옆면이 옆으로 움직였나
                dend = min(max(np.linalg.norm(a - b) for a, b in zip(sig["ends"], prev["ends"])),
                           max(np.linalg.norm(a - b) for a, b in zip(sig["ends"], prev["ends"][::-1])))
                same_doors = len(sig["doors"]) == len(prev["doors"]) and \
                    all(abs(a - b) <= tol_door_deg for a, b in zip(sig["doors"], prev["doors"]))
                if ang < tol_deg and off < tol_xy and dend < 3 * tol_xy and same_doors and sig["doors"]:
                    stable += 1
                else:
                    stable = 0
            prev = sig
            if stable >= settle:
                log("car stopped, doors open", doors=sig["doors"], side=np.round(sig["side"], 3).tolist(), scans=n_seen)
                return True
        await sim_sleep(period)
    return False


# ----------------------------------------------------------------------------------------------
# 임무
# ----------------------------------------------------------------------------------------------
async def mission(item_cls="danger", max_tries=3, both_sides=True, wait_car=True):   # [수정] 대상은 물품별 판정 ([원본] item_cls="water_bottle")
    """wait_car=True: 차가 들어와 멈추고 문이 열릴 때까지 기다렸다가 시작 (정차 위치는 매번 달라도 됨)."""
    import omni.timeline
    import omni.kit.app
    AUTO.update(state="init", log=[], result=None, error=None, abort_req=False, follow_log=[], work_violation=0,
                max_tilt=0.0, t=0.0, held=None, scan_pts=[], lynx=None, drive=None, hold=None, work=False,
                cb_error=None, s_prev=None, s_speed=0.0, report=dict(picked=[], skipped=[], doors=[]))
    # [수정] _rec_t 초기화: 이전 실행의 마지막 기록 시각이 남아 있으면 t 가 그 값을 넘을 때까지 traj 가 비어 있음 (실행 3회차)
    AUTO.update(traj=[], dbg_dir=None, car_hist=[], _img_k=0, _rec_t=-1.0)
    # [원본] AUTO.update(traj=[], dbg_dir=None, car_hist=[], _img_k=0)
    R_ = AUTO["report"]
    import asyncio
    log("debug dir", path=_dbg_dir())
    AUTO["_autosave_task"] = asyncio.ensure_future(_autosave())
    # [수정] Roboflow 검사 연동: INSPECTION_UI_PORT 가 있으면 손목 프레임 전송기를 켠다 (없으면 로컬 YOLO 만)
    import os
    from pathlib import Path
    from runpy import run_path
    inspection = None
    AUTO["inspection_bridge"] = None
    AUTO["inspection_observations"] = []
    if os.environ.get("INSPECTION_UI_PORT"):
        try:
            bridge = run_path(str(Path(SCRIPTS) / "inspection_bridge.py"))
            geometry = run_path(str(Path(SCRIPTS) / "inspection_pose.py"))
            AUTO["inspection_localize"] = geometry["localize"]
            inspection = bridge["InspectionBridge"].from_env()
            AUTO["inspection_bridge"] = inspection
        except (OSError, RuntimeError):
            print("[inspection] 검사 연동 모듈을 시작하지 못했습니다.")
    # [원본] (없음)
    try:
        tl = omni.timeline.get_timeline_interface()
        tl.play()
        app = omni.kit.app.get_app()
        for _ in range(30):
            await app.next_update_async()
        if AUTO.get("sub") is None:
            start_callbacks()
        await sim_sleep(0.5)
        ac = asset_check_runtime()                                   # v6: 총질량 58.6 / 리프트 아래 4.90 / DOF 61 / 게인
        log("asset check", **{k: v for k, v in ac.items()})
        await sim_sleep(1.0)                                         # 바퀴 롤러가 바닥에 내려앉기
        await joints(**arm_targets(lift=0.0, ext=0.0, yaw=0.0, pitch=0.0, roll=0.0))
        K = calibrate_kin()
        await calibrate_gripper()
        log("Lula FK 확인 (패드 점, FK - 시뮬레이터)", diff_mm=fk_check())      # [복사본 접근 2번]
        K["travel_pad_z"] = K["base_z"] + K["PAD_DZ"]
        AUTO["r_work"] = K["r_base"] + K["PAD_X0"] + K["ext_max"] + PRM["work_extra"]
        x, y, _ = base_pose2d()
        AUTO["state"] = "scan"
        await set_lynx_mode("stop")
        AUTO["grid"] = Grid((x, y), size=24.0)
        if not await lidar_fresh(5.0):                                 # [수정] JT128 첫 한 바퀴 ([원본] 없음)
            raise RuntimeError("JT128 점 구름이 오지 않음 - Isaac 을 motion BVH 켜고 실행했는지 확인 (tools/start_isaac_jt128.sh)")
        lidar_scan()                                                   # 지면 높이
        if wait_car and not await wait_for_car():
            raise RuntimeError("차가 들어와 멈추지 않음 (시간 초과)")
        await lidar_fresh()                                            # [수정] JT128 ([원본] 없음)
        P0 = lidar_scan()                                              # 정차 뒤 첫 스캔부터 지도 시작
        if len(P0) < 1000:
            raise RuntimeError("JT128 점이 너무 적음 (%d)" % len(P0))   # [수정] 문구 ([원본] "라이다(레이캐스트) 점이 너무 적음 ...")
        AUTO["grid"] = Grid((x, y), size=24.0, ground=AUTO.get("ground_z", 0.0), profile=body_profile(K))
        AUTO["grid"].add_points(P0)
        AUTO["scan_pts"] = [P0]
        log("first scan", n=len(P0), ground_z=round(AUTO.get("ground_z", 0.0), 3))
        # [v9 2026-12-03 사용자] 위치 추정을 켰으면 출발 전 5 s 정지해서 자이로 바이어스 보정 (실물 로봇 기동 절차와 같음)
        if globals().get("LOC", {}).get("odom") is not None:
            AUTO["state"] = "gyro_calib"
            # [v9.5 2026-12-03 사용자] 보정 중 Lynx 정지 + 보정 중 바퀴가 움직였으면(최대 > 0.1 rad/s) 버리고 다시 (최대 3번)
            #   UI #4 실측: 보정 30 s 동안 바퀴 최대 0.76 rad/s, 몸체 0.0009 rad/s 회전 -> 바이어스 0.001365 (실제 0.0005)
            await set_lynx_mode("stop")
            T_["brake"] = True                                          # [v9.2] 바퀴 브레이크 걸고 보정
            _a = art()
            for _try in range(3):
                # [v9.3] 브레이크 뒤 바퀴 엔코더로 1 s 연속 정지 확인 후 보정 (최대 10 s 대기)
                _still, _tw = 0.0, 0.0
                while _tw < 10.0 and _still < 1.0:
                    await sim_sleep(0.1); _tw += 0.1
                    _qd = _a.get_joint_velocities()
                    _still = _still + 0.1 if max(abs(float(_qd[i])) for i in LOC["wheel_idx"]) < 0.03 else 0.0   # [v9.4] 정지 중 관절 떨림 0.02
                log("brake settle", waited_s=round(_tw, 1), still=_still >= 1.0, attempt=_try)
                loc_gyro_calib_begin()
                await sim_sleep(30.0)                                   # [v9.4 사용자] 30 s(1800개)
                _gb, _gn, _gd = loc_gyro_calib_end()
                log("gyro calib", bias=round(_gb, 6), n=_gn, sec=30.0, attempt=_try, **_gd)
                if _gd.get("wheel_max", 0.0) <= 0.1:
                    break
                log("gyro calib 다시 (보정 중 바퀴 움직임)", wheel_max=_gd.get("wheel_max"), attempt=_try)
            T_["brake"] = False
        await set_lynx_mode("follow")
        # [수정] 멀리서 출발: 차량 YOLO 로 차를 찾아 대기 자리까지 민코프스키 접근. 출발 위치는 차 기준으로 기억 (복귀용)
        AUTO["home_car"] = None
        if PRM.get("approach_from_far") and PRM.get("approach") == "minkowski":
            AUTO["state"] = "approach_car"
            hx, hy, hth = base_pose2d()
            m_far = await approach_car_from_far()
            if m_far is None:
                raise RuntimeError("멀리서 차를 찾아 다가가지 못함 (차량 YOLO / 경로)")
            AUTO["home_car_model"] = m_far
            AUTO["home_car"] = (m_far.frame.to_car([[hx, hy]])[0], m_far.frame.yaw_to_car(hth))
            P1 = await scan_update()
            AUTO["scan_pts"] = [P1]
            x, y, _ = base_pose2d()
            if AUTO.get("lynx_visual"):
                await set_lynx_mode("wait")
        # [원본] (없음 - 차 옆 2 m 에서 출발)
        car = fit_car_and_doors(np.vstack(AUTO["scan_pts"]) - [0, 0, AUTO["grid"].ground], (x, y),
                                exclude_discs=lynx_discs(0.15))
        if car is None or not car["doors"]:
            raise RuntimeError("차/열린 문을 찾지 못함 (라이다 점 %d)" % len(P0))
        # [수정] 차량 YOLO(vehicle_det) + 머리 깊이 + 라이다 -> 차 모델 (차 기준 좌표). 출발 위치도 차 기준으로 기억 (복귀용)
        AUTO["vehicle_model"] = None
        if PRM.get("approach") == "minkowski":
            mid = car["side_c"] + car["u"] * float(np.mean(car["s_range"])) - car["n"] * 0.9
            AUTO["vehicle_model"] = await sense_vehicle(face_xy=mid, prev=AUTO.get("home_car_model"), tag="vehicle_start")   # [수정] 멀리서 만든 차 좌표계에 묶음
            if AUTO["vehicle_model"] is not None and AUTO.get("home_car") is None:   # [수정] 멀리서 출발했으면 그 위치 유지
                hx, hy, hth = base_pose2d()
                F0 = AUTO["vehicle_model"].frame
                AUTO["home_car"] = (F0.to_car([[hx, hy]])[0], F0.yaw_to_car(hth))
        # [원본] (없음 - 라이다 직선 맞추기만)
        sides = [("A", car)]
        k = 0
        while k < len(sides):
            side, car = sides[k]
            served = []                                                # 처리한 문의 경첩 위치
            for _ in range(6):
                # 쌓인 스캔으로 이쪽 옆면을 다시 맞춰 새로 보이는 문을 찾는다 (처음엔 가려 안 보이던 문)
                xx, yy, _ = base_pose2d()
                if served:
                    c2 = fit_car_and_doors(np.vstack(AUTO["scan_pts"]) - [0, 0, AUTO["grid"].ground], (xx, yy),
                                           exclude_discs=lynx_discs(0.15), axis=car["u"])
                    if c2 is not None and c2["n"] @ car["n"] > 0.5:
                        car = c2
                AUTO["car"] = car
                pend = [d for d in car["doors"] if not any(np.linalg.norm(d["hinge"] - h) < 0.4 for h in served)]
                # [수정 2026-12-03 사용자] 한쪽에서 문 2개를 처리한 뒤 새로 잡힌 문은 차 모델(YOLO+깊이)에도 있을 때만 간다.
                #   UI #5: 차 앞끝보다 앞(경첩 y -5.71)에 가짜 세 번째 문 -> B2 로 갔다가 이동 실패, Lynx 와 자리가 꼬여 함께 복귀 실패
                if len(served) >= 2 and pend:
                    vm_ = AUTO.get("vehicle_model")
                    real = [d for d in pend if vm_ is not None and _match_door(vm_, d["hinge"]) is not None]
                    if len(real) < len(pend):
                        log("%s: 차 모델에 없는 문 건너뜀" % side, hinges=[np.round(d["hinge"], 2).tolist() for d in pend if not any(d is r for r in real)])
                    pend = real
                if not pend:
                    break
                _log_car(car, side)
                door = min(pend, key=lambda d: np.linalg.norm(d["opening_center"] - np.array([xx, yy])))
                tag = "%s%d" % (side, len(served))
                R_["doors"].append(tag)
                await serve_door(car, door, tag, item_cls, max_tries=max_tries)
                served.append(door["hinge"])
                if len(served) == 1 and len(car["doors"]) == 1:
                    await scan_update(full=True)                      # 문이 하나만 보였으면 여기서 한 번 더 스캔
            if both_sides and k == 0:
                car2 = await go_other_side(car)
                if car2 is not None and car2["doors"]:
                    sides.append(("B", car2))
                else:
                    log("반대편 문 없음 또는 갈 수 없음")
            k += 1
        AUTO["work"] = False
        await to_travel()
        # [수정] 복귀: 차를 다시 인식해 차 기준으로 기억한 출발 위치로 (차가 움직였어도 상대 위치) ([원본] 없음)
        if AUTO.get("home_car") is not None and AUTO.get("vehicle_model") is not None:
            AUTO["state"] = "return_home"
            m = AUTO["vehicle_model"]
            m2 = await sense_vehicle(face_xy=m.frame.c, prev=m, tag="vehicle_home")
            m = m2 or m
            hc, hyaw = AUTO["home_car"]
            hw = m.frame.to_world([hc])[0]
            # [수정 2026-12-02 사용자] 복귀도 Lynx 를 데리고 간다: 반대편 건너가기와 같은 근접 추종(0.5 m 구간마다 Lynx 붙기 확인).
            #   실측: nav 로 혼자 8.7 m 출발 -> 차 뒤 모서리를 돌자 Lynx 시야에서 사라져 target_unavailable, Lynx 는 B쪽에 남음.
            # [원본] await set_lynx_mode("follow")
            # [원본] ok_home = await nav(hw, m.frame.yaw_to_world(hyaw), tag="home")
            ok_home = await return_home_with_lynx(hw, m.frame.yaw_to_world(hyaw), frame=m.frame, model=m)
            log("복귀", ok=bool(ok_home), goal=np.round(hw, 3).tolist())
        await set_lynx_mode("stop")
        n_ok = sum(1 for p in R_["picked"] if p["success"])
        AUTO["result"] = dict(success=n_ok > 0, picked_ok=n_ok, picked=R_["picked"],
                              skipped=[dict(door=s["door"], item=np.round(s["center"], 3).tolist(), why=s["why"]) for s in R_["skipped"]],
                              doors=R_["doors"], max_tilt=round(AUTO["max_tilt"], 2),
                              car_touch=contacts()["car_touch"], lynx_touch=contacts().get("lynx_touch"),
                              work_violation=AUTO.get("work_violation", 0), asset=AUTO.get("asset_check"),
                              holo_sign_flipped=bool(T_.get("holo_sign_flipped")))
        log("result", picked_ok=n_ok, skipped=len(R_["skipped"]), doors=R_["doors"])
        AUTO["state"] = "done"
        save_log()
        return AUTO["result"]
    except Exception:
        import traceback
        AUTO["state"] = "error"
        AUTO["error"] = traceback.format_exc()
        print("[auto] mission error:", AUTO["error"])
        try:
            AUTO["drive"] = None
            link = globals().get("lynx_handover")
            if link is not None:
                link.stop_motion()
            else:
                lynx_hold(backoff=False)
                robot2.wheels(0.0, 0.0)
            move(vlin=0.1, **arm_targets(ext=0.0))
        except Exception:
            pass
        AUTO["result"] = dict(success=False, picked=R_["picked"], error=AUTO["error"].splitlines()[-1])
        save_log()
        return AUTO["result"]
    # [수정] Roboflow 검사 연동 종료 (중단이면 aborted)
    finally:
        if inspection is not None:
            inspection.finish(aborted=AUTO.get("state") != "done")
        AUTO["inspection_bridge"] = None
    # [원본] (없음)
