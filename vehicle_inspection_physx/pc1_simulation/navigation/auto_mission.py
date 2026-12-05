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

# [수정 2026-12-02 사용자] 단검 제외 (집지 않음)
# [이전] CLASS_TO_PRIM = {"water_bottle": "WaterBottle", "tissue_roll": "TissueRoll", "sunfuel": "SunFuel", "dagger": "Dagger"}
CLASS_TO_PRIM = {"water_bottle": "WaterBottle", "tissue_roll": "TissueRoll", "sunfuel": "SunFuel"}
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
    AUTO["mast_band"] = (c_top, h_lo + off - pad)                    # [2026-12-05] 마스트만 있는 띠 (auto_core._band_clear 가 실제 단면으로)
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
    """[수정 2026-12-04 사용자 "다 고치자"] 이동 높이로: 팔 접기 -> 손목 수평 -> (내릴 때) 지나는 높이가 비는 곳까지 물러남 -> 리프트.
    원인: 위에서 잡기 실패 뒤 손목이 아래 90°, 베이스가 문 안인 채로 리프트를 0.09 m 로 내려 손이 문턱·시트를 눌러 로봇이 넘어감
    (12-04 시트 시험 2회: 21°, 89°. 재현 시험: 그대로 89°, 손목 먼저 펴면 0.87° 이지만 문 안에서는 편 손목도 문턱에 눌려 -65° 로 꺾임).
    [이전] fold_arm 뒤 바로 joints(lift=travel_lift)"""
    await fold_arm()
    q = q_named()
    if any(abs(q[j]) > 0.05 for j in WRIST_J):
        await joints(vrot=0.8, **arm_targets(yaw=0.0, pitch=0.0, roll=0.0))
    tl = travel_lift()
    if abs(q["lift_joint"] - tl) > 0.01:
        if tl < q["lift_joint"]:
            await lower_spot(tl)
        # [2026-12-04 사용자 "리프트 내리는 속도도 빠르게"] 빈손이면 0.40 m/s (URDF lift_joint 속도 한계 0.5, 보기 단계 올림 DETECT_SPEED 0.5 보다 낮게).
        #   물품을 들고 있으면 이전 0.12 그대로. [이전] 항상 vlin=0.12
        v_dn = 0.12 if (AUTO.get("held") or tl > q["lift_joint"]) else 0.40
        if not await joints(vlin=v_dn, **arm_targets(lift=tl)) and tilt_deg() > PRM["tilt_stop_deg"]:
            log("to_travel: 리프트 내리다 기울어짐 -> 5 cm 다시 올림", tilt=round(tilt_deg(), 1))
            await joints(vlin=0.12, **arm_targets(lift=min(1.1, q_named()["lift_joint"] + 0.05)))


async def lower_spot(lift_to, margin=0.05, max_back=0.60):
    """리프트를 lift_to 로 내릴 때 손(코)이 지나는 높이가 비어 있지 않으면 보고 있는 방향 반대로 똑바로 물러난다 (raise_safely 와 같은 검사 sweep_clear, 같은 여유 5 cm).
    12-04 확인: 사고 자세(문 안 x 0.33~0.42)에서 sweep_clear -0.07~-0.09, 0.2~0.3 m 물러나면 +0.07~0.14."""
    K, g = AUTO["kin"], AUTO.get("grid")
    if g is None:
        return
    x, y, th = base_pose2d()
    z_now, z_to = float(pad_world()[0][2]), K["base_z"] + K["PAD_DZ"] + lift_to
    c0 = float(sweep_clear(g, (x, y), th, K, z_now, z_to))
    if c0 >= margin:
        return
    back = -np.array([math.cos(th), math.sin(th)])
    best = (c0, np.array([x, y]))
    for d in np.arange(0.05, max_back + 1e-6, 0.05):
        p = np.array([x, y]) + d * back
        c = float(sweep_clear(g, p, th, K, z_now, z_to))
        if c > best[0]:
            best = (c, p)
        if c >= margin:
            break
    log("리프트 내리기 전 물러남", clear_before=round(c0, 3), clear_at=round(best[0], 3), back=round(float(np.linalg.norm(best[1] - np.array([x, y]))), 3))
    if np.linalg.norm(best[1] - np.array([x, y])) > 0.01:
        await straight(tuple(best[1]), th, 0.08, nose=None, final=True, tag="lower_back")


# [수정 2026-12-03 사용자] 팔 접기·들어 올리기 설정을 한곳에. 팔 접는 속도는 상태(물품을 들고 있는가)로 정한다.
#   vlin 은 팔 관절 하나당 속도, 팔은 4단 -> 전체 속도 = 4 x vlin.
ARM_PRM = dict(
    fold_v_held=0.05,     # [측정 시험대] 물품을 들고 팔 접는 전체 속도 [m/s] (gripper_bench_kit retract_v). [이전] GRIP_PRM["retract_v"]
    fold_v_empty=0.32,    # [기존 값] 빈손으로 팔 접는 전체 속도 [m/s] (관절당 0.08)
    lift_out_min=0.07,    # [선정 2026-11-30] 잡은 뒤 팔 접기 전 최소 상승 [m] (3.5 cm 로 좌석·문턱에 걸림). [이전] GRIP_PRM["lift_out_min"]
)


def fold_vlin():
    """팔 접는 관절당 속도: 물품을 들고 있으면 느리게(흔들림에 빠짐), 빈손이면 기존 속도."""
    return (ARM_PRM["fold_v_held"] if AUTO.get("held") else ARM_PRM["fold_v_empty"]) / len(ARM_J)


async def fold_arm():
    q = q_named()
    if sum(q[j] for j in ARM_J) > 0.01:
        await joints(vlin=fold_vlin(), **arm_targets(ext=0.0))   # [수정 2026-12-03 사용자] [이전] vlin=0.08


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


def lift_keep_ok(goal_xy, goal_yaw):
    """[2026-12-03 사용자] 접근(둘러보기 -> 진입 시작점) 때 리프트를 내리지 않고 가도 되는가.
    지금 자리 ~ 목표 직선 위 5 cm 간격 자리마다, 이동 높이 ~ 지금 리프트 높이 띠에서 코·팔 여유(sweep_clear)가 PRM["m_arm"] 이상.
    리프트가 이미 이동 높이면 False (내릴 것이 없음). 못 구하면 False (이전처럼 내림)."""
    try:
        K, q = AUTO["kin"], q_named()
        z_tr = K.get("travel_pad_z", K["base_z"] + K["PAD_DZ"])
        z_now = K["base_z"] + K["PAD_DZ"] + float(q["lift_joint"])
        if z_now - z_tr < 0.05:
            return False
        b = base_pose2d()
        a, g = np.array(b[:2], float), np.asarray(goal_xy, float)
        n = max(2, int(math.hypot(*(g - a)) / 0.05) + 1)
        for t in np.linspace(0.0, 1.0, n):
            for yw in (b[2], goal_yaw):
                if sweep_clear(AUTO["grid"], a + (g - a) * t, yw, K, z_tr, z_now) < PRM["m_arm"]:
                    return False
        return True
    except Exception:
        return False


async def nav(goal_xy, goal_yaw, r_plan=None, vmax=None, timeout=120.0, tag="", tries=4, face_path=True, margin=None, keep_lift=False):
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
        # [사용자 승인 2026-12-04 "개선안에 맞게"] 경로의 최소 여유를 주행기가 실제로 달리는 기준과 같게: 주행기(auto_sim._drive_step)는 격자 여유가
        #   stop_clear + v_min_clear (0.02 + 0.05 = 0.07 m) 이하이면 최소 속도를 내지 않고 '막힘(deadband)' 으로 멈춤. 위 식은 0.055 m 라
        #   경로가 0.055~0.07 m 로 지나면 '막힘 -> 다시 계획' 을 되풀이 (12-04 세운 캔 10 회: 진입 시작점 이동 한 번에 7 번, 약 30 s).
        #   주행기 기준(안전)은 그대로, 경로만 그 기준을 지킴. [이전] 위 c_drive 그대로 (0.055)
        c_drive = max(c_drive, PRM["stop_clear"] + PRM.get("v_min_clear", 0.05))
        margin = float(np.clip(AUTO["grid"].clearance(goal_xy) - r_plan - 0.01, min(c_drive, PRM["nav_margin"]), PRM["nav_margin"]))
    if keep_lift:                                                   # [2026-12-03 사용자] 접근 단계: 리프트를 내리지 않고 (팔만 접음). [이전] 항상 to_travel()
        await fold_arm()
        log("접근: 리프트 유지", tag=tag, lift=round(float(q_named()["lift_joint"]), 3))
    else:
        await to_travel()
    n_blk_lift = 0                                                  # [2026-12-04] 리프트 든 채 '막힘' 횟수
    for k in range(tries):
        # [버그 수정 2026-12-04] 리프트를 유지한 채 다시 계획할 때: 출발 때 한 번만 본 lift_keep_ok 가 빠져나오기(escape)·새 경로 뒤에는 맞지 않음
        #   (앞문 top_look_pre: 빠져나온 자리에서 lift_keep_ok False 인데 리프트 1.1 m 그대로 -> 가다 서다만 반복하며 40 s 넘게 제자리). 다시 보고 안 되면 내림.
        if keep_lift and k > 0 and not lift_keep_ok(goal_xy, goal_yaw):
            log("접근: 리프트 유지 불가 -> 내림", tag=tag, attempt=k)
            keep_lift = False
            await to_travel()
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
        p_chk, t_chk = np.array(base_pose2d()[:2], float), AUTO["t"]   # [2026-12-04] 리프트 유지 주행의 제자리 감시
        while True:
            t_next = AUTO["t"] + PRM["rescan_period"]
            await sim_wait(lambda: D["status"] != "run" or AUTO["t"] >= t_next, timeout=PRM["rescan_period"] + 1)
            if D["status"] == "done":
                return True
            # [버그 수정 2026-12-04] 리프트를 유지한 채 6 s 동안 2 cm 도 못 가면 (주행이 '막힘' 으로 세지 못하는 가다 서다) 리프트를 내리고 다시 계획.
            #   [이전] timeout 120 s 까지 제자리
            if keep_lift and D["status"] == "run" and AUTO["t"] - t_chk > 6.0:
                p_now = np.array(base_pose2d()[:2], float)
                if float(np.linalg.norm(p_now - p_chk)) < 0.02:
                    log("접근: 리프트 유지한 채 못 나아감 -> 내리고 다시", tag=tag, at=np.round(p_now, 3).tolist())
                    AUTO["drive"]["status"] = "stop"
                    keep_lift = False
                    await to_travel()
                    replan = True
                    break
                p_chk, t_chk = p_now, AUTO["t"]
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
            # [사용자 승인 2026-12-05] 방향을 아는 이동(face_path=False: 목표 yaw 유지)은 막힘 검사도 정지선과 같은 grid_clear_mast (마스트 띠 실제 단면).
            #   방향이 바뀌는 이동(face_path=True)은 원 그대로 (th=None -> 이전과 같은 값). [직전] g.clearance(p) < r_plan + margin * 0.5
            th_chk = None if face_path else float(goal_yaw)
            for a, b in zip(rem[:-1], rem[1:]):
                n = max(2, int(np.linalg.norm(b - a) / g.res))
                _bad = [a + (b - a) * t for t in np.linspace(0, 1, n)[1:-1] if grid_clear_mast(g, a + (b - a) * t, K["r_base"], th=th_chk) + K["r_base"] < r_plan + margin * 0.5]
                if _bad:
                    replan = True
                    _blk = dict(at=np.round(_bad[0], 3).tolist(), **grid_why(g, _bad[0], K["r_base"], th=th_chk))   # [2026-12-05 로그] 막힌 곳과 띠
                    break
            if replan:
                log("path blocked by new scan -> replan", tag=tag, **(_blk if "_blk" in locals() else {}))   # [직전] log(..., tag=tag)
                AUTO["drive"]["status"] = "stop"
                break
        if D["status"] == "tilt":
            await sim_sleep(1.0)
        # [안전 2026-12-04 사용자 승인] 몸체가 이미 닿아 있으면 (베이스 여유 < 0) 다시 계획하지 않고 멈춤.
        #   12-04 시험: 열린 앞문에 닿은 채 '막힘 -> 빠져나오기 -> 다시 계획' 을 되풀이하며 문짝을 계속 들이받음 (blocked breakdown base -0.017).
        #   [이전] 닿아 있어도 tries 번까지 다시 계획
        if D["status"] == "blocked":
            xb, yb, thb = base_pose2d()
            c_touch = footprint_clear(AUTO["grid"], (xb, yb, thb), K["r_base"], nose=nose_now())
            if c_touch < 0.0:
                log("닿음 -> 멈춤 (다시 계획 안 함)", tag=tag, clear=round(float(c_touch), 3), at=np.round([xb, yb, thb], 3).tolist())
                return False
            # [2026-12-04 사용자 승인] 리프트를 든 채 '막힘' 이 2 번이면 리프트를 내리고 다시 계획 (데드밴드에서 가다 서다만 되풀이: 앞문 뚜껑 쪽 누운 캔 top_look_pre).
            #   [이전] 위 6 s 제자리 감시는 '달리는 중' 에만 걸려 '막힘' 되풀이는 못 잡음
            if keep_lift:
                n_blk_lift += 1
                if n_blk_lift >= 2:
                    log("접근: 리프트 든 채 2 번 막힘 -> 내리고 다시", tag=tag, attempt=k)
                    keep_lift = False
                    await to_travel()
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
    # [수정 2026-12-04 사용자] 차에 바짝 붙은 자리에서 리프트부터 내리던 순서를 바꿈: 팔 접고 손목 편 뒤 먼저 물러나고, 끝에 이동 높이로.
    #   [이전] await to_travel()  (물러나기 전에 리프트를 내림 = 12-04 넘어짐과 같은 순서)
    await fold_arm()
    if any(abs(q_named()[j]) > 0.05 for j in WRIST_J):
        await joints(vrot=0.8, **arm_targets(yaw=0.0, pitch=0.0, roll=0.0))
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
    await to_travel()                                              # [수정 2026-12-04] 물러난 뒤에 내림
    x, y, th = base_pose2d()
    log("skip back_off done", tag=tag, clear_after=round(float(footprint_clear(g, (x, y, th), K["r_base"], nose=nose_now())), 3))


async def straight(goal_xy, goal_yaw, vmax, nose="auto", final=False, tag="", tol_xy=None):
    """짧은 직선 이동 (집기 진입/빠짐, 제자리 회전). 방향은 목표 yaw 유지. tol_xy: 이 이동만의 도착 기준 (None = PRM)."""
    D = nav_start([np.array(base_pose2d()[:2]), np.asarray(goal_xy, float)], goal_yaw, vmax=vmax, nose=nose,
                  final=final, tag=tag, face_path=False, tol_xy=tol_xy)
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


async def raise_safely(lift, tag="raise", vlin=0.12):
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
    _why = {"코 높이(sweep)": 0, "베이스": 0, "옮기는 직선": 0, "이동 실패": 0}   # [2026-12-05 로그] 후보가 떨어진 이유 수
    _wb = None
    for bk, lt in cands:
        p = np.array([x, y]) - fwd * bk + left * lt
        # [사용자 2026-12-05 "집는거 부터 성공해보자"] 베이스 여유는 계획기 lift_raise_ok 와 같은 base_clear(실제 점, 높이별, 마스트 실제 단면, th) (P1·P3).
        #   근거: 뒷문 6번 (12-05) 계획기는 '올릴 수 있음'(옆에서·비스듬히 위에서 잡기), 실행기는 격자 원(모든 높이 점을 바닥 반지름 21 cm 로)으로
        #   높이 1.39 m 열린 문 윗모서리까지 재서 '리프트를 움직일 자리 없음' -> '진입점에서 리프트를 올릴 수 없음'. 코가 지나는 높이(sweep_clear 5 cm,
        #   '문 유리 충돌체가 센서 점보다 두꺼움')는 그대로. 옮기는 직선(line_ok)도 주행기 최소 속도 판정과 같은 실제 점 거리 (footprint_clear pts=True).
        #   [직전] if sweep_clear(g, p, th, K, z_now, z_to) < 0.05 or g.clearance(p) - K["r_base"] < 0.05:   # 문 유리 충돌체(볼록 껍질)가 센서 점보다 두꺼움
        #   [직전] line_ok = all(footprint_clear(g, (q[0], q[1], th), K["r_base"], nose=nose_now()) >= 0.03 for q in ...)
        if sweep_clear(g, p, th, K, z_now, z_to) < 0.05:
            _why["코 높이(sweep)"] += 1
            continue
        if base_clear(g, p, K, th=th) < 0.05:
            _why["베이스"] += 1
            if _wb is None:
                _wb = base_why(g, p, K, th=th)
            continue
        line_ok = all(footprint_clear(g, (q[0], q[1], th), K["r_base"], nose=nose_now(), pts=True) >= 0.03
                      for q in (np.array([x, y]) + (p - np.array([x, y])) * t for t in np.linspace(0, 1, 8)))
        if not line_ok:
            _why["옮기는 직선"] += 1
            continue
        if bk > 0 or lt != 0:
            log("move before lift change", tag=tag, back=round(float(bk), 2), side=round(float(lt), 2))
            if not await straight(p, th, 0.08, tag="lift_spot"):
                _why["이동 실패"] += 1
                continue
        await joints(vlin=vlin, **arm_targets(lift=lift, ext=0.0, yaw=0.0, pitch=0.0, roll=0.0))   # [사용자 2026-12-03] 검출 단계는 최대 속도 (top_look). [이전] vlin=0.12 고정
        return True
    log("리프트를 움직일 자리 없음", tag=tag, lift=round(lift, 2), why=_why, base_first=None if _wb is None else why_txt(_wb))   # [2026-12-05 로그] [직전] why 없음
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


def _mn_med(P):
    return np.median(np.asarray(P, float), axis=0)


LOOK_DOWN_PITCH = 0.52   # [2026-12-03 사용자] 둘러보기 마지막: 손목 30° 아래 (예전 TOP_LOOK_PITCH 와 같은 값)
# [사용자 2026-12-03 밤] 문 앞에 서자마자 리프트를 올리고 손목을 45° 숙여 한 번만 내려다본다 (시트 위·발 매트가 한 장에 들어옴).
#   근거 (차 장면 문 앞 시험 tg_door_down.py, gn_data/door_down.json): 리프트 1.1 m + 팔 0.3 m 에서 45°·30° 모두 썬연료 8/8 검출
#   (누운 캔 6가지 + 세움 + 매트, 신뢰도 0.81~0.92), 빈 시트 잘못 찾음 0. 리프트 0.9 m·팔 0·45° 는 4번 놓침.
#   라이다가 누운 캔을 놓쳐 문을 넘어간 경우(앞 시트 +45°)도 이 한 장으로는 8/8. 자세 바꾸는 시간 1.3~5.5 s (DETECT_SPEED).
#   위치 오차는 시트 16~62 mm (카메라 쪽 면만 보임) -> 확인용. 집기 전 측정은 이후 단계(grasp_search / top_look) 그대로.
#   리프트를 못 올리는 자리면 이전 둘러보기 3번 (look_lift 수평 2 + 30°) 으로 대신함.
LOOK_ONE = dict(lift=1.10, ext=0.30, pitch_deg=45.0)
# [2026-12-05 사용자 "그 보기 자세는 찾기만 하는 용도가 맞아 그럼 너의 의도대로 바꿔줘"] 팔 뻗기·손목 숙이기 전에 충돌 모델(collision_model, 팔·손 구 + 지도 점)로
#   지금 자세 -> 보기 자세 경로를 판정. 막히면 팔을 줄여(ext_steps) 다시, 손목 숙임이 막히면 수평으로. 다 막히면 팔·손목을 움직이지 않고 찍음.
#   근거: 반대편 뒷문(12-05 시험)에서 리프트 1.1 m·팔 0.3 m·45° 자세의 오른쪽 손끝이 열린 문 창유리에 닿아 문을 1.1° 밈 (문 감시 기록).
#   같은 자세를 충돌 모델로 다시 재면 손 여유 -1.8 cm (불합격), 팔 0.1 m·45° 는 +8.9 cm (합격). 이 자세는 찾기용 (위치 오차 16~62 mm, 측정은 이후 단계)이라 팔을 줄여도 됨.
#   [이전] 판정 없이 바로 joints(ext, pitch)
LOOK_SAFE_PRM = dict(use=True, ext_steps=(0.30, 0.20, 0.10, 0.0))


def look_pose_safe(lift_v, ext_v, wp):
    """[2026-12-05] 보기 자세 (팔 길이, 손목 숙임) 를 충돌 판정으로 고름. 반환 (ext, pitch, 기록 dict). 판정 모듈이 없으면 요청 그대로 (이전 동작)."""
    P = LOOK_SAFE_PRM
    CM = _coll_mod() if P["use"] else None
    if CM is None:
        return ext_v, wp, dict(checked=False)
    b = base_pose2d(); base = (float(b[0]), float(b[1]), float(b[2]))
    z0 = float(AUTO.get("ground_z", 0.0))
    cloud = CM.DoorCloud(np.array(base[:2], float)); cloud.add(AUTO["grid"].pts3)
    q = q_named()
    ext_now = float(sum(q[j] for j in ARM_J))
    q0 = CM.q_of(float(q["lift_joint"]), ext_now, (float(q["wrist_yaw_joint"]), float(q["wrist_pitch_joint"]), float(q["wrist_roll_joint"])), GRIP_MAX)
    tried = []
    for e in [x for x in P["ext_steps"] if x <= ext_v + 1e-6] or [ext_v]:
        for p in ((wp, 0.0) if wp else (0.0,)):
            q1 = CM.q_of(lift_v, e, (0.0, p, 0.0), GRIP_MAX)
            r = CM.path_check(cloud, [(q0, base, None), (q1, base, None)], z0)
            tried.append((e, round(math.degrees(p), 1), bool(r["ok"]), round(float(r["worst"]), 4), r.get("link")))
            if r["ok"]:
                return e, p, dict(checked=True, ext=e, pitch_deg=round(math.degrees(p), 1), tried=tried)
    return ext_now, float(q["wrist_pitch_joint"]), dict(checked=True, ext=None, tried=tried)


async def _look_here(item_cls, car):
    """[2026-12-03] 둘러본 뒤 손목을 늘 수평으로 되돌린다 (30° 단계에서 찾아 바로 돌아가도)."""
    try:
        return await _look_here_views(item_cls, car)
    finally:
        q = q_named()
        if abs(q["wrist_pitch_joint"]) > 0.02:
            await joints(vrot=DETECT_SPEED["wrist"], **arm_targets(pitch=0.0))   # [이전] vrot=0.5
        if sum(q[j] for j in ARM_J) > 0.01 and not AUTO.get("held"):    # [2026-12-03 밤] 한 번 보기에서 뻗은 팔 접기 (빈손, 검출 속도)
            await joints(vlin=DETECT_SPEED["arm"], **arm_targets(ext=0.0))



# [2026-12-05 사용자 "보기 자세 판정도 집기 로직처럼 ... AMR 을 장애물 없는 방향으로 돌리고 pitch/yaw 로 내려다보기", "범위 ... 테스트 해보자, 걸리는 시간 확인"]
#   한 장 보기 자세를 '후보 -> 거르기(안전만) -> 점수 -> 고르기' 로 (GRASP_CRITERIA P4 싫은 것은 점수, P5 탈락은 안전만, P3 실행과 같은 판정).
#   후보: 베이스 제자리 회전 dyaw x 팔 길이 x 손목 숙임. 손목 yaw 는 카메라가 시트 구역 중심을 보도록 계산.
#   거르기: 회전 = 주행기 _turn_free (vehicle_approach, 5° 마다 발자국), 팔 = collision_model.path_check (look_pose_safe 와 같음), 손목 한계 wrist_limit_check.
#   점수: 시트 구역 표본점 중 (화각 안) 이고 (카메라->점 선이 지도 점에 막히지 않음) 인 비율 - 움직임 벌점.
#   [이전] look_pose_safe: 팔 0.3->0 x 손목 (45°, 0°) 순서로 첫 통과 (B 뒤에서 '팔 0.2 + 손목 수평' 을 골라 시트를 못 봄, 문판 가림은 안 봄)
LOOK_VIEW_PRM = dict(use=True, dyaw_deg=(0, -10, 10, -20, 20, -30, 30), ext=(0.3, 0.2, 0.1, 0.0), pitch_deg=(45.0, 30.0, 60.0),
                     seat_z=(0.56, 0.76), depth_in=0.05, ns=(7, 4, 3), edge=0.03, ray_step=0.03, ray_r=0.025, skip_near=0.08, skip_far=0.10,
                     w_turn=0.10, w_ext=0.03, w_pitch=0.03, t_max=10.0, second=True, min_vis=0.15,
                     # [2026-12-05 사용자 "중간에서도 한 번 더 보게 ... 다각도에서 보게"] 두 번째 보기: 리프트를 중간(0.95 m)으로 내려 다른 각도에서 한 장 더.
                     #   자세는 같은 계획(look_view_plan)으로 고르되 점수에 '첫 장에서 안 보인 시트 구역을 새로 보는 비율'(w_new)을 더함 -> 가린 곳 보완.
                     #   두 장의 검출을 합침 (같은 종류 merge_d 안이면 한 물품, 신뢰도 높은 쪽). 근거: 12-03 result_tilt_4 0.95 m + 30° 9 자세 모두 검출.
                     #   mid 를 쓰면 2위 자세 다시 보기(second)는 하지 않음 (mid 가 두 번째 보기).
                     mid=dict(use=True, lift=0.95, pitch_deg=(30.0, 15.0, 45.0), w_new=1.0), merge_d=0.06)


def _look_region(car, b):
    """시트 구역 표본점 (월드 3D): 둘러보는 문 구멍 폭 x 차 안쪽 팔이 닿는 깊이 x 시트 위 높이."""
    P = LOOK_VIEW_PRM; K = AUTO["kin"]
    side_c, n, u = np.asarray(car["side_c"], float), np.asarray(car["n"], float), np.asarray(car["u"], float)
    doors = car.get("doors") or []
    if not doors:
        return None
    s_b = float((np.asarray(b[:2]) - side_c) @ u)
    d = min(doors, key=lambda d_: abs(float((np.asarray(d_["opening_center"]) - side_c) @ u) - s_b))
    s_c = float((np.asarray(d["opening_center"]) - side_c) @ u); w = float(d["opening_width"])
    reach = K["PAD_X0"] + K["ext_max"] - K["r_base"] - PRM["m_base"] + 0.10          # inside_car 와 같은 깊이
    z0 = float(AUTO["grid"].ground)
    out = []
    for s in np.linspace(s_c - w / 2 + 0.05, s_c + w / 2 - 0.05, P["ns"][0]):
        for v in np.linspace(-P["depth_in"], -reach, P["ns"][1]):
            for z in np.linspace(P["seat_z"][0], P["seat_z"][1], P["ns"][2]):
                xy = side_c + u * s + n * v
                out.append((xy[0], xy[1], z0 + z))
    return np.array(out), d


def look_view_inputs(lift_v):
    """[메인 스레드] look_view_plan 입력: 베이스 자세, 관절, 회전별 주행기 회전 판정(_turn_free, USD·Lynx 자세를 읽음)."""
    b = base_pose2d(); x, y, th = float(b[0]), float(b[1]), float(b[2])
    turn_ok = {dy: (dy == 0 or bool(_turn_free(np.array([x, y]), yaw_to=th + math.radians(dy)))) for dy in LOOK_VIEW_PRM["dyaw_deg"]}
    return (x, y, th), dict(q_named()), turn_ok


def look_view_plan(lift_v, car, b, q, turn_ok, pitch_set=None, seen=None, w_new=0.0):
    """[스레드 안전: USD·관절을 읽지 않음, plan_in_thread 로 부름] b, q, turn_ok 는 look_view_inputs (메인 스레드).
    반환 (순위 목록 [dict(dyaw, ext, pitch, yaw_w, score, vis, ...)], 기록 dict). 판정 모듈이 없거나 구역이 없으면 ([], 기록)."""
    import time as _t
    P = LOOK_VIEW_PRM; t0 = _t.time()
    CM = _coll_mod()
    rec = dict(n=0, n_turn=0, n_coll=0, n_lim=0)
    if CM is None or car is None:
        return [], dict(rec, why="판정 모듈 또는 차 없음")
    reg = _look_region(car, b)
    if reg is None:
        return [], dict(rec, why="문 없음")
    T3, door = reg
    from scipy.spatial import cKDTree
    pts = np.asarray(AUTO["grid"].pts3, float)
    tree = cKDTree(pts) if len(pts) else None
    rob = CM.model()[0]
    x, y, th = b
    z0 = float(AUTO.get("ground_z", 0.0))
    cloud = CM.DoorCloud(np.array([x, y], float)); cloud.add(AUTO["grid"].pts3)
    ext_now = float(sum(q[j] for j in ARM_J))
    q0 = CM.q_of(float(lift_v), ext_now, (float(q["wrist_yaw_joint"]), float(q["wrist_pitch_joint"]), float(q["wrist_roll_joint"])), GRIP_MAX)
    q_fold = CM.q_of(float(lift_v), 0.0, (0.0, 0.0, 0.0), GRIP_MAX)
    f_x, f_y, cx, cy = PERC["intrinsics"]("wrist"); sp = PERC["spec"]("wrist"); Wd, Hd = sp["W"], sp["H"]
    c_t = T3.mean(axis=0)
    out = []
    for dy in P["dyaw_deg"]:
        yaw_b = th + math.radians(dy)
        if not turn_ok.get(dy, False):
            rec["n_turn"] += 1
            continue
        base = (x, y, yaw_b)
        for e in P["ext"]:
            for pd in (pitch_set or P["pitch_deg"]):
                if _t.time() - t0 > P["t_max"]:
                    rec["timeout"] = True
                    break
                rec["n"] += 1
                pr = math.radians(pd)
                wy = 0.0
                for _ in range(2):                                       # 카메라 수평 방향이 구역 중심을 보게 손목 yaw 맞춤
                    W_ = rob.fk(CM.q_of(lift_v, e, (wy, pr, 0.0), GRIP_MAX), base=base, z0=z0)
                    Tc = W_["gripper_stereo_camera_color_optical_frame"]
                    fwd = Tc[:3, 2]; want = c_t - Tc[:3, 3]
                    err = math.atan2(fwd[0] * want[1] - fwd[1] * want[0], fwd[0] * want[0] + fwd[1] * want[1])
                    wy = float(wrap(wy + err))
                ok_l = wrist_limit_check(lift_v, e, wy, pr, 0.0)[0]
                if not ok_l:
                    rec["n_lim"] += 1
                    continue
                q1 = CM.q_of(lift_v, e, (wy, pr, 0.0), GRIP_MAX)
                q_start = q0 if dy == 0 else q_fold                      # 돌 때는 팔 접고 돈 뒤 뻗음 (실행 순서와 같게, P3)
                r = CM.path_check(cloud, [(q_start, base, None), (q1, base, None)], z0)
                if not r["ok"]:
                    rec["n_coll"] += 1
                    continue
                Tc = rob.fk(q1, base=base, z0=z0)["gripper_stereo_camera_color_optical_frame"]
                Rc, pc = Tc[:3, :3], Tc[:3, 3]
                L = (T3 - pc) @ Rc                                       # 광학 좌표 (z 앞, x 오른쪽, y 아래)
                zc = L[:, 2]
                u_ = f_x * L[:, 0] / np.maximum(zc, 1e-6) + cx; v_ = f_y * L[:, 1] / np.maximum(zc, 1e-6) + cy
                mg = P["edge"]
                inf = (zc > sp["dmin"]) & (u_ > mg * Wd) & (u_ < (1 - mg) * Wd) & (v_ > mg * Hd) & (v_ < (1 - mg) * Hd)
                vis = inf.copy()
                if tree is not None:
                    for i in np.nonzero(inf)[0]:
                        dvec = T3[i] - pc; dist = float(np.linalg.norm(dvec))
                        ss = np.arange(P["skip_near"], dist - P["skip_far"], P["ray_step"])
                        if len(ss) and np.any(tree.query(pc + np.outer(ss / dist, dvec), distance_upper_bound=P["ray_r"])[0] < P["ray_r"]):
                            vis[i] = False
                f_in, f_vis = float(inf.mean()), float(vis.mean())
                f_new = float((vis & ~seen).mean()) if seen is not None and len(seen) == len(vis) else 0.0   # 첫 장에서 안 보인 곳을 새로 봄
                sc = f_vis + w_new * f_new - P["w_turn"] * abs(dy) / 30.0 - P["w_ext"] * abs(e - ext_now) / 0.3 - P["w_pitch"] * abs(pd - 45.0) / 15.0
                out.append(dict(dyaw=dy, ext=e, pitch=pr, wyaw=round(wy, 3), yaw_w=yaw_b, score=round(sc, 3), vis=round(f_vis, 3), in_frame=round(f_in, 3),
                                worst=round(float(r["worst"]), 4), new=round(f_new, 3), vis_mask=vis))
    out.sort(key=lambda c: -c["score"])
    rec.update(t_plan=round(_t.time() - t0, 2), n_ok=len(out),   # [버그 수정] t -> t_plan (log 의 t 와 겹침)
               door_s=round(float(door["s_center"]), 3) if "s_center" in door else None,
               top=[{k: (round(math.degrees(v), 1) if k == "pitch" else v) for k, v in c.items() if k not in ("yaw_w", "vis_mask")} for c in out[:3]])
    return out, rec


async def _look_here_views(item_cls, car):
    # [수정 2026-12-02 사용자] 단검 제외: 손목 30° 숙여 찍기(눕힌 단검용) 제거. 한 자리당 손목 수평 2회 (0.75 m -> 0.95 m).
    # [원본] for dl, wp in ((0.0, 0.0), (0.20, 0.0), (-0.20, 0.0), (0.20, TOP_LOOK_PITCH)):   (TOP_LOOK_PITCH = 0.52, 30° 단계에서 그리퍼 활짝)
    # [수정 2026-12-03 사용자] 올라간 자리(0.95 m)에서 손목을 30° 숙여 한 번 더 본다 (좌석 밑·발 닿는 곳·누운 물체).
    #   시험 result_tilt_4: 0.95 m 수평은 시트 위 캔이 시야 밖, 30° 는 9자세 모두 검출 (신뢰도 0.79 이상). 그리퍼는 활짝 (손가락이 시야를 가림, 12-02 기록)
    #   [이전] for dl in (0.0, 0.20): (수평 2회)
    # [사용자 2026-12-03 밤] 한 번 내려다보기 (LOOK_ONE). [이전] for dl, wp in ((0.0, 0.0), (0.20, 0.0), (0.20, LOOK_DOWN_PITCH)): (리프트 look_lift+dl, 팔 0)
    views = [(LOOK_ONE["lift"], LOOK_ONE["ext"], math.radians(LOOK_ONE["pitch_deg"]))]
    _MID = LOOK_VIEW_PRM.get("mid") or {}
    found_all, _seen, _mid_added = [], None, False                   # [2026-12-05] 두 장(위 + 중간) 검출 합침
    k = 0
    while k < len(views):
        lift_v, ext_v, wp = views[k][:3]
        _cv = views[k][3] if len(views[k]) > 3 else None                # [2026-12-05] look_view_plan 2위 자세 / "mid" (중간 높이 두 번째 보기)
        k += 1
        if _cv == "mid":                                               # 팔·손목 접고 리프트를 중간으로 (뻗은 채 내리지 않음)
            await joints(vlin=DETECT_SPEED["arm"], vrot=DETECT_SPEED["wrist"], **arm_targets(ext=0.0, yaw=0.0, pitch=0.0))
        if not await raise_safely(lift_v, tag="look", vlin=DETECT_SPEED["lift"]):   # [사용자 2026-12-03] 검출 단계 최대 속도 (top_look.py DETECT_SPEED)
            if k == 1:                                                 # 한 번 보기 자세를 못 만들면 이전 둘러보기 3번으로
                log("한 번 내려다보기: 리프트를 올릴 수 없음 -> 이전 둘러보기", lift=lift_v)
                views += [(PRM["look_lift"] + dl, 0.0, p_) for dl, p_ in ((0.0, 0.0), (0.20, 0.0), (0.20, LOOK_DOWN_PITCH))]
            continue
        wy_v = 0.0; _c = _cv if isinstance(_cv, dict) else None
        if _cv == "mid":
            _plan, _lr = await plan_in_thread(look_view_plan, lift_v, car, *look_view_inputs(lift_v), pitch_set=_MID["pitch_deg"], seen=_seen, w_new=_MID["w_new"])
            log("보기 자세 계획 (중간)", **_lr)
            if _plan and _plan[0]["vis"] >= LOOK_VIEW_PRM["min_vis"]:
                _c = _plan[0]
            else:
                log("중간 보기: 시트가 보이는 자세 없음 -> 건너뜀", best=(_plan[0]["vis"] if _plan else None))
                continue
        elif _c is None and LOOK_VIEW_PRM["use"] and k == 1 and (wp or ext_v):   # [2026-12-05] 후보·점수로 보기 자세 고르기 (look_view_plan)
            _plan, _lr = await plan_in_thread(look_view_plan, lift_v, car, *look_view_inputs(lift_v))   # 계산은 별도 스레드 (집기 계획과 같은 방식)
            log("보기 자세 계획", **_lr)
            if _plan and _plan[0]["vis"] >= LOOK_VIEW_PRM["min_vis"]:
                _c = _plan[0]
                _seen = _c.get("vis_mask")
                if _MID.get("use") and not _mid_added:                 # 두 번째 보기 = 중간 높이 (2위 자세 대신)
                    views.append((_MID["lift"], 0.0, 0.0, "mid")); _mid_added = True
                elif LOOK_VIEW_PRM["second"] and len(_plan) > 1 and _plan[1]["vis"] >= LOOK_VIEW_PRM["min_vis"]:
                    views.append((lift_v, _plan[1]["ext"], _plan[1]["pitch"], _plan[1]))   # 못 찾으면 2위 자세로 한 번 더
            else:
                log("보기 자세 계획: 시트가 보이는 자세 없음 -> 이전 판정(look_pose_safe)", best=(_plan[0]["vis"] if _plan else None))
        if _c is not None:
            ext_v, wp = _c["ext"], _c["pitch"]
            wy_v = _c["wyaw"]
            _xb, _yb, _thb = base_pose2d()
            if isinstance(_cv, dict):                                  # 2위 자세: 1위 자세에서 바로 옮기지 않고 접은 뒤 (계획 판정과 같은 출발)
                await joints(vlin=DETECT_SPEED["arm"], vrot=DETECT_SPEED["wrist"], **arm_targets(ext=0.0, yaw=0.0, pitch=0.0))
            if abs(wrap(_c["yaw_w"] - _thb)) > math.radians(1.0):
                await joints(vlin=DETECT_SPEED["arm"], vrot=DETECT_SPEED["wrist"], **arm_targets(ext=0.0, yaw=0.0, pitch=0.0))   # 팔 접고 돌기
                if not await straight(np.array([_xb, _yb]), _c["yaw_w"], 0.05, tag="look_turn"):
                    log("보기 자세: 베이스 회전 실패 -> 이 자세 건너뜀", dyaw=_c["dyaw"])
                    continue
            GRIPPER.open(GRIP_MAX, v=1.0)
            await joints(vlin=DETECT_SPEED["arm"], vrot=DETECT_SPEED["wrist"], **arm_targets(ext=ext_v, yaw=wy_v, pitch=wp))
        elif wp or ext_v:
            ext_r, wp_r = ext_v, wp
            ext_v, wp, _ls = look_pose_safe(lift_v, ext_v, wp)         # [2026-12-05] 충돌 판정으로 팔 길이·손목 고름 ([이전] 요청값 그대로)
            if _ls.get("checked") and (abs(ext_v - ext_r) > 1e-6 or abs(wp - wp_r) > 1e-6):
                log("보기 자세 줄임 (충돌 판정)", want=[round(ext_r, 2), round(math.degrees(wp_r), 1)], use=[round(ext_v, 2), round(math.degrees(wp), 1)], tried=_ls["tried"])
            GRIPPER.open(GRIP_MAX, v=1.0)                              # 손가락이 시야를 가리지 않게
            await joints(vlin=DETECT_SPEED["arm"], vrot=DETECT_SPEED["wrist"], **arm_targets(ext=ext_v, pitch=wp))   # [이전] vrot=0.5, 팔 0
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
        save_image("look_%s_wrist_lift%.2f" % (AUTO.get("door_tag"), lift_v), fr["wrist"]["rgb"],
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
                log("look", lift=round(lift_v, 2), yolo="roboflow",
                    found=[np.round(i["center"], 3).tolist() for i in cloud_items])
                return cloud_items
        # [원본] (없음)
        # [수정] 팀 YOLO 4 클래스 -> 물품마다 위치(손목 깊이) + 판정(item_policy). 감지는 모두 UI 로 보내고(inspection result),
        #        회수 대상(시나리오 1: 위험물)만 돌려준다. 안전 물품은 보고만 한다.
        from pc1_simulation.navigation import item_policy as IP
        seen = []
        w_dets = list(PERC["S"].get("yolo_items_dets", []))          # [2026-12-03] 머리 YOLO 가 덮어쓰기 전에 손목 결과 보관
        for c, conf, m in w_dets:
            geo = PERC["item_geometry"]({c: [m]}, fr["wrist"])
            if c not in geo:                                           # [bench 2026-12-01] 얇은 물체(칼날)는 가장자리 깎기 뒤 점이 모자라 빠짐
                _me = measure_item(fr["wrist"], m)                     #   -> 넓힌 마스크 + 깊이 띠 측정(item_measure)으로 위치만
                # [수정 2026-12-02 사용자] 단검 제외: 측정 실패해도 YOLO 깊이 중앙값으로 진입하던 단검 전용 분기 제거
                if _me is None:
                    continue
                geo = {c: dict(center=_me["center"], radius=_me["width"] / 2, z_bot=_me["z_bot"], z_top=_me["z_top"], n=_me["n"],
                               axis=_me.get("axis"))}                  # axis: 눕힌 물체의 긴 축 (자세 계획에서 베이스 방향)
            it = geo[c]
            # [2026-12-03 사용자] 기운·누운 물체: 같은 마스크의 깊이 점군에서 3D 축을 재서 넘긴다 (grasp_search 가 손목 자세를 정함)
            #   [2026-12-03 B 방식] 손목 마스크 점(씨앗) + 머리 카메라 점으로 원통 맞추기 (measure_fused). 실패하면 이전 측정(measure_item)
            _sd, _nc = seed_points(fr["wrist"], m, with_core=True)
            # [2026-12-03 사용자] 머리 카메라도 YOLO: 이름표 붙은 머리 점 (없으면 이전처럼 근처 점) + 두 카메라 일치 확인
            _hl = head_item_points(fr["head"], c, _mn_med(_sd)) if len(_sd) >= GRASP_RULE["min_pts"] else None
            _hp = _hl[0] if _hl is not None else (near_points(fr["head"], _mn_med(_sd), FUSE_RULE["size_max"]) if len(_sd) else np.zeros((0, 3)))
            _mt, _why = measure_fused(_sd, [_hp], n_core=_nc) if len(_sd) >= GRASP_RULE["min_pts"] else (None, "씨앗 부족")
            _ok, _cw = two_camera_check(_sd, _nc, None if _hl is None else _hl[0]) if len(_sd) >= GRASP_RULE["min_pts"] else (False, "씨앗 부족")
            if _mt is None:
                _mt = measure_item(fr["wrist"], m)
            if _mt is not None and _mt.get("shape") == "tilted":
                it = dict(it, center=_mt["center"], radius=_mt["width"] / 2, z_bot=_mt["z_bot"], z_top=_mt["z_top"], axis3=_mt["axis3"],
                          theta=_mt["theta"], zc=float(_mt["center3"][2]), length=_mt["length_vis"], P=_mt.get("P"))
            it["center"] = np.asarray(it["center"], float)
            it["certain"], it["certain_why"] = bool(_ok), _cw             # 불확실하면 serve_door 가 위에서 내려다보고 다시 잰다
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
                hook("items", fr["wrist"]["rgb"], w_dets, None)
            except Exception:
                pass
        if rest:
            log("정상 물품 (회수 안 함)", items=[(i["label"], np.round(i["center"], 3).tolist()) for i in rest])
        log("look", lift=round(lift_v, 2), ext=round(ext_v, 2), pitch_deg=round(math.degrees(wp), 1), yolo=PERC["S"].get("yolo_items_log"),
            found=[np.round(i["center"], 3).tolist() for i in items], targets=[i["label"] for i in items])
        # [2026-12-05] 두 장 합침: 같은 종류가 merge_d 안이면 한 물품 (신뢰도 높은 쪽), 본 장 수 기록
        for it in items:
            same = [o for o in found_all if o["cls"] == it["cls"] and np.linalg.norm(np.asarray(o["center"])[:2] - np.asarray(it["center"])[:2]) < LOOK_VIEW_PRM["merge_d"]]
            if same:
                o = same[0]; o["n_views"] = o.get("n_views", 1) + 1
                if it["conf"] > o["conf"]:
                    it["n_views"] = o["n_views"]; found_all[found_all.index(o)] = it
            else:
                it["n_views"] = 1; found_all.append(it)
        if found_all and not (_mid_added and k < len(views)):           # 중간 보기가 남았으면 마저 보고 합침
            if _mid_added:
                log("보기 합침", n=len(found_all), found=[(np.round(i["center"], 3).tolist(), i["cls"], i["conf"], i.get("n_views")) for i in found_all])
            return found_all
        # [이전] if items: return items   (첫 장에서 찾으면 바로 끝)
        # [원본] items = [] / for m in masks.get(item_cls, []): ... (한 클래스만, 판정 없음)
    return found_all


def _attach_prim(item_cls):
    """[시뮬레이션 평가용] 같은 종류 물품 프림 중 패드에 가장 가까운 것과 거리 (정답 위치를 읽음 - 제어 판단에 쓰지 않음, 실물에는 없음)."""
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


AIM_PRM = dict(pitch_max=1.40,   # [선정] 측정 때 손목을 숙이는 최대 각 [rad] (80°). 12-03 시험대: 최종 진입 뒤 카메라가 캔 거의 위 -> 40° 상한에서 YOLO 3회 모두 못 찾음
               pitch_free=0.70,  # 이 각까지는 여유 검사 없이 숙임 (이전 동작, grasp_task.MEASURE_PITCH_MAX). 넘으면 손 여유(aim_hold_ok)가 될 때만
               yaw_max=0.80,     # [선정] 측정 때 손목을 좌우로 돌리는 최대 각 [rad] (46°: 베이스가 돌아가거나 물품이 옆에 있을 때. 값은 시험으로 조정)
               yaw_min=0.03,     # 이보다 작으면 돌리지 않음
               clear=0.03)       # [선정] 돌린 손과 주변 점 사이 최소 여유 [m]. 모자라면 좌우는 돌리지 않고 숙이기만


def aim_wrist(item):
    """[2026-12-03 사용자] 측정 순간에만: 손목 카메라가 물품을 바라보게 하는 손목 (yaw, pitch). 베이스가 돌아가 있어도 지금 자세에서 계산.
    카메라는 손가락 방향(손 x)을 봄 -> 카메라 위치에서 물품 가운데로 가는 방향을 베이스 좌표로 바꿔 yaw(좌우)·pitch(아래 +).
    손목 한계(kin wrist_ok)·돌린 손의 주변 여유(arm_clearance_pose)가 안 되면 yaw 는 0 (숙이기만: 이전 동작). 반환 (yaw, pitch, 이유)."""
    K, q, b = AUTO["kin"], q_named(), base_pose2d()
    w0 = (float(q["wrist_yaw_joint"]), float(q["wrist_pitch_joint"]), float(q["wrist_roll_joint"]))
    Rb = rot3z(b[2])
    cih = AUTO.get("cam_in_hand")
    cam = pad_world()[0] + (Rb @ wrist_rot(w0)) @ np.asarray(cih if cih is not None else (-0.244, 0.0, 0.057), float)
    d = Rb.T @ (item_c3(item) - cam)
    pitch = float(np.clip(math.atan2(-d[2], max(float(np.hypot(d[0], d[1])), 0.05)), 0.0, AIM_PRM["pitch_max"]))
    yaw = float(np.clip(math.atan2(d[1], d[0]), -AIM_PRM["yaw_max"], AIM_PRM["yaw_max"]))
    if pitch > AIM_PRM["pitch_free"] and not aim_hold_ok(item, 0.0, pitch):
        pitch = AIM_PRM["pitch_free"]                                # 깊이 숙이면 손이 주변에 가까움 -> 이전 상한까지만
    if abs(yaw) < AIM_PRM["yaw_min"]:
        return 0.0, pitch, "정면"
    lift, ext = float(q["lift_joint"]), float(sum(q[j] for j in ARM_J))
    if "wrist_ok" in K:
        ok, why, _ = K["wrist_ok"](lift, ext, yaw, pitch, 0.0)
        if not ok:
            return 0.0, pitch, "손목 한계 (%s)" % why
    try:
        off = np.asarray(K["pad_off"]((yaw, pitch, 0.0)), float)
        c_arm, c_grip = arm_clearance_pose(AUTO["grid"].pts3, np.array(b[:2], float), b[2],
                                           (K["PAD_X0"] + ext + off[0], K["PAD_Y"] + off[1], K["base_z"] + K["PAD_DZ"] + lift + off[2]),
                                           wrist_rot((yaw, pitch, 0.0)), K["grip_len"], K["r_base"], K["PAD_Y"],
                                           dict(item, axis3=item.get("axis3", (0.0, 0.0, 1.0))), grip_half=GRIPPER.half_width(GRIPPER.P.get("open_max_w", 0.167)))
        if min(c_arm, c_grip) < AIM_PRM["clear"]:
            return 0.0, pitch, "돌린 손 여유 %.3f m" % min(c_arm, c_grip)
    except Exception as e:                                           # 여유를 못 구하면 돌리지 않음 (안전 쪽)
        return 0.0, pitch, "여유 계산 실패 (%s)" % str(e)[:60]
    return yaw, pitch, "ok"


def item_clear(item, tag=""):
    """[2026-12-03 사용자] 집을 물품의 (새로 잰) 자리를 장애물 지도에서 비운다 (Grid.clear_item). 잴 때마다 부른다."""
    try:
        n = AUTO["grid"].clear_item(item)
        if n:
            log("지도에서 물품 자리 비움", tag=tag, removed=int(n))
    except Exception as e:
        log("지도에서 물품 자리 비우기 실패", tag=tag, why=str(e)[:80])


def aim_hold_ok(item, yaw, pitch, at=None):
    """[2026-12-03 사용자] 숙인(돌린) 손목을 다음 측정까지 그대로 둬도 되는가: 지금 자리(와 at=(x, y) 가 있으면 그 자리)에서
    손·팔과 주변 점 사이 여유가 AIM_PRM["clear"] 이상. 못 구하면 False (안전 쪽: 이전처럼 수평으로 되돌림)."""
    try:
        K, q, b = AUTO["kin"], q_named(), base_pose2d()
        lift, ext = float(q["lift_joint"]), float(sum(q[j] for j in ARM_J))
        off = np.asarray(K["pad_off"]((yaw, pitch, 0.0)), float)
        for xy in [np.array(b[:2], float)] + ([np.array(at, float)] if at is not None else []):
            c_arm, c_grip = arm_clearance_pose(AUTO["grid"].pts3, xy, b[2],
                                               (K["PAD_X0"] + ext + off[0], K["PAD_Y"] + off[1], K["base_z"] + K["PAD_DZ"] + lift + off[2]),
                                               wrist_rot((yaw, pitch, 0.0)), K["grip_len"], K["r_base"], K["PAD_Y"],
                                               dict(item, axis3=item.get("axis3", (0.0, 0.0, 1.0))), grip_half=GRIPPER.half_width(GRIPPER.P.get("open_max_w", 0.167)))
            if min(c_arm, c_grip) < AIM_PRM["clear"]:
                return False
        return True
    except Exception:
        return False


async def aim_release():
    """숙여 둔 손목을 수평으로 (집기 실패로 빠질 때·손을 뻗기 전). 숙여 둔 상태가 아니면 아무것도 안 함."""
    if AUTO.get("wrist_aim"):
        AUTO["wrist_aim"] = False
        await joints(vrot=0.5, **arm_targets(yaw=0.0, pitch=0.0))


async def track_item(item, item_cls, tag=""):
    """[2026-12-01 사용자] 물체 위치를 손목 카메라로 지금 다시 잰다 (상대 좌표 -> 월드). 반환 (새 item 또는 None, 이동 벡터 xy 또는 None, 측정 info)."""
    # [2026-12-03 사용자] 진입점 재확인과 같은 규칙: 손목을 물품 쪽으로 숙여 찍고, YOLO 가 못 찾아 깊이만으로 잰 값은 쓰지 않음
    #   (12-03 뒷문 시험: 최종 진입 뒤 손목 수평 -> 캔이 화면 밖 -> 깊이 측정이 시트를 재서 199 mm 이동으로 봄 -> 베이스가 20 cm 따라감)
    #   [2026-12-03 사용자] + 좌우로도 물품을 바라봄 (aim_wrist: 측정 순간에만, 잰 뒤 원래 손목으로). 베이스가 돌아가 있어도 화면 가운데.
    q0 = q_named()
    p0, y0 = float(q0["wrist_pitch_joint"]), float(q0["wrist_yaw_joint"])
    yaw, pitch, why_aim = aim_wrist(item)
    #   [2026-12-03 사용자] 수평으로는 못 보는 자리면 다가가도 못 봄 -> 한 번 숙였으면 다음 측정까지 숙인 채 둔다 (AUTO["wrist_aim"]).
    #     여유가 모자라면(aim_hold_ok) 이전처럼 잰 뒤 수평으로. [이전] 잴 때마다 숙였다가 수평으로 되돌림
    held = bool(AUTO.get("wrist_aim"))                               # 앞 측정에서 숙인 채 둔 상태
    aimed = (held or (abs(p0) < 0.05 and abs(y0) < 0.05)) and (pitch > 0.05 or abs(yaw) > 0.0)   # 손목이 수평이거나 숙여 둔 상태일 때만 (잡는 자세 중이면 그대로)
    if aimed:
        if not held:
            GRIPPER.open(GRIP_MAX, v=1.0)                            # 손가락이 시야를 가리지 않게
        if abs(yaw - y0) > 0.02 or abs(pitch - p0) > 0.02:
            await joints(vrot=0.5, **arm_targets(yaw=yaw, pitch=pitch))
            await sim_sleep(0.4)
    me, info = await measure_best(item_cls, near_xy=item["center"], max_d=TRACK_PRM["max_jump"])
    if aimed:
        AUTO["wrist_aim"] = aim_hold_ok(item, yaw, pitch)
        if not AUTO["wrist_aim"]:
            await joints(vrot=0.5, **arm_targets(yaw=0.0, pitch=0.0))
    log("물체 다시 재기 자세", tag=tag, aimed=aimed, kept=bool(AUTO.get("wrist_aim")), yaw_deg=round(math.degrees(yaw), 1), pitch_deg=round(math.degrees(pitch), 1), aim=why_aim, src=info.get("src"))
    if me is not None and info.get("src") == "depth":
        log("물체 다시 재기: YOLO 없음 -> 깊이 측정은 쓰지 않고 이전 값 유지", tag=tag, pitch_deg=round(math.degrees(pitch), 1) if aimed else None)
        return dict(item), np.zeros(2), info
    if me is None:
        log("물체 다시 재기 실패", tag=tag, **info)
        return None, None, info
    d = np.asarray(me["center"], float) - np.asarray(item["center"], float)
    new = dict(item, center=np.asarray(me["center"], float), radius=me["width"] / 2, z_bot=me["z_bot"], z_top=me["z_top"])
    if me.get("shape") == "tilted":                                   # [2026-12-03] 기운 물체: 축·축 가운데 높이도 새 값으로
        new.update(axis3=np.asarray(me["axis3"], float), theta=float(me["theta"]), zc=float(me["center3"][2]), length=me.get("length_vis"))
    item_clear(new, tag=tag)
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


# 옆에서 집기 GraspTask: navigation/grasp_task.py (setup_auto.py 가 이 파일 다음에 exec)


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
    GRIPPER.open(GRIPPER.open_for(2 * item["radius"]), v=0.3)        # 놓기: 손가락 제어를 끄고 벌리면 물품이 물리로 내려앉음
    await sim_sleep(1.0)
    AUTO["held"] = None
    hold_solver(False, "돌려놓음")
    await joints(vlin=fold_vlin(), **arm_targets(ext=0.0))           # [수정 2026-12-03 사용자] 빈손 0.32 m/s (같은 값). [이전] vlin=0.08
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
        while AUTO["t"] < deadline and not GRIPPER.lost_reason():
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


async def lynx_make_room(distance=1.0):
    """[2026-12-06 사용자] 넘길 자리 없음 대책: 카메라 추종 Lynx 를 지금 자리에서 넓은 쪽으로 비키게 한다 (팀 Lynx 제어의 yield:
    돌기 -> 앞으로 distance -> 원래 방향). 센서 값만 씀 (정답 좌표 안 씀, 사용자 "센서에서 주는 상대 좌표값을 사용"):
      Lynx 위치 = Stretch 가 잰 바구니 관측 (lynx_observation), Stretch 위치 = base_pose2d (위치 추정), 여유 = Stretch 라이다 지도,
      Lynx 방향 = (Lynx->Stretch 방향) - (Lynx 카메라가 본 Stretch 방위, /robot2/vision/stretch).
    yield 는 끝에 원래 방향으로 돌아오므로, 비킨 자리에서 Stretch 가 Lynx 카메라 시야(수평 70°, 반 35°) 밖이면 부르기(시각 도킹) 때
    Stretch 를 못 봐 움직이지 않는다 (실측: 비킨 뒤 Stretch 방위 38° -> 40 s 정지 -> "바구니를 찾지 못함").
    그래서 Stretch 방위 20° 안(회수 위치로 0.5 m 옮겨도 시야 안)인 자리를 먼저, 그다음 여유 큰 순.
    Lynx 가 지금 Stretch 를 못 보고 있으면 Lynx 방향을 모르므로 (yield 각도를 정할 수 없음) 비키지 않고 False."""
    from pc1_simulation.control.lynx_controller import SENSOR_TTL
    link = globals().get("lynx_handover")
    if link is None or not getattr(link, "visual", False):
        return False
    m = lynx_observation(max_age=5.0)
    if m is None:
        log("lynx make room: 바구니 관측 없음")
        return False
    g, G = AUTO["grid"], AUTO["geo"]
    S = np.array(base_pose2d()[:2])
    bc = np.asarray(m["center"], float)
    lyaw = None                                                    # Lynx 카메라가 본 Stretch 방위로 Lynx 방향
    tg = link.controller.target if link.controller is not None else None
    if tg is not None and AUTO["t"] - tg[0] <= SENSOR_TTL:
        lyaw = float(wrap(math.atan2(S[1] - bc[1], S[0] - bc[0]) - tg[2]))
    lp = bc - (rot2(lyaw) @ np.asarray(G["basket_off"], float) if lyaw is not None else 0.0)   # 바구니 중심 -> Lynx 중심
    need = G["r_lynx"] + 0.05
    c0 = float(g.clearance(lp))
    fov_ok = math.radians(20.0)
    best = None
    for dist in (distance, 0.8 * distance, 0.6 * distance):
        for a in np.radians(np.arange(0.0, 360.0, 15.0)):
            n = np.array([math.cos(a), math.sin(a)])
            pts = [lp + s * n for s in np.linspace(0.1, dist, 10)]
            if not all(g.inside(q) and g.clearance(q) >= min(c0, need) - 0.01 for q in pts):
                continue
            c_end = float(g.clearance(pts[-1]))
            if c_end < need:
                continue
            bear = None if lyaw is None else abs(float(wrap(math.atan2(S[1] - pts[-1][1], S[0] - pts[-1][0]) - lyaw)))
            key = (bear is not None and bear <= fov_ok, c_end)
            if best is None or key > best[0]:
                best = (key, a, dist, bear)
    if best is None or lyaw is None:
        log("lynx make room: 비킬 곳 없음" if best is None else "lynx make room: Lynx 방향 모름 (Stretch 안 보임)",
            lynx=np.round(lp, 2).tolist(), clear=round(c0, 3))
        return False
    distance = best[2]
    angle = float(wrap(best[1] - lyaw))
    if abs(angle) < 0.2:
        angle = math.copysign(0.2, angle or 1.0)
    t0 = AUTO["t"]
    st = await link.request("yield", timeout=45, angle=round(angle, 3), distance=distance)
    m2 = None
    for _ in range(30):                                            # 옮긴 뒤의 새 관측을 기다림 (예전 관측으로 자리 계산 안 함)
        refresh_lynx_observation()
        if any(o is not None and o[0] > t0 for o in (AUTO.get("lynx_observation"), AUTO.get("lynx_vis_obs"))):
            m2 = lynx_observation()
            break
        await sim_sleep(0.1)
    log("lynx make room", status=st, turn_deg=round(math.degrees(angle), 1), dist=round(distance, 2),
        stretch_bearing_deg=None if best[3] is None else round(math.degrees(best[3]), 1),
        basket_before=np.round(bc, 2).tolist(), basket_after=None if m2 is None else np.round(m2["center"], 2).tolist(),
        clear_before=round(c0, 3), clear_after=None if m2 is None else round(float(g.clearance(np.asarray(m2["center"], float))), 3))
    return st == "done"


async def handover(item, retry=False):
    K = AUTO["kin"]
    G = AUTO["geo"]
    held = AUTO["held"]
    plan = held["plan"]
    link = globals().get("lynx_handover")
    visual = link is not None and link.visual
    hang = plan["z"] - item["z_bot"]                               # 패드 아래로 물품 바닥까지
    AUTO["work"] = False                                           # 넘겨주기: Lynx 가 가까이 오는 것이 정상
    # [수정 2026-12-04 사용자] 재시도라도 아직 진입 시작점보다 차 쪽(3 cm 넘게)에 있으면 물러나기부터 다시 한다.
    #   [이전] if not retry:  (첫 시도가 물러나기에서 실패하면 재시도는 문 안에서 물품을 든 채 바로 리프트를 내림)
    _pb = plan["pre_base"]
    _b0 = base_pose2d()
    _ahead = (_b0[0] - _pb[0]) * math.cos(_pb[2]) + (_b0[1] - _pb[1]) * math.sin(_pb[2])
    if not retry or _ahead > 0.03:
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
    if GRIPPER.lost_reason():                                              # [2026-12-01] 운반 중 떨어뜨림 확인
        return False, GRIPPER.lost_reason()
    await to_travel()                                              # 물품을 바닥 가까이 (문 아래로 지나갈 높이)
    await scan_update(full=True)
    spot = None if retry else handover_spot()
    if spot is None:
        AUTO["state"] = "rendezvous"
        p, spot = rendezvous()
        # [수정 2026-12-06 사용자 "지금 바로 해결하자"] 넘길 자리가 없으면 Lynx 를 차에서 비키게 한 뒤 한 번 더 찾는다 (물품마다 한 번).
        #   실측(정답 좌표 팀 절차): Lynx 가 차 옆면에 붙어 대기 (-0.47,-10.01) -> 시각 인계는 Lynx 를 향한 한 방향만 보므로
        #   Lynx 뒤 정렬점 여유 0.438 < 0.475 m -> 주변 후보 전부 탈락 -> 0.8 s 뒤 같은 배치로 재시도 -> 돌려놓기 (운전석·뒷좌석 둘 다).
        #   [원본] (비키기 없이 바로 "Lynx 회수 위치 없음")
        if spot is None and visual and not held.get("made_room"):
            held["made_room"] = True
            if await lynx_make_room():
                p, spot = rendezvous()
        if spot is None:
            return False, "Lynx 회수 위치 없음"
        log("move to rendezvous", to=np.round(p, 2).tolist())
        if not await nav(p, base_pose2d()[2], tag="rendezvous", face_path=False):
            return False, GRIPPER.lost_reason() or "회수 위치 이동 실패"
        if GRIPPER.lost_reason():
            return False, GRIPPER.lost_reason()
        spot = handover_spot()
        if spot is None:
            return False, "회수 위치 다시 계산 실패"
    AUTO["state"] = "face_lynx"
    if not await straight(np.array(base_pose2d()[:2]), spot["yaw"], 0.05, tag="turn"):
        return False, "회전 실패"
    # 바구니 테두리 사전값 (Lynx 적재물 사양) -> 물품을 그 위로 올린 뒤 Lynx 를 부른다
    lz = G["lynx_base_z"] if visual else lynx_pose_z()
    measured = lynx_observation() if visual else None
    rim0 = measured["rim_z"] if measured is not None else lz + G["rim_off_z"]
    await joints(vlin=0.10, **arm_targets(lift=rim0 + PRM["place_clear"] + hang - K["base_z"] - K["PAD_DZ"]))
    if GRIPPER.lost_reason():                                              # [2026-12-01] Lynx 부르기 전 확인
        return False, GRIPPER.lost_reason()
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
    if GRIPPER.lost_reason():                                              # [2026-12-01] 놓기 전 확인
        return False, GRIPPER.lost_reason()
    AUTO["state"] = "place"
    await joints(vlin=0.06, **arm_targets(ext=ext))
    await sim_sleep(0.5)
    GRIPPER.open(v=0.3)                                               # 놓기: 제어를 끄고 활짝
    # [수정 2026-12-06 사용자 "문제 생긴건 지금 바로 해결하자"] 손가락이 다 열릴 때까지 기다린 뒤 확인.
    #   실측: 0.3 rad/s 로 0.43 rad 열기 = 보간 2.15 s (손 안 회전 감시가 속도를 낮추면 더 김) > 고정 1.5 s -> 0.439 < open_ok 0.48 로 판정 "free"
    #   -> 이어지는 팔 접기 move() 가 보간을 덮어써 손가락이 0.44 에 멈춤 -> "그리퍼 열림과 팔 회수를 확인하지 못해 Lynx 출발을 중단함" (캔은 바구니에 들어감).
    #   [원본] await sim_sleep(1.5)
    await sim_sleep(0.3)
    await GRIPPER.wait_still(tmax=6.0)
    rel = GRIPPER.state()                                             # [2026-12-01] 놓기 확인: 손가락이 끝까지 열렸는가 (걸리면 덜 열림)
    log("손 상태: 놓은 뒤", hand=rel, released=rel["state"] == "open")
    AUTO["held"] = None
    hold_solver(False, "바구니 놓음")
    retracted = await joints(vlin=fold_vlin(), **arm_targets(ext=0.0))   # [수정 2026-12-03 사용자] 빈손 0.32 m/s (같은 값). [이전] vlin=0.08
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


_PLAN_POOL = None


async def plan_in_thread(fn, *args, **kw):
    """[2026-12-04 사용자 "1번이 절충안 / 2번을 먼저 넣어줘"] 집기 계획(충돌 판정, 10~20 s)을 별도 스레드에서 돌린다.
    계산하는 동안에도 시뮬레이션·화면이 멈추지 않음 (이전: 메인 스레드에서 계산 -> 그동안 물리·화면 정지). 같은 함수·같은 입력이라 결과는 같음.
    안전: 계획기는 지도(AUTO grid)·문 주변 점(door_cloud)·숫자만 읽고 USD·관절은 건드리지 않음. 계획하는 동안 로봇은 정지 유지(_hold)이고 지도·점은 바뀌지 않음.
    스레드는 1 개 (계획끼리 겹치지 않게)."""
    global _PLAN_POOL
    import asyncio, functools, concurrent.futures
    if _PLAN_POOL is None:
        _PLAN_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="grasp_plan")
    return await asyncio.get_event_loop().run_in_executor(_PLAN_POOL, functools.partial(fn, *args, **kw))


async def _grasp_hook(hooks, name, **kw):
    """[2026-12-05] grasp_item 의 기록 지점. hooks 가 없으면 아무것도 안 함 (미션). 시험이 함수(동기/비동기)를 넣어 기록만 함. 문자열을 돌려주면 그 이유로 멈춤."""
    h = (hooks or {}).get(name)
    if h is None:
        return None
    r = h(**kw)
    if hasattr(r, "__await__"):
        r = await r
    return r


async def grasp_item(item, item_cls, car, into, max_tries=3, hooks=None, looked_top=False, direct_next=False):
    """[2026-12-05 사용자 "run_grasp 원본 함수로 떼어내는 거 진행해"] serve_door 의 '물품 하나 집기' 반복을 그대로 떼어 냄 (미션·시험이 같이 씀).
    계획 -> (자세 없으면 위에서 보기 1회) -> GraspTask -> 실패 이유별 재시도 (다른 자세 / 잰 값으로 다시 계획 / 다시 보기). 내용은 serve_door 에 있던 것과 같음.
    반환 (why, item): 쥐었으면 AUTO["held"] 가 채워짐 (why 는 마지막 이유). item 은 다시 재거나 다시 본 마지막 값.
    hooks: 시험 기록용 {"plan"|"top_look"|"before_run"|"after_run": 함수}. 미션은 None.
    looked_top/direct_next: 시험이 '이미 위에서 봄' 상태로 시작할 때만 (미션 기본값 False)."""
    K = AUTO["kin"]
    m_b, m_a = PRM["m_base"], PRM["m_arm"]                             # serve_door 에서 물품마다 정하던 값 그대로
    why = "plan 없음"
    avoid = []
    avoid_names = []                                           # [2026-12-03 사용자] 이 물품에서 실패한 잡는 방식 (다시 고르지 않음)
    n_remeasure = 0
    # [2026-12-05] looked_top / direct_next 초기값은 인자 ([이전] looked_top = False, direct_next = False 고정)
    for attempt in range(max_tries):
        AUTO["state"] = "plan"
        gh = GRIPPER.half_width(2 * item["radius"])
        # [bench 2026-12-01] 눕힌 물체(손목 45°): 팔은 물체보다 약 15 cm 위로 들어감 (시험대 IK: 받침면 위 2 cm 를 잡을 때 리프트가
        #   옆 잡기보다 0.20 m 높음). 옆 잡기 높이로 자세를 찾으면 팔이 문턱·좌석에 걸려 '집기 자세 없음' -> 찾을 때만 높여서 찾는다
        # [수정 2026-12-02 사용자] 단검 제외: 위에서 잡기 자세 계획(plan_top, 높여서 찾기 search_dz) 제거
        sitem = item
        plan, tried = await plan_in_thread(grasp_search, sitem, AUTO["grid"], K, into, m_base=m_b, m_arm=m_a, discs=lynx_discs(0.1),
                                           grip_half=gh, avoid=avoid, avoid_names=avoid_names)   # [2026-12-04] 별도 스레드 ([이전] grasp_search(...) 직접)
        _stop = await _grasp_hook(hooks, "plan", attempt=attempt, item=item, plan=plan, tried=tried, looked_top=looked_top)   # [2026-12-05] 시험 기록 지점 (미션은 hooks=None)
        if isinstance(_stop, str):
            why = _stop
            break
        # [2026-12-04 사용자 "필요없는 예외처리 다 빼", GRASP_CRITERIA.md] 삭제: 각도 55° 두 번째 탐색. straight_ok 의 베이스 비틀기 한도(yaw_max 10°)가 10° 넘는 후보를 모두 버려 새 후보가 나올 수 없음.
        # [이전] if plan is None: plan, tried = grasp_search(sitem, ..., yaw_span_deg=55, ...)
        # [수정 2026-12-03 사용자] 어프로치 전에 자세가 없으면 모양이 확실하든 아니든 가까이 가서 90° 내려다보고 다시 잰다 (물품마다 1회).
        #   [이전] 모양이 불확실할 때만: if plan is None and not looked_top and item.get("certain") is not True:
        #   (12-03 시험대: 대각선으로 누운 캔이 '확실' 판정이라 보지도 않고 집기 불가)
        if plan is None and not looked_top:   # [2026-12-03 사용자] 두 조건 모두: 둘러보기 점군·깊이로 자세가 없고
            #   + 모양이 불확실 (두 카메라 불일치·한쪽만 봄·끝면 위주) -> 위에서 90° 내려다보고 다시 재서 한 번 더. 모양이 확실한데 자세가 없으면 바로 집기 불가
            looked_top = True
            log("집기 자세 없음 -> 위에서 보기", item=np.round(item["center"], 3).tolist(), certain=item.get("certain_why"))
            _me, _info = await top_look(item, item_cls, into)
            await _grasp_hook(hooks, "top_look", attempt=attempt, item=item, me=_me, info=_info)
            if _me is not None:
                item = item_from_measure(item, _me)
                direct_next = True
                continue
            log("위에서 보기 실패", why=_info.get("why"))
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
        await _grasp_hook(hooks, "before_run", attempt=attempt, item=item, plan=plan, up=up, direct=direct_next)
        gt = GraspTask(item, item_cls, plan, up, direct=direct_next)
        direct_next = False
        ok, why = await gt.run()
        await _grasp_hook(hooks, "after_run", attempt=attempt, item=item, plan=plan, gt=gt, ok=ok, why=why)
        if ok:
            break
        # [수정 2026-12-03 사용자] 재시도는 영역의 다른 자세로 (실패한 자세 근처를 뺌). 여유는 차에 닿았을 때만 키움.
        #   [이전] 가지 못한 경우만 다른 자세, 나머지(잡기 실패 등)는 모두 여유 +3 cm / +2 cm (옆으로 놓친 경우에는 도움이 안 됨)
        if gt.remeasured is not None:                          # [2026-12-03 사용자] 기울기가 계획과 다름 -> 잰 값으로 다시 계획 (자세 제외 없음)
            n_remeasure += 1
            if n_remeasure > 1:                                # [2026-12-03 사용자] 진입점 재확인으로 다시 계획은 물품마다 1회 (시간이 늘지 않게)
                why = "진입점 재확인 2회째에도 모양이 계획과 다름 (%s)" % why
                break
            log("grasp: 기울기 다시 계획", why=why)
            item = gt.remeasured
            continue
        if "이동 실패" in why or "정지" in why:                # 가지 못한 자세: 그 근처를 빼고 다른 자세로
            avoid.append(plan["pre_base"][:2])
            avoid.append(plan["base"][:2])
            log("grasp failed: %s -> try another pose" % why, attempt=attempt)
        else:
            # [2026-12-04 사용자 "필요없는 예외처리 다 빼", GRASP_CRITERIA.md] 삭제: '접촉' 뒤 여유 +3/+2 cm. 한 건 예외(P6)이고, 실행(align_tilt·pose_ok·line_ok)은 원래 여유로 판정해 계획과 어긋남(P3).
            #   재시도는 실패한 자리·잡는 방식을 빼는 것으로만. [이전] if "접촉" in why: m_b, m_a = m_b + 0.03, m_a + 0.02
            avoid.append(plan["base"][:2])
            if (plan.get("grasp") or {}).get("name"):          # [2026-12-03 사용자] 실패한 잡는 방식은 빼고 다음 순위 방식으로
                avoid_names.append(plan["grasp"]["name"])
                log("grasp: 실패한 잡는 방식 제외", name=plan["grasp"]["name"], alts=plan.get("alts"))
            if gt.used_base is not None:
                avoid.append(gt.used_base[:2])
            log("grasp failed: %s -> retry from another pose" % why, attempt=attempt, margins=(round(m_b, 3), round(m_a, 3)))
            # [수정] 잡기 실패 뒤에는 물품을 다시 본다 (밀렸을 수 있음 - 8회차: 첫 시도에 13 cm 밀린 뒤 옛 위치로 2번 더 실패)
            if any(k_ in why for k_ in ("잡기 확인 실패", "접촉", "다시 찾지", "물체 이동", "놓침", "미끄러짐")):   # [수정 2026-12-04] 놓침·미끄러짐 추가 (놓친 물품은 자리가 바뀜). [이전] 앞의 넷만   # [2026-12-01] 옮겨진 물체도 다시 보기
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
    return why, item


async def serve_door(car, door, tag, item_cls, max_tries=3, max_rounds=6):
    """한 문: 둘러보기 자리로 가서 보이는 물품을 하나씩 집어 넣고, 다시 본다. 더 없거나 못 집는 것만 남으면 끝."""
    K = AUTO["kin"]
    R_ = AUTO["report"]
    AUTO["door_tag"] = tag
    set_car_ctx()                                                      # [B안] 이전 문의 창·윤곽 비움 (둘러본 뒤 이 문 것으로 채움)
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
        # [사용자 2026-12-04 B안] 이 문의 문틀 창(둘러본 3D 점) + 차 윤곽(민코프스키, 차 모델) -> 집기 계획 이중 확인·가중치
        try:
            _vm = AUTO.get("vehicle_model")
            # [수정 2026-12-04 사용자] 사각 창(door_window) 대신 차체 문틀 윤곽(door_outline: 구멍 테두리 점, 8 cm 부풀림).
            #   [직전] window=door_window(...) : 12-04 뒷문에서 문턱·지붕 쪽 틀을 못 잼 (한 평면이 아님)
            # [통합 2026-12-04 사용자 승인] 문틀/안쪽 구분(door_split)을 문 앞에서 한 번 재고 이 문을 떠날 때까지 고정.
            #   손 여유: 문틀·바깥 점 PRM["m_arm"], 안쪽 점(시트 등) CLEAR_PRM["m_in"]. 예전 문틀 윤곽·사각 창·차 윤곽 검사는 끔 (FRAME_PRM / WIN_PRM use False).
            _b0 = base_pose2d()
            set_car_ctx(split=door_split(AUTO["grid"].pts3, _b0[:2], math.atan2(-car["n"][1], -car["n"][0])))
            _sp = CAR_CTX["split"]
            log("%s: 문틀 구분" % tag, ok=bool(_sp.get("ok")), cols=_sp.get("cols"),
                **{k: round(float(_sp[k]), 3) for k in ("x_low", "sill", "top_z", "s_lo", "s_hi") if _sp.get(k) is not None})
            # [직전] set_car_ctx(frame=door_outline(AUTO["grid"].pts3, door["opening_center"], car["n"], door["opening_width"]),
            # [직전] polys=[_vm.frame.to_world(q) for q in _vm.obstacles()] if _vm is not None else None)
            # [직전] log("%s: 문틀 윤곽" % tag, n_frame=int(len(CAR_CTX["frame"]["F"])),
            # [직전] **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in CAR_CTX["frame"].items() if k in ("sill", "top", "s_lo", "s_hi", "n_pts", "hole")},
            # [직전] polys=_vm is not None)
        except Exception as e:
            set_car_ctx()
            log("%s: 문틀 윤곽 측정 실패 -> 이 확인 없이" % tag, err=str(e)[:120])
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
            why, item = await grasp_item(item, item_cls, car, into, max_tries=max_tries)   # [2026-12-05] 집기 반복을 grasp_item() 으로 떼어 냄 (내용 같음, 시험도 같은 함수를 씀)
            # [이전] 이 자리에 집기 반복 (why = "plan 없음" ... for attempt in range(max_tries): ...) - 바뀌지 않은 채 grasp_item() 안으로 옮김
            if AUTO.get("held"):
                ok, res = await handover(AUTO["held"]["item"])
                if isinstance(res, str) and res.startswith("운반 중 떨어뜨림"):   # [2026-12-01] 손이 빔: 넣기 재시도·돌려놓기 대신 기록
                    log("handover: 운반 중 떨어뜨림", why=res)
                    AUTO["held"] = None
                    hold_solver(False, "운반 중 떨어뜨림")
                    GRIPPER.open()
                    await fold_arm()
                    R_["skipped"].append(dict(door=tag, center=item["center"], why=res))
                    AUTO["work"] = False
                    done = True
                    break
                if AUTO.get("held"):                                   # 넣기 실패 -> 팔 접고 넓은 곳에서 한 번 더
                    log("handover retry", why=res)
                    await joints(vlin=fold_vlin(), **arm_targets(ext=0.0))   # [수정 2026-12-03 사용자] 들고 있음 -> 0.05 m/s. [이전] vlin=0.08 (0.32 m/s)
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
            log("%s: 물품 건너뜀" % tag, item=np.round(item["center"], 3).tolist(), why=why, cls=item_cls)   # [수정 2026-12-03] cls: UI 물품 이름용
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
                cars=AUTO.get("car_hist"), basket=AUTO.get("basket"), grip_tab=GRIPPER.tab["width"] if "GRIPPER" in globals() else None,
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
        await GRIPPER.calibrate()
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
            move(vlin=fold_vlin(), **arm_targets(ext=0.0))           # [수정 2026-12-03 사용자] [이전] vlin=0.1 (0.40 m/s)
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
