# [시험 전용] 새 잡기 로직 기능 시험 (Fetch 후보 + 머리 YOLO + 위에서 보기 + 재확인 1회). AUTO_NS 안에서 exec. 모듈 코드 안 바꿈.
#  한 Isaac 실행 = 한 문 자리 (GN_DOOR). 경우마다: 캔 놓기 (서 있음 / 누움은 경사 방향으로) -> 1.5 s 연속 멈춤 -> 2 cm 넘게 움직이면 제외
#  -> 둘러보기 3시점 측정 (미션과 같은 시점) -> 모드별 실행 -> 손 열고 팔 접고 시작 자리로.
#  모드: grasp  = serve_door 와 같은 규칙 (자세 없고 불확실하면 위에서 보기 1회, 재확인 다시 계획 1회, 없으면 집기 불가)
#        top    = 위에서 보기만 (정답과 비교) -> 다시 잰 모양으로 자세가 나오는지
#        remeas = 처음 정보를 '서 있음' 으로 주고 grasp (진입점 재확인 1회 제한 확인)
import asyncio, builtins, math, json, traceback, numpy as np
from collections import Counter
from scipy.spatial.transform import Rotation as _Rot
GN = builtins.GN = dict(done=False, err=None, phase="init", i=0, n=0, rows=[])
DOOR = getattr(builtins, "GN_DOOR", "front")
OUT = VINSP_TEST_DIR + "gn_data/"
CASES = dict(front=[("F_inner", 1.35, -7.85, "U", "grasp"), ("F_edge", 1.02, -7.75, "U", "grasp"), ("F_foot", 1.15, -7.56, "L", "grasp"),
                    ("F_center", 1.20, -7.80, "L", "top")],
             rear=[("R_center", 1.20, -8.70, "U", "grasp"), ("R_center", 1.20, -8.70, "L", "grasp"), ("R_center", 1.20, -8.70, "L", "top"),
                   ("R_center", 1.20, -8.70, "L", "remeas")]).get(DOOR, [])
if getattr(builtins, "GN_CASES", None):                          # 범위 지도 안쪽 자리 (잡을 수 있는 것 위주로 새 로직 동작 확인)
    CASES = list(builtins.GN_CASES)
_ONLY = getattr(builtins, "GN_ONLY", None)
if _ONLY:
    CASES = [c for c in CASES if (c[0], c[3], c[4]) in _ONLY]
TAG = getattr(builtins, "GN_TAG", "")


class _Skip(Exception):
    pass


def _rp(path="/World/Items/SunFuel"):
    from isaacsim.core.prims import SingleRigidPrim
    rp = SingleRigidPrim(path); rp.initialize(); return rp


def truth():
    p, q = _rp().get_world_pose()
    return np.asarray(p, float), _Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()[:, 2]


def surface_z(x, y):
    from omni.physx import get_physx_scene_query_interface
    h = get_physx_scene_query_interface().raycast_closest((float(x), float(y), 1.3), (0, 0, -1.0), 1.4)
    return 1.3 - h["distance"] if h["hit"] else None


def downhill(x, y, r=0.07):
    """받침면 내리막 방향 (수평 단위 벡터)과 기울기. [뒷문 2회차 수정] 4 cm 차분은 단차(시트 홈·버클)를 경사 66~69° 로 봄
    -> 반경 7 cm 안 9x9 점에 평면 맞추기 (가운데값에서 2 cm 넘게 벗어난 점은 뺌). 20° 넘으면 단차로 보고 수평 취급."""
    P = []
    for dx in np.linspace(-r, r, 9):
        for dy in np.linspace(-r, r, 9):
            z = surface_z(x + dx, y + dy)
            if z is not None:
                P.append((dx, dy, z))
    P = np.array(P)
    if len(P) < 10:
        return np.array([1.0, 0.0]), 0.0
    P = P[np.abs(P[:, 2] - np.median(P[:, 2])) < 0.02]
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    gx, gy, _ = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
    g = np.array([gx, gy]); n = float(np.linalg.norm(g))
    if n > math.tan(math.radians(20.0)) or n < 1e-4:
        return np.array([1.0, 0.0]), 0.0
    return -g / n, n


async def can_away():
    """[시험 버그 수정 2026-12-03] 캔을 시험대 밖으로 치우고 '정말 옮겨졌는지' 확인 (안 옮겨졌으면 다시).
    12-03 기록: 위치만 주는 set_world_pose 한 번으로는 5번 중 4번 캔이 시험대 위에 그대로 -> 그 캔이 새 지도에 찍혀 뒤 경우가 '자세 없음'.
    반환 시도 횟수 (0 = 끝내 못 옮김)."""
    tgt = np.array([-4.0, -1.0, 0.2])
    for k in range(1, 7):
        rp = _rp(); rp.set_world_pose(position=tgt, orientation=np.array([1.0, 0.0, 0.0, 0.0]))
        rp.set_linear_velocity(np.zeros(3)); rp.set_angular_velocity(np.zeros(3))
        await sim_sleep(0.5)
        if float(np.hypot(*(np.asarray(_rp().get_world_pose()[0], float)[:2] - tgt[:2]))) < 0.5:
            return k
    return 0


async def place(sx, sy, pose):
    await can_away(); rp0 = _rp()   # [뒷문 1회차 수정] 받침면을 재기 전에 캔을 치움
    await sim_sleep(0.3)                                                                                          #   (앞 경우의 캔 윗면을 받침면으로 재서 경사 34~69° 로 잘못 봄 -> 캔이 차 밖으로 굴러떨어짐)
    zs = surface_z(sx, sy) or 0.6
    if pose == "U":
        ax = np.array([0.0, 0.0, 1.0]); q = [1.0, 0, 0, 0]; lift_c = 0.0875
        info = dict(slope=None)
    elif pose in ("LX", "LY", "LD", "LM") or pose[:2] == "LA":               # 수평으로 누움, 축 방향 고정 (x: 로봇 진입 방향, y: 옆, D: 45°). LA<각도>: 축(바닥 -> 뚜껑) yaw [deg]
        yaw = math.radians(float(pose[2:])) if pose[:2] == "LA" else dict(LX=0.0, LY=math.pi / 2, LD=math.pi / 4, LM=-math.pi / 4)[pose]
        ax = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        R, _ = _Rot.align_vectors([ax], [[0, 0, 1.0]])
        q = list(np.roll(R.as_quat(), 1)); lift_c = 0.034
        info = dict(axis_yaw_deg=round(math.degrees(yaw)))
    else:
        dh, gn = downhill(sx, sy)
        ax = np.r_[dh, -gn]; ax = ax / np.linalg.norm(ax)                       # 축 = 내리막 방향 (경사를 따라 누움)
        R, _ = _Rot.align_vectors([ax], [[0, 0, 1.0]])
        q = list(np.roll(R.as_quat(), 1)); lift_c = 0.034
        info = dict(slope_deg=round(math.degrees(math.atan(gn)), 1), downhill=np.round(dh, 2).tolist())
    mid = np.array([sx, sy, zs + lift_c + 0.01]); o = mid - 0.0875 * ax
    rp = _rp(); rp.set_world_pose(position=o, orientation=np.array(q)); rp.set_linear_velocity(np.zeros(3)); rp.set_angular_velocity(np.zeros(3))
    await sim_sleep(1.5)
    still = 0
    for _k in range(40):
        v_ = float(np.linalg.norm(np.asarray(_rp().get_linear_velocity(), float)))
        still = still + 1 if v_ < 0.002 else 0
        if still >= 3:
            break
        await sim_sleep(0.5)
    # [시험 버그 수정 2026-12-03] 누운 캔이 '정지' 판정(선속도 2 mm/s 미만) 뒤에도 천천히 굴러감: +45° 캔이 시험 중 99 mm 이동
    #   -> 굴러간 자리마다 지도에 점이 남아 정답 자세로도 계획이 안 나오고, 놓은 직후 기록한 정답과 비교해 '측정 오차 72 mm' 로 잘못 읽음.
    #   남은 속도를 여러 번 0 으로 만들고, 2 s 동안 1 mm 넘게 움직이지 않을 때까지 기다린다.
    for _k in range(20):
        for _j in range(5):
            _r = _rp(); _r.set_linear_velocity(np.zeros(3)); _r.set_angular_velocity(np.zeros(3)); await sim_sleep(0.2)
        _p0 = np.asarray(_rp().get_world_pose()[0], float); await sim_sleep(2.0)
        info["drift_mm"] = round(float(np.linalg.norm(np.asarray(_rp().get_world_pose()[0], float) - _p0)) * 1000, 2); info["settle_rounds"] = _k + 1
        if info["drift_mm"] < 1.0:
            break
    o1, a1 = truth(); m1 = o1 + 0.0875 * a1
    info.update(mid=np.round(m1, 3).tolist(), moved_mm=round(float(np.linalg.norm(m1[:2] - mid[:2])) * 1000),
                tilt_deg=round(math.degrees(math.acos(min(1.0, abs(a1[2])))), 1))
    return m1, a1, info


async def look(mid):
    """둘러보기 3시점 (미션 _look_here_views 와 같은 시점) -> 점이 가장 많은 측정."""
    got, views = [], []
    for dl, wp in ((0.0, 0.0), (0.20, 0.0), (0.20, LOOK_DOWN_PITCH)):
        if not await raise_safely(PRM["look_lift"] + dl, tag="look"):
            views.append(dict(view=(dl, wp), lift=False)); continue
        if wp:
            GRIPPER.open(GRIP_MAX, v=1.0)
        await joints(vrot=0.5, **arm_targets(pitch=wp)); await sim_sleep(0.6)
        me, info = await measure_best("sunfuel", near_xy=mid[:2], max_d=0.35)
        views.append(dict(view=(dl, wp), src=info.get("src"), ok=me is not None, certain=None if me is None else me.get("certain"),
                          certain_why=None if me is None else me.get("certain_why")))
        if me is not None and str(info.get("src", "")).startswith("fused"):   # [앞문 1회차 수정] 미션 둘러보기(_look_here_views)처럼 YOLO 씨앗 측정만 씀
            got.append(me)                                                        #   (깊이만 쓴 대체 측정이 점 수가 많아 뽑혀 784 mm 떨어진 것을 잼)
            break                                                                 # [사용자 12-03] 미션(_look_here_views)과 같게: 찾은 시점에서 바로 끝 (남은 시점 안 찍음)
    await joints(vrot=0.5, **arm_targets(pitch=0.0))
    if not got:
        return None, views
    me = max(got, key=lambda m: m["n"])
    item = item_from_measure(dict(cls="sunfuel"), me)
    item["certain"] = any(m.get("certain") for m in got)                  # 시점 중 하나라도 두 카메라가 맞으면 확실
    return item, views


def err_vs_truth(item, m1, a1):
    if item is None:
        return None
    c3 = item_c3(item); a = np.asarray(item.get("axis3", (0, 0, 1.0)), float)
    d = c3 - m1
    return dict(axis_deg=round(math.degrees(math.acos(min(1.0, abs(float(a @ a1) / np.linalg.norm(a))))), 1),
                center_mm=round(float(np.linalg.norm(d)) * 1000, 1),
                perp_mm=round(float(np.linalg.norm(d - (d @ a1) * a1)) * 1000, 1), along_mm=round(float(abs(d @ a1)) * 1000, 1))


def _into():
    """[2026-12-05 반대편 문] 차 안쪽을 보는 방향: 미션과 같이 atan2(-n) (serve_door 의 into). 시험 루프가 AUTO["sg_into"] 에 넣음. 없으면 0.0 (A 쪽, 이전 값).
    [이전] 0.0 고정 (A 쪽만)"""
    return float(AUTO.get("sg_into", 0.0))


def plan_once(item, K, avoid=(), avoid_names=(), m_b=None, m_a=None):
    gh = GRIPPER.half_width(2 * item["radius"])
    m_b = PRM["m_base"] if m_b is None else m_b; m_a = PRM["m_arm"] if m_a is None else m_a
    plan, tried = grasp_search(item, AUTO["grid"], K, _into(), m_base=m_b, m_arm=m_a, discs=lynx_discs(0.1), grip_half=gh, avoid=avoid, avoid_names=avoid_names)
    if plan is None:
        plan, tried = grasp_search(item, AUTO["grid"], K, _into(), yaw_span_deg=55, m_base=m_b, m_arm=m_a,
                                   discs=lynx_discs(0.1), grip_half=gh, avoid=avoid, avoid_names=avoid_names)
    return plan, tried


EV_KEEP = ("align_tilt", "align_tilt: 베이스 보정", "align_tilt: 옮길 자리 없음", "align_tilt: 옮길 자리 막힘", "reach_tilt", "grip close",
           "집기 전 측정", "align", "lift out", "tilt exit", "손목 수평 전 물러남", "grip slip while lifting", "grip slip while backing out",
           "grip slip while leveling wrist", "위에서 보기 계획", "위에서 보기", "위에서 보기: 자세 없음", "손목 카메라 위치 (손 좌표)")


def _bn_counts(tried, n=2):
    """[시험 기록] 잡는 방식별 탈락 사유 상위 n (자세 없음 원인 분석용)."""
    _b = {}
    for x in tried or ():
        if len(x) > 5:
            s_ = str(x[5]); _b.setdefault(s_[s_.rfind("(") + 1:s_.rfind(")")] if "(" in s_ else "?", Counter())[s_[:s_.rfind(" (")][:44] if " (" in s_ else s_[:44]] += 1
    return {k_: v_.most_common(n) for k_, v_ in _b.items()}


async def run_grasp(item, K, rec, o0):
    """[2026-12-05 사용자 "run_grasp 원본 함수로 떼어내는 거 진행해"] 집기 반복은 원본 auto_mission.grasp_item() 을 그대로 부름.
    시험은 hooks 로 기록만 함 (계획·위에서 보기·실행 전 상태 저장·실행 중 캔 궤적·들린 높이). 쥐었는지는 AUTO["held"].
    [이전] 미션 집기 반복을 손으로 옮긴 사본 (_archive_20261205/tg_gn_body_before_grasp_item.py): 미션에서 지운 55° 두 번째 탐색이 남아 있었고,
           잡기 실패 뒤 다시 보기(look_items)가 빠져 있었음."""
    rec["tries"] = []
    cur = {}
    looked0 = bool(getattr(builtins, "GN_LOOKED", False))            # 머리 덩어리 -> 60° 보기를 이미 했음
    builtins.GN_LOOKED = False
    car = getattr(builtins, "SG_CUR_CAR", None) or globals().get("CAR")

    def h_plan(attempt, item, plan, tried, looked_top):
        t = dict(attempt=attempt, certain=item.get("certain"), shape="tilted" if item.get("axis3") is not None else "upright")
        rec["tries"].append(t); cur["t"] = t
        if plan is None and not looked_top:
            t["plan"] = None; t["action"] = "위에서 보기"
            try:
                t["by_name_first"] = _bn_counts(tried)
                t["item_first"] = dict(c=np.round(item["center"], 3).tolist(), r=round(float(item["radius"]), 4), z_bot=round(float(item["z_bot"]), 3), z_top=round(float(item["z_top"]), 3),
                                       zc=None if item.get("zc") is None else round(float(item["zc"]), 3), length=None if item.get("length") is None else round(float(item["length"]), 3))
            except Exception as _e:
                t["by_name_first"] = str(_e)[:100]
            return None
        if plan is None:
            t["plan"] = None
            t["why_counts"] = Counter(str(x[5]).split(" (")[0].split(":")[0] for x in tried if len(x) > 5).most_common(5)
            t["by_name"] = _bn_counts(tried, 3)
            return None
        t["alts"] = plan.get("alts"); t["cov_plus"] = item.get("_cov_plus")
        t["plan"] = dict(grasp=(plan.get("grasp") or {}).get("name"), base=np.round(plan["base"], 3).tolist(), ext=round(plan["ext"], 3),
                         lift=round(plan["lift"], 3), wrist_deg=[round(math.degrees(v), 1) for v in plan.get("wrist", (0, 0, 0))], clear=plan["clear"])
        try:                                                         # 잡는 점이 실제 캔에서 어디인가 (바닥에서 %, 무게중심까지)
            _o, _a = truth()
            _pg = item_c3(item) + np.asarray(plan["grasp"]["p_rel"], float)
            _it = dict(item); _cs = cap_sign(_it); _ax = np.asarray(item.get("axis3", (0, 0, 1.0)), float); _ax = _ax if _ax[2] >= 0 else -_ax
            t["grasp_at"] = dict(from_bottom_pct=round(float((_pg - _o) @ _a) / 0.175 * 100, 1), to_com_mm=round(abs(float((_pg - _o) @ _a) - 0.078) * 1000, 1),
                                 cap_guess=_cs, cap_true=int(np.sign(float(_ax @ _a))), cap_r=_it.get("_cap"))
        except Exception as _e:
            t["grasp_at"] = str(_e)[:150]
        if getattr(builtins, "GN_PLAN_ONLY", False):                  # [시험] 계획까지만
            builtins.GN_LAST_ITEM = item
            return "계획만"
        return None

    def h_top(attempt, item, me, info):
        t = cur.get("t") or {}
        t["top"] = {k: v for k, v in (info or {}).items() if k != "plan"}
        if me is not None:
            try:                                                     # 보고 잰 값의 오차 + 물품 범위 밖으로 샌 캔 자신의 지도 점 수
                it2 = item_from_measure(item, me)
                _o, _a = truth(); _m = _o + 0.0875 * _a
                t["top_err"] = err_vs_truth(it2, _m, _a)
                _G = AUTO["grid"].pts3
                _nr = _G[(np.linalg.norm(_G - _m, axis=1) < 0.13) & (_G[:, 2] > it2["z_bot"] + 0.005)]
                t["leak"] = dict(near=int(len(_nr)), outside=int((~item_mask(_nr, it2)).sum()) if len(_nr) else 0, n_P=None if it2.get("P") is None else int(len(it2["P"])))
                builtins.GN_LAST_ITEM = it2
            except Exception as _e:
                t["top_err"] = str(_e)[:120]

    def h_before(attempt, item, plan, up, direct):
        t = cur.get("t") or {}
        t["direct"] = direct; cur["n_log"] = len(AUTO["log"])
        try:                                                         # [2026-12-05 지표] 잡는 점 오차: 계획한 잡는 점(월드) + 잰 물품 중심, 그때의 정답
            t["plan_grasp_w"] = np.round(item_c3(item) + np.asarray(plan["grasp"]["p_rel"], float), 4).tolist()
            _o, _a = truth()
            t["truth_at_plan"] = dict(o=np.round(_o, 4).tolist(), a=np.round(_a, 3).tolist())
            t["item_est_c3"] = np.round(item_c3(item), 4).tolist()
        except Exception as _e:
            t["plan_grasp_w"] = str(_e)[:100]
        try:                                                         # 실행 직전 상태 저장 -> sg_replay.py 로 같은 계획 그대로 다시
            import copy as _cp, pickle as _pk, os as _os, time as _tm
            _a0 = art(); _bp, _bq = _a0.get_world_pose(); _cp0, _cq0 = _rp().get_world_pose()
            _snap = dict(tag=str(AUTO.get("door_tag")), attempt=attempt, plan=_cp.deepcopy(plan), item=_cp.deepcopy(item), up=up, direct=bool(direct), o0=np.asarray(o0, float),
                         base_pos=np.asarray(_bp, float), base_quat=np.asarray(_bq, float), joints=np.asarray(_a0.get_joint_positions(), float), dof=list(_a0.dof_names),
                         can_pos=np.asarray(_cp0, float), can_quat=np.asarray(_cq0, float), car_ctx=_cp.deepcopy(dict(CAR_CTX)))
            builtins.SG_SNAP = getattr(builtins, "SG_SNAP", []) + [dict(_snap, grid=AUTO.get("grid"), door_cloud=AUTO.get("door_cloud"))]
            t["snap_idx"] = len(builtins.SG_SNAP) - 1
            _os.makedirs(VINSP_TEST_DIR + "gn_data/snaps", exist_ok=True)
            _fn = VINSP_TEST_DIR + "gn_data/snaps/%s_%s_a%d.pkl" % (_tm.strftime("%Y%m%d_%H%M%S"), _snap["tag"], attempt)
            with open(_fn, "wb") as _f:
                _pk.dump(dict(_snap, grid_pts3=np.asarray(AUTO["grid"].pts3), cloud_P=None if AUTO.get("door_cloud") is None else np.asarray(AUTO["door_cloud"].P)), _f)
            t["snap_file"] = _fn
        except Exception as _e:
            t["snap_err"] = str(_e)[:160]
        trace = []; t["trace"] = trace                               # 집는 동안 캔 실제 자세·손가락 각도 (약 0.5 s 간격)

        async def _trace():
            from scipy.spatial.transform import Rotation as _R2
            while True:
                try:
                    p_, q_ = _rp().get_world_pose()
                    a_ = _R2.from_quat(np.roll(np.asarray(q_, float), -1)).apply([0, 0, 1.0])
                    qn_ = q_named(); pw_ = pad_world()[0]
                    trace.append((round(float(AUTO.get("t", 0.0)), 1), str(AUTO.get("state")), [round(float(v), 3) for v in p_], [round(float(v), 2) for v in a_],
                                  [round(float(qn_[j]), 3) for j in ("gripper_finger_left_joint", "gripper_finger_right_joint")],
                                  round(math.degrees(float(qn_["wrist_pitch_joint"])), 1), [round(float(v), 3) for v in pw_], str((GRIPPER.mode or {}).get("kind"))))
                except Exception as e_:
                    trace.append(("err", str(e_)[:80]))
                await sim_sleep(0.5)
        import asyncio as _aio
        cur["tr"] = _aio.ensure_future(_trace())

    async def h_after(attempt, item, plan, gt, ok, why):
        t = cur.get("t") or {}
        await sim_sleep(2.0)                                         # 기록만: 캔이 멈춘 뒤 높이 (로봇은 서 있음)
        if cur.get("tr") is not None:
            cur["tr"].cancel()
        n_log = cur.get("n_log", len(AUTO["log"]))
        t.update(ok=ok, why=why, remeasured=gt.remeasured is not None,
                 events=[(round(e["t"], 1), e["msg"], str({k: v for k, v in e.items() if k not in ("t", "msg", "state")})[:260])
                         for e in AUTO["log"][n_log:] if isinstance(e, dict) and e["msg"] in EV_KEEP])
        t["grip"] = AUTO.get("grip_check")
        t["lifted_mm"] = round((float(item_pose("SunFuel")[2]) - float(o0[2])) * 1000, 1)

    why, item = await grasp_item(item, "sunfuel", car, _into(), max_tries=3, hooks=dict(plan=h_plan, top_look=h_top, before_run=h_before, after_run=h_after),
                                 looked_top=looked0, direct_next=looked0)
    ok = AUTO.get("held") is not None
    rec.update(ok=ok, why="ok" if ok else why, looked_top=looked0 or any(t_.get("action") == "위에서 보기" for t_ in rec["tries"]),
               n_replan=sum(1 for t_ in rec["tries"] if t_.get("remeasured")))


async def _gn_test_main():
    import omni.timeline, omni.kit.app
    try:
        omni.timeline.get_timeline_interface().play()
        for _ in range(30):
            await omni.kit.app.get_app().next_update_async()
        K = AUTO.get("kin")
        if K is None or AUTO.get("sub") is None:
            AUTO.update(state="gn_init", log=[], result=None, error=None, abort_req=False, follow_log=[], work_violation=0, max_tilt=0.0, t=0.0,
                        held=None, scan_pts=[], lynx=None, drive=None, hold=None, work=False, cb_error=None, s_prev=None, s_speed=0.0,
                        report=dict(picked=[], skipped=[], doors=[]), traj=[], dbg_dir=None, car_hist=[], _img_k=0, _rec_t=-1.0,
                        inspection_bridge=None, inspection_observations=[], obj_views=[])
            start_callbacks(); await sim_sleep(1.5)
            await joints(**arm_targets(lift=0.0, ext=0.0, yaw=0.0, pitch=0.0, roll=0.0))
            K = calibrate_kin(); GN["phase"] = "calibrate"; await GRIPPER.calibrate()
            K["travel_pad_z"] = K["base_z"] + K["PAD_DZ"]; AUTO["r_work"] = K["r_base"] + K["PAD_X0"] + K["ext_max"] + PRM["work_extra"]
        AUTO["door_tag"] = DOOR
        x0, y0, th0 = base_pose2d()
        for pth in ("/World/Items/SunFuel_2", "/World/Items/TissueRoll", "/World/Items/WaterBottle", "/World/Items/WaterBottle_4"):
            try:
                rp = _rp(pth); rp.set_world_pose(position=np.array([-4.0, -3.0 - 0.4 * (hash(pth) % 5), 0.15])); rp.set_linear_velocity(np.zeros(3))
            except Exception:
                pass
        GN["n"] = len(CASES)
        for i, (spot, sx, sy, pose, mode) in enumerate(CASES):
            GN["i"] = i; GN["phase"] = "%s/%s/%s" % (spot, pose, mode)
            rec = dict(door=DOOR, spot=spot, pose=pose, mode=mode)
            try:
                AUTO["held"] = None; AUTO["obj_views"] = []
                GRIPPER.open(v=1.0)
                await joints(vrot=0.5, **arm_targets(ext=0.0, yaw=0.0, pitch=0.0, roll=0.0))
                b = base_pose2d()
                if math.hypot(b[0] - x0, b[1] - y0) > 0.02 or abs(wrap(b[2] - th0)) > math.radians(1.5):
                    await to_travel(); await straight((x0, y0), th0, 0.08, tag="gn_home")
                rec["base_start"] = np.round(base_pose2d(), 3).tolist()
                # [시험 버그 수정 2026-12-03] 앞 경우의 캔(시험대 위 또는 바닥에 떨어진 것)을 치운 뒤에 지도를 만든다.
                #   [이전] 캔이 남은 채로 라이다를 찍어 그 점이 새 지도에 장애물로 들어감 -> 뒤 경우들이 '자세 없음' (12-03 다섯 각도 시험 전부 영향)
                rec["can_away_tries"] = await can_away(); await sim_sleep(1.5)
                AUTO["grid"] = Grid((x0, y0), size=24.0)
                # [시험 버그 수정 2] 캔을 옮긴 직후의 라이다 한 바퀴는 옮기기 전 데이터 (12-03 확인: 0.5 s + 2바퀴 뒤에도 앞 캔 점 12개) -> 2 s + 5바퀴 버림
                for _ in range(5):
                    await lidar_fresh(5.0); lidar_scan()
                await lidar_fresh(); P0 = lidar_scan()
                # [시험 기록·보호 2026-12-03] 캔을 치운 뒤인데도 P0 에 앞 캔 점이 남는 일이 2번 (원인 미확정: 치운 직후 라이다만 따로 재면 0.1 s 뒤 0점).
                #   캔의 실제 자리와 P0 의 '놓을 자리 위 점' 수를 남기고, 그 점은 지도에 넣지 않는다 (이때 받침면 위는 비어 있음이 참).
                _zs = surface_z(sx, sy) or 0.6
                _gh = (np.hypot(P0[:, 0] - sx, P0[:, 1] - sy) < 0.30) & (P0[:, 2] > _zs + 0.02) & (P0[:, 2] < _zs + 0.40)
                rec["p0_check"] = dict(can_at=np.round(_rp().get_world_pose()[0], 2).tolist(), ghost_pts=int(_gh.sum()))
                P0 = P0[~_gh]
                AUTO["grid"] = Grid((x0, y0), size=24.0, ground=AUTO.get("ground_z", 0.0), profile=body_profile(K)); AUTO["grid"].add_points(P0); AUTO["scan_pts"] = [P0]
                m1, a1, pinfo = await place(sx, sy, pose)
                rec["place"] = pinfo
                if pinfo["moved_mm"] > 100:                           # [수정] 멈춘 뒤의 실제 자리로 시험하므로 2 cm -> 10 cm (자리를 크게 벗어난 것만 제외)
                    rec.update(skipped="캔이 놓은 자리에서 %d mm 움직임 (제외)" % pinfo["moved_mm"])
                    raise _Skip()
                o0 = truth()[0]
                n_touch0 = _car_touch_count()
                _lp = getattr(builtins, "GN_LOOK_POSE", None)                 # [시험대] 떨어진 시작 자리 -> 미션 경로 주행(nav)으로 둘러보기 자리까지 접근
                if _lp is not None:
                    rec["approach_from"] = np.round(base_pose2d(), 3).tolist()
                    _b = base_pose2d()                                        # [시험 수정 2026-12-03] 이미 그 자리면 주행 안 함 (0 m 이동에 리프트를 내렸다 올림)
                    if (math.hypot(_b[0] - _lp[0], _b[1] - _lp[1]) > 0.03 or abs(wrap(_b[2] - _lp[2])) > math.radians(2.0)) and not await nav(_lp[:2], _lp[2], tag="gn_approach"):
                        rec.update(ok=False, why="둘러보기 자리까지 주행 실패")
                        raise _Skip()
                    await wait_base_still(tag="gn_approach")
                    await scan_update()                                       # 차 시험처럼: 도착 뒤 라이다로 지도 갱신 -> 둘러보기(검사)
                    rec["look_pose"] = np.round(base_pose2d(), 3).tolist()
                if getattr(builtins, "GN_DIRECT_LOOK", False):                # [사용자 2026-12-03] 둘러보기(3시점) 생략: 머리 덩어리 -> 바로 60° 보기 -> 집기
                    item, views = None, ["생략 (바로 60° 보기)"]
                else:
                    item, views = await look(m1)
                if getattr(builtins, "GN_LIDAR_GRID", False):                 # [시험] 둘러보기 때 카메라 점이 더해진 격자 대신 라이다만으로 만든 격자로 계획
                    AUTO["grid"] = Grid((x0, y0), size=24.0, ground=AUTO.get("ground_z", 0.0), profile=body_profile(K)); AUTO["grid"].add_points(P0)
                    rec["grid"] = "lidar_only"
                rec["look"] = views
                _o, _a = truth(); rec["can_moved_mm"] = round(float(np.linalg.norm(_o + 0.0875 * _a - m1)) * 1000, 1)   # 놓은 뒤 지금까지 캔이 움직인 거리
                m1, a1 = _o + 0.0875 * _a, _a                                 # 정답은 지금 자리로
                rec["look_err"] = err_vs_truth(item, m1, a1)
                if item is None:
                    # [2026-12-03 사용자 승인] 둘러보기 YOLO 실패 -> 머리 카메라 깊이에서 솟은 덩어리 -> 그 자리로 60° 보기 -> YOLO 가 확인해야 집음
                    await raise_safely(PRM["look_lift"], tag="look"); await joints(vrot=0.5, **arm_targets(pitch=0.0)); await sim_sleep(0.5)
                    _fr = await capture(("head",))
                    _bl = head_blobs(_fr["head"], (sx, sy), 0.35)
                    rec["blobs"] = [dict(c=np.round(b_["center"], 3).tolist(), n=b_["n"], **b_["blob"]) for b_ in _bl[:4]]
                    save_image("blob_head", _fr["head"]["rgb"], [])
                    if not _bl:
                        rec.update(ok=False, why="둘러보기 측정 실패 (머리 점군에도 솟은 덩어리 없음)")
                        raise _Skip()
                    _it0 = dict(_bl[0], cls="sunfuel", P=None)
                    rec["blob_err_mm"] = round(float(np.hypot(*(_it0["center"] - m1[:2]))) * 1000, 1)
                    _me, _info = await top_look(_it0, "sunfuel", _into())
                    rec["blob_top"] = {k: v for k, v in _info.items() if k != "plan"}
                    if _me is None or not _info.get("yolo_top"):
                        rec.update(ok=False, why="덩어리를 60° 로 봤지만 썬연료로 확인 안 됨 -> 집기 불가")
                        raise _Skip()
                    item = item_from_measure(_it0, _me); item["certain"] = False
                    rec["look_err"] = err_vs_truth(item, m1, a1); rec["via_blob"] = True
                    builtins.GN_LOOKED = True
                rec["item_look"] = dict(shape="tilted" if item.get("axis3") is not None else "upright", certain=item.get("certain"),
                                        theta=round(math.degrees(item.get("theta", 0.0)), 1))
                if mode == "top":
                    p0, _ = plan_once(item, K)
                    rec["plan_before"] = p0 is not None
                    me2, info = await top_look(item, "sunfuel", _into())
                    rec["top"] = {k: v for k, v in info.items() if k != "plan"}
                    rec["top_plan"] = info.get("plan")
                    if me2 is not None:
                        it2 = item_from_measure(item, me2)
                        rec["top_err"] = err_vs_truth(it2, m1, a1)
                        p2, tr2 = plan_once(it2, K)
                        rec["plan_after"] = None if p2 is None else (p2.get("grasp") or {}).get("name")
                        if p2 is None:
                            rec["why_after"] = Counter(str(x[5]).split(" (")[0].split(":")[0] for x in tr2 if len(x) > 5).most_common(4)
                    rec["ok"] = me2 is not None
                else:
                    if mode == "remeas":
                        for k in ("axis3", "theta", "zc", "length"):
                            item.pop(k, None)
                        item["certain"] = True                        # 서 있다고 확신한 처음 정보 -> 진입점에서 알아채야 함
                    await run_grasp(item, K, rec, o0)
                rec["touches"] = _car_touch_count() - n_touch0
            except _Skip:
                pass
            except Exception:
                rec["err"] = traceback.format_exc()[-900:]
            try:                                                      # 정리: 손 열기 -> 팔 접기 -> 시작 자리
                GRIPPER.open(v=1.0); await sim_sleep(0.5)
                await joints(vrot=0.4, **arm_targets(yaw=0.0, pitch=0.0, roll=0.0))
                await fold_arm()
            except Exception:
                rec["cleanup_err"] = traceback.format_exc()[-300:]
            GN["rows"].append(rec)
            json.dump(GN["rows"], open(OUT + "gn_%s%s.json" % (DOOR, TAG), "w"), ensure_ascii=False, default=str, indent=0)
        GN["phase"] = "done"
    except Exception:
        GN["err"] = traceback.format_exc()[-1200:]
    GN["done"] = True

builtins.GN_TASK = asyncio.ensure_future(_gn_test_main())
print("[gn] started", DOOR)
