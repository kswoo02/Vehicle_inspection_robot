# [시험 보조] tg_seat_split.py 와 같고, 작업 핸들을 builtins.SG_TASK 에 남김 (조용히 죽는 원인 확인)
# [시험 전용, 함수 단위] 2026-12-04 새 판정(tg_split_patch: 곧은 자세, 베이스 6 cm 실제 거리, 손 문틀 5 / 안쪽 1.5 cm)으로 시트 위 썬연료 집기.
#  사용자 "시트 위 물건으로만". 원본 tg_seat_e2e.py 와 같은 순서 (2026-12-04 사용자 "시트 위부터 완벽하게").
#  문 앞 도착 상태에서: 지도(라이다, 캔 치운 뒤) -> 캔 놓기 -> _look_here (LOOK_ONE 한 장) -> run_grasp (tg_gn_body: grasp_search -> 없으면 top_look -> GraspTask)
#  판정: 실제로 들렸나 (lifted_mm >= 50) + 손에 있나. 그리퍼 쥐는 토크 5.5 N·m, 상한 7.0 (사용자 확정).
#  결과 gn_data/seat_split.json
import builtins, asyncio, json, math, numpy as np
ns = builtins.AUTO_NS
_old = getattr(builtins, "SG", None)
D = builtins.SG = dict(done=False, rows=[], err=None, phase="init", car=None, car2=None)
# [시험 2026-12-05 사용자 "테스트 환경 구성한걸 사용해서 테스트"] SG_KEEP_CAR: 같은 Isaac 에서 앞 실행이 찾은 차(car, car2)를 그대로 씀
#   -> 시작 자리 이동·스캔·차 맞추기를 다시 하지 않고 지금 로봇 자리에서 바로 문 접근(원본 approach_door)부터. vehicle_model 은 AUTO 에 남아 있음.
if getattr(builtins, "SG_KEEP_CAR", False) and _old and _old.get("car") is not None:
    for _k in ("car", "car2", "car_log", "car2_log"):
        if _k in _old: D[_k] = _old[_k]
    D["kept_car"] = True
elif getattr(builtins, "SG_PRESET_CAR", None):                        # [지표 task 2026-12-05] 통합 실행이 찾은 차를 파일에서 (car_save.py -> sg_metric_rr.py), 새로 띄운 Isaac 에서도 다시 스캔 안 함
    for _k, _v in builtins.SG_PRESET_CAR.items():
        D[_k] = _v
    D["kept_car"] = "preset"
OWN = ("TissueRoll", "WaterBottle", "SunFuel_2", "WaterBottle_4")
CAR = dict(side_c=np.array([0.85, -8.2]), n=np.array([-1.0, 0.0]), u=np.array([0.0, 1.0]))
DOORS = getattr(builtins, "SG_DOORS", [
    dict(name="front", stand=(-0.55, -7.80, 0.0), cases=[("seat", 1.20, -7.88, p) for p in ("U", "LD", "LY", "LX", "LA180")]),
    dict(name="rear", stand=(-0.55, -8.65, 0.0), cases=[("seat", 1.30, -8.70, p) for p in ("U", "LD", "LY", "LX", "LA180")]),
])


def own_away():
    for i_, n_ in enumerate(OWN):
        try:
            rp = ns["_rp"]("/World/Items/" + n_); rp.set_world_pose(position=np.array([-5.0, -6.0 - 0.6 * i_, 0.3]), orientation=np.array([1.0, 0, 0, 0])); rp.set_linear_velocity(np.zeros(3))
        except Exception:
            pass


TILT = builtins.SG_TILT = dict(events=[], on=True)


async def tilt_watch():
    """[시험 2026-12-04] 기울기 감시: 3° 를 처음 넘는 순간의 시각·베이스·관절·직전 로그를 남긴다 (12-04 기울어짐 원인 추적용)."""
    g = ns; hist = []; armed = True
    while TILT["on"]:
        try:
            t = float(g["tilt_deg"]()); b = g["base_pose2d"](); q = g["q_named"]()
            row = (round(float(g["AUTO"].get("t", 0.0)), 2), round(t, 2), [round(float(v), 3) for v in b], round(q["lift_joint"], 3), round(sum(q[j] for j in g["ARM_J"]), 3),
                   [round(math.degrees(q[j]), 1) for j in g["WRIST_J"]], D.get("phase"), str(g["AUTO"].get("state")))
            hist.append(row); hist[:] = hist[-60:]
            if armed and t > 3.0:
                armed = False
                TILT["events"].append(dict(hist=list(hist), log=[(round(e["t"], 1), e["msg"], str({k: v for k, v in e.items() if k not in ("t", "msg")})[:160]) for e in g["AUTO"]["log"][-15:] if isinstance(e, dict)]))
            if t < 1.0:
                armed = True
        except Exception:
            pass
        await g["sim_sleep"](0.1)



_BOLSTERS = None


def bolster_gap(o, a):
    """[시험 2026-12-04] 캔(바닥 원점 o, 축 a)의 수평 범위와 가장 가까운 볼스터 경계상자 사이 거리 [m] (겹치면 음수 쪽 0). 볼스터 없으면 None."""
    global _BOLSTERS
    if _BOLSTERS is None:
        import omni.usd
        from pxr import UsdGeom, Usd
        st = omni.usd.get_context().get_stage(); bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
        _BOLSTERS = []
        for p_ in st.Traverse():
            if "bolster" in p_.GetName() and p_.IsA(UsdGeom.Imageable):
                r_ = bc.ComputeWorldBound(p_).ComputeAlignedRange()
                if not r_.IsEmpty():
                    _BOLSTERS.append((np.array(r_.GetMin())[:2], np.array(r_.GetMax())[:2]))
    if not _BOLSTERS:
        return None
    o = np.asarray(o, float); a = np.asarray(a, float)
    pts = np.array([o + a * t for t in np.linspace(0.0, 0.175, 15)])[:, :2]
    best = 9.0
    for mn, mx in _BOLSTERS:
        d = np.maximum(np.maximum(mn - pts, pts - mx), 0.0)
        best = min(best, float(np.min(np.linalg.norm(d, axis=1))) - 0.033)
    return best


def plan_diag(g, item, K, tr, ax):
    """[시험 2026-12-04] 같은 지도·같은 물품으로 규칙을 하나씩 끄고 계획 -> 어느 규칙이 막는지. 반환 dict (설정은 끝나면 되돌림)."""
    from collections import Counter
    G = g["grasp_search"].__globals__
    SUP, CL, PRM = G["SUPPORT_RULE"], G["CLEAR_PRM"], G["PRM"]
    gh = g["GRIPPER"].half_width(2 * item["radius"])
    discs = g["lynx_discs"](0.1)
    it_true = dict(item, center=np.asarray(tr[:2], float), radius=0.033, zc=float(tr[2]), z_bot=float(tr[2]) - 0.033, z_top=float(tr[2]) + 0.033,
                   axis3=np.asarray(ax, float), length=0.175, theta=math.pi / 2)
    it_true.pop("P", None)

    def run(it, m_b, m_a):
        plan, tried = g["grasp_search"](dict(it), g["AUTO"]["grid"], K, 0.0, yaw_span_deg=55, m_base=m_b, m_arm=m_a, discs=discs, grip_half=gh)
        why = Counter(str(x[5]).split(" (")[0].split(":")[0] for x in tried if len(x) > 5)
        byn = {}
        for x in tried:
            if len(x) > 5:
                s_ = str(x[5]); nm = s_[s_.rfind("(") + 1:s_.rfind(")")] if "(" in s_ else "?"
                d_ = byn.setdefault(nm, dict(why=Counter(), best_base=-9.0, best_arm=-9.0, best_grip=-9.0))
                d_["why"][s_[:s_.rfind(" (")][:30] if " (" in s_ else s_[:30]] += 1
                if "베이스 여유" in s_: d_["best_base"] = max(d_["best_base"], float(x[2]))
                if "팔·손 여유" in s_:
                    if min(x[3], x[4]) > min(d_["best_arm"], d_["best_grip"]): d_["best_arm"], d_["best_grip"], d_["arm_base"] = float(x[3]), float(x[4]), float(x[2])
        out = dict(ok=plan is not None, why=why.most_common(6),
                   byn={k: dict(why=v["why"].most_common(3), best_base=round(v["best_base"], 3), best_arm=round(v["best_arm"], 3), best_grip=round(v["best_grip"], 3), arm_base=v.get("arm_base")) for k, v in byn.items()})
        if plan is not None:
            out["plan"] = dict(grasp=plan["grasp"]["name"], base=np.round(plan["base"], 3).tolist(), ext=round(plan["ext"], 3), lift=round(plan["lift"], 3),
                               wrist_deg=[round(math.degrees(v), 1) for v in plan["wrist"]], clear=plan["clear"], yaw_off=plan.get("yaw_off_deg"))
        return out

    res = dict(item=dict(c=np.round(item["center"], 3).tolist(), r=round(float(item["radius"]), 4), z_bot=round(float(item["z_bot"]), 3), z_top=round(float(item["z_top"]), 3),
                         zc=None if item.get("zc") is None else round(float(item["zc"]), 3), length=None if item.get("length") is None else round(float(item["length"]), 3),
                         axis=None if item.get("axis3") is None else np.round(item["axis3"], 2).tolist()),
               truth=dict(c=np.round(tr, 3).tolist(), axis=np.round(ax, 2).tolist()), prm=dict(m_base=PRM["m_base"], m_arm=PRM["m_arm"], finger_gap=SUP["finger_gap"], clear=dict(CL), v_min_clear=PRM.get("v_min_clear"), stop_clear=PRM.get("stop_clear")))
    # 후보별 손목 각 (dyaw 0, ±10)
    try:
        wr = {}
        for p_w, R_w, q, name in g["shape_grasps"](dict(item), 0.0):
            for dy in (0.0, 10.0, -10.0):
                Rzb = G["_rz"](-math.radians(dy)); w = G["wrist_from_frame"](Rzb @ R_w[:, 0], Rzb @ R_w[:, 1])
                wr.setdefault(name, []).append([round(math.degrees(v), 1) for v in w] + [bool(G["straight_ok"](w, dy)), round(float(p_w[2]) - abs(float(R_w[2, 1])) * gh - float(item["z_bot"]), 4)])
        res["wrist"] = wr
    except Exception as e:
        res["wrist"] = str(e)[:200]
    keep = (SUP["finger_gap"], CL["straight"], PRM.get("v_min_clear"))
    mb, ma = PRM["m_base"], PRM["m_arm"]
    try:
        for tag, it in (("meas", item), ("true", it_true)):
            SUP["finger_gap"], CL["straight"], PRM["v_min_clear"] = keep
            res[tag + "/base"] = run(it, mb, ma)
            SUP["finger_gap"] = -1.0; res[tag + "/no_support"] = run(it, mb, ma); SUP["finger_gap"] = keep[0]
            CL["straight"] = False; res[tag + "/no_straight"] = run(it, mb, ma); CL["straight"] = keep[1]
            PRM["v_min_clear"] = -PRM.get("stop_clear", 0.02) - 1.0; res[tag + "/no_drive_rule"] = run(it, mb, ma); PRM["v_min_clear"] = keep[2]
            res[tag + "/m_base0"] = run(it, 0.0, ma)
            res[tag + "/m_arm0"] = run(it, mb, 0.0)
            PRM["v_min_clear"] = -PRM.get("stop_clear", 0.02) - 1.0; res[tag + "/no_drive+m_base0"] = run(it, 0.0, ma)
            res[tag + "/no_drive+m_base0+m_arm0"] = run(it, 0.0, 0.0); PRM["v_min_clear"] = keep[2]
            CL["straight"] = False; SUP["finger_gap"] = -1.0; PRM["v_min_clear"] = -PRM.get("stop_clear", 0.02) - 1.0
            res[tag + "/all_off"] = run(it, 0.0, 0.0)
    finally:
        SUP["finger_gap"], CL["straight"], PRM["v_min_clear"] = keep
    return res

async def recover(s):
    """[시험, 사용자 승인 2026-12-04 "순간이동 시키면서"] 5° 넘게 기울어 있으면 문 앞 자리로 순간이동해 세운다."""
    g = ns
    if float(g["tilt_deg"]()) <= 5.0:
        return False
    a_ = g["art"](); a_.set_world_pose(position=np.array([s[0], s[1], 0.005]), orientation=np.array([math.cos(s[2] / 2), 0.0, 0.0, math.sin(s[2] / 2)]))
    try:
        a_.set_linear_velocity(np.zeros(3)); a_.set_angular_velocity(np.zeros(3)); a_.set_joint_velocities(np.zeros(a_.num_dof))
    except Exception:
        pass
    g["AUTO"]["hold"] = None; await g["sim_sleep"](2.0); g["AUTO"]["hold"] = None
    return True


async def go_stand(s):
    g = ns
    if g["AUTO"].get("grid") is None:                                # [시험 버그 수정 2026-12-04] 새로 띄운 장면엔 지도가 없음 -> nav 가 KeyError 'grid'. 선 자리에서 먼저 만든다
        _b = g["base_pose2d"]()
        g["AUTO"]["grid"] = g["Grid"]((_b[0], _b[1]), size=24.0, ground=g["AUTO"].get("ground_z", 0.0), profile=g["body_profile"](g["AUTO"]["kin"]))
        for _ in range(3):
            await g["lidar_fresh"](5.0); g["AUTO"]["grid"].add_points(g["lidar_scan"]())
    if await recover(s):
        D.setdefault("recovered", []).append(D.get("phase"))
    q0 = g["q_named"]()                                              # [시험 2026-12-04] 손목이 숙여진 채 끝났으면 먼저 올리고 편다 (to_travel 이 손목을 안 펴고 리프트를 내림)
    if abs(q0["wrist_pitch_joint"]) > 0.05 or abs(q0["wrist_yaw_joint"]) > 0.05:
        if q0["lift_joint"] < 0.5:
            await g["joints"](vlin=0.12, **g["arm_targets"](lift=0.5))
        await g["joints"](vrot=0.8, **g["arm_targets"](yaw=0.0, pitch=0.0, roll=0.0))
    b = g["base_pose2d"]()
    await g["fold_arm"]()
    b = g["base_pose2d"]()                                           # [수정 2026-12-04] 차 가까이(진입 시작점)에서 끝났으면 먼저 차에서 똑바로 물러남
    if b[0] > s[0] + 0.15:                                           #   (12-04: 앞문 마지막 회차 뒤 x -0.11 에서 nav 3회 실패 -> 뒷문 3회 못 감)
        await g["straight"]((s[0], b[1]), b[2], 0.15, nose=None, final=True, tag="se_backoff"); await g["wait_base_still"](tag="se")
    for _k in range(3):                                              # [수정 2026-12-04] 도착할 때까지 (이전: 한 번 가 보고 확인 안 함 -> 뒷문 3회 30~70 cm 못 미침)
        b = g["base_pose2d"]()
        if math.hypot(b[0] - s[0], b[1] - s[1]) <= 0.03 and abs(g["wrap"](b[2] - s[2])) <= math.radians(1.5):
            break
        await g["to_travel"]()
        if not await g["nav"](s[:2], s[2], tag="se_stand"):
            await g["straight"](s[:2], s[2], 0.10, nose=None, final=True, tag="se_stand")
        await g["wait_base_still"](tag="se")
    g["AUTO"]["hold"] = None; await g["wait_base_still"](tag="se")


async def go_door(dr):
    """[2026-12-05 사용자 "응 진행해"] 문 접근을 원본 미션 그대로 (auto_mission.serve_door 의 첫 부분과 같은 순서).
    이전 시험은 고정 자리 dr["stand"](x -0.55, 원본 둘러보기 자리보다 약 0.8 m 가까움)에 서고 문 사이를 그 줄로 옆걸음 ->
    열린 뒷문 끝(x -0.35)에서 마스트 4.6 cm 까지 붙음. 지금: 처음 한 번 미션처럼 차 옆 약 2 m 에서 스캔 -> fit_car_and_doors -> sense_vehicle,
    문마다 차 모델 접근(approach_door, PRM approach=minkowski), 실패하면 look_pose + nav(face_path=False). 반환 (ok, 이유)."""
    g = ns; M = g["serve_door"].__globals__; A = g["AUTO"]
    if D.get("car") is None:
        s0 = getattr(builtins, "SG_START", (-2.0, -8.2, 0.0))          # 미션 시작처럼 차 옆 약 2 m (원본 주석 '차 옆 2 m 에서 출발')
        a_ = g["art"](); a_.set_world_pose(position=np.array([s0[0], s0[1], 0.005]), orientation=np.array([math.cos(s0[2] / 2), 0.0, 0.0, math.sin(s0[2] / 2)]))
        a_.set_linear_velocity(np.zeros(3)); a_.set_angular_velocity(np.zeros(3)); A["hold"] = None
        await g["fold_arm"](); await g["sim_sleep"](1.0)
        if A.get("grid") is None:                                     # [버그 수정 2026-12-05] 새로 띄운 장면엔 지도가 없음 (go_stand 와 같음, 미션은 첫 스캔에서 만듦)
            _b = g["base_pose2d"]()
            A["grid"] = g["Grid"]((_b[0], _b[1]), size=24.0, ground=A.get("ground_z", 0.0), profile=g["body_profile"](A["kin"]))
        A["scan_pts"] = []
        for _ in range(3):
            await M["scan_update"]()
        x, y, _ = g["base_pose2d"]()
        car = M["fit_car_and_doors"](np.vstack(A["scan_pts"]) - [0, 0, A["grid"].ground], (x, y), exclude_discs=M["lynx_discs"](0.15))
        if car is None or not car["doors"]:
            return False, "시험: 차/문 못 찾음"
        D["car"] = car
        if getattr(builtins, "SG_START_SIDE", "A") == "B":              # [2026-12-05 사용자 "반대편 시험은 반대편에서 시작"] 시작 자리에서 찾은 차 = B 쪽 (go_other_side 생략)
            D["car2"] = car
            D["car2_log"] = dict(n=np.round(car["n"], 3).tolist(), doors=[np.round(d_["opening_center"], 3).tolist() for d_ in car["doors"]], start_side="B")
        D["car_log"] = dict(n=np.round(car["n"], 3).tolist(), side_c=np.round(car["side_c"], 3).tolist(), doors=[np.round(d_["opening_center"], 3).tolist() for d_ in car["doors"]])
        A["vehicle_model"] = None
        if M["PRM"].get("approach") == "minkowski":
            mid = car["side_c"] + car["u"] * float(np.mean(car["s_range"])) - car["n"] * 0.9
            A["vehicle_model"] = await M["sense_vehicle"](face_xy=mid, tag="vehicle_start")
        D["car_log"]["vm"] = A["vehicle_model"] is not None
    car = D["car"]
    if dr.get("side") == "B":                                         # [2026-12-05 사용자 "반대편 문도"] 미션 그대로 go_other_side 로 차 끝을 돌아감
        if D.get("car2") is None:
            D["car2"] = await M["go_other_side"](car)
            if D["car2"] is None or not D["car2"]["doors"]:
                return False, "시험: 반대편으로 못 감 / 문 없음"
            D["car2_log"] = dict(n=np.round(D["car2"]["n"], 3).tolist(), doors=[np.round(d_["opening_center"], 3).tolist() for d_ in D["car2"]["doors"]])
        car = D["car2"]
    A["sg_into"] = math.atan2(-car["n"][1], -car["n"][0])               # serve_door 의 into 와 같음
    D["cur_car"] = car                                                  # [2026-12-05] 둘러보기에 미션이 찾은 차를 넘김 ([이전] 고정 CAR, A 쪽 값)
    builtins.SG_CUR_CAR = car                                           # [2026-12-05] grasp_item(원본) 의 다시 보기(look_items)에도 같은 차
    door = min(car["doors"], key=lambda d_: abs(float(d_["opening_center"][1]) - dr["stand"][1]))
    tag = "se_" + dr["name"]
    if getattr(builtins, "SG_DOOR_START", False) and dr.get("stand_pose") is not None:
        # [지표 task 2026-12-05 사용자 "그리퍼쪽 성능 지표에 필요한 task 만 남겨서"] 미션 조건 아님: 주행(스캔·approach_door)은 지표 밖이라
        #   통합 실행에서 원본 approach_door 가 실제로 선 자세(stand_pose)로 베이스를 옮겨 시작. Lynx 호출은 원본 serve_door 와 같게 follow -> hold.
        M["set_car_ctx"]()
        A["state"] = "goto_door"; A["work"] = False
        sp = dr["stand_pose"]
        # [시험 버그 수정 2026-12-05] 베이스만 옮기면 Lynx 는 앞 자리(차 반대편 등)에 남아 handover 때 "Lynx 가 회수 위치에 오지 못함" (지표 1~15회 바구니 실패).
        #   미션에서는 Lynx 가 따라오므로 문 앞 도착 때 로봇 뒤에 있음 -> 시작 상태로 Lynx 도 로봇 자리에서 차 길이 방향 뒤(-y) 1.3 m 로 옮김 (미션 조건 아님).
        if getattr(builtins, "SG_LYNX_PLACE", True):
            from pc1_simulation.robots.robot2 import robot2 as _R2
            _R2.stop(); _a2 = _R2.art2(); _p, _ = _a2.get_world_pose()
            _ly = (sp[0], sp[1] - 1.3, math.pi / 2)
            _a2.set_world_pose(position=np.array([_ly[0], _ly[1], float(_p[2])]), orientation=np.array([math.cos(_ly[2] / 2), 0.0, 0.0, math.sin(_ly[2] / 2)]))
            _a2.set_linear_velocity(np.zeros(3)); _a2.set_angular_velocity(np.zeros(3))
            D.setdefault("lynx_place", []).append([round(v, 3) for v in _ly])
        await M["set_lynx_mode"]("follow")
        for _ in range(3):
            A["hold"] = None
            a_ = g["art"](); a_.set_world_pose(position=np.array([sp[0], sp[1], 0.005]), orientation=np.array([math.cos(sp[2] / 2), 0.0, 0.0, math.sin(sp[2] / 2)]))
            a_.set_linear_velocity(np.zeros(3)); a_.set_angular_velocity(np.zeros(3))
            await g["sim_sleep"](1.0); await g["wait_base_still"](tag="se")
            _bb = g["base_pose2d"]()
            if math.hypot(_bb[0] - sp[0], _bb[1] - sp[1]) < 0.02 and abs(g["wrap"](_bb[2] - sp[2])) < math.radians(1.5):
                break
        A["work"] = True
        await M["set_lynx_mode"]("hold")
        return True, "시험: 문 앞 자세로 옮김 (미션 조건 아님)"
    M["set_car_ctx"]()
    # [버그 수정 2026-12-05 사용자 "Lynx 받고 나서 뒤로 물러나게 되어 있는데 테스트에서 안 불러와진 것 같다"]
    #   원본 serve_door 처럼 문으로 갈 때 work=False + set_lynx_mode("follow"), 문 앞에 서면 work=True + set_lynx_mode("hold")(backoff: 팔 작업 반경 안이면 Lynx 가 물러남).
    #   [이전] 시험이 이 두 호출을 빼먹어 첫 바구니 넣기 뒤 Lynx 가 hold(backoff=False) 로 문 앞에 남음 -> 다음 문 주행 막힘
    A["state"] = "goto_door"; A["work"] = False
    await M["set_lynx_mode"]("follow")
    ok, how = False, None
    vm = A.get("vehicle_model")
    if vm is not None and M["PRM"].get("approach") == "minkowski":
        vd = M["_match_door"](vm, door["hinge"])
        if vd is not None:
            ok, A["vehicle_model"] = await M["approach_door"](vm, vd, tag); how = "approach_door"
    if not ok:
        goal, yaw = M["look_pose"](car, door)
        if goal is None:
            return False, "시험: 둘러볼 자리 없음"
        ok = await M["nav"](goal, yaw, tag=tag, face_path=False); how = (how + "->" if how else "") + "look_pose+nav"
    await g["wait_base_still"](tag="se")
    if ok:                                                              # [버그 수정 2026-12-05] 원본 serve_door: 문 앞 도착 -> work=True, Lynx hold(backoff)
        A["work"] = True
        await M["set_lynx_mode"]("hold")
    return bool(ok), how


async def _go():
    g = ns; K = g["AUTO"]["kin"]
    asyncio.ensure_future(tilt_watch())
    tt0 = g["to_travel"]
    async def tt_fix():                                               # [시험에서만 덧씌움 2026-12-04] 리프트 내리기 전에 손목 먼저 편다 (재현: 그대로 89°, 펴면 0.87°). 모듈 수정은 승인 뒤
        q_ = g["q_named"]()
        if abs(q_["wrist_pitch_joint"]) > 0.05 or abs(q_["wrist_yaw_joint"]) > 0.05:
            await g["fold_arm"]()
            await g["joints"](vrot=0.8, **g["arm_targets"](yaw=0.0, pitch=0.0, roll=0.0))
            D["tt_fix_n"] = D.get("tt_fix_n", 0) + 1
        await tt0()
    # g["to_travel"] = tt_fix                                    # [2026-12-04] 모듈 to_travel 을 고쳤으므로 덧씌우지 않음
    try:
        for dr in DOORS:
            for cs in dr["cases"]:
                D["phase"] = "%s/%s" % (dr["name"], cs[3])
                rec = dict(door=dr["name"], pose=cs[3], spot=cs[1:3])
                try:
                    g["AUTO"]["held"] = None; g["AUTO"]["obj_views"] = []; g["AUTO"]["door_tag"] = "se_%s_%s" % (dr["name"], cs[3])
                    g["GRIPPER"].open(v=1.0)
                    await g["joints"](vrot=0.8, **g["arm_targets"](yaw=0.0, pitch=0.0, roll=0.0))
                    await g["joints"](vlin=g["DETECT_SPEED"]["arm"], **g["arm_targets"](ext=0.0))
                    await g["can_away"](); own_away(); await g["sim_sleep"](1.0)
                    if getattr(builtins, "SG_MISSION_APPROACH", True):          # [2026-12-05 사용자] 원본 미션 문 접근
                        _ok, _how = await go_door(dr); rec["approach"] = _how
                        if not _ok:
                            rec.update(ok=False, why="시험: 미션 문 접근 실패 (%s)" % _how); raise RuntimeError("stand")
                    else:
                        await go_stand(dr["stand"])                            # [이전] 고정 자리 + 옆걸음
                    x0, y0, _ = g["base_pose2d"]()
                    _b = g["base_pose2d"](); rec["stand_err"] = dict(dx_mm=round((_b[0] - dr["stand"][0]) * 1000, 1), dy_mm=round((_b[1] - dr["stand"][1]) * 1000, 1), dyaw_deg=round(math.degrees(g["wrap"](_b[2] - dr["stand"][2])), 2))
                    g["AUTO"]["grid"] = g["Grid"]((x0, y0), size=24.0, ground=g["AUTO"].get("ground_z", 0.0), profile=g["body_profile"](K))
                    for _ in range(5):
                        await g["lidar_fresh"](5.0); g["lidar_scan"]()
                    await g["lidar_fresh"](); g["AUTO"]["grid"].add_points(g["lidar_scan"]())
                    _b = g["base_pose2d"]()                                    # [통합 판정] 문 앞, 팔 접고, 캔 놓기 전 한 번 재고 고정 (모듈 door_split)
                    g["set_car_ctx"](split=g["door_split"](g["AUTO"]["grid"].pts3, _b[:2], float(dr["stand"][2])))
                    _sp = g["CAR_CTX"]["split"]; rec["frame"] = {k: (round(float(_sp[k]), 3) if isinstance(_sp.get(k), float) else _sp.get(k)) for k in ("ok", "cols", "x_low", "sill", "top_z", "s_lo", "s_hi")}
                    if not getattr(builtins, "SG_MISSION_APPROACH", True) and math.hypot(_b[0] - dr["stand"][0], _b[1] - dr["stand"][1]) > 0.05:   # [2026-12-05] 미션 접근이면 고정 자리 검사 안 함
                        rec.update(ok=False, why="시험: 문 앞 도착 실패 (%.2f m)" % math.hypot(_b[0] - dr["stand"][0], _b[1] - dr["stand"][1])); raise RuntimeError("stand")
                    await g["place"](cs[1], cs[2], cs[3]); await g["sim_sleep"](2.0)
                    _o, _a = g["truth"](); _tr = _o + 0.0875 * _a
                    rec["placed"] = np.round(_tr, 3).tolist()
                    if math.hypot(_tr[0] - cs[1], _tr[1] - cs[2]) > 0.06 or _tr[2] < 0.45:
                        rec.update(ok=False, why="시험: 놓은 캔이 굴러감/떨어짐"); raise RuntimeError("rolled")
                    # [시험 2026-12-04 사용자 "볼스터는 포기하고 해당 상황이 안 생기게"] 놓은 캔이 볼스터(시트 양옆 솟은 부분, USD 부품 *bolster*)에서
                    #   2 cm 안이면 이 경우는 빼고 넘어감. 캔 수평 범위 = 축 따라 ±0.0875 m + 반지름 0.033 m. 볼스터 경계는 USD 경계상자.
                    _gap = bolster_gap(_o, _a)
                    rec["bolster_gap_mm"] = None if _gap is None else round(_gap * 1000, 1)
                    if _gap is not None and _gap < 0.02:
                        rec.update(ok=False, why="시험: 볼스터에 붙음 (배치 제외, %.0f mm)" % (_gap * 1000)); raise RuntimeError("bolster")
                    t0 = float(g["AUTO"].get("t", 0.0))
                    rec["look_base"] = np.round(g["base_pose2d"](), 3).tolist()   # [2026-12-05 사용자 "검출하던 위치 ... 기억"] 둘러본 자리
                    items = await g["_look_here"]("sunfuel", D.get("cur_car") if getattr(builtins, "SG_MISSION_APPROACH", True) and D.get("cur_car") is not None else CAR)   # [이전] CAR 고정
                    o, a = g["truth"](); tr = o + 0.0875 * a
                    rec["truth"] = np.round(tr, 3).tolist()
                    rec["look"] = [dict(conf=i_["conf"], c=np.round(i_["center"], 3).tolist(), err_mm=round(float(np.hypot(*(np.asarray(i_["center"])[:2] - tr[:2]))) * 1000, 1)) for i_ in items]
                    if getattr(builtins, "SG_LOOK_ONLY", False):             # [시험 2026-12-05 사용자 "B 뒷좌석 검출만 재시험"] 보기만 하고 집지 않음 + 진단 기록
                        _A = g["AUTO"]
                        rec["look_diag"] = dict(
                            lynx=[round(float(v), 3) for v in list(g["lynx_pose"]())[:3]],
                            doors=(builtins.DOOR_ANGS() if hasattr(builtins, "DOOR_ANGS") else None),
                            log=[dict(t=round(e.get("t", 0), 1), msg=e.get("msg"), **{k: v for k, v in e.items() if k in ("want", "use", "found", "targets", "yolo", "ext", "pitch_deg")})
                                 for e in _A["log"] if isinstance(e, dict) and e.get("t", 0) >= t0 and any(k_ in str(e.get("msg")) for k_ in ("look", "보기"))],
                            dets=[(str(c_), round(float(cf_), 3)) for c_, cf_, _m in g["PERC"]["S"].get("yolo_items_dets", [])])
                        rec.update(ok=bool(items), why="보기만 (찾음)" if items else "보기만 (못 찾음)")
                        raise RuntimeError("stand")
                    if not items:
                        rec.update(ok=False, why="한 장 보기: 썬연료 못 찾음")
                    else:
                        item = min(items, key=lambda i_: float(np.hypot(*(np.asarray(i_["center"])[:2] - tr[:2]))))
                        o0 = np.asarray(g["item_pose"]("SunFuel"), float)
                        if getattr(builtins, "SG_DIAG", False):                # [시험 2026-12-04] 자세 없음 원인: 로봇은 그대로, 계획만 조건을 바꿔 돌림
                            rec["diag"] = plan_diag(g, item, K, tr, a); rec["why"] = "진단만"
                            raise RuntimeError("stand")
                        await g["run_grasp"](item, K, rec, o0)
                        lifted = [t_.get("lifted_mm") for t_ in rec.get("tries", []) if t_.get("lifted_mm") is not None]
                        rec["lifted_mm"] = lifted[-1] if lifted else None
                        rec["held_end"] = g["AUTO"].get("held") is not None
                        rec["success"] = bool(rec["lifted_mm"] is not None and rec["lifted_mm"] >= 50)
                    rec["t_s"] = round(float(g["AUTO"].get("t", 0.0)) - t0, 1)
                    rec["t_sim"] = [round(t0, 1), round(float(g["AUTO"].get("t", 0.0)), 1)]   # [2026-12-05 지표] 이 사례 구간 (시뮬 시간, 감시 기록 자르기용)
                except RuntimeError as _e:
                    if str(_e) not in ("stand", "rolled"):
                        import traceback; rec["err"] = traceback.format_exc()[-700:]
                except Exception:
                    import traceback; rec["err"] = traceback.format_exc()[-700:]
                try:                                                       # [오차 기록] 문 앞 선 자리 오차, 계획 베이스 대 실제
                    rec["stand_err"] = rec.get("stand_err")
                except Exception:
                    pass
                rec["tilt_end"] = round(float(g["tilt_deg"]()), 2)
                D["rows"].append(rec)
                json.dump(D, open(VINSP_TEST_DIR + "gn_data/seat_split.json", "w"), ensure_ascii=False, default=str)
                g["GRIPPER"].open(v=1.0); await g["sim_sleep"](0.5); g["AUTO"]["held"] = None
                await g["fold_arm"]()
    except Exception:
        import traceback; D["err"] = traceback.format_exc()[-900:]
    finally:
        D["done"] = True; D["phase"] = "done"
        TILT["on"] = False; D["tilt_events"] = TILT["events"]
        g["to_travel"] = tt0
        try:                                                         # [2026-12-04 사용자] 성능 지표용: 결과를 VINSP_LOG_DIR (tests/grasp/isaac/logs) 에도 저장
            import time as _t
            json.dump(D, open(VINSP_LOG_DIR + "%s_seat_%s.json" % (_t.strftime("%Y%m%d_%H%M%S"), getattr(builtins, "SG_TAG", "run")), "w"), ensure_ascii=False, default=str)
        except Exception:
            pass
        json.dump(D, open(VINSP_TEST_DIR + "gn_data/seat_split.json", "w"), ensure_ascii=False, default=str)

builtins.SG_TASK = asyncio.ensure_future(_go())
print("se start")
