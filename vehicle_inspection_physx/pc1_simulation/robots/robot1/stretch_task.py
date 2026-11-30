"""Stretch 4 로 차 안 원통형 물품을 옆에서 집기 (stretch.py, perception.py 를 먼저 exec).

목표값은 모두 인식 결과(item_geometry)에서 계산한다.
잡는 점(패드 중앙) = 베이스 기준 (0.44 + 팔 길이, -0.0874, 0.1775 + 리프트)  [실측]
"""
import math

import numpy as np

PAD_X0 = 0.4651 - 0.025      # 팔 길이 0 일 때 베이스(base_link) 기준 패드 x
PAD_Y = -0.0874
PAD_DZ = 0.1495              # 리프트 0 일 때 base_link 에서 패드까지 높이 (실측)
EXT_GRASP = 0.50             # 잡을 때 팔 길이 (베이스 앞면과 차 옆면 사이 여유 확보)
PRE_GAP = 0.07               # 접근 전 물품 표면과 패드 사이 거리
LIFT_UP = 0.07               # 시트 볼스터 위로 28 mm, 손목과 문틀 몰딩 사이 약 58 mm


def grasp_plan(item, grasp_frac=0.6, yaw_deg=0.0, open_rad=None):
    """베이스가 yaw 방향(+x 기준)을 보고, 물품이 팔 축 위에 오게 선다. yaw 로 비스듬히 접근 가능.
    open_rad: 접근할 때 손가락 벌림(관절 rad). None 이면 최대(0.5 = 142 mm)."""
    cx, cy = item["center"]
    h = item["z_top"] - item["z_bot"]
    z = item["z_bot"] + grasp_frac * h
    bz = float(pose(ROOT + "/base_link")[2, 3])     # 실제 베이스 높이 (바닥 상태에 따라 다름 - 확인됨)
    lift = z - bz - PAD_DZ
    yaw = math.radians(yaw_deg)
    a, b = PAD_X0 + EXT_GRASP, PAD_Y
    base = (cx - (a * math.cos(yaw) - b * math.sin(yaw)), cy - (a * math.sin(yaw) + b * math.cos(yaw)), yaw)
    r = max(item["radius"], 0.02)
    ext_pre = EXT_GRASP - r - PRE_GAP
    return dict(base=base, lift=float(lift), ext_pre=float(max(0.0, ext_pre)), ext=EXT_GRASP, z=float(z), open_rad=open_rad)


def start_contact_monitor_stretch(apply_api=True):
    """apply_api=True 는 정지 상태에서만 (시뮬레이션 중 API 를 붙이면 articulation 이 무효가 됨)."""
    from pxr import PhysxSchema, UsdPhysics, PhysicsSchemaTools
    from omni.physx import get_physx_simulation_interface
    import omni.usd
    if apply_api:
        st = omni.usd.get_context().get_stage()
        for p in st.Traverse():
            if p.GetPath().pathString.startswith(ROOT + "/") and p.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
    T_["contact_sub"] = None
    T_["contacts"] = {}

    def on_contact(headers, data):
        for h in headers:
            a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            c0 = str(PhysicsSchemaTools.intToSdfPath(h.collider0))
            c1 = str(PhysicsSchemaTools.intToSdfPath(h.collider1))
            pts = data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]
            min_sep = min((float(p.separation) for p in pts), default=1.0)
            max_imp = max((float(np.linalg.norm([p.impulse.x, p.impulse.y, p.impulse.z])) for p in pts), default=0.0)
            for ra, cc in ((a0, c1), (a1, c0)):
                if not ra.startswith(ROOT + "/") or cc.startswith(ROOT + "/"):
                    continue
                link = ra.split("/")[-1]
                if "_roller_" in link and not (cc.startswith("/World/Vehicles") or cc.startswith("/World/Items") or cc.startswith("/Pkg")):
                    # 바닥과 닿는 것은 롤러 (v6). 바퀴별 마지막 접지 시각 -> wheels_grounded()
                    T_.setdefault("ground_t", {})[link.split("_roller_")[0]] = T_.get("sim_t", 0.0)
                    continue
                if cc.startswith("/World/Vehicles") or cc.startswith("/World/Items") or cc.startswith("/Pkg"):
                    key = (link, cc.replace("/World/Vehicles/Sonata/", "car:").replace("/World/Items/", "item:").replace("/Pkg/", "lynx:"))
                    rec = T_["contacts"].setdefault(key, dict(n=0, min_sep=1.0, max_impulse=0.0))
                    rec["n"] += 1
                    rec["min_sep"] = min(rec["min_sep"], min_sep)
                    rec["max_impulse"] = max(rec["max_impulse"], max_imp)
    T_["contact_sub"] = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)


def contacts(touch_tol=0.001):
    """실제 충돌 = 간격 <= 1 mm 이거나 충격량 > 0. 그 외는 접촉 오프셋 안의 근접(near)."""
    c = T_.get("contacts", {})
    out = dict(car_touch={}, car_near={}, item_touch={})
    for k, r in c.items():
        touch = r["min_sep"] <= touch_tol or r["max_impulse"] > 1e-6
        if k[1].startswith("car:"):
            out["car_touch" if touch else "car_near"]["|".join(k)] = dict(n=r["n"], min_sep_mm=round(r["min_sep"] * 1000, 1), imp=round(r["max_impulse"], 4))
        elif k[1].startswith("lynx:"):
            if touch:
                out.setdefault("lynx_touch", {})["|".join(k)] = dict(n=r["n"], min_sep_mm=round(r["min_sep"] * 1000, 1), imp=round(r["max_impulse"], 4))
        elif touch:
            out["item_touch"]["|".join(k)] = r["n"]
    out.setdefault("lynx_touch", {})
    return out


def wheels_grounded(window=0.2):
    """바퀴별로 롤러가 최근 window 초 안에 바닥에 닿았는지 (v6: 바닥 접촉은 wheel_N_roller_* 링크)."""
    g = T_.get("ground_t", {})
    t = T_.get("sim_t", 0.0)
    return {w: (t - g.get(w, -9.0)) <= window for w in ("wheel_0", "wheel_1", "wheel_2")}


def item_pose(name):
    """평가용: 물품 실제 위치 (제어에는 쓰지 않음)."""
    from omni.physx import get_physx_interface
    return np.array(get_physx_interface().get_rigidbody_transformation(f"/World/Items/{name}")["position"])


def run_place_on_ground(item_prim, back_x=0.30):
    """들고 있는 물품을 차에서 물러나 길 위에 내려놓는다."""
    from omni.physx import get_physx_interface
    x, y, th = base_pose2d()
    steps = [
        ("back", lambda: base_goto(back_x, y, th)),
        ("down", lambda: move(**arm_targets(lift=0.03))),
        ("open", lambda: (kin_release(item_prim), set_gripper(0.0))),
        ("up", lambda: move(**arm_targets(lift=0.6))),
    ]
    return _run(steps, item_prim)


SG_PATH = "/World/SurfaceGripper/Gripper"


def _sg():
    from isaacsim.robot.surface_gripper import _surface_gripper
    if "sg_iface" not in T_:
        T_["sg_iface"] = _surface_gripper.acquire_surface_gripper_interface()
    return T_["sg_iface"]


KIN_LINK = ROOT + "/quick_connect_interface_link"


def kin_attach(item_prim):
    """잡힌 물품을 kinematic 으로 바꾸고 그리퍼에 고정해 함께 움직인다(손가락 조임은 멈춤).
    마찰로만 쥐면 베이스 이동 때 빠지고(여러 번 확인), 동적 물체를 위치로 끌면 떨림(확인)."""
    import omni.usd
    from pxr import Usd, UsdPhysics                    # [수정] Usd 추가 (PrimRange)  [원본] from pxr import UsdPhysics
    st = omni.usd.get_context().get_stage()
    path = f"/World/Items/{item_prim}"
    rel = np.linalg.inv(pose(KIN_LINK)) @ pose(path)
    T_["traj"] = None
    qn = q_named()
    # 손가락을 살짝 벌려 둔다: 조인 채 붙이면 손가락과 생수가 서로 밀어 팔이 막히고 로봇이 기움(확인)
    command(**{jn: min(GRIP_MAX, qn[jn] + 0.05) for jn in GRIP_J})
    UsdPhysics.RigidBodyAPI(st.GetPrimAtPath(path)).GetKinematicEnabledAttr().Set(True)
    # [수정] 붙잡는 동안 물품 <-> 로봇 자기 링크 충돌을 끈다 (차/바구니 충돌은 유지).
    #        kinematic 물품은 밀리지 않아, 팔을 접으면(ext=0) lift/mast/head 링크를 파고든 힘이 전부 로봇으로 가서
    #        폭주했다 (실행 2회차 t=184 s: 접촉 충격량 head 44 / lift 39 N·s, 리프트 1.2 m 로 튐, 로봇 8 m 날아가 뒤집힘).
    _fp = UsdPhysics.FilteredPairsAPI.Apply(st.GetPrimAtPath(path))
    _fp.CreateFilteredPairsRel().SetTargets([p.GetPath() for p in Usd.PrimRange(st.GetPrimAtPath(ROOT))
                                             if p.HasAPI(UsdPhysics.RigidBodyAPI)])
    # [원본] (없음 - 붙잡은 물품도 로봇 링크와 충돌)
    _carry_prim(path)                                  # 물리 콜백 밖에서 미리 초기화
    T_["kin"] = dict(item=path, link=KIN_LINK, rel=rel)
    T_["attached"] = item_prim


def kin_release(item_prim):
    import omni.usd
    from pxr import UsdPhysics
    st = omni.usd.get_context().get_stage()
    path = f"/World/Items/{item_prim}"
    T_["kin"] = None
    UsdPhysics.RigidBodyAPI(st.GetPrimAtPath(path)).GetKinematicEnabledAttr().Set(False)
    # [수정] 놓을 때 물품 <-> 로봇 충돌 필터를 되돌린다 (kin_attach 참고)
    _pr = st.GetPrimAtPath(path)
    if _pr.HasAPI(UsdPhysics.FilteredPairsAPI):
        UsdPhysics.FilteredPairsAPI(_pr).GetFilteredPairsRel().ClearTargets(True)
    # [원본] (없음)
    T_["attached"] = None


def check_grasp(item_prim):
    """손가락이 물품에 닿아 멈췄고 물품이 패드 근처인지 확인. 실패면 순서 중단. 손가락 조임은 유지."""
    B = pose(f"/World/Items/{item_prim}")
    pad, _ = pad_world()
    d_xy = float(np.linalg.norm(B[:2, 3] - pad[:2]))
    grip = q_named()["gripper_finger_left_joint"]
    T_["attach_check"] = dict(d_xy_mm=round(d_xy * 1000, 1), grip=round(grip, 4))
    if grip < 0.05 or d_xy > 0.05:   # 생수 지름 65 mm: 손가락 사이면 잡힘. 30 mm 기준은 닫을 때 밀려 0.2 mm 차로 실패(확인)
        T_["seq"]["abort"] = f"잡기 확인 실패: 패드-물품 {d_xy*1000:.0f} mm, 그리퍼 {grip:.3f} rad"
        set_gripper(0.0)
        move(vlin=0.1, **arm_targets(ext=0.0))      # 실패하면 팔부터 접는다(뻗은 채 두면 넘어짐 - 확인)


def attach(item_prim):
    """(보류) Surface Gripper 로 붙잡기 - 부착점이 생수를 찾지 못함(2회 확인). 원인 미해결."""
    import omni.usd
    st = omni.usd.get_context().get_stage()
    B = pose(f"/World/Items/{item_prim}")
    pad, _ = pad_world()
    d_xy = float(np.linalg.norm(B[:2, 3] - pad[:2]))
    grip = q_named()["gripper_finger_left_joint"]
    T_["attach_check"] = dict(d_xy_mm=round(d_xy * 1000, 1), grip=round(grip, 4))
    if grip < 0.05 or d_xy > 0.05:   # 생수 지름 65 mm: 손가락 사이면 잡힘. 30 mm 기준은 닫을 때 밀려 0.2 mm 차로 실패(확인)
        T_["seq"]["abort"] = f"잡기 확인 실패: 패드-물품 {d_xy*1000:.0f} mm, 그리퍼 {grip:.3f} rad"
        set_gripper(0.0)
        move(vlin=0.1, **arm_targets(ext=0.0))      # 실패하면 팔부터 접는다(뻗은 채 두면 넘어짐 - 확인)
        return
    T_["traj"] = None
    qn = q_named()
    command(**{jn: qn[jn] for jn in GRIP_J})      # 손가락은 지금 위치에 멈춤(조임 해제)
    _sg().close_gripper(SG_PATH)
    T_["attached"] = item_prim


def detach(item_prim):
    _sg().open_gripper(SG_PATH)
    T_["attached"] = None


def _old_attach(item_prim):
    """(사용 안 함) 직접 만든 고정 관절 방식 - 런타임 상대 위치가 반영되지 않아 폭주(확인)."""
    import omni.usd
    from pxr import UsdPhysics, Gf
    from scipy.spatial.transform import Rotation as _R
    st = omni.usd.get_context().get_stage()
    G = pose(GRASP)
    B = pose(f"/World/Items/{item_prim}")
    # 잡기 확인: 손가락이 물품에 닿아 멈췄고(완전히 닫히지 않음) 물품 축이 패드 근처일 때만 묶는다.
    # 확인 없이 묶으면 멀리 떨어진 물품에 팔이 묶여 관절이 꼬이고 로봇이 넘어짐(확인).
    pad, _ = pad_world()
    d_xy = float(np.linalg.norm(B[:2, 3] - pad[:2]))
    grip = q_named()["gripper_finger_left_joint"]
    T_["attach_check"] = dict(d_xy_mm=round(d_xy * 1000, 1), grip=round(grip, 4))
    if grip < 0.05 or d_xy > 0.05:   # 생수 지름 65 mm: 손가락 사이면 잡힘. 30 mm 기준은 닫을 때 밀려 0.2 mm 차로 실패(확인)
        T_["attached"] = None
        T_["attach_failed"] = True
        T_["seq"]["abort"] = f"잡기 확인 실패: 패드-물품 {d_xy*1000:.0f} mm, 그리퍼 {grip:.3f} rad"
        set_gripper(0.0)
        move(vlin=0.1, **arm_targets(ext=0.0))      # 실패하면 팔부터 접는다(뻗은 채 두면 넘어짐 - 확인)
        return
    rel = np.linalg.inv(G) @ B
    q = _R.from_matrix(rel[:3, :3]).as_quat()
    j = UsdPhysics.FixedJoint(st.GetPrimAtPath(f"/World/GraspJoints/{item_prim}"))
    j.GetLocalPos0Attr().Set(Gf.Vec3f(*rel[:3, 3].tolist()))
    j.GetLocalRot0Attr().Set(Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
    # 묶은 뒤에도 손가락이 계속 조이면 묶인 물체를 파고들어 계산이 터짐(확인) -> 손가락을 지금 위치에 멈춘다
    T_["traj"] = None
    qn = q_named()
    command(**{jn: qn[jn] for jn in GRIP_J})
    j.GetJointEnabledAttr().Set(True)
    T_["attached"] = item_prim


def _old_detach(item_prim):
    pass


def run_grasp(plan, item_prim):
    """잡기 순서: 리프트 -> 베이스 -> 접근 -> 중심 -> 닫기 -> 들기 -> 접기. 물리 스텝으로 진행."""
    from omni.physx import get_physx_interface
    steps = [
        ("lift", lambda: (move(**arm_targets(lift=plan["lift"], ext=0.0, yaw=0.0, pitch=0.0, roll=0.0)),
                          command(**{j: (plan.get("open_rad") or GRIP_MAX) for j in GRIP_J}))),
        ("base", lambda: base_goto(*plan["base"])),
        ("pre", lambda: move(**arm_targets(ext=plan["ext_pre"]))),
        ("reach", lambda: move(vlin=0.05, **arm_targets(ext=plan["ext"]))),
        ("close", lambda: move(vrot=0.3, **{j: 0.0 for j in GRIP_J})),   # 천천히 닫기, 멈추면 다음 단계
        ("attach", lambda: (check_grasp(item_prim), kin_attach(item_prim) if not T_["seq"].get("abort") else None)),  # 확인 후 운동학적 부착
        ("up", lambda: move(vlin=0.05, **arm_targets(lift=plan["lift"] + LIFT_UP))),
        ("retract", lambda: move(vlin=0.08, **arm_targets(ext=0.0))),
    ]
    return _run(steps, item_prim)


def _run(steps, item_prim):
    from omni.physx import get_physx_interface
    S_ = dict(i=-1, wait=0.0, log=[], z0=float(item_pose(item_prim)[2]))

    def started(name):
        if name in ("base", "back", "turn"):
            return T_.get("base_done")
        if name in ("lynx", "clear"):
            return T_["lynx_done_fn"]()
        if name == "open":
            return T_.get("traj_done") and S_["wait"] > 1.0
        if name == "settle":
            return S_["wait"] > 0.5
        if name == "attach":
            return S_["wait"] > 0.3
        if name == "close":                              # 천천히 닫다가 손가락이 멈추면(생수에 닿음) 끝
            return T_.get("traj_done") or (S_["wait"] > 0.6 and abs(q_named()["gripper_finger_left_joint"] - S_.setdefault("gq", [9.0])[-1]) < 1e-4) or S_["gq"].append(q_named()["gripper_finger_left_joint"])
        return T_.get("traj_done")

    def tick(dt):
        if S_["i"] >= len(steps) or S_.get("abort"):
            return
        Bm = pose(ROOT + "/base_link")
        S_["max_tilt"] = max(S_.get("max_tilt", 0.0), float(np.degrees(np.arccos(np.clip(Bm[2, 2], -1, 1)))))
        if S_["i"] >= 0:
            name = steps[S_["i"]][0]
            S_["wait"] += dt
            if not started(name) or S_["wait"] < 0.3:
                return
            p = item_pose(item_prim)
            Bm = pose(ROOT + "/base_link")
            S_["log"].append(dict(step=name, t=round(S_["wait"], 2), item=np.round(p, 4).tolist(),
                                  tilt_deg=round(float(np.degrees(np.arccos(np.clip(Bm[2, 2], -1, 1)))), 2),
                                  rise_mm=round((p[2] - S_["z0"]) * 1000, 1), grip=round(q_named()["gripper_finger_left_joint"], 4)))
        S_["i"] += 1
        S_["wait"] = 0.0
        if S_["i"] < len(steps):
            steps[S_["i"]][1]()
        else:
            S_["done"] = True
    T_["seq"] = S_
    T_["seq_sub"] = get_physx_interface().subscribe_physics_step_events(tick)
    return S_


EXT_PLACE = 0.35             # 바구니 위에서 팔 길이
PAD_Z_PLACE = 1.12           # 놓는 높이: 생수 바닥(그리퍼 -6 cm)이 바구니 테두리(0.951 m, 실측)보다 6 cm 위


def place_pose(back_x=0.0):
    """넣을 때 Stretch 베이스 자세와 그리퍼(바구니 중심이 와야 할) 위치."""
    _, y, _ = base_pose2d()
    yaw = -math.pi + 0.01                      # 시계 방향으로 돌아 -x 를 봄 (반시계는 열린 앞문 끝에 걸림)
    pad = (back_x + math.cos(yaw) * (PAD_X0 + EXT_PLACE) - math.sin(yaw) * PAD_Y,
           y + math.sin(yaw) * (PAD_X0 + EXT_PLACE) + math.cos(yaw) * PAD_Y)
    return (back_x, y, yaw), pad


LYNX_WAIT = (-1.6, -9.6)     # Lynx 대기 위치 (빈 차선)
PAD_Z_DROP = 0.93           # 놓는 높이: 팔 아랫면(그리퍼 +5 cm)이 테두리(0.951)보다 위, 생수 바닥은 테두리 14 cm 아래
CARRY_PAD_Z = 0.60           # 운반 높이(무게중심 낮춤). 팔은 항상 접은 상태로 이동(사용자 지시)


def run_handover(item_prim, lynx_goto, lynx_done, lynx_pose=None):
    """팔 접기 -> 물러남 -> 운반 높이 -> 회전 -> Lynx 도착 -> 올림 -> 바구니 중심 위로 뻗기 -> 멈춤
    -> 테두리에 안 닿는 높이까지 천천히 내림 -> 천천히 놓기 -> 올림 -> 접기."""
    base_place, pad = place_pose()
    x0, y0, _ = base_pose2d()
    bz = float(pose(ROOT + "/base_link")[2, 3])

    def ext_to_basket():
        # Lynx 가 알려 준 위치(바구니 중심 = Lynx 베이스 xy)까지 팔 방향 거리로 팔 길이를 정한다
        bx, by, byaw = base_pose2d()
        cx, cy = (lynx_pose()[:2] if lynx_pose else pad)
        along = (cx - bx) * math.cos(byaw) + (cy - by) * math.sin(byaw)
        e = float(np.clip(along - PAD_X0, 0.0, 0.5))
        T_["place_ext"] = dict(ext=round(e, 3), basket=(round(cx, 3), round(cy, 3)))
        return move(vlin=0.06, **arm_targets(ext=e))

    steps = [
        ("retract", lambda: move(vlin=0.08, **arm_targets(ext=0.0))),
        ("clear", lambda: lynx_goto(*LYNX_WAIT)),       # Lynx 는 회전 반경 밖 대기 위치로 비켜 있다가 부르면 온다
        ("back", lambda: base_goto(min(x0, 0.60), y0, 0.0, vmax=0.1, amax=0.2)),
        ("lower", lambda: move(vlin=0.08, **arm_targets(lift=CARRY_PAD_Z - bz - PAD_DZ))),
        ("turn", lambda: base_goto(*base_place, vmax=0.15, amax=0.2, wmax=0.3)),
        ("lynx", lambda: lynx_goto(pad[0], pad[1])),
        ("raise", lambda: move(vlin=0.08, **arm_targets(lift=PAD_Z_PLACE - bz - PAD_DZ))),
        ("extend", ext_to_basket),
        ("settle", lambda: None),
        ("open", lambda: (kin_release(item_prim), move(vrot=0.3, **{j: GRIP_MAX for j in GRIP_J}))),
        ("retract2", lambda: move(vlin=0.08, **arm_targets(ext=0.0))),
    ]
    T_["lynx_done_fn"] = lynx_done
    T_["handover_pad"] = pad
    return _run(steps, item_prim)
