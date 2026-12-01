"""물리로 쥐기 (kin_attach 없이) - 그리퍼 튜닝 결과 적용 [2026-11-30, 복사본 vehicle_inspection_physx_grip 전용]

근거: stretch4_checkpoint_sim/tools/gripper_bench_kit.py 시험 결과 (output/gripper_bench/RESULTS.md).
setup_auto.py 가 stretch.py 와 같은 전역 공간에 exec 한다 (T_, art, q_named, command, pose, ROOT, GRIP_J 를 씀).
에셋 파일은 고치지 않는다: 패드·충돌 끔·재질·비틀림은 실행 중 스테이지에서만 (재생 전에 setup_gripper_model 호출).

흐름: 벌림(패드 간격 = 지름 + 양쪽 여유) -> 작은 토크로 접촉 찾기 -> 스프링형 구동(낮은 강성, 접촉보다 δ 안쪽 목표) + 대칭 결합
      -> 휨(실제 각도 - 명령 목표)으로 잡힘 판정 -> 들 때 손가락이 더 닫히면 미끄러짐 판정.
"""
import math as _gm
import numpy as _gn

# ---------------- 튜닝값 (근거: [측정] 시험대 / [계산] / [가정] / [사용자]) ----------------
GRIP_PRM = dict(
    k_s=25.0,             # [측정] 스프링형 구동 강성 [N·m/rad] (USD 500 대신, 실행 중에만)
    c=1.0,                # [측정] 감쇠 [N·m·s/rad] (2.0·3.0 은 옆 4 N 버팀이 나빠짐)
    delta=0.10,           # [측정] 접촉 각도보다 안쪽 목표 [rad] -> 쥐는 토크 k_s·δ = 2.5 N·m
    tau_touch=0.3,        # [선정] 접촉 찾기 토크 [N·m] (시편이 밀리지 않을 만큼 작게)
    k_sym=50.0,           # [측정] 대칭 결합 [N·m/rad] (100 은 옆 2 N 에서 밀림)
    max_force=5.0,        # [측정 USD] 손가락 구동 상한. 조건 k_s·δ <= 0.5·max_force 만족
    open_margin=0.015,    # [지침] 벌림: 패드 면 간격 = 지름 + 양쪽 15 mm
    stall_dq=0.0005,      # [선정] 멈춤: 이 시간창 동안 양쪽 손가락 변화 < 0.0005 rad
    stall_win=0.1,        # [선정] 멈춤 판정 시간창 [s] (시뮬레이션 시간)
    stall_max=3.0,        # [선정] 멈춤 대기 상한 [s]
    touch_max=6.0,        # [측정 2026-11-30] 접촉 찾기 상한 [s]: 0.3 N·m 로 약 0.03 rad/s. base 벌림 0.356 -> 접촉 약 0.27 rad 까지
                          #   약 3 s 걸려 3 s 상한에 걸림 (받침대 시험 4번: 0.2994 에서 끊겨 잡았는데 "안 잡힘" 오판). 사용자 승인
    lift_out_min=0.07,    # [선정 2026-11-30] 잡은 뒤 팔 접기 전 최소 상승 [m] (3.5 cm 로 좌석·문턱에 걸림), retract_lift 위쪽 여유 안에서
    retract_v=0.05,       # [측정 시험대] 들고 팔 접는 전체 속도 [m/s] (gripper_bench_kit retract_v)
    empty_defl=0.02,      # [측정 2026-12-01 시험대] 휨이 이보다 작으면 손이 빔 (잡고 있음 0.062~0.102, 물품이 빠지면 0.05 s 에 0.025, 0.2 s 에 0.0003)
    open_ok=0.48,         # [선정] 놓은 뒤 손가락이 이 각도 이상 열리면 놓기 확인 (최대 0.5 rad)
    slip_eps=0.015,       # [측정 2026-11-30, 사용자 승인] 들기 이후 손가락이 이만큼 더 닫히면 미끄러짐. 0.005 는 차 안에서 캔이 자리 잡는
                          #   0.0105 rad 를 미끄러짐으로 오판. 시험대: 통과 73회 최대 0.0076, 실제 미끄러짐은 대부분 0.02 이상 -> 0.015 (헛경보 0/73)
    pad_r=0.015, pad_t=0.004, pad_protrude=0.002,   # [측정] 손끝 패드 원기둥 (흡착컵 크기)
    pad_face="x+",        # [측정] 패드 면 = 손끝 충돌체 안쪽 옆면 (66 mm 캔이 실제로 닿는 면)
    mu_pad=(1.5, 1.3),    # [측정] 패드 마찰 (1.2 는 들기 기울기 6.0° 실패)
    torsion_r=0.01,       # [지침 범위] 패드·물품 비틀림 마찰 반경 [m]
    finger_body_coll=False,   # [측정+사용자] 손가락 본체(판스프링 근사 덩어리) 충돌 끔
    mu_item_default=(0.5, 0.4),   # [가정] 재질 없는 물품(썬연료)에 줄 마찰
)


# ---------------- 재생 전: 그리퍼 모델 (실행 중 스테이지만) ----------------
def setup_gripper_model(stage, root, items_root="/World/Items", P=None):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
    P = P or GRIP_PRM
    out = dict(pads={}, body_off=[], items=[])
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], useExtentsHint=False)

    def find(name):
        for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if p.GetName() == name:
                return p
    mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/GripPad")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(float(P["mu_pad"][0])); pm.CreateDynamicFrictionAttr().Set(float(P["mu_pad"][1]))
    pm.CreateRestitutionAttr().Set(0.0)
    ax = "xyz".index(P["pad_face"][0]); sg = 1.0 if P["pad_face"][1] == "+" else -1.0
    T_["pad_local"] = {}
    for sd in ("left", "right"):
        lp = find("gripper_fingertip_%s_link" % sd)
        col = [c for c in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()) if c.HasAPI(UsdPhysics.CollisionAPI)][0]
        rng = bc.ComputeRelativeBound(col, lp).ComputeAlignedRange()
        mn, mx = _gn.array(rng.GetMin()), _gn.array(rng.GetMax())
        face = (mn + mx) / 2
        face[ax] = mx[ax] if sg > 0 else mn[ax]
        n = _gn.zeros(3); n[ax] = sg
        pos = face + n * (P["pad_protrude"] - P["pad_t"] / 2)
        g = UsdGeom.Cylinder.Define(stage, str(lp.GetPath()) + "/grip_pad")
        g.CreateRadiusAttr(float(P["pad_r"])); g.CreateHeightAttr(float(P["pad_t"])); g.CreateAxisAttr("XYZ"[ax])
        UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        UsdGeom.Imageable(g).CreatePurposeAttr().Set("guide")
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        api = PhysxSchema.PhysxCollisionAPI.Apply(g.GetPrim())
        api.CreateTorsionalPatchRadiusAttr().Set(float(P["torsion_r"])); api.CreateMinTorsionalPatchRadiusAttr().Set(float(P["torsion_r"]))
        T_["pad_local"][sd] = pos
        out["pads"][sd] = _gn.round(pos * 1000, 1).tolist()
    if not P["finger_body_coll"]:
        for sd in ("left", "right"):
            p = find("gripper_finger_%s_link" % sd)
            for c in list(Usd.PrimRange(p)):
                if c.IsInstance():
                    c.SetInstanceable(False)
            for c in Usd.PrimRange(p):
                if c.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
                    out["body_off"].append("/".join(str(c.GetPath()).split("/")[-3:]))
    imat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/GripItemDefault")
    ipm = UsdPhysics.MaterialAPI.Apply(imat.GetPrim())
    ipm.CreateStaticFrictionAttr().Set(float(P["mu_item_default"][0])); ipm.CreateDynamicFrictionAttr().Set(float(P["mu_item_default"][1]))
    ipm.CreateRestitutionAttr().Set(0.0)
    ir = stage.GetPrimAtPath(items_root)
    if ir:
        for it in ir.GetChildren():
            for c in Usd.PrimRange(it):
                if not c.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                api = PhysxSchema.PhysxCollisionAPI.Apply(c)
                api.CreateTorsionalPatchRadiusAttr().Set(float(P["torsion_r"])); api.CreateMinTorsionalPatchRadiusAttr().Set(float(P["torsion_r"]))
                if not UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")[0]:   # 재질 없는 충돌체만 (썬연료)
                    UsdShade.MaterialBindingAPI.Apply(c).Bind(imat, UsdShade.Tokens.strongerThanDescendants, "physics")
                    out["items"].append(str(c.GetPath()))
    return out


# ---------------- 재생 중: 손가락 제어 (stretch._on_step 이 물리 스텝마다 _grip_step 호출) ----------------
def _grip_idx():
    a = art()
    return a, _gn.array([a.dof_names.index(j) for j in GRIP_J])


def _grip_step(dt):
    g = T_.get("grip")
    if not g:
        return
    a, idx = _grip_idx()
    q = a.get_joint_positions(joint_indices=idx)
    e = float(q[1] - q[0])
    k = GRIP_PRM["k_sym"]
    if g["kind"] == "torque":                                   # 접촉 찾기: 일정 토크 + 대칭 결합
        tau = -abs(g["tau"])
        a.set_joint_efforts(_gn.array([tau + k * e, tau - k * e]), joint_indices=idx)
    elif g["kind"] == "spring":                                 # 스프링형: 낮은 강성 위치 목표 + 대칭 결합 토크
        command(**{j: g["target"] for j in GRIP_J})
        a.set_joint_efforts(_gn.array([k * e, -k * e]), joint_indices=idx)
        _hand_watch()                                           # [2026-12-01] 잡고 있는 동안 손 상태 감시


def hand_state(q_hold=None):
    """[2026-12-01] 손가락 신호만으로 손 상태. 반환 dict(state, defl, q).
    state: held(잡고 있음) | slipping(잡은 뒤 더 닫히는 중) | empty(스프링 목표까지 닫힘 = 손이 빔) | open(제어 끔, 열림) | free(제어 끔, 덜 열림)"""
    q = grip_q()
    qm = float(_gn.mean(q))
    g = T_.get("grip") or {}
    if g.get("kind") != "spring":
        return dict(state="open" if qm >= GRIP_PRM["open_ok"] else "free", defl=None, q=_gn.round(q, 4).tolist())
    defl = qm - float(g["target"])
    if defl < GRIP_PRM["empty_defl"]:
        st = "empty"
    elif q_hold is not None and qm < float(_gn.mean(q_hold)) - GRIP_PRM["slip_eps"]:
        st = "slipping"
    else:
        st = "held"
    return dict(state=st, defl=round(defl, 4), q=_gn.round(q, 4).tolist())


def _hand_watch():
    """[2026-12-01] 물리 스텝마다: 물품을 잡고 있는 동안(AUTO["held"]) 손이 비면 그 순간(단계, 위치)을 기록. 동작은 바꾸지 않음."""
    H = AUTO.get("held")
    if not H or H.get("lost"):
        return
    s = hand_state(H.get("q_hold"))
    if s["state"] == "empty":
        x, y, th = base_pose2d()
        H["lost"] = dict(t=round(AUTO["t"], 2), phase=AUTO.get("state"), pad=_gn.round(pad_world()[0], 3).tolist(),
                         base=[round(x, 3), round(y, 3)], defl=s["defl"])
        log("손 상태: 물품 놓침", **H["lost"])


def grip_set(kind, **kw):
    """kind: torque(tau) | spring(target). 남은 손가락 궤적을 끊고 게인을 바꾼다."""
    a, idx = _grip_idx()
    if "grip_gains0" not in T_:
        kp, kd = a._articulation_view.get_gains(joint_indices=idx)
        T_["grip_gains0"] = (_gn.array(kp), _gn.array(kd))
    T_["traj"] = None
    kp0, kd0 = T_["grip_gains0"]
    if kind == "torque":
        a._articulation_view.set_gains(kps=_gn.zeros_like(kp0), kds=kd0, joint_indices=idx)
    else:
        a._articulation_view.set_gains(kps=_gn.full_like(kp0, GRIP_PRM["k_s"]), kds=_gn.full_like(kd0, GRIP_PRM["c"]), joint_indices=idx)
    T_["grip"] = dict(kind=kind, **kw)


def grip_off():
    """손가락 제어를 끄고 원래 게인으로 (지금 각도에서 멈춤). 열기·놓기 전에 반드시 호출."""
    if not T_.get("grip") and "grip_gains0" not in T_:
        return
    a, idx = _grip_idx()
    T_["grip"] = None
    T_["traj"] = None
    q = a.get_joint_positions(joint_indices=idx)
    a.set_joint_efforts(_gn.zeros(2), joint_indices=idx)
    command(**{j: float(v) for j, v in zip(GRIP_J, q)})
    if "grip_gains0" in T_:
        kp0, kd0 = T_["grip_gains0"]
        a._articulation_view.set_gains(kps=kp0, kds=kd0, joint_indices=idx)


def grip_q():
    return _gn.array([q_named()[j] for j in GRIP_J])


async def grip_wait_still(tmax=None):
    """시뮬레이션 시간 기준 멈춤 (양쪽 손가락). 반환: 걸린 시간 [s] 또는 None(상한)."""
    P = GRIP_PRM
    tmax = P["stall_max"] if tmax is None else tmax
    t0, last = AUTO.get("t", 0.0), grip_q()
    while AUTO.get("t", 0.0) - t0 < tmax:
        await sim_sleep(P["stall_win"])
        q = grip_q()
        if float(_gn.max(_gn.abs(q - last))) < P["stall_dq"]:
            return round(AUTO.get("t", 0.0) - t0, 2)
        last = q
    return None


async def grip_close_physical():
    """접촉 찾기(작은 토크) -> 스프링형(접촉 - δ). 반환 dict(q_contact, q, target, defl, held)."""
    P = GRIP_PRM
    grip_set("torque", tau=P["tau_touch"])
    t_touch = await grip_wait_still(P["touch_max"])
    qc = float(_gn.mean(grip_q()))
    tgt = max(0.0, qc - P["delta"])
    grip_set("spring", target=tgt)
    t_sp = await grip_wait_still()
    await sim_sleep(0.5)
    q = grip_q()
    defl = float(_gn.mean(q)) - tgt
    held = bool(defl >= 0.5 * P["delta"] and float(_gn.mean(q)) > 0.05)       # [S5] 잡힘 판정 (116/116)
    return dict(q_contact=round(qc, 4), q=_gn.round(q, 4).tolist(), target=round(tgt, 4), defl=round(defl, 4),
                held=held, touch_s=t_touch, settle_s=t_sp, touch_timeout=t_touch is None)


def grip_slipped(q_ref):
    """[S5] 들기 이후 손가락이 q_ref 보다 slip_eps 넘게 더 닫혔으면 True (미끄러지는 중)."""
    return float(_gn.mean(grip_q())) < float(_gn.mean(q_ref)) - GRIP_PRM["slip_eps"]


def pad_gap_now():
    """두 패드 면 사이 간격 [m] (지금 손가락 각도)."""
    c = [pose(ROOT + "/gripper_fingertip_%s_link" % sd)[:3, :3] @ T_["pad_local"][sd] + pose(ROOT + "/gripper_fingertip_%s_link" % sd)[:3, 3]
         for sd in ("left", "right")]
    return float(_gn.linalg.norm(c[0] - c[1])) - GRIP_PRM["pad_t"]


def open_for(dia):
    """벌림 각도: 패드 면 간격 >= 지름 + 양쪽 open_margin (calibrate_gripper 가 잰 표에서 보간)."""
    tab = AUTO.get("pad_gap_tab")
    need = float(dia) + 2 * GRIP_PRM["open_margin"]
    if not tab:
        return GRIP_MAX
    # [버그 수정] 0.15 rad 아래는 두 패드가 엇갈려 간격이 들쭉날쭉 (측정: 0.10 rad 에서 -1.8 mm) -> 0.15 rad 이상만 씀
    tab = [t for t in tab if t[0] >= 0.15 - 1e-9]
    qs, gs = _gn.array([t[0] for t in tab]), _gn.array([t[1] for t in tab])
    o = _gn.argsort(gs)
    return float(min(GRIP_MAX, _gn.interp(need, gs[o], qs[o])))
