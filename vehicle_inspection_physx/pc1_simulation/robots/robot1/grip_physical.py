"""물리로 쥐기 (kin_attach 없이) - 그리퍼 튜닝 결과 적용 [2026-11-30, 복사본 vehicle_inspection_physx_grip_official 전용]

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
    delta=0.24,           # [사용자 결정 2026-12-01] 쥐는 토크 k_s·δ = 6.0 N·m. 서보 FeeTech SM80BL 정지 토크(약 80 kg·cm = 7.8 N·m, 판매처 사양) 이내,
                          #   정격(약 20 kg·cm = 2.0 N·m)의 3배 -> 실물에서 오래 쥐면 발열 확인 필요. 손끝/서보 토크 비율 미공개 (1:1 가정).
                          #   근거 시험 (시험대 썬연료, 높이 60%, 깊이 -11 mm): 6.0 N·m 5/5 놓침 없음, 기울기 3.7~5.4° / 4.5 N·m 기울기 5~26°, 미끄러짐 2회.
                          #   차 안 미션 4.5 N·m: 썬연료 1/6. [이전] 0.18 (4.5 N·m), 0.0784 (1.96 N·m, 정격), 0.10 (2.5 N·m)
    tau_touch=0.3,        # [선정] 접촉 찾기 토크 [N·m] (시편이 밀리지 않을 만큼 작게)
    k_sym=50.0,           # [측정] 대칭 결합 [N·m/rad] (100 은 옆 2 N 에서 밀림)
    max_force=10.0,       # [2026-12-01] 손가락 구동 상한 [N·m]: USD 값 5 면 6 N·m 를 명령해도 5 에서 잘림 -> 실행 중 장면에서만 10 으로 (URDF effort 20 이내).
                          #   setup_gripper_model 이 관절 drive maxForce 에 넣음 (에셋 파일은 그대로). [이전] 5.0 (USD 값, 설정 안 함)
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
    slip_keep_frac=0.6,   # [2026-12-01] 미끄러짐은 휨이 쥘 때의 이 비율 아래로 줄었을 때만 (힘이 남아 있으면 자리 잡음)
    slip_eps=0.015,       # [측정 2026-11-30, 사용자 승인] 들기 이후 손가락이 이만큼 더 닫히면 미끄러짐. 0.005 는 차 안에서 캔이 자리 잡는
                          #   0.0105 rad 를 미끄러짐으로 오판. 시험대: 통과 73회 최대 0.0076, 실제 미끄러짐은 대부분 0.02 이상 -> 0.015 (헛경보 0/73)
    pad_r=0.006, pad_t=0.004, pad_protrude=0.002,   # [변형 tip 2026-12-01] 손끝 끝단 작은 패드 (원래 r 0.015, 손끝 면 가운데)
    pad_mode="official",  # [official 2026-12-01] 추가 패드 없음: 공식 손끝(흡착컵)·손가락 충돌체 그대로 접촉. 형상은 공식 메시, 근사 방식만 볼록 분해
    coll_approx="convexDecomposition",   # [official] 공식 충돌 메시의 근사 방식 (USD 기본 볼록 껍질은 휜 손가락 안쪽을 채움)
    pad_at_tip=True,      # [변형 tip] 패드 아래 가장자리를 손끝 충돌체 끝단에 맞춤 (원래 False: 손끝 면 가운데, 끝단보다 약 21 mm 안쪽)
    pad_face_r=0.015,     # [변형 tip 시험 3] 원래 큰 패드(손끝 면 가운데, r 15 mm)도 함께 단다 (옆에서 잡을 때 위치 오차 여유). 0 이면 안 담
    pad_face="x+",        # [측정] 패드 면 = 손끝 충돌체 안쪽 옆면 (66 mm 캔이 실제로 닿는 면)
    mu_pad=(0.85, 0.6),   # [근거 2026-12-01] 손끝 = 고무 흡착컵 (Hello Robot 문서). 공식 마찰계수 없음 -> 고무 일반 자료:
                          #   부드러운 고무-콘크리트 정지 0.85 (UF), 고무-콘크리트 운동 0.6~0.85 (Misumi) 의 아래쪽. 고무-금속 자료는 못 찾음.
                          #   결합 방식 max (pad_combine): 손끝 접촉에서는 이 값이 그대로 쓰임. [이전] (1.5, 1.3) + 평균 결합 = 실제 1.0/0.85
    torsion_r=0.0,        # [근거 2026-12-01] 공식 값 없음 -> PhysX 기본 (비틀림 마찰 끔). [이전] 0.01 (가정)
    pad_combine="max",    # [근거] PhysX 마찰 결합 기본은 average. 손끝 재질값이 그대로 쓰이도록 max (PxCombineMode: max 가 우선)
    finger_body_coll=True,     # [official] 손가락 몸통 충돌 켬 (공식 그대로)  [복사본] False   # [측정+사용자] 손가락 본체(판스프링 근사 덩어리) 충돌 끔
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
    # [2026-12-01] 손가락 구동 상한 (실행 중 장면만): 쥐는 토크 k_s·δ 가 USD maxForce 에서 잘리지 않게
    out["finger_max_force"] = []
    for jn in ("gripper_finger_left_joint", "gripper_finger_right_joint"):
        jp = find(jn)
        if jp is None:
            continue
        for kind in ("angular", "linear"):
            d = UsdPhysics.DriveAPI.Get(jp, kind)
            if d and d.GetMaxForceAttr().Get() is not None:
                old = d.GetMaxForceAttr().Get()
                d.GetMaxForceAttr().Set(float(P["max_force"]))
                out["finger_max_force"].append((jn, round(float(old), 2), float(P["max_force"])))
    mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/GripPad")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(float(P["mu_pad"][0])); pm.CreateDynamicFrictionAttr().Set(float(P["mu_pad"][1]))
    pm.CreateRestitutionAttr().Set(0.0)
    if P.get("pad_combine"):
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set(P["pad_combine"])
    ax = "xyz".index(P["pad_face"][0]); sg = 1.0 if P["pad_face"][1] == "+" else -1.0
    T_["pad_local"] = {}
    T_.pop("pad_face_local", None)
    official = P.get("pad_mode") == "official"
    if official:                                                     # 공식 충돌체: 인스턴스 풀고 근사 방식·재질만 지정 (형상 그대로)
        for nm in ["gripper_fingertip_%s_link" % sd for sd in ("left", "right")] + ["gripper_finger_%s_link" % sd for sd in ("left", "right")]:
            lp_ = find(nm)
            for c in list(Usd.PrimRange(lp_)):
                if c.IsInstance():
                    c.SetInstanceable(False)
            for c in Usd.PrimRange(lp_):
                if c.IsA(UsdGeom.Mesh) and (c.HasAPI(UsdPhysics.CollisionAPI) or c.GetParent().HasAPI(UsdPhysics.CollisionAPI)):
                    UsdPhysics.CollisionAPI.Apply(c)
                    UsdPhysics.MeshCollisionAPI.Apply(c).CreateApproximationAttr(P["coll_approx"])
                    if P["coll_approx"] == "convexDecomposition":
                        cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(c)
                        cd.CreateMaxConvexHullsAttr(32); cd.CreateHullVertexLimitAttr(64); cd.CreateErrorPercentageAttr(2.0)
                    out.setdefault("approx", []).append("/".join(str(c.GetPath()).split("/")[-3:]))
                if c.HasAPI(UsdPhysics.CollisionAPI) and "fingertip" in nm:   # 손끝(고무 흡착컵): 마찰 재질 [가정값] + 비틀림 마찰
                    UsdShade.MaterialBindingAPI.Apply(c).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
                    api = PhysxSchema.PhysxCollisionAPI.Apply(c)
                    api.CreateTorsionalPatchRadiusAttr().Set(float(P["torsion_r"])); api.CreateMinTorsionalPatchRadiusAttr().Set(float(P["torsion_r"]))
    for sd in ("left", "right"):
        lp = find("gripper_fingertip_%s_link" % sd)
        col = [c for c in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()) if c.HasAPI(UsdPhysics.CollisionAPI)][0]
        rng = bc.ComputeRelativeBound(col, lp).ComputeAlignedRange()
        mn, mx = _gn.array(rng.GetMin()), _gn.array(rng.GetMax())
        face = (mn + mx) / 2
        face[ax] = mx[ax] if sg > 0 else mn[ax]
        n = _gn.zeros(3); n[ax] = sg
        if official:                                                 # 기준점만 계산 (충돌체 추가 없음): 흡착컵 중심, 컵 앞면
            Xf = _gn.array(UsdGeom.Xformable(lp).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            Xg = _gn.array(UsdGeom.Xformable(find("grasp_center_link")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            app = Xf[:3, :3].T @ (Xg[:3, :3] @ _gn.array([1.0, 0, 0])); app[ax] = 0.0
            k = int(_gn.argmax(_gn.abs(app))); sk = 1.0 if app[k] > 0 else -1.0
            third = [i for i in range(3) if i not in (ax, k)][0]
            r_cup = float(mx[third] - mn[third]) / 2                 # 컵 반지름 = 컵 폭의 절반 (공식 메시 실측, 약 17.9 mm)
            pos = face.copy(); pos[k] = (mx[k] if sk > 0 else mn[k]) - sk * r_cup
            P["pad_r"] = r_cup; P["pad_t"] = 0.0; P["pad_face_r"] = 0.0
            T_["pad_local"][sd] = pos
            out["pads"][sd] = _gn.round(pos * 1000, 1).tolist(); out["cup_r_mm"] = round(r_cup * 1000, 1)
            continue
        pos = face + n * (P["pad_protrude"] - P["pad_t"] / 2)
        pos_face = pos.copy()
        if P.get("pad_at_tip"):                                  # [변형 tip] 손끝 면 안에서 '끝단 쪽' 축을 찾아 패드를 끝단으로
            Xf = _gn.array(UsdGeom.Xformable(lp).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            Xg = _gn.array(UsdGeom.Xformable(find("grasp_center_link")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            app = Xf[:3, :3].T @ (Xg[:3, :3] @ _gn.array([1.0, 0, 0]))   # 접근(손가락 끝) 방향, 손끝 링크 좌표
            app[ax] = 0.0
            k = int(_gn.argmax(_gn.abs(app))); sk = 1.0 if app[k] > 0 else -1.0
            tip = mx[k] if sk > 0 else mn[k]
            pos[k] = tip - sk * P["pad_r"]
            out.setdefault("tip_axis", {})[sd] = ("xyz"[k], sk)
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
        if P.get("pad_at_tip") and P.get("pad_face_r", 0) > 0:   # [변형 tip 시험 3] 원래 위치의 큰 패드 추가
            gf = UsdGeom.Cylinder.Define(stage, str(lp.GetPath()) + "/grip_pad_face")
            gf.CreateRadiusAttr(float(P["pad_face_r"])); gf.CreateHeightAttr(float(P["pad_t"])); gf.CreateAxisAttr("XYZ"[ax])
            UsdGeom.Xformable(gf).AddTranslateOp().Set(Gf.Vec3d(*map(float, pos_face)))
            UsdGeom.Imageable(gf).CreatePurposeAttr().Set("guide")
            UsdPhysics.CollisionAPI.Apply(gf.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(gf.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
            apf = PhysxSchema.PhysxCollisionAPI.Apply(gf.GetPrim())
            apf.CreateTorsionalPatchRadiusAttr().Set(float(P["torsion_r"])); apf.CreateMinTorsionalPatchRadiusAttr().Set(float(P["torsion_r"]))
            out.setdefault("pads_face", {})[sd] = _gn.round(pos_face * 1000, 1).tolist()
            T_.setdefault("pad_face_local", {})[sd] = pos_face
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
    defl = qm - max(float(g["target"]), T_.get("q_meet", 0.0))     # [변형 tip] 패드가 서로 닿는 각도 기준
    if defl < GRIP_PRM["empty_defl"]:
        st = "empty"
    elif q_hold is not None and qm < float(_gn.mean(q_hold)) - GRIP_PRM["slip_eps"] \
            and defl < GRIP_PRM.get("slip_keep_frac", 0.6) * (float(_gn.mean(q_hold)) - max(float(g["target"]), T_.get("q_meet", 0.0))):
        # [2026-12-01 수정] 더 닫혀도 휨(쥐는 힘)이 쥘 때의 60% 넘게 남아 있으면 다시 자리 잡은 것 (6 N·m 차 안 미션:
        #   0.032 rad 더 닫혔지만 휨 0.223 -> 0.192 로 꽉 쥔 채였는데 '미끄러짐' 으로 손을 열어 떨어뜨림)
        #   [이전] 손가락이 slip_eps 넘게 더 닫히면 바로 slipping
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
        log("손 상태: 물품 놓침", **{("lost_t" if k == "t" else k): v for k, v in H["lost"].items()})   # [2026-12-03] log 의 t 와 겹쳐 TypeError
        # [원본] log("손 상태: 물품 놓침", **H["lost"])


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
    # [변형 tip, 버그 수정] 얇은 물체: 목표가 0 으로 잘리면 휨 = 손가락 각도 자체가 되어 빈손도 '잡힘'.
    #   기준을 '두 패드가 서로 닿는 각도'(q_meet, calibrate_gripper 표) 위로: 유효 휨 = q - max(목표, q_meet), 유효 δ = 접촉 - max(목표, q_meet)
    #   [원본] defl = mean(q) - tgt; held = defl >= 0.5 δ and mean(q) > 0.05
    base = max(tgt, T_.get("q_meet", 0.0))
    defl = float(_gn.mean(q)) - base
    d_eff = qc - base
    held = bool(d_eff > 0.02 and defl >= 0.5 * min(P["delta"], d_eff))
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


async def calibrate_q_meet():
    """[변형 tip] 두 패드가 서로 닿는 손가락 각도: calibrate_gripper 의 패드 간격 표(위치 명령으로 잰 값)에서 간격 0 이 되는 각도.
    (접촉 찾기 토크로 닫아 재면 손가락이 느려 시간 제한 각도가 기록됨 - 2026-12-01 0.319 오측정)"""
    tab = sorted(AUTO.get("pad_gap_tab") or [], key=lambda t: -t[0])          # 열린 쪽부터
    q_meet = 0.0
    for (qa, ga), (qb, gb) in zip(tab[:-1], tab[1:]):
        if ga > 0 >= gb:
            q_meet = qb + (qa - qb) * (0 - gb) / max(ga - gb, 1e-9)
            break
    else:
        # [official 2026-12-01 버그 수정] 공식 흡착컵은 서로 맞닿지 않아 간격이 0 이 되지 않음 (최소 약 9 mm).
        #   간격 0 각도가 없으면 '간격이 가장 작아지는 각도'를 쓴다 (그보다 더 닫히면 손가락이 엇갈려 다시 벌어짐).
        #   [이전] 0.0 으로 남아 얇은 물체 판정 보정이 꺼짐 -> 손잡이를 놓쳐도 '잡힘'
        if tab:
            q_meet = min(tab, key=lambda t: t[1])[0]
    T_["q_meet"] = round(float(q_meet), 4)
    log("q_meet calibrated", q_meet=T_["q_meet"], pad_r=GRIP_PRM["pad_r"])
    return T_["q_meet"]
