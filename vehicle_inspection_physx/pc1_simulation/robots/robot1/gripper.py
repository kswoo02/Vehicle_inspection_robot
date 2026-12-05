"""Stretch 4 그리퍼: 물리로 쥐기 (물품을 붙이지 않고 마찰·손가락 힘으로만).

setup_auto.py 가 stretch.py 와 같은 전역 공간에 exec 하고, 재생 전에 GRIPPER.setup(...) 을 부른다.
쓰는 전역: T_, art, command, move, q_named, pose, ROOT, GRASP, AUTO, log, sim_sleep, sim_wait, base_pose2d, pad_world,
           GRASP_RULE (item_measure.py), GRIP_HALF_W (auto_core.py).
흐름: setup (장면) -> calibrate (표) -> open_for / open (벌림) -> close (접촉 찾기 토크 -> 스프링 목표 -> 휨으로 잡힘 판정)
      -> step (물리 스텝마다 토크·스프링·대칭 결합, 손 감시) -> state / lost_reason (손 상태) -> open (놓기).
튜닝 근거와 이전 값: docs/CHANGES_grip.md, /home/rokey/robot/docs/gripper_modularization_plan_20261203.md
"""
import numpy as _gn

GRIP_J = ["gripper_finger_left_joint", "gripper_finger_right_joint"]
GRIP_MAX = 0.5                # 관절 0.5 rad = 열림 (안쪽 간격 142 mm), 0 = 닫힘
SIDES = ("left", "right")

GRIP_PRM = dict(
    k_s=25.0,                 # [측정] 스프링형 구동 강성 [N·m/rad] (USD 500 대신, 실행 중에만)
    c=1.0,                    # [측정] 감쇠 [N·m·s/rad] (2.0·3.0 은 옆 4 N 버팀이 나빠짐)
    delta=0.22,               # [사용자 2026-12-03] 쥐는 토크 k_s·δ = 5.5 N·m. [이전 12-01] 0.24 (6.0 N·m) (아래 max_force 설명 참고)
    tau_touch=0.3,            # [선정] 접촉 찾기 토크 [N·m] (물품이 밀리지 않을 만큼 작게)
    k_sym=50.0,               # [측정] 대칭 결합 [N·m/rad] (100 은 옆 2 N 에서 밀림)
    max_force=7.0,            # [사용자 2026-12-03] 손가락 구동 상한 [N·m] (USD 5 는 6 N·m 를 자름). [이전] 10.0
                              #   실물은 가운데 서보가 스프링강 손가락을 감아쥐고 끝의 고무 흡착 패드로 들어 올린다.
                              #   URDF 는 이를 단순한 두 손가락 + 단단한 표면으로 표현해서 실물보다 큰 토크가 필요하다.
                              #   실물은 더 작은 토크로도 들 수 있지만 URDF 의 기술적 한계 때문에 이 값을 쓴다.
                              #   (계산: 썬연료 0.32 kg, 마찰 0.85, 안전계수 2 -> 필요 토크 약 0.7 N·m)
    open_margin=0.015,        # [지침] 벌림: 컵 면 간격 = 지름 + 양쪽 15 mm
    stall_dq=0.0005,          # [선정] 멈춤: 시간창 동안 양쪽 손가락 변화 < 이 값 [rad]
    stall_win=0.1,            # [선정] 멈춤 판정 시간창 [s] (시뮬레이션 시간)
    stall_max=3.0,            # [선정] 멈춤 대기 상한 [s]
    touch_max=6.0,            # [측정] 접촉 찾기 상한 [s] (0.3 N·m 로 약 0.03 rad/s, 3 s 는 닫히는 중에 끊김)
    empty_defl=0.02,          # [측정] 휨이 이보다 작으면 손이 빔 (잡고 있음 0.062~0.102)
    hold_mass=0.32,           # [에셋] 잡힘 판정에 쓰는 물품 질량 [kg] (SunFuel(1).usdz MassAPI). 다른 물품을 잡으면 그 값으로
    hold_sf=2.0,              # [근거] 쥐는 힘 안전계수 (그리퍼 쥐는 힘 계산 2 mu N >= m g S, Robotiq payload vs grip force)
    open_ok=0.48,             # [선정] 놓은 뒤 이 각도 이상 열리면 놓기 확인
    slip_eps=0.015,           # [측정, 사용자 승인] 들기 뒤 손가락이 이만큼 더 닫히면 미끄러짐 후보 (시험대 통과 최대 0.0076)
    slip_keep_frac=0.6,       # [측정] 단, 휨이 쥘 때의 이 비율 아래로 줄었을 때만 미끄러짐 (힘이 남아 있으면 자리 잡은 것)
    mu=(2.0, 2.0),            # [사용자 2026-12-04 "올리자"] (정지, 운동) 마찰 2.0 / 2.0: Hello Robot 공식 stretch_mujoco 저장소와 DeepMind MuJoCo Menagerie 의
                              #   Stretch 3 손끝 고무 friction="2 0.02 0.1" (models/stretch.xml, hello_robot_stretch_3/stretch.xml). MuJoCo 는 정지/운동 구분이 없어 둘 다 2.0.
                              #   공식 측정값은 아니고 객관적 지표로 씀 (사용자). MuJoCo 는 priority 로 고무 값이 그대로 쓰임 = 우리 tip_combine "max" 와 같은 효과.
                              #   [영향] hold_defl(잡힘 판정 최소 휨)이 이 값에 반비례 -> 약 절반. 쥐는 토크(5.5 N·m)는 그대로.
                              # [이전] mu=(1.0, 1.0)  [official 2026-12-03 사용자] (정지, 운동) 마찰: NVIDIA Isaac Sim 매니퓰레이터 튜토리얼의 그리퍼 마찰 1.0 / 1.0.
                              #   우리 URDF 손가락(단단한 두 손가락)과 물품 재질 쌍에 맞는 측정값이 없어 공식 예제 값을 씀. 손가락 몸통도 같은 값
                              #   (시험 2026-12-03: 썬연료를 잡을 때 몸통 충격량 0 -> 몸통 값은 결과에 영향 없음)
                              #   [이전] (0.85, 0.6): 고무-마른 콘크리트 기준이라 고무-금속(지금 표현)에 맞지 않음 (Engineering ToolBox)
    tip_combine="max",        # [근거] 손끝 마찰 결합: 손끝 값이 그대로 쓰이게 max (PhysX 기본 average). 손가락 몸통은 기본
    torsion_r=0.018,          # [사용자 승인 2026-12-03] 비틀림 접촉 반경 [m] = 흡착컵 반지름 (공식 메시 약 17.9 mm). [이전] 0.0 (PhysX 기본, 비틀림 마찰 끔)
                              #   PhysX PxShape 문서: torsionalPatchRadius 0 이면 비틀림 마찰 없음, >0 이면 접촉면 눌림으로 생기는 회전 마찰을 근사.
                              #   minTorsionalPatchRadius >0 이면 눌림 깊이와 무관하게 적용. 실물은 고무 컵이 면으로 닿아 회전을 막는데 단단한 손끝은 점 접촉.
                              #   12-03 시험대 기록: 가운데에서 16 mm 벗어나 쥔 누운 캔이 들자마자 손 안에서 30~49° 돌고 손목 되돌릴 때 빠짐 (쥐는 토크 5.5 N·m 에서도)
    coll_approx="convexDecomposition",   # [official] 공식 손가락 메시 근사 (볼록 껍질은 휜 손가락 안쪽을 채움)
    pad_face="x+",            # [측정] 손끝 충돌체 안쪽 옆면 (캔이 닿는 면)
    mu_item_default=(0.5, 0.4),   # [가정] 재질 없는 물품(썬연료)에 줄 마찰
)


def _material(stage, path, mu, combine=None):
    from pxr import PhysxSchema, UsdPhysics, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(float(mu[0])); pm.CreateDynamicFrictionAttr().Set(float(mu[1]))
    pm.CreateRestitutionAttr().Set(0.0)
    if combine:
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set(combine)
    return mat


def _torsion(prim, r):
    from pxr import PhysxSchema
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateTorsionalPatchRadiusAttr().Set(float(r)); api.CreateMinTorsionalPatchRadiusAttr().Set(float(r))


class Gripper:
    def __init__(self, P=GRIP_PRM):
        self.P = P
        self.mode = None              # None | dict(kind="torque", tau) | dict(kind="spring", target)
        self.gains0 = None            # 손가락 원래 게인 (kp, kd)
        self.pad_local = {}           # 흡착컵 중심 (손끝 링크 좌표)
        self.cup_r = 0.0
        self.q_meet = 0.0             # 두 컵이 가장 가까운 손가락 각도
        self.tab = dict(width=[], gap=[], cup_x=[])   # 각도별 손끝 링크 거리 / 컵 면 간격 / 컵 중심 x (calibrate)

    # ---------------- 재생 전: 장면 (실행 중 스테이지만, 에셋 파일은 그대로) ----------------
    def setup(self, stage, root, items_root="/World/Items"):
        """손가락 구동 상한, 마찰 재질 (손끝 GripPad max 결합, 손가락 몸통 FingerRubber), 충돌체 근사, 흡착컵 기준점, 물품 기본 재질."""
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
        P = self.P
        out = dict(finger_max_force=[], approx=[], pads={}, items=[])

        def find(name):
            for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if p.GetName() == name:
                    return p

        def world(prim):
            return _gn.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        for jn in GRIP_J:
            jp = find(jn)
            for kind in ("angular", "linear") if jp else ():
                d = UsdPhysics.DriveAPI.Get(jp, kind)
                if d and d.GetMaxForceAttr().Get() is not None:
                    out["finger_max_force"].append((jn, round(float(d.GetMaxForceAttr().Get()), 2), float(P["max_force"])))
                    d.GetMaxForceAttr().Set(float(P["max_force"]))
        tip_mat = _material(stage, "/World/PhysicsMaterials/GripPad", P["mu"], P["tip_combine"])
        body_mat = _material(stage, "/World/PhysicsMaterials/FingerRubber", P["mu"])
        strong = UsdShade.Tokens.strongerThanDescendants
        for kind in ("fingertip", "finger"):                   # 인스턴스 풀고 공식 충돌 메시에 근사 방식·재질만 지정 (형상 그대로)
            for sd in SIDES:
                lp = find("gripper_%s_%s_link" % (kind, sd))
                for c in list(Usd.PrimRange(lp)):
                    if c.IsInstance():
                        c.SetInstanceable(False)
                for c in Usd.PrimRange(lp):
                    if c.IsA(UsdGeom.Mesh) and (c.HasAPI(UsdPhysics.CollisionAPI) or c.GetParent().HasAPI(UsdPhysics.CollisionAPI)):
                        UsdPhysics.CollisionAPI.Apply(c)
                        UsdPhysics.MeshCollisionAPI.Apply(c).CreateApproximationAttr(P["coll_approx"])
                        if P["coll_approx"] == "convexDecomposition":
                            from pxr import PhysxSchema
                            cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(c)
                            cd.CreateMaxConvexHullsAttr(32); cd.CreateHullVertexLimitAttr(64); cd.CreateErrorPercentageAttr(2.0)
                            # 32·64 는 PhysX 공식 기본값. 오차 2 % (공식 기본 10 %): 같은 조건 비교 시험 2026-12-03 에서 2 % 는
                            #   실제 옆 오차 16.5 mm 까지 모두 잡음, 10 % 는 10.3 mm 에서 1회 놓침 (잡히는 한계는 둘 다 약 17 mm)
                        out["approx"].append("/".join(str(c.GetPath()).split("/")[-3:]))
                    if c.HasAPI(UsdPhysics.CollisionAPI):
                        UsdShade.MaterialBindingAPI.Apply(c).Bind(tip_mat if kind == "fingertip" else body_mat, strong, "physics")
                        if kind == "fingertip":
                            _torsion(c, P["torsion_r"])
        # 흡착컵 기준점: 손끝 충돌체 안쪽 옆면 위, 손가락 끝 방향으로 컵 반지름만큼 들어간 점 (컵 반지름 = 컵 폭의 절반, 공식 메시 약 17.9 mm)
        ax = "xyz".index(P["pad_face"][0])
        sg = 1.0 if P["pad_face"][1] == "+" else -1.0
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], useExtentsHint=False)
        Xg = world(find("grasp_center_link"))
        for sd in SIDES:
            lp = find("gripper_fingertip_%s_link" % sd)
            col = [c for c in Usd.PrimRange(lp, Usd.TraverseInstanceProxies()) if c.HasAPI(UsdPhysics.CollisionAPI)][0]
            rng = bc.ComputeRelativeBound(col, lp).ComputeAlignedRange()
            mn, mx = _gn.array(rng.GetMin()), _gn.array(rng.GetMax())
            pos = (mn + mx) / 2
            pos[ax] = mx[ax] if sg > 0 else mn[ax]
            app = world(lp)[:3, :3].T @ (Xg[:3, :3] @ _gn.array([1.0, 0, 0]))   # 접근(손가락 끝) 방향, 손끝 링크 좌표
            app[ax] = 0.0
            k = int(_gn.argmax(_gn.abs(app))); sk = 1.0 if app[k] > 0 else -1.0
            third = [i for i in range(3) if i not in (ax, k)][0]
            self.cup_r = float(mx[third] - mn[third]) / 2
            pos[k] = (mx[k] if sk > 0 else mn[k]) - sk * self.cup_r
            self.pad_local[sd] = pos
            out["pads"][sd] = _gn.round(pos * 1000, 1).tolist()
        out["cup_r_mm"] = round(self.cup_r * 1000, 1)
        imat = _material(stage, "/World/PhysicsMaterials/GripItemDefault", P["mu_item_default"])
        ir = stage.GetPrimAtPath(items_root)
        for it in ir.GetChildren() if ir else ():
            for c in Usd.PrimRange(it):
                if not c.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                _torsion(c, P["torsion_r"])
                if not UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")[0]:   # 재질 없는 충돌체만 (썬연료)
                    UsdShade.MaterialBindingAPI.Apply(c).Bind(imat, strong, "physics")
                    out["items"].append(str(c.GetPath()))
        return out

    # ---------------- 재생 중: 손가락 제어 ----------------
    def _idx(self):
        a = art()
        return a, _gn.array([a.dof_names.index(j) for j in GRIP_J])

    def q(self):
        return _gn.array([q_named()[j] for j in GRIP_J])

    def step(self, dt):
        """stretch._on_step 이 물리 스텝마다 부른다: 접촉 찾기(일정 토크) 또는 스프링형(낮은 강성 위치 목표) + 대칭 결합."""
        g = self.mode
        if not g:
            return
        a, idx = self._idx()
        q = a.get_joint_positions(joint_indices=idx)
        e = float(q[1] - q[0]) * self.P["k_sym"]
        if g["kind"] == "torque":
            tau = -abs(g["tau"])
            a.set_joint_efforts(_gn.array([tau + e, tau - e]), joint_indices=idx)
        else:
            command(**{j: g["target"] for j in GRIP_J})
            a.set_joint_efforts(_gn.array([e, -e]), joint_indices=idx)
            self._watch()

    def _gains(self, kp, kd):
        # 비공개 _articulation_view 사용: 공개 ArticulationController.set_gains 는 관절 지정(joint_indices)이 없어 손가락만 못 바꿈
        a, idx = self._idx()
        a._articulation_view.set_gains(kps=kp, kds=kd, joint_indices=idx)

    def set_mode(self, kind, **kw):
        """kind: torque(tau) | spring(target). 남은 손가락 궤적을 끊고 게인을 바꾼다."""
        a, idx = self._idx()
        if self.gains0 is None:
            kp, kd = a._articulation_view.get_gains(joint_indices=idx)
            self.gains0 = (_gn.array(kp), _gn.array(kd))
        T_["traj"] = None
        kp0, kd0 = self.gains0
        if kind == "torque":
            self._gains(_gn.zeros_like(kp0), kd0)
        else:
            self._gains(_gn.full_like(kp0, self.P["k_s"]), _gn.full_like(kd0, self.P["c"]))
        self.mode = dict(kind=kind, **kw)

    def off(self):
        """손가락 제어를 끄고 원래 게인으로 (지금 각도에서 멈춤)."""
        if not self.mode and self.gains0 is None:
            return
        a, idx = self._idx()
        self.mode = None
        T_["traj"] = None
        q = a.get_joint_positions(joint_indices=idx)
        a.set_joint_efforts(_gn.zeros(2), joint_indices=idx)
        command(**{j: float(v) for j, v in zip(GRIP_J, q)})
        if self.gains0 is not None:
            self._gains(*self.gains0)

    def open(self, q=GRIP_MAX, v=None):
        """제어를 끄고 q 로 연다. v(rad/s) 를 주면 그 속도로, 없으면 바로 명령. 놓기·벌리기·실패 정리에 공통."""
        self.off()
        if v:
            move(vrot=v, **{j: q for j in GRIP_J})
        else:
            command(**{j: q for j in GRIP_J})

    async def wait_still(self, tmax=None):
        """시뮬레이션 시간 기준 양쪽 손가락 멈춤. 반환: 걸린 시간 [s] 또는 None(상한)."""
        P = self.P
        tmax = P["stall_max"] if tmax is None else tmax
        t0, last = AUTO.get("t", 0.0), self.q()
        while AUTO.get("t", 0.0) - t0 < tmax:
            await sim_sleep(P["stall_win"])
            q = self.q()
            if float(_gn.max(_gn.abs(q - last))) < P["stall_dq"]:
                return round(AUTO.get("t", 0.0) - t0, 2)
            last = q
        return None

    async def close(self):
        """접촉 찾기(작은 토크) -> 스프링형(접촉 - δ) -> 휨으로 잡힘 판정. 반환 dict(q_contact, q, target, defl, held, ...)."""
        P = self.P
        self.set_mode("torque", tau=P["tau_touch"])
        t_touch = await self.wait_still(P["touch_max"])
        qc = float(_gn.mean(self.q()))
        tgt = max(0.0, qc - P["delta"])
        self.set_mode("spring", target=tgt)
        t_sp = await self.wait_still()
        await sim_sleep(0.5)
        q = self.q()
        base = max(tgt, self.q_meet)              # 얇은 물체: 목표가 0 으로 잘려도 빈손을 '잡힘' 으로 보지 않게 두 컵이 가장 가까운 각도 위로
        defl = float(_gn.mean(q)) - base
        held = bool(defl >= self.hold_defl())    # [수정 2026-12-03 사용자] 물품 무게를 버틸 최소 휨. [이전] 접촉 휨 > 0.02 이고 휨 >= δ 의 절반
        if t_touch is None:                       # [사용자 승인 2026-12-03] 접촉 찾기 시간 초과 = 닿은 각도를 모름 -> 쥐는 토크가 설정보다 약함 -> 잡힘으로 치지 않음
            held = False                          #   [이전] 시간 초과 순간의 각도를 닿은 각도로 쓰고 그대로 판정 (설정 5.5 N·m 에 실제 3.9 N·m 로 들다가 놓침)
        #   시험 2026-12-03: 빈손 16회 휨 0.000, 잡음 0.175~0.235 -> 두 기준 모두 같은 판정
        return dict(q_contact=round(qc, 4), q=_gn.round(q, 4).tolist(), target=round(tgt, 4), defl=round(defl, 4),
                    held=held, touch_s=t_touch, settle_s=t_sp, touch_timeout=t_touch is None)

    # ---------------- 손 상태 ----------------
    def state(self, q_hold=None):
        """손가락 신호만으로 손 상태. 반환 dict(state, defl, q).
        held | slipping (잡은 뒤 더 닫히고 휨도 줄어듦) | empty (스프링 목표까지 닫힘 = 빔) | open | free (제어 끔, 덜 열림)."""
        P, q = self.P, self.q()
        qm = float(_gn.mean(q))
        if not self.mode or self.mode["kind"] != "spring":
            return dict(state="open" if qm >= P["open_ok"] else "free", defl=None, q=_gn.round(q, 4).tolist())
        base = max(float(self.mode["target"]), self.q_meet)
        defl = qm - base
        if defl < P["empty_defl"]:
            st = "empty"
        elif q_hold is not None and qm < float(_gn.mean(q_hold)) - P["slip_eps"] \
                and defl < P["slip_keep_frac"] * (float(_gn.mean(q_hold)) - base):
            st = "slipping"                       # 더 닫혀도 휨이 60% 넘게 남아 있으면 다시 자리 잡은 것 (6 N·m 미션: 0.032 rad 더 닫혔지만 꽉 쥠)
        else:
            st = "held"
        return dict(state=st, defl=round(defl, 4), q=_gn.round(q, 4).tolist())

    def _watch(self):
        """물품을 잡고 있는 동안(AUTO["held"]) 손이 비면 그 순간(단계, 위치)을 기록. 동작은 바꾸지 않음."""
        H = AUTO.get("held")
        if not H or H.get("lost"):
            return
        s = self.state(H.get("q_hold"))
        if s["state"] == "empty":
            x, y, _ = base_pose2d()
            H["lost"] = dict(t=round(AUTO["t"], 2), phase=AUTO.get("state"), pad=_gn.round(pad_world()[0], 3).tolist(),
                             base=[round(x, 3), round(y, 3)], defl=s["defl"])
            log("손 상태: 물품 놓침", **{("lost_t" if k == "t" else k): v for k, v in H["lost"].items()})   # [병합 2026-12-03, 팀 수정] log 의 t 와 겹쳐 TypeError
            # [이전] log("손 상태: 물품 놓침", **H["lost"])

    def lost_reason(self):
        """운반 중 손이 비었으면 이유 문자열 (언제·어느 단계·어디서), 아니면 None."""
        L = (AUTO.get("held") or {}).get("lost")
        return "운반 중 떨어뜨림 (%s 단계, t=%.1f, 패드 위치 %s)" % (L["phase"], L["t"], L["pad"]) if L else None

    # ---------------- 보정과 기하 ----------------
    def _cups(self):
        out = []
        for sd in SIDES:
            T = pose(ROOT + "/gripper_fingertip_%s_link" % sd)
            out.append(T[:3, :3] @ self.pad_local[sd] + T[:3, 3])
        return out

    def width(self):
        """손끝 링크 원점 사이 거리 [m]."""
        L, R = (pose(ROOT + "/gripper_fingertip_%s_link" % sd)[:3, 3] for sd in SIDES)
        return float(_gn.linalg.norm(L - R))

    def pad_gap(self):
        """두 흡착컵 중심 사이 간격 [m]."""
        a, b = self._cups()
        return float(_gn.linalg.norm(a - b))

    def cup_x(self):
        """흡착컵 중심의 그리퍼 좌표 x (grasp_center_link 기준, 손가락 방향) [m]."""
        Gi = _gn.linalg.inv(pose(GRASP))
        return float(_gn.mean([(Gi @ _gn.r_[c, 1.0])[0] for c in self._cups()]))

    async def calibrate(self):
        """손가락 0 ~ GRIP_MAX 11단계 위치 명령으로 표 (손끝 링크 거리, 컵 면 간격, 컵 중심 x) 를 재고 q_meet 를 구한다."""
        self.tab = dict(width=[], gap=[], cup_x=[])
        for q in _gn.linspace(0.0, GRIP_MAX, 11):
            q = float(q)
            move(vrot=1.0, **{j: q for j in GRIP_J})
            await sim_wait(lambda: T_.get("traj_done"), timeout=10)
            await sim_sleep(0.3)
            self.tab["width"].append((q, self.width()))
            self.tab["gap"].append((q, self.pad_gap()))
            self.tab["cup_x"].append((q, self.cup_x()))
        self.q_meet = self._q_meet()
        for k in ("gap", "width"):
            log("gripper table", kind=k, tab=[(round(a, 3), round(b, 4)) for a, b in self.tab[k]])
        log("q_meet calibrated", q_meet=self.q_meet, cup_r=round(self.cup_r, 4))

    def _q_meet(self):
        """두 컵이 닿는 각도 (간격 0). 공식 흡착컵은 맞닿지 않아 간격이 0 이 되지 않음 (최소 약 9 mm) -> 간격이 가장 작은 각도."""
        tab = sorted(self.tab["gap"], key=lambda t: -t[0])          # 열린 쪽부터
        for (qa, ga), (qb, gb) in zip(tab[:-1], tab[1:]):
            if ga > 0 >= gb:
                return round(float(qb + (qa - qb) * (0 - gb) / max(ga - gb, 1e-9)), 4)
        return round(float(min(tab, key=lambda t: t[1])[0]), 4) if tab else 0.0

    def open_for(self, dia):
        """벌림 각도: 컵 면 간격 >= 지름 + 양쪽 open_margin (표에서 보간)."""
        need = float(dia) + 2 * self.P["open_margin"]
        tab = [t for t in self.tab["gap"] if t[0] >= 0.15 - 1e-9]     # 0.15 rad 아래는 두 컵이 엇갈려 간격이 들쭉날쭉 (0.10 rad 에서 -1.8 mm)
        if not tab:
            return GRIP_MAX
        qs, gs = _gn.array([t[0] for t in tab]), _gn.array([t[1] for t in tab])
        o = _gn.argsort(gs)
        return float(min(GRIP_MAX, _gn.interp(need, gs[o], qs[o])))

    def _gap_at(self, q):
        tab = sorted(t for t in self.tab["gap"] if t[0] >= 0.15 - 1e-9)
        return float(_gn.interp(q, [t[0] for t in tab], [t[1] for t in tab])) if tab else None

    def hold_defl(self):
        """잡힘 판정 최소 휨 [rad]: 두 컵 마찰로 무게를 버틸 힘 2 mu N >= m g S (Robotiq 쥐는 힘 계산)
        -> 손가락 토크 tau = N L (L = 컵이 움직이는 거리 / 손가락 각도, 보정표 기울기) -> 휨 = tau / k_s. 썬연료 약 0.03 rad."""
        P = self.P
        g15, g50 = self._gap_at(0.15), self._gap_at(GRIP_MAX)
        lever = (g50 - g15) / (GRIP_MAX - 0.15) / 2 if g15 is not None else 0.196   # 실측 약 0.196 m/rad
        n_req = P["hold_mass"] * 9.81 * P["hold_sf"] / (2 * P["mu"][0])
        return n_req * lever / P["k_s"]

    def side_room(self, dia):
        """벌린 손가락 안에서 옆으로 어긋나도 되는 양 [m] = (벌린 컵 간격 - 실제 지름 추정) / 2.
        실제 지름 추정 = 잰 폭 + GRASP_RULE["width_bias"] (손목 깊이 측정이 작게 나옴).
        [수정 2026-12-03 사용자] 시험: 썬연료 이 값 약 12.5 mm, 실제로 잡히는 한계 약 17 mm (16.5 mm 잡음, 17.7 mm 부터 놓침).
        [이전] 바깥 반폭 - 반지름 - 0.012 (0.012 는 팀 원본 grip_for 의 '지름 추정 2 cm 작음' 보정값)."""
        true_dia = float(dia) + float(GRASP_RULE["width_bias"])
        gap = self._gap_at(self.open_for(dia))
        if gap is None:
            gap = float(dia) + 2 * self.P["open_margin"]
        return (gap - true_dia) / 2

    def half_width(self, dia):
        """벌린 손가락 바깥 반폭 (자세 계획 충돌 검사·옆 여유 판정): 실제로 벌릴 각도(open_for)에서의 손끝 거리로.
        [수정 2026-12-03 사용자] 계획도 실제 벌림에 맞춤. [이전] grip_for: 지름 + 7.4 cm 로 벌린다고 봄 (실제는 지름 + 3 cm)."""
        tab = self.tab["width"]
        if not tab:
            return GRIP_HALF_W
        qs, ws = _gn.array([t[0] for t in tab]), _gn.array([t[1] for t in tab])
        w = float(_gn.interp(self.open_for(dia), qs, ws))
        return float(_gn.clip(GRIP_HALF_W - (ws.max() - w) / 2, 0.04, GRIP_HALF_W))

    def grasp_depth(self, width, frac=None):
        """잡는 깊이를 측정 폭에서 정함: 그 폭을 쥘 때 손가락 각도 -> 컵 중심 x + GRASP_RULE["depth_off"] (튜닝값, 컵 중심선 기준).
        잡는 점 PAD_IN_GRASP 와 기구학 상수 PAD_X0 를 함께 옮긴다 (잡은 뒤 바구니 팔 길이도 이 잡는 점 기준). 반환 진단 dict."""
        gt, ct = sorted(self.tab["gap"]), sorted(self.tab["cup_x"])
        if not gt or not ct:
            return dict(applied=False, why="표 없음")
        i0 = min(range(len(gt)), key=lambda i: gt[i][1])            # 간격 최소 각도부터 (그 아래는 손가락이 엇갈림)
        q_hold = float(_gn.interp(float(width), [t[1] for t in gt[i0:]], [t[0] for t in gt[i0:]]))
        cx = float(_gn.interp(q_hold, [t[0] for t in ct], [t[1] for t in ct]))
        # frac: [2026-12-03 사용자] 컵 중심선이 물품의 '손이 들어가는 쪽 면에서 두께의 frac 지점' 에 오게 (0.5 = 가운데, 0.6 = 가운데보다 두께의 10% 더 깊이)
        #   잡는 점(물품 가운데에 맞추는 점) = 컵 중심선 - (frac - 0.5) x 폭. frac 없으면 이전 규칙 (컵 중심선 + depth_off)
        off = float(GRASP_RULE["depth_off"]) if frac is None else -(float(frac) - 0.5) * float(width)
        new_x = cx + off
        g = globals()
        dx = new_x - float(g["PAD_IN_GRASP"][0])
        g["PAD_IN_GRASP"] = _gn.array([new_x, 0.0, 0.0])
        AUTO["kin"]["PAD_X0"] = float(AUTO["kin"]["PAD_X0"] + dx)
        return dict(applied=True, q_hold=round(q_hold, 4), cup_x_mm=round(cx * 1000, 1), grasp_x_mm=round(new_x * 1000, 1), off_mm=round(off * 1000, 1),
                    moved_mm=round(dx * 1000, 1))


GRIPPER = Gripper()
