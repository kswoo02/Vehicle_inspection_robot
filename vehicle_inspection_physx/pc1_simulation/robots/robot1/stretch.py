"""Stretch 4 제어 도우미 (Isaac Sim 5.1, MCP execute_script 로 exec).

로봇 에셋: stretch4_urdf_v6_omni (usd/stretch4_sg4_omni.usd) 를 /World/stretch 에 참조로 넣는다.
  - 질량 보정(총 58.6 kg), 옴니휠 롤러 48개, 확정 게인이 USD 에 들어 있다. 여기서 게인을 다시 쓰지 않는다(비교만).
  - DOF 61 (롤러 48 포함). 모든 명령은 joint_indices 로 주고, 롤러에는 명령을 주지 않는다.
- 관절: lift(0~1.2 m), 팔 4단(각 0~0.13 m, 같은 값), 손목 yaw/pitch/roll, 그리퍼 좌우(0~0.5 rad).
- 베이스: 내장 HolonomicController 로 바퀴 속도를 준다 (가속 0.25 m/s^2, 회전 가속 2.0 rad/s^2, 최고 0.3 m/s).
- 잡는 점: grasp_center_link.
"""
import builtins
import math

import numpy as np
import omni.usd
from omni.physx import get_physx_interface
from scipy.spatial.transform import Rotation as Rot

ROOT = builtins.__dict__.get("STRETCH_ROOT", "/World/stretch")   # 에셋 교체: /stretch -> /World/stretch
ART = ROOT + "/base_footprint"
GRASP = ROOT + "/grasp_center_link"
ARM_J = [f"arm_l{i}_joint" for i in range(1, 5)]
WRIST_J = ["wrist_yaw_joint", "wrist_pitch_joint", "wrist_roll_joint"]
# GRIP_J, GRIP_MAX: robots/robot1/gripper.py

T_ = builtins.__dict__.setdefault("STRETCH", {})


def pose(path):
    t = get_physx_interface().get_rigidbody_transformation(path)
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(t["rotation"]).as_matrix()
    M[:3, 3] = t["position"]
    return M


def art():
    from isaacsim.core.prims import SingleArticulation
    a = T_.get("art")
    ok = False
    if a is not None:
        try:
            ok = a.is_valid() and a.dof_names is not None
        except Exception:
            ok = False
    if not ok:
        a = SingleArticulation(ART)
        a.initialize()
        T_["art"] = a
    return a


def q_named():
    a = art()
    q = a.get_joint_positions()
    return {n: float(q[i]) for i, n in enumerate(a.dof_names)}


def command(**targets):
    """관절 이름 -> 목표 (m 또는 rad)."""
    from isaacsim.core.utils.types import ArticulationAction
    a = art()
    idx = np.array([a.dof_names.index(n) for n in targets])
    a.apply_action(ArticulationAction(joint_positions=np.array(list(targets.values()), float), joint_indices=idx))


# [2026-12-03 사용자] 손목 허용 범위: 실물 로봇 자기충돌 감시(센트리, stretch4_body 2026.11.2 의 MuJoCo 충돌 모델) 분석 결과 표.
#   분석: 충돌 제외 설정 그대로 + 바퀴 충돌 켬 + 바닥 추가, 손목 yaw x pitch 2.5° 간격. 각도는 정면 자세(yaw·pitch·roll 0) 기준,
#   pitch + 는 아래, roll 은 URDF 부호 (펌웨어와 반대). 리프트 4단계·팔 3단계·roll 2가지만 검사됨 -> 검사 안 된 구간은 보수적으로.
#   Isaac 에는 센트리가 없으므로 같은 범위를 여기서 지킨다. 쥔 물체·케이블은 넣지 않음 (사용자 결정).
WRIST_LIMITS = dict(
    yaw_lo=math.radians(-65.0),        # 아래쪽은 관절 한계까지 충돌 없음
    yaw_hi=math.radians(190.0),        # 팔 0 m 에서 손끝 ↔ 마스트 (0.15 m 195°, 0.52 m 212.5°) -> 가장 작은 값
    pitch_up=math.radians(-65.0),      # roll 0 에서 관절 한계까지 충돌 없음
    pitch_up_roll90=math.radians(-12.5),   # roll -90° 이면 카메라 ↔ 손목 yaw 브래킷
    pitch_dn_hi_lift=math.radians(135.0),  # 리프트 0.4 m 이상: 팔 접음·손가락 닫음 135° (가장 작은 값; 벌림 175°, 팔 뺌 185~245°)
    pitch_dn_lo_lift=math.radians(57.5),   # 리프트 0.4 m 아래: 0.15 m·팔 0 m 에서 베이스와 57.5° (사이 구간은 검사 안 됨 -> 이 값)
    lift_hi=0.40,
    roll_m45=(math.radians(-25.0), math.radians(65.0)),   # pitch -45° (위로) 이면 roll 은 이 범위만
    # 센트리가 검사하지 않는 곳 (직접 막아야 함)
    floor_lift=((math.radians(30.0), 0.0), (math.radians(45.0), 0.045), (math.radians(90.0), 0.125)),  # pitch -> 손끝이 바닥에 닿는 리프트
    floor_margin=0.02,                 # [선정] 바닥 위 여유 [m]
    wheel=dict(lift_max=0.15, yaw=(math.radians(30.0), math.radians(100.0)), pitch=(math.radians(50.0), math.radians(75.0)),
               pad=math.radians(5.0)),  # 앞바퀴 (wheel_0) 띠 + [선정] 각도 여유 5°
)


def wrist_limit_check(lift, ext, yaw, pitch, roll):
    """손목 자세가 허용 범위 안인가 (WRIST_LIMITS). 반환 (ok, 이유 또는 None, 바닥 때문에 필요한 최소 리프트)."""
    W = WRIST_LIMITS
    yaw, pitch, roll = float(yaw or 0.0), float(pitch or 0.0), float(roll or 0.0)
    if not (W["yaw_lo"] <= yaw <= W["yaw_hi"]):
        return False, "손목 yaw %.0f° 범위 밖" % math.degrees(yaw), None
    up_lim = W["pitch_up_roll90"] if abs(roll) > math.radians(45.0) else W["pitch_up"]
    dn_lim = W["pitch_dn_hi_lift"] if lift >= W["lift_hi"] else W["pitch_dn_lo_lift"]
    if not (up_lim <= pitch <= dn_lim):
        return False, "손목 pitch %.0f° 범위 밖 (리프트 %.2f m 에서 %.0f~%.0f°)" % (
            math.degrees(pitch), lift, math.degrees(up_lim), math.degrees(dn_lim)), None
    if pitch <= -math.radians(30.0) and not (W["roll_m45"][0] <= roll <= W["roll_m45"][1]):
        return False, "손목을 위로 든 채 roll %.0f° 범위 밖" % math.degrees(roll), None
    fl = W["floor_lift"]
    need = 0.0 if pitch <= fl[0][0] else float(np.interp(pitch, [p for p, _ in fl], [h for _, h in fl])) + W["floor_margin"]
    if lift < need:
        return False, "손끝이 바닥에 닿음 (pitch %.0f° 에서 리프트 %.3f m 이상)" % (math.degrees(pitch), need), need
    w = W["wheel"]
    if (lift <= w["lift_max"] and w["yaw"][0] - w["pad"] <= yaw <= w["yaw"][1] + w["pad"]
            and w["pitch"][0] - w["pad"] <= pitch <= w["pitch"][1] + w["pad"]):
        return False, "앞바퀴와 닿는 자세 (리프트 %.2f, yaw %.0f°, pitch %.0f°)" % (lift, math.degrees(yaw), math.degrees(pitch)), None
    return True, None, need


def arm_targets(lift=None, ext=None, yaw=None, pitch=None, roll=None):
    t = {}
    if lift is not None:
        # [2026-12-01] 팔을 접은 채(팔 길이 < ext_clear) 내릴 때 최소 리프트 (calibrate_lift_floor 실측). 손목·그리퍼가 베이스를 뚫지 않게.
        #   [원본] t["lift_joint"] = float(np.clip(lift, 0, 1.2))
        lo = 0.0
        LF = T_.get("lift_floor")
        if LF:
            e = ext if ext is not None else sum(q_named()[j] for j in ARM_J)
            if e < LF["ext_clear"]:
                lo = LF["lift_min"]
        t["lift_joint"] = float(np.clip(lift, lo, 1.2))
    if ext is not None:
        e = float(np.clip(ext, 0, 0.52)) / 4
        t.update({j: e for j in ARM_J})
    for j, v in zip(WRIST_J, (yaw, pitch, roll)):
        if v is not None:
            t[j] = float(v)
    # [2026-12-03 사용자] 손목 허용 범위 (WRIST_LIMITS). 바닥에 닿으면 리프트를 올리고, 그 밖의 위반은 손목 명령을 빼고 기록한다
    #   (실물 센트리가 멈추는 것과 같은 효과). 지금 쓰는 자세(pitch 0, 둘러보기 30°, yaw 0.10 rad 안)는 모두 범위 안 -> 동작 변화 없음.
    #   [이전] 손목 명령을 그대로 보냄
    if any(v is not None for v in (yaw, pitch, roll)) or "lift_joint" in t:
        q = q_named()
        ev = {j: t.get(j, q[j]) for j in WRIST_J}
        lf = t.get("lift_joint", q["lift_joint"])
        ex = ext if ext is not None else sum(q[j] for j in ARM_J)
        ok, why, need = wrist_limit_check(lf, ex, ev["wrist_yaw_joint"], ev["wrist_pitch_joint"], ev["wrist_roll_joint"])
        if not ok and need is not None and lf < need:
            t["lift_joint"] = float(min(1.2, need))
            ok, why, _ = wrist_limit_check(t["lift_joint"], ex, ev["wrist_yaw_joint"], ev["wrist_pitch_joint"], ev["wrist_roll_joint"])
            _limit_log("손목 한계: 바닥 -> 리프트 올림", lift=round(t["lift_joint"], 3))
        # [수정 2026-12-04 사용자 "다 고치자"] 리프트를 내리는 명령인데 지금 손목이 그 높이에서 허용 밖이면 리프트를 내리지 않는다.
        #   [이전] 손목 명령만 빼고 리프트는 그대로 내림 -> 아래를 향한 손이 문턱·시트를 눌러 로봇이 넘어감 (12-04, 89°)
        if not ok and "lift_joint" in t and t["lift_joint"] < q["lift_joint"] - 1e-3:
            ok_now, _, _ = wrist_limit_check(q["lift_joint"], ex, ev["wrist_yaw_joint"], ev["wrist_pitch_joint"], ev["wrist_roll_joint"])
            if ok_now:
                t.pop("lift_joint", None)
                ok = True
                _limit_log("손목 한계: 리프트 내림 거부 (손목을 먼저 펴야 함)", why=why, cmd=dict(yaw=yaw, pitch=pitch, roll=roll, lift=lift, ext=ext))
        if not ok:
            for j in WRIST_J:
                t.pop(j, None)
            _limit_log("손목 한계: 손목 명령 뺌", why=why, cmd=dict(yaw=yaw, pitch=pitch, roll=roll, lift=lift, ext=ext))
    return t


def _limit_log(msg, **kw):
    f = builtins.__dict__.get("AUTO_NS", {}).get("log")
    if f is not None:
        f(msg, **kw)
    else:
        print("[stretch]", msg, kw)


PAD_IN_GRASP = np.array([0.010, 0.0, 0.0])    # [사용자 지정 2026-11-30, 복사본] 잡는 위치 = 그리퍼 몸체 x 0.245 m (grasp_center 0.235 + 0.010)
# [원본] PAD_IN_GRASP = np.array([-0.025, 0.0, 0.0])   # 손가락 패드 중앙 (grasp_center_link 좌표, 실측) -> 0.210 (손가락 안쪽, 시험대에서 실패)


def _gain_table():
    """에셋의 omni_gains.py (유일한 기준). setup_stretch.py 가 STRETCH_ASSET['gains'] 경로를 넣는다."""
    A = builtins.__dict__.get("STRETCH_ASSET", {})
    path = A.get("gains")
    if not path:
        return None
    ns = {}
    exec(open(path).read(), ns)
    return ns


def check_gains_usd(tol=0.01):
    """정지 상태에서 USD 의 관절 구동값을 omni_gains.py 와 비교만 한다 (덮어쓰지 않음).
    USD 회전 구동은 deg 단위로 저장된다 -> rad 단위로 바꿔 비교. 돌려주는 값: 다른 항목 목록."""
    from pxr import UsdPhysics
    st = omni.usd.get_context().get_stage()
    ns = _gain_table()
    if ns is None:
        return ["omni_gains.py 경로 없음 (STRETCH_ASSET['gains'])"]
    bad = []
    d2r = 180.0 / math.pi
    for n, (k, d, f, _arm) in ns["GAINS"].items():
        jp = st.GetPrimAtPath(f"{ROOT}/joints/{n}")
        if not jp:
            bad.append(n + " 관절 prim 없음")
            continue
        rev = jp.IsA(UsdPhysics.RevoluteJoint)
        dr = UsdPhysics.DriveAPI.Get(jp, "angular" if rev else "linear")
        ku, du, fu = (dr.GetStiffnessAttr().Get() or 0.0), (dr.GetDampingAttr().Get() or 0.0), (dr.GetMaxForceAttr().Get() or 0.0)
        if rev:
            ku, du = ku * d2r, du * d2r
        if abs(ku - k) > tol * k or abs(du - d) > tol * max(d, 1e-6) or abs(fu - f) > tol * f:
            bad.append("%s kp %.1f/%.1f kd %.2f/%.2f f %.1f/%.1f" % (n, ku, k, du, d, fu, f))
    for j in WHEEL_J:
        dr = UsdPhysics.DriveAPI.Get(st.GetPrimAtPath(f"{ROOT}/joints/{j}"), "angular")
        if (dr.GetStiffnessAttr().Get() or 0.0) != 0.0 or abs((dr.GetDampingAttr().Get() or 0.0) * d2r - ns["WHEEL_KD"]) > 0.01 * ns["WHEEL_KD"]:
            bad.append(j + " 바퀴 구동값이 다름")
    return bad


def set_wrist_gains():
    """(v6) 게인은 USD 에 들어 있다. 덮어쓰지 않고 비교만 한다."""
    bad = check_gains_usd()
    print("[gain check]", "USD 게인 = omni_gains.py" if not bad else bad)
    return bad


def pad_world():
    G = pose(GRASP)
    return G[:3, 3] + G[:3, :3] @ PAD_IN_GRASP, G[:3, :3]


# ---- 부드러운 관절 이동 (물리 스텝마다 목표 보간) ----
def _on_step(dt):
    tr = T_.get("traj")
    if tr:
        tr["t"] += dt
        s = min(1.0, tr["t"] / tr["T"])
        s = s * s * (3 - 2 * s)
        command(**{k: tr["q0"][k] + (tr["q1"][k] - tr["q0"][k]) * s for k in tr["q1"]})
        if tr["t"] >= tr["T"]:
            T_["traj"] = None
            T_["traj_done"] = True
    b = T_.get("base")
    if b:
        _base_step(dt, b)
    G = globals().get("GRIPPER")                    # 물리로 쥐기: 손가락 토크·스프링 + 대칭 결합 (gripper.py)
    if G is not None:
        G.step(dt)


def ensure_stepper():
    if T_.get("sub") is None:
        T_["sub"] = get_physx_interface().subscribe_physics_step_events(_on_step)


def move(vlin=0.15, vrot=0.8, tmin=0.4, **targets):
    """관절 목표로 보간 이동. 직선 관절 vlin m/s, 회전 vrot rad/s."""
    ensure_stepper()
    cur = q_named()
    q0 = {k: cur[k] for k in targets}
    T = tmin
    for k, v in targets.items():
        sp = vlin if (k == "lift_joint" or k.startswith("arm_l")) else vrot
        sp *= float(T_.get("slow", 1.0))                    # [2026-12-05 사용자 "속도 낮추기"] 쥔 물품이 손 안에서 돌면 grasp_task.inhand_watch 가 낮춤 (평소 1.0)
        T = max(T, 1.5 * abs(v - q0[k]) / sp)
    T_["traj"] = dict(q0=q0, q1=dict(targets), T=T, t=0.0)
    T_["traj_done"] = False
    return T


# ---- 베이스: 내장 HolonomicController 로 바퀴 속도 명령 (v6 옴니휠 에셋) ----
# 컨트롤러 설정은 에셋 test_omni_drive.py 값 그대로 (Isaac Sim 5.1 실측 확정, 다시 튜닝하지 않음).
#   바퀴 위치/자세/반지름/롤러 각도는 USD 바퀴 관절(localPos0/localRot0, isaacmecanumwheel:*)에서 읽는다.
#   angular_gain = 부호 * sum(r_i^2) (= -0.0908). 부호는 실측 확정값 -1, 첫 회전에서 반대로 돌면 자동으로 뒤집는다.
HOLO = dict(linear_gain=1.5, ang_sign=-1.0, max_linear_speed=1.0, max_angular_speed=1.5, max_wheel_speed=15.0)
# 프로젝트 주행 규칙 (컨트롤러에 넣는 명령에 적용)
BASE_RULE = dict(amax=0.25, alpha_max=2.0, vmax=0.3, a_emergency=0.5)   # 비상 정지만 README 권고 상한 0.5 m/s^2
WHEEL_J = ["wheel_0_joint", "wheel_1_joint", "wheel_2_joint"]


def base_pose2d():
    M = pose(ROOT + "/base_link")
    return M[0, 3], M[1, 3], math.atan2(M[1, 0], M[0, 0])


def _enable_wheeled_ext():
    try:
        import omni.kit.app
        em = omni.kit.app.get_app().get_extension_manager()
        if not em.is_extension_enabled("isaacsim.robot.wheeled_robots"):
            em.set_extension_enabled_immediate("isaacsim.robot.wheeled_robots", True)
    except Exception as e:
        print("[holo] 확장 켜기 실패(이미 켜져 있으면 무시):", e)


def wheel_spec():
    """USD 바퀴 관절에서 컨트롤러 입력을 읽는다 (base_link 기준, 관절 축 = 관절 프레임 축)."""
    from pxr import UsdPhysics
    st = omni.usd.get_context().get_stage()
    pos, quat, rad, ang, axis = [], [], [], [], None
    for j in WHEEL_J:
        jp = st.GetPrimAtPath(f"{ROOT}/joints/{j}")
        rj = UsdPhysics.RevoluteJoint(jp)
        b0 = rj.GetBody0Rel().GetTargets()[0].name
        if b0 != "base_link":
            raise RuntimeError(f"{j} 의 부모가 base_link 가 아님: {b0}")
        p = rj.GetLocalPos0Attr().Get()
        q = rj.GetLocalRot0Attr().Get()
        pos.append([float(p[0]), float(p[1]), float(p[2])])
        quat.append([float(q.GetReal())] + [float(c) for c in q.GetImaginary()])      # w x y z
        r = jp.GetAttribute("isaacmecanumwheel:radius")
        g = jp.GetAttribute("isaacmecanumwheel:angle")
        if not (r and r.Get() and g and g.Get() is not None):
            raise RuntimeError(f"{j} 에 isaacmecanumwheel:radius/angle 없음 -> v6 옴니 USD 가 아님")
        rad.append(float(r.Get()))
        ang.append(float(g.Get()))
        ax = str(rj.GetAxisAttr().Get())
        axis = [1.0 if ax == "X" else 0.0, 1.0 if ax == "Y" else 0.0, 1.0 if ax == "Z" else 0.0]
    return dict(pos=np.array(pos), quat=np.array(quat), radius=np.array(rad), angle=np.array(ang), axis=np.array(axis))


def holo_setup(sign=None):
    """HolonomicController 를 만든다 (정지/재생 어느 때나). 롤러 관절은 건드리지 않는다."""
    _enable_wheeled_ext()
    from isaacsim.robot.wheeled_robots.controllers.holonomic_controller import HolonomicController
    sp = wheel_spec()
    if sign is not None:
        HOLO["ang_sign"] = float(sign)
    r_sq = float(np.sum(sp["pos"][:, 0] ** 2 + sp["pos"][:, 1] ** 2))
    ctrl = HolonomicController(
        name="stretch_omni", wheel_radius=sp["radius"], wheel_positions=sp["pos"],
        wheel_orientations=sp["quat"], mecanum_angles=sp["angle"],
        wheel_axis=sp["axis"], up_axis=np.array([0.0, 0.0, 1.0]),
        max_linear_speed=HOLO["max_linear_speed"], max_angular_speed=HOLO["max_angular_speed"],
        max_wheel_speed=HOLO["max_wheel_speed"],
        linear_gain=HOLO["linear_gain"], angular_gain=HOLO["ang_sign"] * r_sq)
    T_["holo"] = dict(ctrl=ctrl, spec=sp, r_sq=r_sq, cmd=np.zeros(3), widx=None,
                      chk=dict(t=0.0, bad=0.0, prev=None, done=False))
    print("[holo] 바퀴 반지름 %s, 롤러 각 %s, angular_gain %.4f" % (sp["radius"].round(3).tolist(), sp["angle"].tolist(),
                                                              HOLO["ang_sign"] * r_sq))
    return T_["holo"]


def _wheel_idx(a):
    H = T_["holo"]
    if H["widx"] is None or len(a.dof_names) != H.get("ndof"):
        H["widx"] = np.array([a.dof_names.index(j) for j in WHEEL_J])
        H["ndof"] = len(a.dof_names)
    return H["widx"]


def holo_drive(vx, vy, wz, dt, emergency=False):
    """몸체(base_link) 기준 명령 [vx, vy, wz] 를 가감속 규칙으로 다듬어 바퀴 속도로 준다. 실제로 낸 명령을 돌려준다."""
    from isaacsim.core.utils.types import ArticulationAction
    H = T_.get("holo") or holo_setup()
    R_ = BASE_RULE
    if T_.get("brake"):                       # [v9.2 2026-12-03 사용자] 자이로 보정 중 브레이크: 어떤 명령이 와도 바퀴 속도 0 (실물 모터 정지 유지)
        vx = vy = wz = 0.0
        H["cmd"] = np.zeros(3)
    tgt = np.array([vx, vy, wz], float)
    # [2026-12-05 사용자 "속도 낮추기"] 쥔 물품이 손 안에서 돌면 (grasp_task.inhand_watch) 최고 속도·가감속을 같이 낮춤. 비상 정지는 그대로.
    #   손 안 회전은 베이스 가속 때 커짐 (12-05 운전석 뒤: 후진 시작 3 s 에 12° -> 58°, Isaac 정답) -> 속도만이 아니라 가속도도 낮춤.
    _sf = float(T_.get("slow", 1.0))
    vmax_, amax_, alpha_ = R_["vmax"] * _sf, R_["amax"] * _sf, R_["alpha_max"] * _sf
    tgt[2] = float(np.clip(tgt[2], -HOLO["max_angular_speed"] * _sf, HOLO["max_angular_speed"] * _sf)) if _sf < 1.0 else tgt[2]
    sp = math.hypot(tgt[0], tgt[1])
    if sp > vmax_:
        tgt[:2] *= vmax_ / sp
    cur = H["cmd"]
    dv = tgt[:2] - cur[:2]
    lim = (R_["a_emergency"] if emergency else amax_) * dt
    n = float(np.linalg.norm(dv))
    if n > lim:
        dv *= lim / n
    dw = float(np.clip(tgt[2] - cur[2], -alpha_ * dt, alpha_ * dt))
    # [이전] vmax/amax/alpha_max = BASE_RULE 그대로
    cmd = np.array([cur[0] + dv[0], cur[1] + dv[1], cur[2] + dw])
    if np.all(np.abs(cmd) < 1e-5):
        cmd[:] = 0.0
    H["cmd"] = cmd
    _yaw_sign_check(cmd[2], dt)
    a = art()
    idx = _wheel_idx(a)
    act = H["ctrl"].forward(cmd.copy())
    ws = np.asarray(act.joint_velocities, float).reshape(-1)[:len(idx)]
    a.apply_action(ArticulationAction(joint_velocities=ws, joint_indices=idx))
    return cmd


def _yaw_sign_check(w_cmd, dt):
    """처음 회전할 때 실제 yaw 방향이 명령과 반대면 angular_gain 부호를 뒤집는다 (test_omni_drive.py 의 0.5 s 시험과 같은 목적)."""
    H = T_["holo"]
    c = H["chk"]
    _, _, th = base_pose2d()
    prev, c["prev"] = c["prev"], th
    if c["done"] or prev is None or abs(w_cmd) < 0.15:
        return
    rate = math.atan2(math.sin(th - prev), math.cos(th - prev)) / max(dt, 1e-6)
    if abs(rate) < 0.05:
        return
    c["t"] += dt
    if rate * w_cmd < 0:
        c["bad"] += dt
    if c["bad"] > 0.4:
        print("[holo] 회전 방향이 명령과 반대 -> angular_gain 부호 뒤집음")
        cmd = H["cmd"].copy()
        holo_setup(sign=-HOLO["ang_sign"])
        T_["holo"]["cmd"] = cmd
        T_["holo"]["chk"]["done"] = True
        T_["holo_sign_flipped"] = True
    elif c["t"] > 0.8:
        c["done"] = True


def holo_cmd_now():
    H = T_.get("holo")
    return H["cmd"].copy() if H else np.zeros(3)


def wheel_brake(on):
    """(v6) 게인을 바꾸지 않는다. 켜면 바퀴 목표 속도 0 (속도 구동 감쇠 20 이 바퀴를 세운다)."""
    T_["brake"] = on
    if on and T_.get("holo") is not None:
        try:
            from isaacsim.core.utils.types import ArticulationAction
            a = art()
            idx = _wheel_idx(a)
            a.apply_action(ArticulationAction(joint_velocities=np.zeros(len(idx)), joint_indices=idx))
            T_["holo"]["cmd"] = np.zeros(3)
        except Exception:
            pass


def set_wheel_rollers():
    """(v6) 사용하지 않음: 롤러가 실제 형상으로 있어 바퀴 마찰을 0 으로 만들면 안 된다."""
    print("[v6] set_wheel_rollers 는 쓰지 않습니다 (롤러 형상 있음)")


def _base_step(dt, b):
    """base_goto: 목표까지 사다리꼴 속도 + 위치 피드백으로 바퀴 구동 (순간이동 없음)."""
    x, y, th = base_pose2d()
    gx, gy, gth = b["goal"]
    dx, dy = gx - x, gy - y
    dist = math.hypot(dx, dy)
    dth = math.atan2(math.sin(gth - th), math.cos(gth - th))
    v = min(b["vmax"], math.sqrt(2 * BASE_RULE["amax"] * max(dist - 0.003, 0.0)), 0.8 * dist / max(dt, 1e-3))
    vw = np.array([dx, dy]) / dist * v if dist > 1e-6 else np.zeros(2)
    w = float(np.clip(1.5 * dth, -b["wmax"], b["wmax"]))
    c, s_ = math.cos(-th), math.sin(-th)
    holo_drive(c * vw[0] - s_ * vw[1], s_ * vw[0] + c * vw[1], w, dt)
    if dist < 0.01 and abs(dth) < math.radians(1.0):
        holo_drive(0.0, 0.0, 0.0, dt)
        if np.all(np.abs(holo_cmd_now()) < 1e-4):
            T_["base"] = None
            T_["base_done"] = True
            wheel_brake(True)


def _carry_prim(path):
    from isaacsim.core.prims import SingleRigidPrim
    cp = T_.setdefault("carry_prims", {})
    if path not in cp:
        cp[path] = SingleRigidPrim(path)
        cp[path].initialize()
    return cp[path]


def base_goto(x, y, yaw, vmax=0.3, amax=None, wmax=0.5):
    """바퀴 구동으로 목표 자세까지 (위치 피드백). amax 는 프로젝트 규칙 0.25 m/s^2 고정 (인자 무시)."""
    ensure_stepper()
    wheel_brake(False)
    T_["base"] = dict(goal=(x, y, yaw), vmax=min(vmax, BASE_RULE["vmax"]), wmax=wmax)
    T_["base_done"] = False


