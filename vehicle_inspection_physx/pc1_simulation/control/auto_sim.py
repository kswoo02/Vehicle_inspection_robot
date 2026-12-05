"""자율 회수 - Isaac Sim 쪽 (센서, 바퀴 구동 주행, Lynx 추종). setup_auto.py 가 exec 한다.

stretch.py / stretch_task.py 가 먼저 같은 globals 에 exec 되어 있어야 한다 (pose, art, move, T_ ...).
auto_core.py 의 계산 함수를 쓴다.

센서 (정답 라벨/USD 좌표를 실행 중 인식에 쓰지 않는다):
  - 머리 3D 라이다: PhysX 레이캐스트로 흉내 (360도 x 여러 고도각). 자기 몸(ROOT=/World/stretch)만 거른다(로봇 모델 마스크).
  - 머리 카메라(camera_center_optical_link), 손목 카메라(gripper_stereo_camera_color_optical_frame): RGB-D.
  - RGB-D 장면에서는 Lynx 바구니를 Stretch 머리 라이다로 측정하고 Stretch 위치는 바퀴 오도메트리를 쓴다.
  - 기존 비 RGB-D 장면은 시뮬레이터 로봇 자세를 사용한다.

주행:
  - DRIVE_MODE="wheel" (기본, v6 옴니휠): 경로 추종 제어기가 매 스텝 cmd_vel(vx, vy, w)를 내고,
    stretch.py holo_drive() 가 가감속 규칙(0.25 m/s^2, 2.0 rad/s^2, 0.3 m/s)을 적용해 내장 HolonomicController 로 바퀴 속도를 준다.
    차체 속도를 직접 넣지 않는다. 실제 이동량이 명령의 92~98% 이므로 위치 피드백(경로 추종 + 도착 유지)으로 보정한다.
    순간이동이 아니므로 충돌이 실제로 생긴다 -> 거리 감시(제동 거리 포함)로 감속/정지.
  - 기울기가 tilt_stop_deg 를 넘으면 즉시 정지한다 (PRM tilt_fallback_pose=True 일 때만 pose 로 전환).
"""
import builtins
import math
import time

import numpy as np

AUTO = builtins.__dict__.setdefault("AUTO", {})

# 조정 값 (위치/좌표가 아니라 안전 여유·속도 같은 정책 값)
PRM = dict(
    drive_mode="wheel",
    vmax=0.25, amax=0.25, wmax=0.50,           # 프로젝트 규칙: 가속 0.25 m/s^2, 최고 0.3 m/s (holo_drive 가 한 번 더 제한)
    carry_vmax=0.15, carry_amax=0.12, carry_wmax=0.30,   # [bench 2026-12-01] 물품을 들고 있을 때 (흔들림에 썬연료가 빠짐) [선정]
    lift_tol=0.005,
    v_creep=0.01,                              # 이보다 느린 명령이 1.5 s 이어지면 막힘으로 본다 (바퀴 구동)                            # 리프트 정착: 목표 오차 5 mm 이하가 된 뒤 팔을 움직인다
    tilt_fallback_pose=False,
    v_final=0.08,                              # 집기 자세로 들어갈 때 속도
    tol_xy=0.015, tol_yaw=math.radians(1.0),
    w_min=0.15,                                # [수정] 회전 명령 최소 크기 (실측 데드밴드, _drive_step)  [원본] 없음
    v_min=0.035,                               # [수정] 직진 명령 최소 크기 (실측 데드밴드, _drive_step)  [원본] 없음
    v_min_clear=0.05,                          # [수정] 직진 최소 크기를 쓰는 장애물 여유 (정지선 + 이 값 초과)  [원본] 없음
    nav_margin=0.10,                           # 경로 계획: 베이스-장애물 최소 여유
    head_depth=False,                          # [수정] 차량 인식 씨앗에 머리 깊이 사용 (False: 라이다를 머리 RGB 에 투영 - 실물 구성)  [원본] 없음
    approach_from_far=True,                    # [수정] 미션 시작: 차량 YOLO 로 차를 찾아 대기 자리(옆면 1.6 m)까지 민코프스키 접근  [원본] 없음
    approach="minkowski",                      # [수정] 문 접근: minkowski (차량 YOLO+깊이+라이다 차 모델, 차 기준 경로) | grid (기존)  [원본] 없음
    mk_mode="raster",                          # [수정] 민코프스키 계산: raster (지금 라이다 점 ⊕ 높이 층별 로봇 모양) | polygon (차 모델 다각형)  [원본] 없음
    mk_margin=0.08,                            # [수정] 격자 민코프스키 추가 여유 (m): 주행기 최소 속도 조건(정지선 0.02 + 0.05) 보다 크게  [원본] 없음
    pick_policy="danger_only",                 # [수정] 회수 대상: danger_only (시나리오 1: 위험물만) | all  [원본] 없음
    use_roboflow=False,                        # [수정] Roboflow 클라우드 판정 (팀 YOLO 를 로컬 서버로 쓰므로 기본 끔)  [원본] 없음
    stop_clear=0.02, slow_clear=0.20,          # 주행 중: 이 여유 아래면 정지 / 감속 시작 (좁은 곳은 아주 천천히)
    tilt_stop_deg=4.0,
    m_base=0.06, m_arm=0.05,                   # [사용자 2026-12-04] 베이스 6 cm 고정 ("6cm는 바꿀생각없어"), 팔·손 5 cm (손-안쪽 점은 auto_core CLEAR_PRM m_in 1.5 cm).
                                               #   12-04 측정(곧은 자세, 각 문 288 칸): 8/10 cm 뒷문 3·앞문 9 칸 -> 6/5/1.5 cm 뒷문 10·앞문 46 칸
    # [직전] m_base=0.08, m_arm=0.10,          # 집기: 베이스-차/문, 팔-실내 최소 여유  [수정 2026-12-02] 손가락-뒷문 아래 접촉 -> 팔 여유 +7 cm (+3, +5 cm 로도 접촉)
    # [원본] m_base=0.08, m_arm=0.03,
    look_lift=0.75,                            # 실내 둘러보기 리프트 높이 (기존 검증값)
    place_clear=0.06,                          # 놓을 때 물품 바닥 - 바구니 테두리
    follow_min=1.0,                            # Lynx 최소 추종 거리 (차체 위치로 추가 확인)
    lynx_vmax=0.35, lynx_wmax=0.8, lynx_amax=0.4,
    lynx_rearrive=0.10,                        # [수정] Lynx 최종 회전 중 다시 접근할 거리 (히스테리시스)  [원본] 없음 (0.03 고정)
    gap_min=0.10,                              # 회수 위치에서 두 로봇 몸체 사이 최소 간격
    work_extra=0.15,                           # 작업 반경 = 베이스 반지름 + 최대 팔 도달 + 이 값
    # [수정] JT128 사용: lidar_az/lidar_elev 는 쓰지 않음 (호환용으로 남김), lidar_voxel 추가
    lidar_az=720, lidar_elev=tuple(range(-2, -51, -2)), lidar_range=8.0, lidar_voxel=0.03,
    # [원본] lidar_az=720, lidar_elev=tuple(range(-2, -51, -2)), lidar_range=8.0,   # 0.5도 x 25채널 (문 유리 충돌체 사이 틈 줄이기)
    rescan_period=1.0,                         # 주행 중 라이다 갱신 주기 (s)
)

HEAD_LINK = ROOT + "/head_link"
HEAD_CAM = ROOT + "/camera_center_optical_link"
WRIST_CAM = ROOT + "/gripper_stereo_camera_color_optical_frame"
WRIST_ANCHORS = [WRIST_CAM, ROOT + "/gripper_camera_link", ROOT + "/wrist_roll_link"]
L_BASE = "/Pkg/lynx/base_link"


def log(msg, **kw):
    t = round(AUTO.get("t", 0.0), 2)
    rec = dict(t=t, state=AUTO.get("state"), msg=msg, **kw)
    AUTO.setdefault("log", []).append(rec)
    print("[auto %6.2f] %s %s" % (t, msg, kw if kw else ""))


# ----------------------------------------------------------------------------------------------
# 고정 변환 / 로봇 치수 (정지 상태에서 USD 로 한 번 측정)
# ----------------------------------------------------------------------------------------------
def _usd_world(path):
    from pxr import UsdGeom
    import omni.usd
    st = omni.usd.get_context().get_stage()
    return np.array(UsdGeom.XformCache(0).GetLocalToWorldTransform(st.GetPrimAtPath(path))).T


def _is_body(path):
    from pxr import UsdPhysics
    import omni.usd
    p = omni.usd.get_context().get_stage().GetPrimAtPath(path)
    return p.IsValid() and p.HasAPI(UsdPhysics.RigidBodyAPI)


def fixed_rel(target, anchors):
    """target 링크 자세 = pose(anchor) @ rel. anchor 는 강체인 첫 후보 (고정 관절 사슬)."""
    for a in anchors:
        if _is_body(a):
            return a, np.linalg.inv(_usd_world(a)) @ _usd_world(target)
    raise RuntimeError("강체 기준 링크 없음: %s" % anchors)


def _local_bound(path):
    from pxr import UsdGeom, Usd
    import omni.usd
    st = omni.usd.get_context().get_stage()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = bc.ComputeLocalBound(st.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def _world_bound(path):
    from pxr import UsdGeom, Usd
    import omni.usd
    st = omni.usd.get_context().get_stage()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = bc.ComputeWorldBound(st.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def _joint_mat(pos, rot):
    """USD 관절 프레임 (위치, 쿼터니언) -> 4x4 (열벡터)."""
    M = np.eye(4)
    q = rot
    M[:3, :3] = Rot.from_quat([q.GetImaginary()[0], q.GetImaginary()[1], q.GetImaginary()[2], q.GetReal()]).as_matrix()
    M[:3, 3] = [float(c) for c in pos]
    return M


def _corners_in(root, M_frame, M_fix=None):
    """root 아래 모든 형상의 바운딩 박스 꼭짓점을 M_frame 좌표계로 (M_fix: 실행 중 자세 보정)."""
    from pxr import UsdGeom, Usd
    import omni.usd
    st = omni.usd.get_context().get_stage()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    xc = UsdGeom.XformCache(0)
    inv = np.linalg.inv(M_frame)
    out = []
    for p in Usd.PrimRange(st.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Gprim):
            continue
        r = bc.ComputeUntransformedBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        Mw = np.array(xc.GetLocalToWorldTransform(p)).T
        if M_fix is not None:
            Mw = M_fix @ Mw
        lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                for z in (lo[2], hi[2]):
                    out.append((inv @ Mw @ np.array([x, y, z, 1.0]))[:3])
    return np.array(out) if out else np.zeros((0, 3))


def find_payload():
    """Lynx 에 고정 관절로 붙는 적재물(바구니)과 실행 중 자세 보정.
    바구니는 USD 에 적힌 자세가 아니라 고정 관절이 잡아 주는 자세에 놓인다 (정지 상태 바운딩 박스는 25 cm 낮음)."""
    from pxr import Usd, UsdPhysics
    import omni.usd
    st = omni.usd.get_context().get_stage()
    for p in Usd.PrimRange(st.GetPrimAtPath("/Pkg")):
        if not p.IsA(UsdPhysics.FixedJoint):
            continue
        j = UsdPhysics.Joint(p)
        b0 = [t.pathString for t in j.GetBody0Rel().GetTargets()]
        b1 = [t.pathString for t in j.GetBody1Rel().GetTargets()]
        if not b0 or not b1 or b1[0].startswith("/Pkg/lynx"):
            continue
        W0 = _usd_world(b0[0])
        W0[:3, :3] /= np.linalg.norm(W0[:3, :3], axis=0)                  # 크기 제외한 자세
        T0 = _joint_mat(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
        T1 = _joint_mat(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
        run = W0 @ T0 @ np.linalg.inv(T1)                                   # 실행 중 몸체 자세 (크기 없음)
        auth = _usd_world(b1[0])
        sc = np.linalg.norm(auth[:3, :3], axis=0)
        auth_rigid = auth.copy()
        auth_rigid[:3, :3] /= sc
        fix = run @ np.linalg.inv(auth_rigid)                               # 적힌 자세 -> 실행 중 자세
        return b1[0], fix
    return None, None


def measure_robots():
    """정지 상태에서 호출. 베이스 반지름, Lynx 크기, 바구니 위치(Lynx 기준), 바퀴 배치, 센서 고정 변환."""
    G = {}
    C = _corners_in(ROOT + "/base_link", _usd_world(ROOT + "/base_link"))
    G["r_base"] = float(np.max(np.abs(C[:, :2]))) if len(C) else 0.215
    if not (0.15 < G["r_base"] < 0.35):
        G["r_base"] = 0.215                                   # URDF 계산 지름 0.43 m
    G["head_anchor"], G["head_rel"] = fixed_rel(HEAD_LINK, [HEAD_LINK, ROOT + "/base_link"])
    G["hcam_anchor"], G["hcam_rel"] = fixed_rel(HEAD_CAM, [HEAD_CAM, HEAD_LINK, ROOT + "/base_link"])
    G["wcam_anchor"], G["wcam_rel"] = fixed_rel(WRIST_CAM, WRIST_ANCHORS)
    # Lynx: 바닥 크기(바구니 포함)와 바구니 중심 오프셋 (Lynx 가 자기 적재물 위치를 안다고 본다)
    Mb = _usd_world(L_BASE)
    C = _corners_in("/Pkg/lynx", Mb)
    demo_basket = L_BASE.rsplit("/", 1)[0] + "/body_link/cargo_basket"
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    bpath, fix = (demo_basket, None) if stage.GetPrimAtPath(demo_basket) else find_payload()
    G["basket_path"] = bpath
    G["lynx_base_z"] = float(Mb[2, 3])
    if bpath:
        CB = _corners_in(bpath, Mb, fix)
        G["basket_off"] = (CB.min(0) + CB.max(0))[:2] / 2
        G["basket_half"] = (CB.max(0) - CB.min(0))[:2] / 2
        G["rim_off_z"] = float(CB[:, 2].max())                         # 바구니 윗면 - Lynx 베이스 높이 (적재물 사양)
        C = np.vstack([C, CB])
    else:
        G["basket_off"] = np.zeros(2)
        G["basket_half"] = np.array([0.2, 0.2])
        G["rim_off_z"] = 0.81
    G["lynx_lo"], G["lynx_hi"] = C.min(0)[:2], C.max(0)[:2]
    G["r_lynx"] = float(np.max(np.hypot(*np.meshgrid([G["lynx_lo"][0], G["lynx_hi"][0]],
                                                         [G["lynx_lo"][1], G["lynx_hi"][1]]))))
    # 높이별 몸체 반지름 (베이스 / 마스트 / 머리) - 문틀처럼 높은 장애물 아래로 베이스가 들어갈 수 있게
    Mbase = _usd_world(ROOT + "/base_link")
    prof = []
    for links in (["base_link"], ["mast_link"], ["head_link"]):
        CC = np.vstack([_corners_in(ROOT + "/" + l, Mbase) for l in links])
        if len(CC):
            prof.append((float(CC[:, 2].min()), float(CC[:, 2].max()), float(np.hypot(CC[:, 0], CC[:, 1]).max())))
    G["body_profile"] = prof
    CC = _corners_in(ROOT + "/lift_link", Mbase)                     # 리프트 0 일 때 캐리지 (base_link 기준)
    if len(CC):
        lo, hi = CC.min(0), CC.max(0)
        G["carriage"] = (float(lo[2]), float(hi[2]), float(np.hypot(CC[:, 0], CC[:, 1]).max()),       # 높이, 중심 원 반지름
                         float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2),                       # 실제 중심 (base_link)
                         float(np.hypot(hi[0] - lo[0], hi[1] - lo[1]) / 2))                            # 실제 반지름
    else:
        G["carriage"] = None
    # [사용자 승인 2026-12-05] 마스트 실제 단면 (base_link 좌표 x0, x1, y0, y1): 마스트 높이 띠 여유를 원 대신 이 사각형으로 (auto_core._mast_rect_clear)
    CM_ = _corners_in(ROOT + "/mast_link", Mbase)
    G["mast_rect"] = (float(CM_[:, 0].min()), float(CM_[:, 0].max()), float(CM_[:, 1].min()), float(CM_[:, 1].max())) if len(CM_) else None
    # 바퀴 (표시용 역기구학): 관절 위치/축을 base_link 좌표로
    G["wheels"] = _wheel_geometry()
    AUTO["geo"] = G
    return G


def _wheel_geometry():
    from pxr import UsdPhysics, Gf
    import omni.usd
    st = omni.usd.get_context().get_stage()
    out = dict(pos=[], dir=[], r=0.05)
    try:
        Mb = _usd_world(ROOT + "/base_link")
        for j in WHEEL_J:
            jp = st.GetPrimAtPath(f"{ROOT}/joints/{j}")
            rj = UsdPhysics.RevoluteJoint(jp)
            b0 = rj.GetBody0Rel().GetTargets()[0].pathString
            M0 = _usd_world(b0)
            lp = np.array(rj.GetLocalPos0Attr().Get())
            q = rj.GetLocalRot0Attr().Get()
            qd = Gf.Quatd(float(q.GetReal()), Gf.Vec3d(*[float(c) for c in q.GetImaginary()]))
            Rq = np.array(Gf.Matrix3d(Gf.Rotation(qd)).GetTranspose())        # 열벡터 형식
            ax = {"X": 0, "Y": 1, "Z": 2}[str(rj.GetAxisAttr().Get())]
            a_local = Rq[:, ax]
            Mrel = np.linalg.inv(Mb) @ M0
            p = (Mrel @ np.r_[lp, 1.0])[:2]
            a = Mrel[:3, :3] @ a_local
            d = np.cross(a, [0, 0, 1.0])[:2]
            out["pos"].append(p)
            out["dir"].append(d / max(np.linalg.norm(d), 1e-9))
        lo, hi = _local_bound(ROOT + "/" + WHEEL_J[0].replace("_joint", "_link"))
        out["r"] = float(max(hi - lo) / 2) if np.all(np.isfinite(lo)) else 0.05
    except Exception as e:                                      # 표시용이므로 실패해도 주행은 된다
        out["err"] = str(e)
    return out


def calibrate_kin():
    """팔 접힌 상태에서 패드 위치를 재서 운동학 상수를 구한다 (기존 '실측' 상수 대체)."""
    q = q_named()
    ext = sum(q[j] for j in ARM_J)
    lift = q["lift_joint"]
    B = pose(ROOT + "/base_link")
    pad, _ = pad_world()
    pl = np.linalg.inv(B) @ np.r_[pad, 1.0]
    G = AUTO["geo"]
    K = dict(PAD_X0=float(pl[0] - ext), PAD_Y=float(pl[1]), PAD_DZ=float(pl[2] - lift),
             base_z=float(B[2, 3]), r_base=G["r_base"], ext_min=0.05, ext_max=0.52)
    K["carriage"] = AUTO["geo"].get("carriage")
    # [2026-12-03 사용자] 손목을 돌린 손: 패드가 손목 0 일 때보다 얼마나 옮겨지는지 (FK, 베이스 좌표) + 손목 허용 범위 + 기울기 기준.
    #   grasp_search 가 기운·누운 물체에서 같은 탐색으로 자세를 고를 때 쓴다 (서 있는 물체는 쓰지 않음).
    p00 = tool_world(np.eye(4), 0.5, 0.3, 0.0)
    K["pad_off"] = lambda w: tuple(float(v) for v in (tool_world(np.eye(4), 0.5, 0.3, w[0], w[1], w[2]) - p00))
    K["grip_len"] = float(-K["pad_off"]((0.0, math.pi / 2, 0.0))[0])   # 손목 pitch 축 ~ 패드 (FK 2026-12-03: 0.306 m)
    K["wrist_ok"] = wrist_limit_check
    K["tilt_min_deg"] = float(GRASP_RULE["tilt_min_deg"])
    AUTO["kin"] = K
    log("kinematics calibrated", **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in K.items() if not callable(v)})
    calibrate_lift_floor()                                         # [2026-12-01] 팔 접힘 최소 리프트
    return K


def calibrate_lift_floor(margin=0.02):
    """[2026-12-01] 팔을 접은 채(팔 길이 작음) 리프트를 내리면 손목·그리퍼가 베이스 몸체를 뚫고 내려간다 (자기 충돌 꺼짐, 시각적으로 관통).
    USD 링크 경계 상자(base_link 기준)로 잰다: 손목·그리퍼 링크 아랫면(리프트 0 기준)이 베이스 윗면 + margin 위에 오는 최소 리프트,
    그리고 손목·그리퍼가 베이스 발자국 밖으로 나가는 팔 길이 (그 이상 뻗었으면 최소 리프트를 적용하지 않음).
    URDF/USD 는 바꾸지 않는다 (명령 단계 arm_targets 에서 제한)."""
    import omni.usd
    st = omni.usd.get_context().get_stage()
    q = q_named()
    lift, ext = q["lift_joint"], sum(q[j] for j in ARM_J)
    Mb = _usd_world(ROOT + "/base_link")
    CB = _corners_in(ROOT + "/base_link", Mb)
    top = float(CB[:, 2].max())
    rx = float(np.max(np.abs(CB[:, :2])))
    z0, x0 = 9.0, 9.0
    for p in st.GetPrimAtPath(ROOT).GetChildren():
        n = p.GetName()
        if not (n.startswith("wrist") or n.startswith("gripper")) or "optical" in n:
            continue
        C = _corners_in(ROOT + "/" + n, Mb)
        if C is None or len(C) == 0:
            continue
        z0 = min(z0, float(C[:, 2].min()) - lift)
        x0 = min(x0, float(C[:, 0].min()) - ext)
    LF = dict(lift_min=round(max(0.0, top + margin - z0), 4), ext_clear=round(max(0.0, rx + margin - x0), 4),
              base_top=round(top, 4), wrist_bottom_at_lift0=round(z0, 4), wrist_x_at_ext0=round(x0, 4), margin=margin)
    T_["lift_floor"] = LF
    log("lift floor calibrated", **LF)
    return LF


# ----------------------------------------------------------------------------------------------
# 센서
# ----------------------------------------------------------------------------------------------
def lynx_pose():
    """Simulator truth for scoring, recording and the legacy non-RGB-D scene."""
    return robot2.pose2d()


def lynx_observation(max_age=None):
    # [수정 2026-12-02 사용자] 지금은 Lynx(바구니) 위치를 시뮬레이터 값에서 받아온다 (Stretch 는 Lynx 에 명령만 보냄).
    #   라이다로 바구니를 찾는 방식은 Lynx 가 4~6 m 뒤처지면 관측이 끊겨 "넘겨줄 자리 없음"으로 집기를 건너뜀.
    # [원본] observation = AUTO.get("lynx_observation")
    # [원본] if observation is not None and time.monotonic() - observation[0] <= 0.8:
    # [원본]     return observation[1]
    # [원본] return None
    # [수정 2026-12-03 사용자] LYNX_OBS=vision(기본): 정답 대신 관측값 -> 라이다 테두리(0.8 s 안) > 머리 카메라 자홍색 마스크 > 오래된 라이다
    #   LYNX_OBS=gt: 예전처럼 시뮬레이터 값
    import os
    #   [수정] 둘 다 오래됐으면 더 최근 것 (25 s 전 카메라 값이 0.2 s 전 라이다보다 앞서 쓰여 오판). max_age(s): 그보다 오래된 관측은 없음 취급
    if os.environ.get("LYNX_OBS", "vision") != "gt":
        now = AUTO.get("t", 0.0)                                      # 시뮬 시간 (관측 기록도 시뮬 시간)
        obs = [o for o in (AUTO.get("lynx_observation"), AUTO.get("lynx_vis_obs")) if o is not None]
        lid = AUTO.get("lynx_observation")
        if lid is not None and now - lid[0] <= 0.8:
            return lid[1]
        if not obs:
            return None
        t, bk = max(obs, key=lambda o: o[0])
        if max_age is not None and now - t > max_age:
            return None
        return bk
    geo = AUTO["geo"]
    x, y, yaw = lynx_pose()
    return dict(center=np.array([x, y]) + rot2(yaw) @ np.asarray(geo["basket_off"], float),
                rim_z=lynx_pose_z() + geo["rim_off_z"], half=np.asarray(geo["basket_half"], float),
                axis=np.array([math.cos(yaw), math.sin(yaw)]))


def basket_points_magenta(frame):
    """[2026-12-03 사용자] 머리 카메라 한 장 -> 자홍색 픽셀의 월드 점 (OpenCV HSV 마스킹)."""
    from pc1_simulation.control.basket_mask import magenta_mask, MAGENTA
    if np.asarray(frame.get("depth")).ndim != 2 or np.asarray(frame.get("rgb")).ndim != 3:
        return np.zeros((0, 3))
    m = magenta_mask(frame["rgb"])
    if int(m.sum()) < MAGENTA["min_px"]:
        return np.zeros((0, 3))
    P, _ = PERC["_backproject"](m, frame["depth"], frame["T_wc"], frame.get("cam"))
    return P


def update_basket_from_frame(frame):
    """머리 카메라에 바구니가 보이면 관측값 갱신 (capture 마다 자동)."""
    from pc1_simulation.control.basket_mask import basket_from_points
    P = basket_points_magenta(frame)
    bk = basket_from_points(P, AUTO["geo"]["basket_half"], eye=frame["T_wc"][:2, 3]) if len(P) else None
    if bk is None:
        return None
    AUTO["lynx_vis_obs"] = (AUTO.get("t", 0.0), bk)                 # 라이다 관측과 같은 시계(시뮬 시간)
    if AUTO.get("t", 0.0) - AUTO.get("_bk_log_t", -1e9) > 5.0:
        AUTO["_bk_log_t"] = AUTO.get("t", 0.0)
        log("basket (magenta)", center=np.round(bk["center"], 3).tolist(), rim_z=round(bk["rim_z"], 3), n=bk["n"],
            extent=bk["extent"])
    return bk


def refresh_lynx_observation():
    if not AUTO.get("lynx_visual"):
        return
    from pc1_simulation.control.lynx_basket import locate_basket
    from pc1_simulation.control.lynx_controller import SENSOR_TTL

    rig = AUTO.get("lidar_rig")
    if rig is None or "kin" not in AUTO:
        return
    now = AUTO.get("t", 0.0)                                         # [수정 2026-12-03] 시뮬 시간 ([원본] time.monotonic())
    generation = tuple(unit.scans for unit in rig.units.values())
    previous = AUTO.get("lynx_observation_scan")
    if previous is not None and (now - previous[0] < 0.22 or generation == previous[1]):
        return
    AUTO["lynx_observation_scan"] = now, generation
    points = rig.scan_world()
    if not len(points):
        return
    x, y, _ = base_pose2d()
    geo = AUTO["geo"]
    link = globals().get("lynx_handover")
    target = link.controller.target if link is not None else None
    hint = None
    if target is not None and target[1] is not None and now - target[0] <= SENSOR_TTL:
        hint = target[1] / math.cos(target[2])
    rim = geo["lynx_base_z"] + geo["rim_off_z"]
    nearby = (np.abs(points[:, 2] - rim) < 0.09) & (np.hypot(points[:, 0] - x, points[:, 1] - y) < 5.0)
    nearby = points[nearby]
    basket = locate_basket(nearby[~self_mask(nearby)], np.array([x, y]), rim, geo["basket_half"],
                           max_distance=5.0, depth_hint=hint) if len(nearby) else None
    if basket is not None:
        AUTO["lynx_observation"] = now, basket


# [수정] 진단 (2026-12-01): 주행이 막혔을 때 여유를 정한 것이 무엇인지 (베이스 / 코 원 i / Lynx) + 가장 가까운 점.
#        들고 있는 물품·손끝 패드처럼 로봇과 같이 움직이는 점을 장애물로 보는지 확인용. 동작은 바꾸지 않는다.
def clear_breakdown(pose3, nose=None):
    grid = AUTO["grid"]
    K = AUTO["kin"]
    x, y, th = pose3
    # [사용자 승인 2026-12-05 "응 넣어줘"] 진단 base 를 실제 판정(footprint_clear 격자 쪽 = grid_clear_mast)과 같은 함수로 + 막은 띠·점.
    #   [직전] base=round(float(grid.clearance((x, y)) - K["r_base"]), 3)  (옛 원 방식이라 판정과 다른 값을 찍음: 뒷문 -2.8 cm vs 판정 11 cm)
    _w = grid_why(grid, (x, y), K["r_base"], th=th)
    out = dict(base=_w["value"], base_part=_w["part"], base_pt=_w["pt"],
               lynx=round(float(lynx_rect_clear((x, y), K["r_base"]) - 0.03), 3), nose=[])
    B = np.array([x, y])
    if nose:
        R_ = rot2(th)
        for i, (nx, ny, nr, zl, zh) in enumerate([nose] if isinstance(nose[0], (int, float)) else nose):
            p = B + R_ @ np.array([nx, ny])
            t, P = grid.tree(zl, zh)
            if t is None:
                out["nose"].append(dict(i=i, clear=99.0))
                continue
            d, j = t.query(p)
            q = P[j]
            ql = rot2(-th) @ (q[:2] - B)                                    # 가장 가까운 점 (로봇 좌표: x 앞, y 왼쪽)
            out["nose"].append(dict(i=i, disc=[round(nx, 3), round(ny, 3), round(nr, 3), round(zl, 2), round(zh, 2)],
                                    clear=round(float(d - nr), 3), pt_robot=np.round([ql[0], ql[1], q[2]], 3).tolist()))
    held = AUTO.get("held")
    if held:
        out["held"] = dict(prim=held.get("prim"), n_nose=len(nose) if nose and not isinstance(nose[0], (int, float)) else 1)
    return out
# [원본] (없음)


def lynx_rect_clear(xy, r=0.0):
    """점(반지름 r 원)에서 Lynx 몸체 사각형(바구니 포함, 공유 자세)까지 거리. 원 근사보다 정확 (회수 위치에서 필요)."""
    if AUTO.get("lynx_visual"):
        return min((math.dist(xy, center) - radius - r for center, radius in lynx_discs(0.0)), default=99.0)
    G = AUTO["geo"]
    lx, ly, lth = lynx_pose()
    p = rot2(-lth) @ (np.asarray(xy, float) - [lx, ly])
    dx = max(G["lynx_lo"][0] - p[0], 0.0, p[0] - G["lynx_hi"][0])
    dy = max(G["lynx_lo"][1] - p[1], 0.0, p[1] - G["lynx_hi"][1])
    return math.hypot(dx, dy) - r


def lynx_pose_z():
    from omni.physx import get_physx_interface
    return float(get_physx_interface().get_rigidbody_transformation(L_BASE)["position"][2])


def lynx_discs(extra=0.10):
    geo = AUTO["geo"]
    if AUTO.get("lynx_visual"):
        basket = lynx_observation()
        if basket is None:
            return []
        return [(basket["center"], geo["r_lynx"] + np.linalg.norm(geo["basket_off"]) + extra)]
    return [(lynx_pose()[:2], geo["r_lynx"] + extra)]


# [수정] 가상 라이다(물리 레이캐스트 + 몸 충돌체 id 로 자기 몸 건너뛰기) 를 실제 센서 Hesai JT128 x2 (Isaac RTX OmniLidar) 로 교체.
#        센서 생성/읽기: pc1_simulation/robots/robot1/robot_jt128.py, pc1_simulation/sensors/jt128_lidar.py (setup_auto.py 에서 AUTO["lidar_rig"] 로 붙임).
#        자기 몸·들고 있는 물품은 로봇 모델 치수(self_mask)로 거른다 (실제 센서와 같은 조건, 물체 id 사용 안 함).
#        반환 형식은 이전과 같다: 월드 좌표 (N,3), AUTO["ground_z"], AUTO["last_scan"] 갱신.
def lidar_scan():
    """머리 JT128 2개의 마지막 완성된 한 바퀴 (0.1 s). 월드 좌표, 자기 몸/Lynx 제외, voxel 로 줄임."""
    rig = AUTO.get("lidar_rig")
    if rig is None:
        raise RuntimeError("JT128 라이다 없음 (setup_auto.py 가 붙여야 함)")
    rig.poll()
    P = rig.scan_world()
    if len(P) == 0:
        AUTO["last_scan"] = P
        return P
    G = AUTO["geo"]
    O = (pose(G["head_anchor"]) @ G["head_rel"])[:3, 3]
    P = P[np.hypot(P[:, 0] - O[0], P[:, 1] - O[1]) < PRM["lidar_range"]]
    if "kin" not in AUTO:                                            # UI 브리지가 mission() 전에 부를 때 (자기 몸 치수 필요)
        calibrate_kin()
    if len(P):
        P = P[~self_mask(P)]
    if len(P):                                                       # voxel 로 줄이기 (한 바퀴 약 18만 점 -> 격자 비용)
        v = PRM.get("lidar_voxel", 0.03)
        _, keep = np.unique(np.floor(P / v).astype(np.int64), axis=0, return_index=True)
        P = P[np.sort(keep)]
    # 지면 높이: 로봇 0.6~3 m 링에서 가장 낮은 띠(최저+0.10 m) 의 중앙값
    r = np.hypot(P[:, 0] - O[0], P[:, 1] - O[1]) if len(P) else np.zeros(0)
    ring = P[(r > 0.6) & (r < 3.0)] if len(P) else P
    if len(ring) > 200:
        z0 = np.percentile(ring[:, 2], 1)
        AUTO["ground_z"] = float(np.median(ring[ring[:, 2] < z0 + 0.10, 2]))
    refresh_lynx_observation()
    for (lx, ly), lr in lynx_discs(0.15):
        carrier = np.hypot(P[:, 0] - lx, P[:, 1] - ly) <= lr
        if AUTO.get("lynx_visual"):
            carrier &= P[:, 2] <= G["lynx_base_z"] + G["rim_off_z"] + 0.06
        P = P[~carrier]
    AUTO["last_scan"] = P
    return P


async def lidar_fresh(timeout=1.0):
    """새 한 바퀴가 들어올 때까지 (시뮬레이션 시간) 기다린다."""
    rig = AUTO.get("lidar_rig")
    if rig is None:
        return False
    n0 = sum(u.scans for u in rig.units.values())
    return await sim_wait(lambda: (rig.poll(), sum(u.scans for u in rig.units.values()) > n0)[1], timeout)


# [원본] 가상 라이다
# def lidar_scan():
#     """머리 라이다 흉내: 360도 x 고도각 목록. 자기 몸과 들고 있는 물품은 건너뛰고 다음 표면을 찾는다.
#     Lynx 는 공유 위치 원으로 빼서(움직이는 장애물) 정적 지도에 남기지 않는다."""
#     import carb
#     from omni.physx import get_physx_scene_query_interface
#     sq = get_physx_scene_query_interface()
#     G = AUTO["geo"]
#     O = (pose(G["head_anchor"]) @ G["head_rel"])[:3, 3]
#     held = (T_.get("kin") or {}).get("item")
#     rmax = PRM["lidar_range"]
#     pts, els = [], []
#     for el in PRM["lidar_elev"]:
#         ce, se = math.cos(math.radians(el)), math.sin(math.radians(el))
#         for k in range(PRM["lidar_az"]):
#             az = 2 * math.pi * k / PRM["lidar_az"]
#             d = np.array([ce * math.cos(az), ce * math.sin(az), se])
#             o = O.copy()
#             left = rmax
#             for _ in range(16):                                  # 자기 몸(머리/마스트) 안을 지나 다음 표면까지
#                 h = sq.raycast_closest(carb.Float3(*o.tolist()), carb.Float3(*d.tolist()), left)
#                 if not h.get("hit"):
#                     break
#                 body = str(h.get("rigidBody") or h.get("collision") or "")
#                 hp = h["position"]
#                 p = np.array([float(hp[0]), float(hp[1]), float(hp[2])])
#                 if body.startswith(ROOT + "/") or (held and body.startswith(held)):
#                     step = float(h["distance"]) + 0.02
#                     o = o + d * step
#                     left -= step
#                     if left <= 0:
#                         break
#                     continue
#                 pts.append(p)
#                 els.append(el)
#                 break
#     P = np.array(pts) if pts else np.zeros((0, 3))
#     els = np.array(els)
#     # 지면 높이: 가장 아래로 쏜 두 고도각이 로봇 3 m 안에서 맞힌 점의 중앙값
#     low = sorted(PRM["lidar_elev"])[:2]
#     gm = np.isin(els, low) & (np.hypot(P[:, 0] - O[0], P[:, 1] - O[1]) < 3.0) if len(P) else np.zeros(0, bool)
#     if gm.sum() > 30:
#         AUTO["ground_z"] = float(np.median(P[gm, 2]))
#     (lx, ly), lr = lynx_disc(0.15)
#     if len(P):
#         P = P[np.hypot(P[:, 0] - lx, P[:, 1] - ly) > lr]
#     AUTO["last_scan"] = P
#     return P


def self_mask(P, pad=0.06):
    """로봇 모델로 자기 몸(베이스 원, 마스트, 팔/그리퍼/들고 있는 물품) 점을 가린다."""
    if len(P) == 0:
        return np.zeros(0, bool)
    K = AUTO["kin"]
    B = pose(ROOT + "/base_link")
    L = (np.linalg.inv(B) @ np.c_[P, np.ones(len(P))].T).T
    q = q_named()
    ext = sum(q[j] for j in ARM_J)
    body = np.hypot(L[:, 0], L[:, 1]) < K["r_base"] + pad
    arm = (L[:, 0] > -0.15) & (L[:, 0] < K["PAD_X0"] + ext + 0.15) & (np.abs(L[:, 1] - K["PAD_Y"]) < 0.16)
    return body | arm


def setup_cams():
    """정지 상태에서 호출. 머리/손목 RGB-D (perception.py 와 같은 화각 -> item_geometry 그대로 사용)."""
    import omni.replicator.core as rep
    import omni.usd
    import carb
    from pxr import Gf, UsdGeom
    st = omni.usd.get_context().get_stage()
    HAP = PERC["H_APERTURE"]                               # [2026-12-01] 카메라별 사양 (perception.CAMERA_SPECS)
    # [수정] JT128(RTX 라이다)는 재생 중 매 프레임 Replicator 가 돌아야 점이 나온다 -> captureOnPlay 켬.
    #        카메라 2대는 평소 렌더를 끄고(capture() 때만 켬) 비용을 막는다.
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", True)
    # [원본] carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    cams = AUTO.setdefault("cams", {})
    for name, link in (("head", HEAD_CAM), ("wrist", WRIST_CAM)):
        if name in cams:
            continue
        path = link + "/auto_rgbd"
        cam = UsdGeom.Camera.Define(st, path)
        sp = PERC["spec"](name)
        W, H, FOCAL = sp["W"], sp["H"], PERC["focal_mm"](name)   # [원본] 두 카메라 모두 PERC W/H/FOCAL (레거시 D415)
        xf = UsdGeom.Xformable(cam)
        xf.ClearXformOpOrder()
        xf.AddRotateXOp().Set(180.0)                       # 광학 프레임(z 앞, y 아래) -> USD 카메라
        cam.CreateFocalLengthAttr(float(FOCAL))
        cam.CreateHorizontalApertureAttr(HAP)
        cam.CreateVerticalApertureAttr(HAP * H / W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
        rp = rep.create.render_product(path, (W, H))
        an = {"rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
              "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")}
        for a in an.values():
            a.attach(rp)
        rp.hydra_texture.set_updates_enabled(False)          # [수정] 평소 렌더 끔 ([원본] 없음)
        cams[name] = dict(path=path, rp=rp, annot=an)


def cam_pose(name):
    G = AUTO["geo"]
    if name == "head":
        return pose(G["hcam_anchor"]) @ G["hcam_rel"]
    return pose(G["wcam_anchor"]) @ G["wcam_rel"]


# [수정] captureOnPlay 를 켠 상태에서 orchestrator.stop/step 을 부르면 타임라인이 멈춘다(물리 리셋).
#        재생 중이면: 카메라 렌더를 잠깐 켜고 몇 프레임 뒤 읽는다 (로봇은 정지 상태에서 찍음). 재생 중이 아니면 이전 방식.
async def capture(names=("head", "wrist"), frames=6):
    """머리/손목 RGB-D 한 장씩. 반환 {name: dict(rgb, depth, T_wc)}."""
    import omni.kit.app
    import omni.timeline
    tl = omni.timeline.get_timeline_interface()
    if not tl.is_playing():
        return await _capture_step(names)
    app = omni.kit.app.get_app()
    cams = AUTO["cams"]
    for n in names:
        cams[n]["rp"].hydra_texture.set_updates_enabled(True)
    try:
        for _ in range(frames):
            await app.next_update_async()
        for _try in range(3):                                         # [수정] RGB·깊이가 둘 다 2차원 영상일 때까지 (23회차: 빈 깊이 배열)
            if all(np.asarray(cams[n]["annot"]["depth"].get_data()).ndim == 2 and
                   np.asarray(cams[n]["annot"]["rgb"].get_data()).ndim == 3 for n in names):
                break
            for _ in range(3):
                await app.next_update_async()
        poses = {n: cam_pose(n) for n in names}
        out = {}
        for n in names:
            a = cams[n]["annot"]
            out[n] = dict(rgb=np.asarray(a["rgb"].get_data())[..., :3].copy(),
                          depth=np.asarray(a["depth"].get_data()).astype(np.float32).copy(), T_wc=poses[n],
                          cam=n)                                 # [2026-12-01] 카메라 이름 (역투영 사양 선택)
    finally:
        for n in names:
            if not (AUTO.get("cam_stream") and n == "head"):          # [수정] 녹화 중이면 머리 카메라 렌더 유지 ([원본] 항상 끔)
                cams[n]["rp"].hydra_texture.set_updates_enabled(False)
    if "head" in out and AUTO.get("lynx_visual"):                     # [2026-12-03 사용자] 찍을 때마다 자홍색 바구니 확인
        try:
            update_basket_from_frame(out["head"])
        except Exception as e:
            log("basket mask error", err=repr(e))
    return out


async def _capture_step(names):
    """정지 상태 촬영 (이전 capture 와 같음, captureOnPlay 를 잠깐 끄고 orchestrator 한 걸음)."""
    import asyncio
    import carb
    import omni.kit.app
    import omni.replicator.core as rep
    st = carb.settings.get_settings()
    cams = AUTO["cams"]
    poses = {n: cam_pose(n) for n in names}
    st.set("/omni/replicator/captureOnPlay", False)
    for n in names:
        cams[n]["rp"].hydra_texture.set_updates_enabled(True)
    try:
        if not str(rep.orchestrator.get_status()).endswith("STOPPED"):
            await asyncio.wait_for(rep.orchestrator.stop_async(), 20)
        await asyncio.wait_for(rep.orchestrator.step_async(rt_subframes=4, delta_time=0.0, pause_timeline=True), 30)
        app = omni.kit.app.get_app()
        for _ in range(10):
            await app.next_update_async()
        out = {}
        for n in names:
            a = cams[n]["annot"]
            out[n] = dict(rgb=np.asarray(a["rgb"].get_data())[..., :3].copy(),
                          depth=np.asarray(a["depth"].get_data()).astype(np.float32).copy(), T_wc=poses[n],
                          cam=n)                                 # [2026-12-01] 카메라 이름 (역투영 사양 선택)
    finally:
        for n in names:
            cams[n]["rp"].hydra_texture.set_updates_enabled(False)
        st.set("/omni/replicator/captureOnPlay", True)
    return out


# [원본]
# async def capture(names=("head", "wrist")):
#     """렌더만 돌려 영상을 받는다 (perception.capture 와 같은 방식). 끝나면 재생을 이어 간다."""
#     import asyncio
#     import omni.kit.app
#     import omni.replicator.core as rep
#     import omni.timeline
#     tl = omni.timeline.get_timeline_interface()
#     was_playing = tl.is_playing()
#     poses = {n: cam_pose(n) for n in names}                  # 렌더 시점 자세 (정지 중이므로 같음)
#     if not str(rep.orchestrator.get_status()).endswith("STOPPED"):
#         await asyncio.wait_for(rep.orchestrator.stop_async(), 20)
#     await asyncio.wait_for(rep.orchestrator.step_async(rt_subframes=4, delta_time=0.0, pause_timeline=True), 30)
#     app = omni.kit.app.get_app()
#     for _ in range(10):
#         await app.next_update_async()
#     out = {}
#     for n in names:
#         a = AUTO["cams"][n]["annot"]
#         out[n] = dict(rgb=np.asarray(a["rgb"].get_data())[..., :3].copy(),
#                       depth=np.asarray(a["depth"].get_data()).astype(np.float32).copy(), T_wc=poses[n])
#     if was_playing:
#         tl.play()
#     AUTO["frames"] = out
#     return out

def depth_points(frame, stride=3, dmax=3.5, mask_self=True):
    """깊이 영상 전체 -> 월드 점 (장애물/바구니용)."""
    cam = frame.get("cam")                                       # [2026-12-01] 카메라별 사양
    fx, fy, cx, cy = PERC["intrinsics"](cam)
    dmin = PERC["spec"](cam)["dmin"] if cam == "wrist" else 0.15   # 손목: OAK-D SR MinZ, 머리: 기존 값
    if np.asarray(frame["depth"]).ndim != 2:                          # [팀 d8e22ff 되살림] 빈 깊이 영상이면 건너뜀
        return np.zeros((0, 3))
    D = frame["depth"][::stride, ::stride]
    v, u = np.mgrid[0:frame["depth"].shape[0]:stride, 0:frame["depth"].shape[1]:stride]
    ok = np.isfinite(D) & (D > dmin) & (D < dmax)
    z = D[ok]
    pc = np.stack([(u[ok] - cx) / fx * z, (v[ok] - cy) / fy * z, z, np.ones_like(z)], 1)
    P = (frame["T_wc"] @ pc.T).T[:, :3]
    return P[~self_mask(P)] if mask_self else P


# ----------------------------------------------------------------------------------------------
# 주행 제어 (물리 스텝 콜백)
# ----------------------------------------------------------------------------------------------
def tilt_deg():
    B = pose(ROOT + "/base_link")
    return float(np.degrees(np.arccos(np.clip(B[2, 2], -1, 1))))


def drive_setup(mode=None):
    """정지 상태에서 호출. wheel: HolonomicController 준비 (게인/마찰은 USD 값 그대로, 바꾸지 않음)."""
    mode = mode or PRM["drive_mode"]
    AUTO["mode"] = mode
    AUTO["frictionless"] = False
    if mode == "wheel":
        holo_setup()


def _root_rel():
    """base_link -> 관절 뿌리(base_footprint) 고정 변환 (속도/자세 명령을 뿌리에 준다)."""
    if "root_rel" not in AUTO:
        a = art()
        pos, q = a.get_world_pose()
        Mr = np.eye(4)
        Mr[:3, :3] = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        Mr[:3, 3] = pos
        AUTO["root_rel"] = np.linalg.inv(pose(ROOT + "/base_link")) @ Mr
    return AUTO["root_rel"]


def _actuate(vel_w, w, dt, emergency=False):
    """월드 속도(base_link 기준) vel_w, 회전 w 를 실제로 낸다. wheel: 바퀴 속도 명령 (차체 속도 직접 지정 없음)."""
    a = art()
    B = pose(ROOT + "/base_link")
    th = math.atan2(B[1, 0], B[0, 0])
    if AUTO["mode"] == "wheel":
        vb = rot2(-th) @ np.asarray(vel_w, float)               # 몸체(base_link) 기준 명령
        AUTO["cmd_out"] = holo_drive(float(vb[0]), float(vb[1]), float(w), dt, emergency=emergency)
    else:                                                       # pose: cmd_vel 을 적분해 자세로 옮김
        x, y = B[0, 3] + vel_w[0] * dt, B[1, 3] + vel_w[1] * dt
        th2 = th + w * dt
        Bt = np.eye(4)
        Bt[:3, :3] = Rot.from_euler("z", th2).as_matrix()
        Bt[:3, 3] = [x, y, B[2, 3]]
        Mr = Bt @ _root_rel()
        q = Rot.from_matrix(Mr[:3, :3]).as_quat()
        a.set_world_pose(position=Mr[:3, 3], orientation=np.array([q[3], q[0], q[1], q[2]]))
        a.set_linear_velocity(np.zeros(3))
        a.set_angular_velocity(np.zeros(3))


def _hold(dt):
    """정지 중 제자리 유지 (바퀴 마찰 0 이면 집기 반력에 밀리므로 능동 유지)."""
    # [2026-12-06 사용자 "1번부터 진행해줘" (자이로 보정 문제)] 브레이크(T_["brake"], 자이로 보정 중) 동안은 제자리 유지 구동을 하지 않고 바퀴 목표 0.
    #   시험 gyro_calib_diag.py: est 에서 유지 기준(base_pose2d)은 추정 자세라 보정 중 바이어스만큼 흘러감 -> 유지 구동이 몸체를 실제로 돌림
    #   (30 s 에 -1.44°, 15 mm) -> 보정이 실제 회전을 바이어스로 먹음 (잰 값 -0.00048, 실제 +0.0005). 바퀴 0 이면 몸체 0°, 잰 값 +0.000395.
    #   브레이크를 풀면 그 자리를 새 유지 기준으로 잡음. [이전] 브레이크와 관계없이 항상 유지 구동
    if T_.get("brake") and AUTO["mode"] == "wheel":          # pose 모드는 원래대로 (유지 구동 없음)
        AUTO["hold"] = None
        _actuate(np.zeros(2), 0.0, dt)
        return
    h = AUTO.get("hold")
    x, y, th = base_pose2d()
    if h is None:
        AUTO["hold"] = h = (x, y, th)
    if AUTO["mode"] == "wheel":
        e = np.array([h[0] - x, h[1] - y])
        ey = wrap(h[2] - th)
        if np.linalg.norm(e) < 0.003 and abs(ey) < math.radians(0.3):
            e, ey = np.zeros(2), 0.0                             # 떨림 방지 구간: 바퀴 목표 0 (속도 구동 감쇠가 버팀)
        v = np.clip(2.0 * e, -0.05, 0.05)
        _actuate(v, float(np.clip(2.0 * ey, -0.2, 0.2)), dt)
    elif AUTO.get("frictionless") and math.hypot(h[0] - x, h[1] - y) > 0.003:
        _actuate(np.array([h[0] - x, h[1] - y]) / dt, wrap(h[2] - th) / dt, dt)


def nose_now(extra=0.0):
    """현재 패드 높이의 코 원들. 들고 있는 물품이 있으면 아래로 늘어진 만큼 띠를 넓힌다."""
    K = AUTO["kin"]
    pz = float(pad_world()[0][2])
    ns = nose_circles(K, pz, extra)
    held = AUTO.get("held")
    if held:
        it = held["item"]
        hang = held["plan"]["z"] - it["z_bot"]
        x0 = K["PAD_X0"]
        ns.append((x0, K["PAD_Y"], it["radius"] + 0.03 + extra, pz - hang - 0.02, pz + 0.10))
    return ns


def nav_start(path, goal_yaw, vmax=None, nose="auto", final=False, tag="", face_path=True, stop=None, tol_xy=None):
    """face_path=False: 진행 방향으로 돌지 않고 목표 yaw 를 유지 (차 옆 직선 진입/후진)."""
    vmax = vmax or PRM["vmax"]
    if AUTO.get("held"):                                          # [bench 2026-12-01] 들고 있으면 천천히
        vmax = min(vmax, PRM["carry_vmax"])
    D = dict(path=[np.asarray(p, float) for p in path], yaw=float(goal_yaw), vmax=vmax,
             v=0.0, done=False, blocked_t=0.0, status="run", nose=nose, final=final, tag=tag, face_path=face_path,
             stop=stop, tol_xy=tol_xy)                          # [2026-12-04 A안] 이 이동만의 도착 기준 (None = PRM tol_xy)
    AUTO["drive"] = D
    AUTO["hold"] = None
    if AUTO["mode"] != "wheel":
        wheel_brake(False)
    return D


def _drive_step(dt):
    D = AUTO.get("drive")
    x, y, th = base_pose2d()
    tl = tilt_deg()
    AUTO["max_tilt"] = max(AUTO.get("max_tilt", 0.0), tl)
    if tl > PRM["tilt_stop_deg"] and AUTO["mode"] == "wheel" and D and D["status"] == "run":
        _actuate(np.zeros(2), 0.0, dt, emergency=True)
        D["status"] = "tilt"
        if PRM.get("tilt_fallback_pose"):
            AUTO["mode"] = "pose"
        log("tilt %.1f deg -> stop" % tl, fallback_pose=bool(PRM.get("tilt_fallback_pose")))
        return
    if D is None or D["done"] or D["status"] != "run":
        _hold(dt)
        return
    grid = AUTO["grid"]
    _held = bool(AUTO.get("held"))                               # [bench 2026-12-01] 들고 있으면 가속·회전도 낮춤
    _amax = PRM["carry_amax"] if _held else PRM["amax"]
    vel, w, v, remain, eyaw = holo_cmd((x, y, th), D["path"], D["yaw"], D["v"], dt,
                                       vmax=D["vmax"], amax=_amax, wmax=PRM["carry_wmax"] if _held else PRM["wmax"],
                                       face_path_dist=0.6 if D["face_path"] else 1e9)
    # 거리 감시: 예상 자세의 여유 (차/문 = 정적 지도, Lynx = 공유 위치 원)
    #  일반 주행: 0.3 s 앞을 본다. 최종 진입(계획에서 직선 여유 확인): 0.05 s 앞, 정지 기준 1.5 cm
    look = 0.05 if D["final"] else 0.3
    if AUTO["mode"] == "wheel":                                  # 실제 관성: 현재 속도의 제동 거리만큼 더 앞을 본다
        look += AUTO.get("s_speed", 0.0) / (2.0 * BASE_RULE["a_emergency"])
    # [복사본 2026-12-01 레거시 잔재 수정 B] 줄이기 전 속도(vel)로 직선 앞을 보면, 실제로는 기어가는데도 7.5 cm 앞 (경로가 굽으면
    #   경로 밖 2~4 cm) 점을 보고 멈춘다 (가설 시험 2026-11-30). -> 실제로 낼 속도(직전 감속 비율 x 계획 속도) 또는 지금 속도 중 큰 값으로
    #   거리를 정하고, 그 거리만큼 '경로를 따라간' 점을 본다. 정지선·감속·비상 정지 규칙은 그대로.
    #   [원본] ahead = (x + vel[0] * look, y + vel[1] * look, th + w * look)
    spd = max(AUTO.get("s_speed", 0.0), float(np.linalg.norm(vel)) * D.get("sc", 0.0))
    _P = D["path"] if len(D["path"]) >= 2 else [np.array([x, y])] + list(D["path"])
    _pt = lookahead_point(_P, np.array([x, y]), spd * look)[0]
    ahead = (float(_pt[0]), float(_pt[1]), th + w * look)
    K = AUTO["kin"]
    nose = nose_now() if D["nose"] == "auto" else D["nose"]            # 기본: 현재 리프트 높이의 코 (항상 감시)
    clr = footprint_clear(grid, ahead, K["r_base"], nose=nose)
    # [2026-12-04 사용자 승인] 최소 속도 판정(아래 v_min_clear)용 여유: 베이스를 실제 점 거리로. 정지선·감속(clr)은 격자 그대로.
    clr_pts = footprint_clear(grid, ahead, K["r_base"], nose=nose, pts=True)
    c_lx = lynx_rect_clear(ahead[:2], K["r_base"]) - 0.03                   # Lynx: 몸체 사각형 기준
    if nose:
        for nx, ny, nr, zl, zh in ([nose] if isinstance(nose[0], (int, float)) else nose):
            if zl < AUTO["geo"]["rim_off_z"] + 0.15:                      # 코가 바구니 테두리보다 낮을 때만 Lynx 와 비교
                npt = np.array(ahead[:2]) + rot2(ahead[2]) @ np.array([nx, ny])
                c_lx = min(c_lx, lynx_rect_clear(npt, nr) - 0.03)
    clr = min(clr, c_lx)
    clr_pts = min(clr_pts, c_lx)
    # [직전] clr = min(clr, lynx_rect_clear(...) - 0.03); 코마다 clr = min(clr, lynx_rect_clear(npt, nr) - 0.03) (값 같음, c_lx 로 모음)
    lo = PRM["stop_clear"] if not D["final"] else 0.015
    if D.get("stop") is not None:
        lo = min(lo, D["stop"])                                      # 계획에서 좁은 길을 허용한 구간
    if D.get("stopped"):
        lo += 0.005                                              # 멈췄다가 다시 갈 때 여유 (떨림 방지)
    sc = float(np.clip((clr - lo) / max(PRM["slow_clear"] - lo, 1e-3), 0.0, 1.0))
    if D["final"]:
        sc = max(sc, 0.4) if clr > lo else 0.0
    # [복사본 접근 3번] 여유가 커지는 쪽으로 가는 중이면 막지 않는다 (2~7 cm 띠에서 출발도 빠져나오기도 못 하던 문제).
    #   지금 자리 여유 > 0 (안 겹침) 이고 명령 방향으로 2 cm 갔을 때 여유가 2 mm 넘게 커지면: 최소 속도로 움직임 허용
    away = False
    nvel = float(np.linalg.norm(vel))
    _tol = D.get("tol_xy") or PRM["tol_xy"]                      # [2026-12-04 A안] 이동별 도착 기준 ([이전] PRM["tol_xy"] 고정)
    if AUTO["mode"] == "wheel" and nvel > 1e-6 and remain > _tol:
        dvec = vel / nvel
        c_now = footprint_clear(grid, (x, y, th), K["r_base"], nose=nose)
        c_step = footprint_clear(grid, (x + dvec[0] * 0.02, y + dvec[1] * 0.02, th), K["r_base"], nose=nose)
        away = c_now > 0.0 and c_step > c_now + 0.002
        if away:
            sc = max(sc, min(1.0, PRM["v_min"] / max(D["vmax"], 1e-3)))
    D["away"] = away
    D["min_clear"] = min(D.get("min_clear", 9.0), clr)
    if sc <= 0.0:
        D["stopped"] = True
        D["sc"] = 0.0
        D["blocked_t"] += dt
        _actuate(np.zeros(2), 0.0, dt, emergency=True)
        D["v"] = 0.0
        if D["blocked_t"] > 1.5:
            D["status"] = "blocked"
            log("nav blocked", tag=D["tag"], clear=round(clr, 3))
            log("blocked breakdown", tag=D["tag"], **clear_breakdown((x, y, th), nose))   # [수정] 진단 ([원본] 없음)
        return
    D["stopped"] = False
    if sc * D["vmax"] < PRM["v_creep"]:
        # 정지선 바로 위에서 아주 느리게 기어가는 상태: 실제 바퀴(관성/미끄러짐)로는 거의 안 움직여 영원히 머문다
        # (가짜 시뮬 v6 에서 확인) -> 막힘으로 세어 다시 계획하게 한다
        D["blocked_t"] += dt
        if D["blocked_t"] > 1.5:
            D["status"] = "blocked"
            _actuate(np.zeros(2), 0.0, dt, emergency=True)
            log("nav blocked (creep)", tag=D["tag"], clear=round(clr, 3))
            log("blocked breakdown", tag=D["tag"], **clear_breakdown((x, y, th), nose))   # [수정] 진단 ([원본] 없음)
            return
    else:
        D["blocked_t"] = max(0.0, D["blocked_t"] - 0.5 * dt)
    # 감속 비율은 출력에만 곱한다 (속도 상태에 곱하면 매 스텝 줄어 멈춰 버림 - 검증에서 확인)
    sc = min(sc, D.get("sc", 0.0) + _amax / max(D["vmax"], 1e-3) * dt)   # 비율도 가속 한도 안에서 올림
    D["sc"] = sc
    D["v"] = v
    w_out = w * max(sc, 0.5)
    # [수정] 회전 데드밴드: 실측 |w|<0.15 rad/s 는 바퀴가 롤러 저항을 못 이겨 거의 안 돎 (0.10->0.023, 0.15->0.117 rad/s).
    #        w=1.5*오차 라 5.7 도 미만 오차가 영원히 남았다 (실행 3회차 align 4.9 도, around2 2.9 도에서 정지).
    if AUTO["mode"] == "wheel" and abs(eyaw) > PRM["tol_yaw"] and 0.0 < abs(w_out) < PRM["w_min"]:
        w_out = math.copysign(PRM["w_min"], w_out)
    vel_out = vel * sc
    # [수정] 직진 데드밴드: 실측 |v|<0.03 m/s 는 바퀴가 거의 안 돎 (0.01->0.000, 0.02->0~0.014, 0.03->0.026 m/s).
    #        목표 근처 감속(sqrt(2ad)) x 여유 감속(sc) 으로 명령이 0.015 m/s 까지 떨어져 1.7 cm 앞에서 몇 분간 정지 (UI 연동 1회차 pre_grasp).
    #        정지 판단(sc<=0)은 위에서 이미 했으므로, 움직여도 되는 경우에만 최소 크기로 올린다.
    #        단, 장애물 여유가 정지선(lo) + v_min_clear 보다 클 때만 올린다. 장애물 가까이(감속 띠)에서 올리면
    #        다시 스캔한 문 모서리가 정지선 안으로 들어와 끼임 -> 어느 쪽으로도 못 감 (UI 연동 2회차 조수석, 여유 3 mm).
    #        그 띠에서 명령이 데드밴드 아래면 기어가기와 같이 막힘으로 세어 다시 계획한다.
    n_v = float(np.linalg.norm(vel_out))
    if AUTO["mode"] == "wheel" and remain > _tol and 0.0 < n_v < PRM["v_min"]:
        # [2026-12-04 사용자 승인 "코드만 바꿔"] 기준 lo + v_min_clear (7 cm) 그대로, 여유를 실제 점 거리(clr_pts)로 잼. 격자는 5 cm 칸이라
        #   실제보다 1~3 cm 짧게 봐 계획(base_clear)과 어긋남. 정지(sc<=0)는 위에서 격자 clr 로 이미 판단 -> 정지선 2 cm 는 그대로 보수적.
        #   [직전] if clr > lo + PRM["v_min_clear"] or away:
        if clr_pts > lo + PRM["v_min_clear"] or away:                # [복사본 접근 3번] 멀어지는 중이면 최소 속도 허용
            vel_out = vel_out * (PRM["v_min"] / n_v)
        else:
            D["blocked_t"] += dt
            if D["blocked_t"] > 1.5:
                D["status"] = "blocked"
                _actuate(np.zeros(2), 0.0, dt, emergency=True)
                log("nav blocked (deadband near obstacle)", tag=D["tag"], clear=round(clr, 3), clear_pts=round(clr_pts, 3))
                log("blocked breakdown", tag=D["tag"], **clear_breakdown((x, y, th), nose))   # [수정] 진단 ([원본] 없음)
                return
    _actuate(vel_out, w_out, dt)
    # [원본] _actuate(vel * sc, w * max(sc, 0.5), dt)
    if remain < _tol and abs(eyaw) < PRM["tol_yaw"]:
        D["done"] = True
        D["status"] = "done"
        gp = D["path"][-1]
        AUTO["hold"] = (float(gp[0]), float(gp[1]), D["yaw"])   # 도착 후 위치 피드백으로 목표 자세 유지 (미끄러짐 보정)
        _actuate(np.zeros(2), 0.0, dt)
        if AUTO["mode"] != "wheel" and not AUTO.get("frictionless"):
            wheel_brake(True)


# ----------------------------------------------------------------------------------------------
# Lynx (안전거리 추종 / 경로 이동)
# ----------------------------------------------------------------------------------------------
def lynx_follow():
    AUTO["lynx"] = dict(mode="follow", v=0.0)
    AUTO.pop("lynx_follow_cmd", None)


def lynx_follow_command():
    command = AUTO.get("lynx_follow_cmd")
    if command is not None and AUTO.get("t", 0.0) - command[0] <= 0.5 and any(command[1:]):   # [수정 2026-12-03] 시뮬 시간 ([원본] time.monotonic())
        return command[1:]
    return None


def lynx_goto(path, final_yaw, *, require_follow=False):
    AUTO["lynx"] = dict(mode="goto", path=[np.asarray(p, float) for p in path], yaw=final_yaw, v=0.0,
                        done=False, status="run", require_follow=require_follow)


def lynx_back(dist, v=0.12):
    """Lynx 를 바라보는 방향 반대로 곧게 후진 (뒤쪽 여유 확인)."""
    lp = lynx_pose()
    AUTO["lynx"] = dict(mode="back", start=np.array(lp[:2]), dist=dist, vb=v, v=0.0, status="run")


def lynx_hold(backoff=True):
    """backoff=False: 회수 위치에 불려 와 선 경우 (작업 반경 안이 정상)."""
    AUTO["lynx"] = dict(mode="hold", v=0.0, backoff=backoff)


def _lynx_body_clear(pose_xy_th):
    """Lynx 앞쪽 끝 점의 정적 지도 여유 (차/문)."""
    G = AUTO["geo"]
    x, y, th = pose_xy_th
    front = np.array([x, y]) + rot2(th) @ np.array([G["lynx_hi"][0], 0.0])
    half_w = (G["lynx_hi"][1] - G["lynx_lo"][1]) / 2
    return AUTO["grid"].clearance(front) - half_w


def _lynx_step(dt):
    link = globals().get("lynx_handover")
    if link is not None and link.controller is not None:
        link.step()
        return
    L = AUTO.get("lynx")
    if not L:
        return
    lp = lynx_pose()
    sx, sy, _ = base_pose2d()
    G = AUTO["geo"]
    d = math.hypot(lp[0] - sx, lp[1] - sy)
    AUTO["_lk"] = AUTO.get("_lk", 0) + 1
    if AUTO["_lk"] % 10 == 0:
        AUTO.setdefault("follow_log", []).append((round(AUTO["t"], 2), round(d, 3), L["mode"], AUTO.get("work", False),
                                                  round(AUTO.get("s_speed", 0.0), 3)))
    if AUTO.get("work") and d < AUTO["r_work"] and L["mode"] != "goto" and L.get("backoff", True):
        AUTO["work_violation"] = AUTO.get("work_violation", 0) + 1
    v_cmd, w_cmd = 0.0, 0.0
    follow_cmd = lynx_follow_command()
    if L["mode"] == "follow":
        if follow_cmd is None:
            L["why"] = "waiting_for_vision_motion"
        elif AUTO.get("work") or d < PRM["follow_min"]:
            L["why"] = "keep_clear"
        else:
            L["why"] = "rgbd"
            v_cmd = float(np.clip(follow_cmd[0], 0.0, PRM["lynx_vmax"]))
            w_cmd = float(np.clip(follow_cmd[1], -PRM["lynx_wmax"], PRM["lynx_wmax"]))
    elif L["mode"] == "back":
        moved = float(np.linalg.norm(np.array(lp[:2]) - L["start"]))
        G_ = AUTO["geo"]
        rear = np.array(lp[:2]) - np.array([math.cos(lp[2]), math.sin(lp[2])]) * (-G_["lynx_lo"][0] + 0.10)
        half_w = (G_["lynx_hi"][1] - G_["lynx_lo"][1]) / 2
        rear_blocked = AUTO["grid"].clearance(rear) - half_w < 0.05
        if moved >= L["dist"] or rear_blocked:
            L["status"] = "done" if moved >= L["dist"] else "blocked"
            robot2.wheels(0.0, 0.0)
        else:
            robot2.wheels(-L["vb"], 0.0)
        return
    elif L["mode"] == "hold":
        if L.get("backoff", True) and AUTO.get("work") and d < AUTO["r_work"]:
            back = (lp[0] - math.cos(lp[2]) * 0.3, lp[1] - math.sin(lp[2]) * 0.3)
            away = (lp[0] - sx) * math.cos(lp[2]) + (lp[1] - sy) * math.sin(lp[2]) < 0   # Stretch 가 앞쪽
            if away and AUTO["grid"].clearance(back) > AUTO["geo"]["r_lynx"] * 0.6:
                robot2.wheels(-0.08, 0.0)
                L["v"] = 0.0
                return
    elif L["mode"] == "goto" and L["status"] == "run":
        if L.get("require_follow") and follow_cmd is None:
            L.update(status="vision_lost", v=0.0)
            robot2.wheels(0.0, 0.0)
            return
        tgt, remain, _ = lookahead_point(L["path"], np.array(lp[:2]), 0.4)
        gap = d - AUTO["kin"]["r_base"] - _lynx_extent_toward(lp, (sx, sy))
        # [수정] 도착 히스테리시스: 최종 회전 단계에 들어간 뒤에는 10 cm 넘게 밀릴 때만 다시 접근.
        #        스키드 스티어 제자리 회전으로 중심이 3 cm 넘게 밀리면 목표점 쪽 회전(w=0.8)과 최종 yaw 회전을
        #        계속 오가 90 s 시간 초과 (실행 4회차 call_lynx, yaw 1.30<->1.25 반복)
        if remain > (PRM["lynx_rearrive"] if L.get("final_turn") else 0.03):
            L["final_turn"] = False
        # [원본] if remain > 0.03:
            v_cmd, w_cmd, _ = diff_cmd(lp, tgt, vmax=min(PRM["lynx_vmax"], 0.5 * remain + 0.05), wmax=PRM["lynx_wmax"])
            if gap < PRM["gap_min"] and v_cmd > 0:
                v_cmd = 0.0
                L["status"] = "gap_stop"
                log("lynx stopped by gap", gap=round(gap, 3))
        else:
            L["final_turn"] = True                                  # [수정] 최종 회전 단계 표시
            e = wrap(L["yaw"] - lp[2])
            if abs(e) < math.radians(2):
                L["status"] = "done"
            else:
                w_cmd = float(np.clip(2.0 * e, -0.5, 0.5))
    need = 0.12 if L["mode"] == "follow" else 0.03                     # 따라갈 때는 좁은 곳(문 사이/벽 옆)에 들어가지 않음
    if v_cmd > 0 and _lynx_body_clear((lp[0] + math.cos(lp[2]) * 0.15, lp[1] + math.sin(lp[2]) * 0.15, lp[2])) < need:
        v_cmd = 0.0                                              # 차/문에 닿기 전에 멈춤
        L["blocked_t"] = L.get("blocked_t", 0.0) + dt
        if L["mode"] == "goto" and L["blocked_t"] > 3.0 and L.get("status") == "run":
            L["status"] = "blocked"
            log("lynx blocked on its path")
    else:
        L["blocked_t"] = 0.0
    L["v"] = float(np.clip(v_cmd, L["v"] - PRM["lynx_amax"] * dt, L["v"] + PRM["lynx_amax"] * dt)) if v_cmd > 0 else 0.0
    robot2.wheels(L["v"], w_cmd)


def _lynx_extent_toward(lp, target_xy):
    """Lynx 중심에서 target 방향으로 몸체(바구니 포함) 끝까지 거리."""
    G = AUTO["geo"]
    d = np.asarray(target_xy, float) - np.array(lp[:2])
    dl = rot2(-lp[2]) @ (d / max(np.linalg.norm(d), 1e-9))
    tx = (G["lynx_hi"][0] if dl[0] > 0 else -G["lynx_lo"][0]) / max(abs(dl[0]), 1e-6)
    ty = (G["lynx_hi"][1] if dl[1] > 0 else -G["lynx_lo"][1]) / max(abs(dl[1]), 1e-6)
    return float(min(tx, ty))


# ----------------------------------------------------------------------------------------------
# 콜백 묶음
# ----------------------------------------------------------------------------------------------
def _auto_step(dt):
    try:
        AUTO["t"] = AUTO.get("t", 0.0) + dt
        T_["sim_t"] = AUTO["t"]
        x, y, th = base_pose2d()
        prev = AUTO.get("s_prev")
        if prev is not None:
            AUTO["s_speed"] = 0.8 * AUTO.get("s_speed", 0.0) + 0.2 * math.hypot(x - prev[0], y - prev[1]) / max(dt, 1e-6)
        AUTO["s_prev"] = (x, y)
        refresh_lynx_observation()
        if AUTO.get("close_follow_guard") and not close_follow_motion_ready():
            drive = AUTO.get("drive")
            if drive is not None and drive["status"] == "run":
                drive["v"] = 0.0
                drive["blocked_t"] = 0.0
                paused_at = AUTO.setdefault("close_follow_paused_at", AUTO["t"])
                if AUTO["t"] - paused_at >= 12.0:
                    drive["status"] = "lynx_wait_timeout"
            AUTO["hold"] = (x, y, th)
            if AUTO["mode"] == "wheel":
                holo_drive(0.0, 0.0, 0.0, dt, emergency=True)
        elif AUTO.get("escape"):                                     # 좁은 자리 빠져나오기
            AUTO.pop("close_follow_paused_at", None)
            _escape_step(dt)                                         #        이 동안 _drive_step(정지 유지 _hold)이 명령을 덮어쓰지 않게 건너뜀
        else:
            AUTO.pop("close_follow_paused_at", None)
            _drive_step(dt)
        # [원본] _drive_step(dt)
        _lynx_step(dt)
        _record(x, y, th)
    except Exception as e:                                       # 콜백 예외는 한 번만 기록하고 멈춘다
        import traceback
        AUTO["cb_error"] = traceback.format_exc()
        AUTO["drive"] = None
        AUTO["lynx"] = None
        if AUTO.get("lynx_visual"):
            from contextlib import suppress
            with suppress(Exception):
                lynx_handover.stop_motion()
            with suppress(Exception):
                holo_drive(0.0, 0.0, 0.0, dt, emergency=True)
        print("[auto] callback error:", e)


# [수정] 복구 동작: 정지선(stop_clear) 안쪽에 들어간 상태에서는 어떤 경로도 출발할 수 없다
#        (JT128 1회차: 반대편 마지막 접근(final, 정지선 1.5 cm)으로 펜더 1.5 cm 앞에 선 뒤 다음 이동이 계속 막힘).
#        여유가 가장 커지는 방향으로 천천히 빠져나온다. 여유가 줄어들면 바로 멈춘다. ([원본] 없음)
def escape_dir(step=0.08, n_dir=16):
    """현재 자리에서 step 만큼 옮겼을 때 몸체 여유가 가장 큰 방향 (월드 단위 벡터), 그때 여유, 지금 여유."""
    K = AUTO["kin"]
    x, y, th = base_pose2d()
    nose = nose_now()
    c0 = footprint_clear(AUTO["grid"], (x, y, th), K["r_base"], nose=nose)
    best = (None, c0)
    for k in range(n_dir):
        a = 2 * math.pi * k / n_dir
        d = np.array([math.cos(a), math.sin(a)])
        c = footprint_clear(AUTO["grid"], (x + step * d[0], y + step * d[1], th), K["r_base"], nose=nose)
        c = min(c, lynx_rect_clear((x + step * d[0], y + step * d[1]), K["r_base"]) - 0.03)
        if c > best[1] + 1e-3:
            best = (d, c)
    return best[0], best[1], c0


def escape_start(v=0.06, t_max=3.0, extra=0.04):
    d, c1, c0 = escape_dir()
    if d is None:
        return False
    AUTO["escape"] = dict(d=d, v=v, t_end=AUTO["t"] + t_max, target=PRM["stop_clear"] + extra, c=c0, status="run")
    log("escape start", dir=np.round(d, 2).tolist(), clear_now=round(c0, 3), clear_step=round(c1, 3))
    return True


def _escape_step(dt):
    E = AUTO["escape"]
    K = AUTO["kin"]
    x, y, th = base_pose2d()
    c = footprint_clear(AUTO["grid"], (x, y, th), K["r_base"], nose=nose_now())
    if c >= E["target"] or AUTO["t"] > E["t_end"] or c < E["c"] - 0.01:
        _actuate(np.zeros(2), 0.0, dt)
        E["status"] = "done" if c >= E["target"] else "fail"
        E["c_end"] = c
        AUTO["escape"] = None
        AUTO["escape_last"] = E
        log("escape end", status=E["status"], clear=round(c, 3))
        return
    E["c"] = max(E["c"], c)
    _actuate(E["d"] * E["v"], 0.0, dt)


def _record(x, y, th, period=0.25):
    """디버그용 궤적: 0.25 s 마다 두 로봇 자세, 관절, 기울기, 주행 상태, 장애물 여유."""
    t = AUTO.get("t", 0.0)
    if t - AUTO.get("_rec_t", -1.0) < period:
        return
    AUTO["_rec_t"] = t
    q = q_named()
    D = AUTO.get("drive") or {}
    L = AUTO.get("lynx") or {}
    lp = robot2.pose2d()
    held = AUTO.get("held") or {}
    tr = AUTO.setdefault("traj", [])
    tr.append(dict(t=round(t, 2), state=AUTO.get("state"), door=AUTO.get("door_tag"),
                   s=[round(x, 3), round(y, 3), round(th, 4)], tilt=round(tilt_deg(), 2),
                   lift=round(q["lift_joint"], 3), ext=round(sum(q[j] for j in ARM_J), 3),
                   grip=round(q["gripper_finger_left_joint"], 3),
                   drive=D.get("status"), tag=D.get("tag"), clr=round(D.get("min_clear", 9.0), 3), v=round(D.get("v", 0.0), 3),
                   lynx=[round(lp[0], 3), round(lp[1], 3), round(lp[2], 4)], lmode=L.get("mode"), lstat=L.get("status"),
                   lwhy=L.get("why"), held=held.get("prim"), mode=AUTO.get("mode"),
                   cmd=[round(float(c), 3) for c in holo_cmd_now()],
                   wg=[int(v) for v in wheels_grounded().values()]))
    if len(tr) > 40000:
        del tr[:10000]


def start_callbacks():
    from omni.physx import get_physx_interface
    ensure_stepper()                                              # stretch.py 관절 보간/운동학적 부착
    robot2.R2["goal"] = None                                      # robot2 자체 goto 끄기 (여기서 바퀴 명령)
    robot2.ensure2()
    AUTO["sub"] = get_physx_interface().subscribe_physics_step_events(_auto_step)


async def sim_wait(pred, timeout=60.0, poll=1):
    """시뮬레이션 시간으로 조건을 기다린다. 반환: 조건 성립 여부."""
    import time
    import omni.kit.app
    app = omni.kit.app.get_app()
    t0 = AUTO.get("t", 0.0)
    w0 = time.time()
    while not pred():
        if time.time() - w0 > max(120.0, timeout * 20):
            raise RuntimeError("시뮬레이션 시간이 흐르지 않음 (재생 중인지 확인)")
        if AUTO.get("abort_req"):
            raise RuntimeError("사용자 중단")
        if AUTO.get("cb_error"):
            raise RuntimeError("콜백 오류:\n" + AUTO["cb_error"])
        if AUTO.get("t", 0.0) - t0 > timeout:
            return False
        for _ in range(poll):
            await app.next_update_async()
    return True


async def sim_sleep(sec):
    t0 = AUTO.get("t", 0.0)
    await sim_wait(lambda: AUTO.get("t", 0.0) - t0 >= sec, timeout=sec + 5)


async def joints(**targets_kw):
    """move() 후 끝날 때까지 기다림.
    v6: 리프트를 움직이면 목표 오차 5 mm 이하가 될 때까지 기다린 다음 팔을 움직인다.
        리프트와 팔을 한 번에 주면: 팔을 접는 경우 팔 먼저 -> 리프트, 펴는 경우 리프트(정착) -> 팔."""
    vlin = targets_kw.pop("vlin", 0.15)
    vrot = targets_kw.pop("vrot", 0.8)
    q = q_named()
    lift_t = targets_kw.get("lift_joint")
    arm_keys = [k for k in targets_kw if k.startswith("arm_l")]
    if lift_t is not None and arm_keys and abs(lift_t - q["lift_joint"]) > PRM["lift_tol"]:
        arm_part = {k: targets_kw.pop(k) for k in arm_keys}
        retract = sum(arm_part.values()) <= sum(q[k] for k in arm_keys) + 1e-4
        if retract:
            ok = await joints(vlin=vlin, vrot=vrot, **arm_part)
            return await joints(vlin=vlin, vrot=vrot, **targets_kw) and ok
        ok = await joints(vlin=vlin, vrot=vrot, **targets_kw)
        return await joints(vlin=vlin, vrot=vrot, **arm_part) and ok
    move(vlin=vlin, vrot=vrot, **targets_kw)
    # [수정 2026-12-04 사용자 "다 고치자"] 팔·리프트가 움직이는 동안에도 기울기를 본다 (주행 중에만 보던 것). 넘으면 그 자리에서 멈추고 False.
    #   12-04: 리프트가 내려가며 손이 문턱을 눌러 89° 까지 넘어가는 동안 아무도 멈추지 않음. [이전] ok = await sim_wait(lambda: T_.get("traj_done"), timeout=30)
    _t0 = tilt_deg()
    ok = await sim_wait(lambda: T_.get("traj_done") or (tilt_deg() > PRM["tilt_stop_deg"] and tilt_deg() > _t0 + 1.0), timeout=30)
    if not T_.get("traj_done") and tilt_deg() > PRM["tilt_stop_deg"]:
        _q = q_named()
        move(vlin=vlin, vrot=vrot, **{k: float(_q[k]) for k in targets_kw})
        log("팔 동작 중 기울어짐 -> 멈춤", tilt=round(tilt_deg(), 1), cmd={k: round(float(v), 3) for k, v in targets_kw.items()})
        await sim_sleep(0.3)
        return False
    if lift_t is not None:
        settled = await sim_wait(lambda: abs(q_named()["lift_joint"] - lift_t) <= PRM["lift_tol"], timeout=5.0)
        if not settled:
            log("lift not settled", target=round(lift_t, 4), now=round(q_named()["lift_joint"], 4))
    await sim_sleep(0.2)
    return ok


# ----------------------------------------------------------------------------------------------
# 에셋 확인 (재생 중): 질량 / 게인 / DOF
# ----------------------------------------------------------------------------------------------
def asset_check_runtime():
    """get_body_masses 합 약 58.6 kg, 리프트 아래 합 4.90 kg, DOF 61(롤러 48), 게인 = omni_gains.py 를 출력/기록."""
    out = dict(ok=True, problems=[])
    try:
        a = art()
        names = list(a.dof_names)
        nroll = sum("_roller_" in n for n in names)
        out["dof"], out["rollers"] = len(names), nroll
        if len(names) != 61 or nroll != 48:
            out["problems"].append("DOF %d (롤러 %d) - 기대 61 (48)" % (len(names), nroll))
        V = a._articulation_view
        bn = list(V.body_names)
        bm = np.asarray(V.get_body_masses()).reshape(-1)
        M = dict(zip(bn, bm))
        out["mass_total"] = round(float(bm.sum()), 3)
        below = _links_below("lift_link")
        out["mass_below_lift"] = round(float(sum(M.get(n, 0.0) for n in below)), 3)
        heavy = [n for n, m in M.items() if abs(m - 1.0) < 1e-6]
        if abs(out["mass_total"] - 58.58) > 0.2:
            out["problems"].append("총질량 %.2f kg (기대 58.6)" % out["mass_total"])
        if abs(out["mass_below_lift"] - 4.905) > 0.05:
            out["problems"].append("리프트 아래 %.3f kg (기대 4.90)" % out["mass_below_lift"])
        if heavy:
            out["problems"].append("1 kg 가짜 질량 링크 %d개 %s" % (len(heavy), heavy[:5]))
        ns = _gain_table()
        if ns:
            idx = {k: i for i, k in enumerate(names)}
            kp, kd = [np.asarray(x).reshape(-1) for x in V.get_gains()]
            fm = np.asarray(V.get_max_efforts()).reshape(-1)
            for n, (k, d, f, _arm) in ns["GAINS"].items():
                i = idx[n]
                if abs(kp[i] - k) > 0.01 * k or abs(kd[i] - d) > 0.01 * d or abs(fm[i] - f) > 0.01 * f:
                    out["problems"].append("게인 다름 %s kp %.1f/%.1f kd %.2f/%.2f f %.1f/%.1f" % (n, kp[i], k, kd[i], d, fm[i], f))
            rol = [i for n, i in idx.items() if "_roller_" in n]
            if rol and (kp[rol].max() > 0 or kd[rol].max() > 0):
                out["problems"].append("롤러에 구동이 있음")
    except Exception as e:
        out["problems"].append("확인 실패: %s" % e)
    out["ok"] = not out["problems"]
    AUTO["asset_check"] = out
    print("[asset] 총질량 %s kg (기준 58.6), 리프트 아래 %s kg (기준 4.90), DOF %s (롤러 %s) -> %s" % (
        out.get("mass_total"), out.get("mass_below_lift"), out.get("dof"), out.get("rollers"),
        "OK" if out["ok"] else out["problems"]))
    return out


def _links_below(link):
    """관절 트리에서 link 와 그 아래 모든 링크 이름 (USD 관절에서 읽음)."""
    from pxr import UsdPhysics
    import omni.usd
    st = omni.usd.get_context().get_stage()
    child = {}
    for p in st.GetPrimAtPath(ROOT + "/joints").GetChildren():
        j = UsdPhysics.Joint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if b0 and b1:
            child.setdefault(b0[0].name, []).append(b1[0].name)
    out, stack = [], [link]
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(child.get(n, []))
    return out
