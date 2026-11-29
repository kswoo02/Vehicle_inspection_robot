"""로봇 에셋 확인 [확정 RobotAsset]: 게인은 USD 에 들어 있으므로 쓰지 않고 omni_gains.py 와 비교만 함.

재생 전: apply_finger_friction (손가락 재질, USD 에 없음)
재생 후: compare_gains (강성·감쇠·최대 힘, 바퀴 속도 구동, 롤러 구동 없음), mass_report (총질량, 리프트 아래 질량)
"""
import importlib.util
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from .config import ASSET, NAMES, FINGER


def _stage():
    import omni.usd
    return omni.usd.get_context().get_stage()


def load_gains():
    """v6 scripts/omni_gains.py (게인 유일한 기준)"""
    spec = importlib.util.spec_from_file_location("omni_gains", ASSET.path(ASSET.gains_module_dir + "/omni_gains.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def apply_torsional_patch(robot_root, item_root="/World/Items", radius=0.01, names=NAMES):
    """[확정 2026-11-29] 실행 중 스테이지에서만: 손가락 링크와 물품의 충돌체에 torsionalPatchRadius (원본 에셋 수정 없음). 반환: 적용한 충돌체 수"""
    from pxr import PhysxSchema
    st = _stage()
    n = 0
    roots = [str(p.GetPath()) for p in Usd.PrimRange(st.GetPrimAtPath(robot_root)) if p.GetName() in names.finger_links]
    # [확정 2026-11-29] 손가락 링크 아래 인스턴스 프림을 실행 중 스테이지에서만 인스턴스 해제 (원본 로봇 USD 수정 없음) -> 충돌체에 값 적용 가능
    for r in roots:
        for c in list(Usd.PrimRange(st.GetPrimAtPath(r))):
            if c.IsInstance():
                c.SetInstanceable(False)
    if st.GetPrimAtPath(item_root):
        roots.append(item_root)
    for r in roots:
        for c in Usd.PrimRange(st.GetPrimAtPath(r), Usd.TraverseInstanceProxies()):
            if c.HasAPI(UsdPhysics.CollisionAPI) and not c.IsInstanceProxy():
                api = PhysxSchema.PhysxCollisionAPI.Apply(c)
                api.CreateTorsionalPatchRadiusAttr().Set(float(radius))
                api.CreateMinTorsionalPatchRadiusAttr().Set(float(radius))
                n += 1
    return n


def set_finger_approximation(robot_root, approx, names=NAMES):
    """[확정 2026-11-29] 실행 중 스테이지에서만 손가락 6 개 충돌체의 physics:approximation 을 바꿈 (원본 로봇 USD 수정 없음).
    반환: {충돌체 경로 끝: 다시 읽은 값}"""
    st = _stage()
    out = {}
    links = set(names.finger_links) | {"aruco_fingertip_left_link", "aruco_fingertip_right_link"}
    if approx == "convexHull":                                # 원래 값: 바꾸지 않고 다시 읽기만
        for p in Usd.PrimRange(st.GetPrimAtPath(robot_root), Usd.TraverseInstanceProxies()):
            if p.GetName() in links:
                for c in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
                    if c.HasAPI(UsdPhysics.CollisionAPI):
                        a = c.GetAttribute("physics:approximation")
                        out["/".join(str(c.GetPath()).split("/")[-3:])] = a.Get() if a else None
        return out
    for p in Usd.PrimRange(st.GetPrimAtPath(robot_root)):     # [버그 수정] 인스턴스 해제를 먼저 (안 하면 하위 충돌체를 못 바꿈)
        if p.GetName() in links:
            for c in list(Usd.PrimRange(p)):
                if c.IsInstance():
                    c.SetInstanceable(False)
    for p in Usd.PrimRange(st.GetPrimAtPath(robot_root)):
        if p.GetName() not in links:
            continue
        for c in list(Usd.PrimRange(p)):
            if c.HasAPI(UsdPhysics.CollisionAPI) and not c.IsA(UsdGeom.Mesh):
                # 충돌 API 가 메시의 부모 Xform 에 붙어 있어 PhysX 조회가 INVALID_PARSING -> 실행 중 스테이지에서만 자식 Mesh 로 옮김
                meshes = [m for m in Usd.PrimRange(c) if m.IsA(UsdGeom.Mesh)]
                for m in meshes:
                    UsdPhysics.CollisionAPI.Apply(m)
                    UsdPhysics.MeshCollisionAPI.Apply(m).CreateApproximationAttr().Set(approx)
                    out["/".join(str(m.GetPath()).split("/")[-4:])] = m.GetAttribute("physics:approximation").Get()
                if meshes:
                    c.RemoveAPI(UsdPhysics.MeshCollisionAPI)
                    c.RemoveAPI(UsdPhysics.CollisionAPI)
            elif c.IsA(UsdGeom.Mesh) and c.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(c).CreateApproximationAttr().Set(approx)
                out["/".join(str(c.GetPath()).split("/")[-4:])] = c.GetAttribute("physics:approximation").Get()
    return out


def couple_fingers(robot_root, gearing=-1.0, log=print):
    """[확정 2026-11-29] 실행 중 스테이지에서만: 오른손가락 관절에 PhysxMimicJointAPI(rotZ, 기준 = 왼손가락 관절), 오른손가락 구동 제거.
    반환: 다시 읽은 값 dict"""
    from pxr import PhysxSchema
    st = _stage()
    jl = jr = None
    for p in Usd.PrimRange(st.GetPrimAtPath(robot_root)):
        if p.GetName() == "gripper_finger_left_joint":
            jl = p
        elif p.GetName() == "gripper_finger_right_joint":
            jr = p
    if jl is None or jr is None:
        return dict(error="손가락 관절 없음")
    m = PhysxSchema.PhysxMimicJointAPI.Apply(jr, "rotZ")
    m.CreateReferenceJointRel().SetTargets([jl.GetPath()])
    m.CreateReferenceJointAxisAttr().Set("rotZ")
    m.CreateGearingAttr().Set(float(gearing))
    m.CreateOffsetAttr().Set(0.0)
    jr.RemoveAPI(UsdPhysics.DriveAPI, "angular")
    return dict(mimic_on=str(jr.GetPath()).split("/")[-1], reference=[str(t).split("/")[-1] for t in m.GetReferenceJointRel().GetTargets()],
                gearing=m.GetGearingAttr().Get(), offset=m.GetOffsetAttr().Get(), right_drive=jr.HasAPI(UsdPhysics.DriveAPI, "angular"),
                left_drive=jl.HasAPI(UsdPhysics.DriveAPI, "angular"))


def read_torsional_patch(robot_root, item_root="/World/Items", names=NAMES):
    """확인용: 손가락·물품 충돌체에서 torsionalPatchRadius 를 다시 읽음 -> {충돌체 경로 끝: 값}"""
    from pxr import PhysxSchema
    st = _stage()
    out = {}
    roots = [str(p.GetPath()) for p in Usd.PrimRange(st.GetPrimAtPath(robot_root)) if p.GetName() in names.finger_links] + [item_root]
    for r in roots:
        for c in Usd.PrimRange(st.GetPrimAtPath(r)):
            if c.HasAPI(UsdPhysics.CollisionAPI):
                a = c.GetAttribute("physxCollision:torsionalPatchRadius")
                out["/".join(str(c.GetPath()).split("/")[-3:])] = a.Get() if a and a.HasAuthoredValue() else None
    return out


def apply_finger_friction(robot_root, mat_cfg=FINGER, names=NAMES):
    """손가락 링크 충돌체에 마찰 재질 (인스턴스 프림이라 링크에 묶어 하위에 적용)"""
    st = _stage()
    mat = UsdShade.Material.Define(st, "/World/PhysicsMaterials/FingerRubber")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(mat_cfg.static_friction)
    pm.CreateDynamicFrictionAttr().Set(mat_cfg.dynamic_friction)
    pm.CreateRestitutionAttr().Set(0.0)
    from pxr import PhysxSchema
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set(mat_cfg.combine)   # [확정 2026-11-29] max
    n = 0
    for p in Usd.PrimRange(st.GetPrimAtPath(robot_root)):
        if p.GetName() in names.finger_links:
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
            n += 1
    return n


def compare_gains(art):
    """재생 후 articulation 의 실제 게인을 omni_gains.py 와 비교. 반환: 다른 항목 목록 (비면 일치)"""
    g = load_gains()
    V = art._articulation_view
    names = list(art.dof_names)
    idx = {n: i for i, n in enumerate(names)}
    kp, kd = [np.asarray(x).reshape(-1) for x in V.get_gains()]
    fm = np.asarray(V.get_max_efforts()).reshape(-1)
    bad = []
    for n, (k, d, f, _) in g.GAINS.items():
        i = idx[n]
        if abs(kp[i] - k) > 0.01 * k or abs(kd[i] - d) > 0.01 * d or abs(fm[i] - f) > 0.01 * f:
            bad.append(f"{n} kp {kp[i]:.1f}/{k} kd {kd[i]:.2f}/{d} f {fm[i]:.1f}/{f}")
    for n in (w for w in names if w.startswith("wheel_") and w.endswith("_joint") and "_roller_" not in w):
        i = idx[n]
        if kp[i] != 0 or abs(kd[i] - g.WHEEL_KD) > 0.01 or abs(fm[i] - g.WHEEL_TMAX) > 0.01:
            bad.append(f"{n} kp {kp[i]} kd {kd[i]:.2f} f {fm[i]:.1f}")
    rol = [i for n, i in idx.items() if "_roller_" in n]
    if rol and (kp[rol].max() > 0 or kd[rol].max() > 0):
        bad.append("롤러에 구동이 있음")
    return dict(dof=len(names), rollers=len(rol), mismatch=bad)


def links_below(joint_name, urdf_path=None):
    """URDF 트리에서 관절의 자식 링크와 그 아래 링크 전부"""
    root = ET.parse(urdf_path or ASSET.path(ASSET.urdf)).getroot()
    children, start = {}, None
    for j in root.findall("joint"):
        parent, child = j.find("parent").get("link"), j.find("child").get("link")
        children.setdefault(parent, []).append(child)
        if j.get("name") == joint_name:
            start = child
    out, stack = [], [start]
    while stack:
        l = stack.pop()
        out.append(l)
        stack += children.get(l, [])
    return out


def mass_report(art):
    """총질량, 리프트 아래 질량 (get_body_masses)"""
    V = art._articulation_view
    m = dict(zip(V.body_names, np.asarray(V.get_body_masses()).reshape(-1)))
    below = sum(m.get(n, 0.0) for n in links_below(NAMES.lift))
    total = float(sum(m.values()))
    return dict(total=round(total, 3), below_lift=round(float(below), 3),
                ok=abs(total - ASSET.total_mass) < ASSET.mass_tol and abs(below - ASSET.below_lift_mass) < ASSET.mass_tol)
