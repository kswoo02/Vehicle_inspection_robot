"""Surface Gripper (Isaac 5.1 공식 기능): 손가락 마찰 집기가 미끄러졌을 때만 씀 [확정]

재생 전에 실행 중 장면(메모리 스테이지)에만 만든다 (로봇 USD 수정 없음). 부착 관절은 꺼 둔 채로 두고,
손가락이 물품에 닿아 멈춘 것을 확인한 뒤에만 close() 한다.
설정값은 팀원 문열기 프로젝트 setup_stretch.py 와 같음 [기존]: 잡는 점 5 cm 뒤에서 앞(+x)으로 최대 12 cm 찾음.
5.1 헬퍼가 스키마 이름 대신 상수명 "ATTACHMENT_POINT_API" 를 붙이는 문제 [기존 확인] -> 올바른 이름으로 바꿈.
"""
import numpy as np

from .config import GRASP, NAMES


def create(stage, robot_root, cfg=GRASP):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from usd.schema.isaac import robot_schema as rs
    body = gc = None
    for p in Usd.PrimRange(stage.GetPrimAtPath(robot_root)):
        if p.GetName() == cfg.sg_body_link:
            body = p
        elif p.GetName() == NAMES.grasp_frame:
            gc = p
    if body is None or gc is None:
        raise RuntimeError("Surface Gripper: 그리퍼 링크를 찾지 못함")
    xc = UsdGeom.XformCache(0)
    Mb = np.array(xc.GetLocalToWorldTransform(body)).T
    Mg = np.array(xc.GetLocalToWorldTransform(gc)).T
    rel = np.linalg.inv(Mb) @ Mg
    app = rel[:3, 0] / np.linalg.norm(rel[:3, 0])           # 접근 방향 (잡는 점 x 축, 몸체 좌표)
    palm = rel[:3, 3] - app * cfg.sg_palm_back
    z = np.array([0, 0, 1.0])
    ax = np.cross(z, app); ang = float(np.degrees(np.arccos(np.clip(z @ app, -1, 1))))
    q = Gf.Rotation(Gf.Vec3d(*ax.tolist()), ang).GetQuat() if np.linalg.norm(ax) > 1e-6 else Gf.Quatd(1, 0, 0, 0)
    UsdGeom.Scope.Define(stage, cfg.sg_path.rsplit("/", 1)[0])
    sg = rs.CreateSurfaceGripper(stage, cfg.sg_path)
    sg.GetAttribute("isaac:maxGripDistance").Set(cfg.sg_max_dist)
    sg.GetAttribute("isaac:shearForceLimit").Set(cfg.sg_force_limit)
    sg.GetAttribute("isaac:coaxialForceLimit").Set(cfg.sg_force_limit)
    ap = UsdPhysics.Joint.Define(stage, cfg.sg_path.rsplit("/", 1)[0] + "/AttachPalm").GetPrim()
    rs.ApplyAttachmentPointAPI(ap)
    ap.RemoveAppliedSchema("ATTACHMENT_POINT_API")
    ap.AddAppliedSchema("IsaacAttachmentPointAPI")
    ap.GetAttribute("isaac:forwardAxis").Set("Z")
    ap.GetAttribute("isaac:clearanceOffset").Set(0.01)
    j = UsdPhysics.Joint(ap)
    j.CreateBody0Rel().SetTargets([body.GetPath()])
    j.CreateLocalPos0Attr(Gf.Vec3f(*palm.tolist())); j.CreateLocalRot0Attr(Gf.Quatf(q))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateExcludeFromArticulationAttr(True)
    j.CreateJointEnabledAttr(False)          # 비어 있을 때 켜 두면 손바닥이 월드에 고정됨 [기존 확인]
    for dof, (lo, hi) in {"transX": (1, -1), "transY": (1, -1), "transZ": (0, 0.01), "rotX": (-3, 3), "rotY": (-3, 3), "rotZ": (-3, 3)}.items():
        l = UsdPhysics.LimitAPI.Apply(ap, dof); l.CreateLowAttr(lo); l.CreateHighAttr(hi)
    for dof, (k, c) in {"transZ": (5000, 100), "rotX": (100, 0), "rotY": (100, 0), "rotZ": (10000, 0)}.items():
        d = UsdPhysics.DriveAPI.Apply(ap, dof); d.CreateStiffnessAttr(k); d.CreateDampingAttr(c)
    sg.GetRelationship("isaac:attachmentPoints").SetTargets([ap.GetPath()])
    return cfg.sg_path


class SurfaceGripperCtl:
    def __init__(self, cfg=GRASP):
        from isaacsim.robot.surface_gripper import _surface_gripper
        self.cfg = cfg
        self.iface = _surface_gripper.acquire_surface_gripper_interface()

    def close(self):
        self.iface.close_gripper(self.cfg.sg_path)

    def open(self):
        self.iface.open_gripper(self.cfg.sg_path)

    def status(self):
        try:
            return str(self.iface.get_gripper_status(self.cfg.sg_path))
        except Exception as e:                       # noqa: BLE001
            return f"상태 읽기 실패 {e!r}"

    def gripped(self):
        try:
            return list(self.iface.get_gripped_objects(self.cfg.sg_path))
        except Exception:                            # noqa: BLE001
            return []
