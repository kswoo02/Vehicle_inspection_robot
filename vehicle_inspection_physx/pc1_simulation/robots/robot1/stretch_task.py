"""Stretch 4 보조 기능: 접촉 감시, 바퀴 접지, 물품 자세(평가용) (stretch.py 를 먼저 exec).
[2026-12-01 정리, 복사본] 레거시 고정 좌표 집기·넘겨주기(run_grasp, run_handover, EXT_GRASP 등)와 kin_attach/attach 계열 삭제.

목표값은 모두 인식 결과(item_geometry)에서 계산한다.
잡는 점(패드 중앙) = 베이스 기준 (0.44 + 팔 길이, -0.0874, 0.1775 + 리프트)  [실측]
"""
import math

import numpy as np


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


SG_PATH = "/World/SurfaceGripper/Gripper"


def _sg():
    from isaacsim.robot.surface_gripper import _surface_gripper
    if "sg_iface" not in T_:
        T_["sg_iface"] = _surface_gripper.acquire_surface_gripper_interface()
    return T_["sg_iface"]


KIN_LINK = ROOT + "/quick_connect_interface_link"


