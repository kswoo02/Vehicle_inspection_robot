"""그리퍼 열기·닫기 방향 확인 (정지 상태, 1회): 손가락 관절 2개의 USD 한계, 명령 목표값, 실제 위치, 두 손끝 링크 사이 실제 거리.
목표 0.0 -> 0.344 -> 0.0 -> (argv 'pics' 면 벌림·닫음 손목 카메라 사진). 팔은 앞으로 조금 펴고 손목 아래로 숙여 손가락이 카메라에 보이게.
실행: PYTHONUNBUFFERED=1 <Isaac Sim>/python.sh tools/gripper_test.py <출력 폴더>"""
import math, os, sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.core.utils.extensions import enable_extension
for e in ("isaacsim.sensors.physics", "omni.replicator.core"):
    enable_extension(e)
app.update()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import numpy as np
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
from scene.build_scene import build_scene
sc = build_scene()
from sensors.cameras import RgbdCameras
cams = RgbdCameras(sc["robot"]); cams.create()
import omni.timeline, omni.usd
from pxr import Usd, UsdPhysics
from stretch_safe.config import NAMES
st = omni.usd.get_context().get_stage()
for p in Usd.PrimRange(st.GetPrimAtPath(sc["robot"])):
    if p.GetName() in NAMES.fingers:
        print("LIMIT", p.GetName(), "lower", p.GetAttribute("physics:lowerLimit").Get(), "upper", p.GetAttribute("physics:upperLimit").Get(),
              "axis", p.GetAttribute("physics:axis").Get(), "body0", UsdPhysics.Joint(p).GetBody0Rel().GetTargets(),
              "localRot0", p.GetAttribute("physics:localRot0").Get(), flush=True)
omni.timeline.get_timeline_interface().play()
for _ in range(30):
    app.update()
from stretch_safe.robot import RobotHandle
from omni.physx import get_physx_interface
px = get_physx_interface()
print("DBG play ok", flush=True)
rb = RobotHandle(sc["robot"]); rb.initialize()
print("DBG handle ok", rb.art.dof_names[:3], flush=True)
tips = [rb.find(n) for n in ("gripper_fingertip_left_link", "gripper_fingertip_right_link")]
def tip_dist():
    a, b = (np.array(px.get_rigidbody_transformation(t)["position"]) for t in tips)
    return float(np.linalg.norm(a - b))
def hold(names, vals, n=90):
    for _ in range(n):
        rb.command(names, vals)
        app.update()
print("DBG tips", tips, tip_dist(), flush=True)
# 팔 조금 펴고 손목 숙임 (손가락이 손목 카메라에 보이게)
arm = list(NAMES.arm)
hold(["lift_joint"] + arm + ["wrist_pitch_joint"], [0.6] + [0.05] * len(arm) + [0.0], 120)
import omni.replicator.core as rep
from PIL import Image
for label, tgt in (("시작(0.0)", 0.0), ("벌림 0.344", 0.344), ("닫음 0.0", 0.0), ("최대 0.5", 0.5), ("닫음 0.0 (2)", 0.0)):
    hold(list(NAMES.fingers), [tgt, tgt], 120)
    q = rb.joint_positions(list(NAMES.fingers))
    print(f"STEP {label}: 목표 [{tgt}, {tgt}] 실제 {np.round(q, 4).tolist()} 손끝 거리 {tip_dist() * 1000:.1f} mm", flush=True)
    if label.startswith(("벌림", "닫음 0.0 (2)")):
        rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False)
        img = cams.cams["wrist"].read()["rgb"]
        f = os.path.join(OUT, "gripper_" + ("open" if label.startswith("벌림") else "close") + ".png")
        Image.fromarray(np.asarray(img).astype(np.uint8)).save(f); print("IMG", f, flush=True)
os._exit(0)
