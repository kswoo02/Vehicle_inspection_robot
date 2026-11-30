# Stretch 4 옴니휠 USD 확인 한 번에 (Isaac Sim 5.1)
#
# 실행: ~/isaacsim/python.sh scripts/check_asset.py [--usd 경로]
# 다른 폴더(예: stretch_safe/)에서 실행하면 그 폴더의 profile.py 가 파이썬 표준 모듈을 가릴 수 있으니
# 이 스크립트가 있는 폴더나 홈에서 실행할 것.
#
# 확인 항목: 총질량 58.6 kg, 리프트 아래 4.90 kg, DOF 61, 게인 = omni_gains.py, 리프트 정지 하중 약 48 N,
#            손목 pitch 중력 토크 약 0.6 N·m, articulation root / 관절 prim 경로. 마지막 줄에 PASS/FAIL.

import argparse, os, sys
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--usd", default=os.path.join(here, "..", "usd", "stretch4_sg4_omni.usd"))
args = ap.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np, omni.usd
from pxr import UsdPhysics
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
sys.path.insert(0, here)
from omni_gains import GAINS, WHEEL_KD

w = World(physics_dt=1 / 120); w.scene.add_default_ground_plane()
add_reference_to_stage(os.path.abspath(args.usd), "/World/stretch")
st = omni.usd.get_context().get_stage()
art = next(str(p.GetPath()) for p in st.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
r = w.scene.add(SingleArticulation(art, name="r")); w.reset()
V = r._articulation_view
names = list(r.dof_names); idx = {k: i for i, k in enumerate(names)}
fails = []
def check(label, ok, msg):
    print(("  OK  " if ok else "  FAIL") + f" {label}: {msg}", flush=True)
    if not ok: fails.append(label)

check("articulation root", art == "/World/stretch/base_footprint", art)
jp = [str(p.GetPath()) for p in st.Traverse() if p.GetName() == "lift_joint"]
check("관절 prim 경로", jp == ["/World/stretch/joints/lift_joint"], str(jp))
check("DOF 수", len(names) == 61 and sum("_roller_" in n for n in names) == 48, f"{len(names)} (롤러 {sum('_roller_' in n for n in names)})")

bn = list(V.body_names); bm = np.asarray(V.get_body_masses()).reshape(-1); M = dict(zip(bn, bm))
check("총질량", abs(bm.sum() - 58.58) < 0.1, f"{bm.sum():.3f} kg (기준 58.58)")
heavy = [n for n, m in M.items() if abs(m - 1.0) < 1e-6]
check("1 kg 가짜 질량 링크", not heavy, f"{len(heavy)}개 {heavy[:5]}")

kp, kd = [np.asarray(x).reshape(-1) for x in V.get_gains()]
fm = np.asarray(V.get_max_efforts()).reshape(-1)
bad = []
for n, (k, d, f, _) in GAINS.items():
    i = idx[n]
    if abs(kp[i] - k) > 0.01 * k or abs(kd[i] - d) > 0.01 * d or abs(fm[i] - f) > 0.01 * f:
        bad.append(f"{n} kp {kp[i]:.1f}/{k} kd {kd[i]:.2f}/{d} f {fm[i]:.1f}/{f}")
for n in ("wheel_0_joint", "wheel_1_joint", "wheel_2_joint"):
    i = idx[n]
    if kp[i] != 0 or abs(kd[i] - WHEEL_KD) > 0.01: bad.append(f"{n} kp {kp[i]} kd {kd[i]}")
rol = [i for n, i in idx.items() if "_roller_" in n]
if kp[rol].max() > 0 or kd[rol].max() > 0: bad.append("롤러에 구동이 있음")
check("게인 = omni_gains.py", not bad, "일치" if not bad else "; ".join(bad))

ji = np.array([idx["lift_joint"]])
for _ in range(360):
    r.apply_action(ArticulationAction(joint_positions=np.array([0.5]), joint_indices=ji)); w.step(render=False)
e = r.get_measured_joint_efforts(); q = r.get_joint_positions()
check("리프트 정지 하중", 40 < e[idx["lift_joint"]] < 56, f"{e[idx['lift_joint']]:.1f} N (기준 약 48, 리프트 {q[idx['lift_joint']]:.4f} m)")
check("손목 pitch 중력 토크", abs(e[idx["wrist_pitch_joint"]]) < 1.0, f"{e[idx['wrist_pitch_joint']]:+.2f} N·m (기준 약 0.6)")

print("RESULT", "PASS" if not fails else "FAIL " + ", ".join(fails), flush=True)
os._exit(0 if not fails else 1)
