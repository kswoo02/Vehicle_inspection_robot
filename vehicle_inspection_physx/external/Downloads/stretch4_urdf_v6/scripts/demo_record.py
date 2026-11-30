# Stretch 4 옴니휠 + 게인 실검증 녹화 (Isaac Sim 5.1)
#
# 실행: ~/isaacsim/python.sh scripts/demo_record.py --out /저장/폴더
# 결과: <out>/demo.webp (영상), <out>/frames/, <out>/results.json (수치)
#
# 1) USD 에 들어간 게인을 시뮬레이터(PhysX 텐서 API)에서 다시 읽어 기대값과 비교
# 2) Isaac Sim 내장 Gain Tuner 확장(isaacsim.robot_setup.gain_tuner)의 GainTuner 클래스로
#    GUI 의 "Step" 테스트와 같은 사각파 시험을 관절 그룹별로 실행
# 3) 내장 HolonomicController 로 회전 없이 정사각형 주행 -> 제자리 회전 -> 돌면서 한 방향 직진

import argparse, json, math, os
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--usd", default=os.path.join(here, "..", "usd", "stretch4_sg4_omni.usd"))
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)

from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 960, "height": 540})

import numpy as np
import omni.usd
from pxr import UsdPhysics, UsdLux, UsdGeom, Gf, Sdf
from scipy.spatial.transform import Rotation as R
from PIL import Image, ImageDraw, ImageFont
from isaacsim.core.api import World
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.sensors.camera import Camera
from isaacsim.robot.wheeled_robots.controllers.holonomic_controller import HolonomicController
enable_extension("isaacsim.robot_setup.gain_tuner")
app.update()
from isaacsim.robot_setup.gain_tuner.gains_tuner import GainTuner, GainsTestMode

DT = 1.0 / 120.0
CAP_EVERY = 4                       # 120 Hz 물리, 30 fps 녹화
world = World(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=DT)
world.scene.add_default_ground_plane()
stage = omni.usd.get_context().get_stage()
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(900)
dl = UsdLux.DistantLight.Define(stage, "/World/Sun"); dl.CreateIntensityAttr(2500)
UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(-45, 30, 0))
# 정사각형 꼭짓점 표시 (시각용, 충돌 없음)
for i, (x, y) in enumerate([(0, 0), (0.6, 0), (0.6, 0.6), (0, 0.6)]):
    VisualCuboid(f"/World/mark{i}", position=np.array([x, y, 0.003]), scale=np.array([0.08, 0.08, 0.006]),
                 color=np.array([0.95, 0.45, 0.1]))

ROBOT = "/World/stretch"
add_reference_to_stage(os.path.abspath(args.usd), ROBOT)
art_path = next(str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
robot = world.scene.add(SingleArticulation(art_path, name="stretch"))

cam = Camera("/World/cam", resolution=(960, 540))
world.reset()
cam.initialize()
# 카메라가 (0.3, 0.3, 0.45) 를 보도록
def look_at(eye, tgt):
    f = np.array(tgt) - np.array(eye); f /= np.linalg.norm(f)
    yaw = math.atan2(f[1], f[0]); pitch = -math.asin(f[2])
    q = R.from_euler("ZYX", [yaw, pitch, 0]).as_quat()      # 월드 기준 카메라(+x 전방) 자세
    cam.set_world_pose(position=np.array(eye), orientation=np.array([q[3], q[0], q[1], q[2]]), camera_axes="world")
look_at([1.75, -1.35, 2.05], [0.3, 0.3, 0.55])
cam.set_focal_length(1.5)

FONT = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf", 26)
FONT_S = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf", 20)
frames, nstep, label, sublabel = [], 0, "", ""

def step():
    global nstep
    cap = (nstep % CAP_EVERY == 0)
    world.step(render=cap)
    if cap:
        rgba = cam.get_rgba()
        if rgba is not None and rgba.size > 0 and rgba.ndim == 3:
            im = Image.fromarray(rgba[:, :, :3].astype(np.uint8))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 960, 74], fill=(0, 0, 0))
            d.text((16, 8), label, font=FONT, fill=(255, 255, 255))
            d.text((16, 42), sublabel, font=FONT_S, fill=(255, 200, 120))
            frames.append(im)
    nstep += 1

names = list(robot.dof_names)
idx = {n: i for i, n in enumerate(names)}

# 내려앉기
label, sublabel = "준비", "바닥에 내려앉는 중"
for _ in range(120):
    step()

# ---------------- 1) 게인이 시뮬레이터에 실제로 들어갔는지 ----------------
D2R = math.pi / 180
import sys
sys.path.insert(0, here)
from omni_gains import GAINS as _G, WHEEL_KD as _WKD
EXPECT = {n: (v[0], v[1]) for n, v in _G.items()}
EXPECT.update({w: (0.0, _WKD) for w in ("wheel_0_joint", "wheel_1_joint", "wheel_2_joint")})
kps, kds = robot.get_articulation_controller().get_gains()
fmax = np.asarray(robot._articulation_view.get_max_efforts()).reshape(-1)
vmax = np.asarray(robot.dof_properties["maxVelocity"]).reshape(-1)
gain_check = []
for n, (ek, ed) in EXPECT.items():
    i = idx[n]
    gain_check.append({"joint": n, "kp_expect": ek, "kp_sim": float(kps[i]), "kd_expect": ed, "kd_sim": float(kds[i]), "fmax_sim": float(fmax[i]), "vmax_sim": float(vmax[i]),
                       "ok": bool(abs(kps[i] - ek) <= 0.01 * max(ek, 1) and abs(kds[i] - ed) <= 0.01 * max(ed, 1))})
roller_kp = [float(kps[i]) for n, i in idx.items() if "_roller_" in n]
roller_kd = [float(kds[i]) for n, i in idx.items() if "_roller_" in n]
print("[게인 확인]", sum(g["ok"] for g in gain_check), "/", len(gain_check), "일치;",
      "롤러 최대 kp", max(roller_kp), "kd", max(roller_kd), flush=True)
for g in gain_check:
    print("   ", g, flush=True)

# ---------------- 2) Gain Tuner Step 테스트 ----------------
_dp = robot.dof_properties
lim = np.stack([_dp["lower"], _dp["upper"]], axis=1)
def finger_target(n, a):     # 한계 부호에 맞춰 손가락 목표
    l, h = lim[idx[n]]
    return a if abs(h) >= abs(l) else -a

GROUPS = [  # (표시 이름, [(관절, 최소, 최대)], 주기[s])
    ("리프트 0.30 ↔ 0.60 m", [("lift_joint", 0.30, 0.60)], 3.0),
    ("팔 4단 0 ↔ 0.40 m (단마다 0.10)", [(f"arm_l{k}_joint", 0.0, 0.10) for k in range(1, 5)], 3.0),
    ("손목 yaw 0 ↔ 0.8 rad", [("wrist_yaw_joint", 0.0, 0.8)], 2.0),
    ("손목 pitch 0 ↔ -0.6 rad", [("wrist_pitch_joint", 0.0, -0.6)], 2.0),
    ("손목 roll 0 ↔ 1.0 rad", [("wrist_roll_joint", 0.0, 1.0)], 2.0),
    ("그리퍼 닫힘 ↔ 열림 0.4 rad", [("gripper_finger_left_joint", 0.05, finger_target("gripper_finger_left_joint", 0.4)),
                                ("gripper_finger_right_joint", finger_target("gripper_finger_right_joint", 0.05),
                                 finger_target("gripper_finger_right_joint", 0.4))], 2.0),
]
gain_tests = []
gt = GainTuner()
used_builtin = True
try:
    gt.setup(ROBOT)
    for _ in range(3):
        step()
    if not gt._articulation:
        raise RuntimeError("GainTuner articulation 없음")
    gt_names = list(gt._articulation.dof_names)
except Exception as e:
    print("[GainTuner] 내장 클래스 사용 실패:", repr(e), flush=True)
    used_builtin = False

for title, joints, period in GROUPS:
    label, sublabel = "Gain Tuner Step 테스트", title
    jn = [j for j, _, _ in joints]
    if used_builtin:
        gi = [gt_names.index(j) for j in jn]
        # 주기 첫 절반은 최대, 다음 절반은 최소 (내장 step_step 의 사각파)
        params = {"test_mode": GainsTestMode.STEP, "test_duration": period, "joint_indices": gi,
                  "sequence": [{"joint_indices": gi, "joint_step_max": [b for _, _, b in joints],
                                "joint_step_min": [a for _, a, _ in joints],
                                "joint_periods": [period] * len(gi), "joint_phases": [0.0] * len(gi)}]}
        gt.initialize_gains_test(params)
        while not gt.update_gains_test(DT):
            step()
        res = []
        for j, g in zip(jn, gi):
            pc, vc, po, vo, t = gt.get_joint_states_from_gains_test(g)
            res.append((j, np.asarray(pc), np.asarray(po)))
    else:
        raise SystemExit("GainTuner 를 쓸 수 없음")
    for j, pc, po in res:
        n = min(len(pc), len(po)); pc, po = pc[:n], po[:n]
        t = np.arange(n) * DT
        half = n // 2
        jmin = [a for jj, a, _ in joints if jj == j][0]; jmax = [b for jj, _, b in joints if jj == j][0]
        amp = jmax - jmin
        seg = po[1:half]
        # 상승: 처음 위치 -> 최대 목표.  10-90% 상승 시간, 오버슈트, 정착 오차(절반 끝 0.2초 평균)
        start = po[0]
        a_ = jmax - start if abs(jmax - start) > 1e-6 else amp
        prog = (seg - start) / a_
        t10 = np.argmax(prog >= 0.1) * DT if (prog >= 0.1).any() else None
        t90 = np.argmax(prog >= 0.9) * DT if (prog >= 0.9).any() else None
        overs = max(0.0, float(prog.max() - 1.0)) * 100
        ss = float(np.mean(po[half - 24:half]) - jmax)
        rmse = float(np.sqrt(np.mean((pc - po) ** 2)))
        unit = "m" if j.startswith(("lift", "arm")) else "rad"
        r = {"group": title, "joint": j, "unit": unit, "cmd_max": jmax, "cmd_min": jmin,
             "rise_10_90_s": None if (t10 is None or t90 is None) else round(t90 - t10, 3),
             "overshoot_pct": round(overs, 1), "steady_err": round(ss, 5), "rmse": round(rmse, 4),
             "t": t[::4].round(3).tolist(), "cmd": pc[::4].round(5).tolist(), "obs": po[::4].round(5).tolist()}
        gain_tests.append(r)
        print(f"[Step] {j:28s} 상승 {r['rise_10_90_s']} s  오버슈트 {r['overshoot_pct']}%  정착오차 {ss:+.5f} {unit}  RMSE {rmse:.4f}", flush=True)
for _ in range(60):
    step()

# ---------------- 3) 옴니휠 주행 ----------------
WH = ["wheel_0_joint", "wheel_1_joint", "wheel_2_joint"]
widx = np.array([idx[w] for w in WH])
URDF_W = {"wheel_0_joint": ((0.150688, 0.087, 0.072), (-math.pi / 2, 0, 2.094395)),
          "wheel_1_joint": ((-0.150688, 0.087, 0.072), (-math.pi / 2, 0, -2.094395)),
          "wheel_2_joint": ((0.0, -0.174, 0.072), (-math.pi / 2, 0, 0.0))}
pos = np.array([URDF_W[w][0] for w in WH])
quats = [[q[3], q[0], q[1], q[2]] for q in (R.from_euler("xyz", URDF_W[w][1]).as_quat() for w in WH)]
r_sq = float(np.sum(pos[:, :2] ** 2))
ctrl = HolonomicController(name="omni", wheel_radius=np.array([0.1] * 3), wheel_positions=pos,
                           wheel_orientations=np.array(quats), mecanum_angles=np.array([-90.0] * 3),
                           wheel_axis=np.array([0, 0, 1]), up_axis=np.array([0, 0, 1]),
                           max_linear_speed=1.0, max_angular_speed=1.5, max_wheel_speed=15.0,
                           linear_gain=1.5, angular_gain=-r_sq)

def pose():
    p, q = robot.get_world_pose()
    return np.array(p), R.from_quat([q[1], q[2], q[3], q[0]]).as_euler("xyz")[2]

traj = []
def drive(title, world_cmd, secs, world_frame=True):
    """world_cmd = [vx, vy, wz]. world_frame 이면 vx,vy 를 월드 기준으로 보고 매 스텝 몸체 기준으로 변환"""
    global label, sublabel
    label, sublabel = "옴니휠 주행 (내장 HolonomicController)", title
    for _ in range(int(secs / DT)):
        p, yaw = pose()
        v = np.array(world_cmd[:2], dtype=float)
        if world_frame:
            v = R.from_euler("z", -yaw).apply(np.r_[v, 0])[:2]
        a = ctrl.forward(np.array([v[0], v[1], world_cmd[2]]))
        robot.apply_action(ArticulationAction(joint_velocities=np.array(a.joint_velocities), joint_indices=widx))
        if nstep % 4 == 0:
            traj.append({"t": round(nstep * DT, 3), "x": round(float(p[0]), 4), "y": round(float(p[1]), 4),
                         "yaw_deg": round(math.degrees(yaw), 2), "seg": title})
        step()

def halt(secs=0.6):
    global sublabel
    for _ in range(int(secs / DT)):
        robot.apply_action(ArticulationAction(joint_velocities=np.zeros(3), joint_indices=widx))
        step()

p0, y0 = pose()
print(f"[주행 시작] x {p0[0]:.3f} y {p0[1]:.3f} yaw {math.degrees(y0):.1f}", flush=True)
seg_res = []
def seg(title, cmd, secs, **kw):
    a, ya = pose()
    drive(title, cmd, secs, **kw); halt()
    b, yb = pose()
    seg_res.append({"seg": title, "cmd": cmd, "secs": secs, "dx": round(float(b[0] - a[0]), 3),
                    "dy": round(float(b[1] - a[1]), 3),
                    "dyaw_deg": round(math.degrees((yb - ya + math.pi) % (2 * math.pi) - math.pi), 1)})
    print("[구간]", seg_res[-1], flush=True)

seg("1. +x 직진 0.25 m/s (회전 없이)", [0.25, 0, 0], 2.4)
seg("2. +y 옆걸음 0.25 m/s", [0, 0.25, 0], 2.4)
seg("3. -x 뒤로 0.25 m/s", [-0.25, 0, 0], 2.4)
seg("4. -y 옆걸음 0.25 m/s", [0, -0.25, 0], 2.4)
seg("5. 제자리 회전 0.6 rad/s", [0, 0, 0.6], 5.2)
seg("6. 돌면서 +x 직진 (월드 기준 0.2 m/s, 0.6 rad/s)", [0.2, 0, 0.6], 3.0)
p1, y1 = pose()

json.dump({"gain_check": gain_check, "roller_kp_max": max(roller_kp), "roller_kd_max": max(roller_kd),
           "gain_tests": gain_tests, "gain_tuner_builtin": used_builtin,
           "drive_segments": seg_res, "trajectory": traj,
           "isaac_version": open(os.path.expanduser("~/isaacsim/VERSION")).read().strip()},
          open(os.path.join(args.out, "results.json"), "w"), ensure_ascii=False)
print("[프레임]", len(frames), flush=True)
# animated WebP (30 fps)
small = [f.resize((800, 450), Image.LANCZOS) for f in frames]
small[0].save(os.path.join(args.out, "demo.webp"), save_all=True, append_images=small[1:],
              duration=33, loop=0, quality=62, method=4)
for k in range(0, len(frames), 60):
    frames[k].save(os.path.join(args.out, "frames", f"f{k:05d}.jpg"), quality=85)
print("[완료]", os.path.join(args.out, "demo.webp"), f"{os.path.getsize(os.path.join(args.out, 'demo.webp'))/1e6:.1f} MB", flush=True)
os._exit(0)
