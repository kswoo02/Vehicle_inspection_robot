"""YOLO 학습 데이터 3종 생성 (Isaac Sim 5.1, Kit 안에서 exec). 데이터 생성 전용 — 로봇 제어 코드는 쓰지 않는다.

    exec(open('/home/rokey/door_opening/scripts/data_gen_v2.py').read())
    DG2_start("items", 4000)        # ① 물체: water_bottle, tissue_roll, sunfuel, dagger (손목 카메라 시점, 소나타 실내)
    DG2_start("vehicle", 2000)      # ② 차량: sedan, k511a1, car_door(열린 문) (머리 카메라 시점, 1~6 m)
    DG2_start("robot", 2000)        # ③ 로봇: stretch (Lynx 앞 카메라 시점, following)
    DG2["progress"], DG2["err"]

장면: setup_auto.py (맵 + 쏘나타 + Stretch + Lynx + 생수·휴지) 에 썬연료(SunFuel.usdz), 도검류(dagger.glb→usd), K511A1 을
메모리 스테이지에 참조로 더한다 (파일 저장 없음). 라벨은 Isaac 인스턴스 분할 + 시맨틱 라벨로 자동 생성한다.
저장: ~/door_opening/dataset_v2/raw/<mode>/<id>.jpg, <id>_inst.png(uint16), <id>.json(id -> 프림 경로·클래스)
좌표 값(좌석 면, 주차 위치, 로봇이 설 빈 차선)은 데이터 생성 장면 설정값이다 (로봇 제어에는 쓰지 않음).
"""
import asyncio
import builtins
import json
import math
import os

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom   # [수정] Usd 추가 (로봇 인스턴스 풀기) ([원본] from pxr import Gf, Sdf, UsdGeom)

DG2 = builtins.__dict__.setdefault("DG2", {})
HOME = os.path.expanduser("~")
OUT2 = HOME + "/door_opening/dataset_v2/raw"
SCRIPTS2 = HOME + "/door_opening/scripts/"
SUNFUEL_USD = HOME + "/Downloads/SunFuel(1).usdz"
DAGGER_USD = HOME + "/door_opening/assets/datagen/dagger/dagger.usd"
K511_USD = HOME + "/door_opening/assets/datagen/K511A1_usd/K511A1.usd"
ROBOT = "/World/stretch"
LYNX = "/Pkg"
K511 = "/World/Vehicles/K511A1"
ITEM_PATHS = {"WaterBottle": "water_bottle", "WaterBottle_2": "water_bottle", "WaterBottle_3": "water_bottle",
              "WaterBottle_4": "water_bottle", "TissueRoll": "tissue_roll", "SunFuel": "sunfuel", "Dagger": "dagger"}
# 물품 반지름(눕힐 때 높이)과 바닥 높이 보정
ITEM_R = {"water_bottle": 0.033, "tissue_roll": 0.05, "sunfuel": 0.033, "dagger": 0.0}
ITEM_Z0 = {"dagger": 0.011}


def _st():
    return omni.usd.get_context().get_stage()


def _labels(prim, cls):
    from isaacsim.core.utils.semantics import add_update_semantics
    add_update_semantics(prim, cls)


def _xf(path):
    """translate / rotateZ / rotateX 순서로 다시 잡는다."""
    p = _st().GetPrimAtPath(path)
    xf = UsdGeom.Xformable(p)
    xf.ClearXformOpOrder()
    return p, (xf.AddTranslateOp(), xf.AddRotateZOp(), xf.AddRotateXOp())


def _vis(path, on):
    p = _st().GetPrimAtPath(path)
    if p:
        (UsdGeom.Imageable(p).MakeVisible if on else UsdGeom.Imageable(p).MakeInvisible)()


# ----------------------------------------------------------------------------------------------
# 장면
# ----------------------------------------------------------------------------------------------
def build():
    """setup_auto 장면 + 썬연료·도검류·K511A1 + 데이터 카메라. 로봇/브리지 콜백은 쓰지 않는다."""
    NS = {"__name__": "dg2_ns"}
    exec(open(SCRIPTS2 + "setup_auto.py").read(), NS)
    DG2["NS"] = NS
    st = _st()
    for name, usd in (("SunFuel", SUNFUEL_USD), ("Dagger", DAGGER_USD)):
        it = UsdGeom.Xform.Define(st, f"/World/Items/{name}")
        it.GetPrim().GetReferences().AddReference(usd)
        _labels(it.GetPrim(), ITEM_PATHS[name])
    k = UsdGeom.Xform.Define(st, K511)
    k.GetPrim().GetReferences().AddReference(K511_USD)
    _labels(k.GetPrim(), "k511a1")
    _vis(K511, False)
    _labels(st.GetPrimAtPath("/World/Vehicles/Sonata"), "sedan")
    _labels(st.GetPrimAtPath(ROBOT), "stretch")
    # [수정] 새 도색 Stretch(2026-12-01) 는 부품 176개가 instanceable -> 데이터 카메라(분할 annotator) 에서 프로토타입의 옛 재질(흰색)로 그려짐.
    #        로봇만 인스턴스를 풀어 실제 바인딩(Charcoal 등)으로 렌더 (에셋 파일은 그대로)
    for _p in Usd.PrimRange(st.GetPrimAtPath(ROBOT)):
        if _p.IsInstanceable():
            _p.SetInstanceable(False)
    # [원본] (없음)
    # data_gen.py 의 카메라·조명·문 경첩·차 색 도구 (같은 네임스페이스에 exec)
    exec(open(SCRIPTS2 + "data_gen.py").read(), DG2)
    DG2["setup"]()                                   # 카메라/annotator, 경첩, 조명, 차 색. 로봇은 숨김
    # 인스턴스 분할에 프림 경로도 같이 받는다
    DG2["G"] = builtins.DOOR_DATAGEN
    kb = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(st.GetPrimAtPath(K511)).ComputeAlignedRange()
    DG2["k511_box"] = (np.array(kb.GetMin()), np.array(kb.GetMax()))
    # 로봇 머리·손목 카메라 렌더는 데이터 생성에 필요 없음 (렌더 비용 약 30%)
    for c in (builtins.__dict__.get("AUTO", {}).get("cams") or {}).values():
        try:
            c["rp"].hydra_texture.set_updates_enabled(False)
        except Exception:
            pass
    DG2["built"] = True


def door_labels(open_th=20.0):
    """열린 문(>open_th 도)만 car_door_<이름>, 닫힌 문은 sedan 으로 라벨."""
    st = _st()
    for d, deg in DG2["door_deg"].items():
        _labels(st.GetPrimAtPath(f"/World/Vehicles/Sonata/{d}"), ("car_door_" + d) if abs(deg) > open_th else "sedan")


def set_doors(rng, p_closed=0.4, force=None):
    G = DG2["G"]
    DG2["door_deg"] = {}
    for d in DG2["DOORS"]:
        h = G["hinges"][d]
        if force and d in force:
            deg = force[d]
        elif rng.random() < p_closed:
            deg = 0.0
        else:
            deg = rng.uniform(h["lo"], h["hi"])
        DG2["set_door"](d, deg)
        DG2["door_deg"][d] = deg


def light_paint(rng):
    G = DG2["G"]
    G["sun"].GetAttribute("inputs:intensity").Set(float(G["sun_I0"] * rng.uniform(0.35, 1.7)))
    G["dome"].GetAttribute("inputs:intensity").Set(float(G["dome_I0"] * rng.uniform(0.35, 1.7)))
    ops = {o.GetOpName(): o for o in UsdGeom.Xformable(G["sun"]).GetOrderedXformOps()}
    if "xformOp:rotateXYZ" in ops:
        ops["xformOp:rotateXYZ"].Set(Gf.Vec3f(rng.uniform(-65, -15), rng.uniform(-40, 40), rng.uniform(0, 360)))
    if rng.random() < 0.35:
        G["paint"].Set(G["paint0"])
    else:
        palette = [(0.02, 0.02, 0.02), (0.6, 0.6, 0.62), (0.08, 0.1, 0.25), (0.45, 0.05, 0.05), (0.2, 0.2, 0.2),
                   (0.8, 0.78, 0.7), (0.05, 0.2, 0.08)]
        c = np.array(palette[rng.integers(len(palette))]) * rng.uniform(0.85, 1.15)
        G["paint"].Set(Gf.Vec3f(*np.clip(c, 0, 1).tolist()))


# ----------------------------------------------------------------------------------------------
# ① 물체
# ----------------------------------------------------------------------------------------------
CAR_T = (2.2, -7.9)            # 데이터 생성 장면의 차 위치 (setup_stretch.py): 월드 = (2.2 - x_l, -7.9 - y_l)
SURFACES = [                   # data_gen_bottle.py 와 같은 차 로컬 면: (x 범위, y 범위, 높이)
    ((0.22, 0.54), (-0.22, 0.12), 0.581), ((-0.54, -0.22), (-0.22, 0.12), 0.581), ((-0.48, 0.48), (0.64, 0.92), 0.566),
    ((0.30, 0.55), (0.36, 0.48), 0.301), ((-0.55, -0.30), (0.36, 0.48), 0.301), ((-0.55, -0.30), (-0.75, -0.50), 0.301)]
SURF_W = np.array([3, 2, 3, 1, 1, 1], float)


def place_items(rng):
    names = []
    bottles = [n for n in ITEM_PATHS if n.startswith("WaterBottle")]
    rng.shuffle(bottles)
    names += bottles[:rng.choice([0, 1, 1, 2])]
    for n, p in (("TissueRoll", 0.55), ("SunFuel", 0.6), ("Dagger", 0.6)):
        if rng.random() < p:
            names.append(n)
    if not names:
        names.append(rng.choice(["SunFuel", "Dagger", "TissueRoll", bottles[0]]))
    placed = []
    for n in ITEM_PATHS:
        _vis(f"/World/Items/{n}", n in names)
    for n in names:
        cls = ITEM_PATHS[n]
        for _ in range(30):
            k = rng.choice(len(SURFACES), p=SURF_W / SURF_W.sum())
            (x0, x1), (y0, y1), z = SURFACES[k]
            xl, yl = rng.uniform(x0, x1), rng.uniform(y0, y1)
            w = np.array([CAR_T[0] - xl, CAR_T[1] - yl, z])
            if all(np.linalg.norm(w[:2] - q[1][:2]) > 0.13 for q in placed):
                break
        lying = cls != "dagger" and rng.random() < (0.25 if cls != "tissue_roll" else 0.2)
        _, (t, rz, rx) = _xf(f"/World/Items/{n}")
        t.Set(Gf.Vec3d(w[0], w[1], z + ITEM_Z0.get(cls, 0.0) + (ITEM_R[cls] if lying else 0.0)))
        rz.Set(float(rng.uniform(0, 360)))
        rx.Set(90.0 if lying else 0.0)
        placed.append((n, w, xl))
    return placed


def randomize_items(rng):
    set_doors(rng, p_closed=0.5)
    light_paint(rng)
    placed = place_items(rng)
    n, w, xl = placed[rng.integers(len(placed))]
    driver = (rng.random() < 0.5) if abs(xl) < 0.2 else (xl > 0)
    front = w[1] > -8.03
    door = ("door_fr" if front else "door_rr") if driver else ("door_fl" if front else "door_rl")
    h = DG2["G"]["hinges"][door]
    negative = rng.random() < 0.05                 # 5%: 문 닫힘 (물품이 안 보이는 장면)
    if not negative:
        lo, hi = (h["lo"], -35.0) if h["lo"] < 0 else (35.0, h["hi"])
        deg = rng.uniform(lo, hi)
    else:
        deg = 0.0
    DG2["set_door"](door, deg)
    side_x = 1.2 if driver else 3.2
    out = -1.0 if driver else 1.0
    eye = np.array([side_x + out * rng.uniform(0.45, 1.5), w[1] + rng.uniform(-0.5, 0.15), rng.uniform(0.6, 1.35)])
    tgt = w + np.array([0, 0, 0.06]) + rng.uniform(-0.12, 0.12, 3) * np.array([1, 1, 0.4])
    DG2["look_at"](eye, tgt, roll_deg=rng.uniform(-10, 10))
    return negative


def items_mode_on():
    _vis(ROBOT, False)
    _vis(LYNX, False)
    _vis(K511, False)
    _vis("/World/Vehicles/Sonata", True)


# ----------------------------------------------------------------------------------------------
# ② 차량
# ----------------------------------------------------------------------------------------------
def place_k511(rng, adjacent):
    """K511A1 을 소나타 주차 칸(또는 옆 차선)에 차 길이 방향을 y 로 맞춰 둔다."""
    lo, hi = DG2["k511_box"]
    c_local = (lo + hi) / 2
    yaw = 90.0 + rng.uniform(-6, 6) + (180.0 if rng.random() < 0.5 else 0.0)
    cx = CAR_T[0] + (-3.6 if adjacent else rng.uniform(-0.3, 0.3))        # 옆 차선은 Stretch 쪽 빈 차선
    cy = CAR_T[1] + rng.uniform(-1.0, 1.0)
    a = math.radians(yaw)
    off = np.array([math.cos(a) * c_local[0] - math.sin(a) * c_local[1], math.sin(a) * c_local[0] + math.cos(a) * c_local[1]])
    _, (t, rz, rx) = _xf(K511)
    t.Set(Gf.Vec3d(cx - off[0], cy - off[1], 0.0))
    rz.Set(yaw)
    rx.Set(0.0)
    return np.array([cx, cy])


def randomize_vehicle(rng):
    light_paint(rng)
    set_doors(rng, p_closed=0.35)
    door_labels()
    u = rng.random()
    sonata, k511, both = u < 0.5, 0.5 <= u < 0.85, u >= 0.85
    _vis("/World/Vehicles/Sonata", sonata or both)
    _vis(K511, k511 or both)
    centers = []
    if sonata or both:
        centers.append(np.array(CAR_T))
    if k511 or both:
        centers.append(place_k511(rng, adjacent=both))
    c = centers[rng.integers(len(centers))]
    # 머리 카메라: 차 둘레 1~6 m, 높이 대부분 Stretch 머리(약 1.2~1.7 m)
    r = rng.uniform(1.0, 6.0) + (1.2 if (k511 or both) else 0.0)
    th = rng.uniform(0, 2 * math.pi)
    eye = np.array([c[0] + r * math.cos(th), c[1] + r * math.sin(th) * 1.3,
                    rng.uniform(1.2, 1.7) if rng.random() < 0.8 else rng.uniform(0.5, 1.2)])
    tgt = np.array([c[0], c[1], 0.8]) + rng.uniform(-1.2, 1.2, 3) * np.array([1, 1.4, 0.5])
    negative = rng.random() < 0.04                            # 4%: 차가 안 보이는 장면
    if negative:
        tgt = eye + np.array([-math.cos(th), -math.sin(th), 0]) * -3.0
    DG2["look_at"](eye, tgt, roll_deg=rng.uniform(-6, 6))
    return negative


def vehicle_mode_on(rng):
    _vis(ROBOT, False)
    _vis(LYNX, False)
    for n in ITEM_PATHS:
        _vis(f"/World/Items/{n}", n.startswith("WaterBottle") or n == "TissueRoll")


# ----------------------------------------------------------------------------------------------
# ③ 로봇 (following): Lynx 앞 카메라에서 본 Stretch. 자세는 물리로 잠깐 만들고 멈춘 뒤 여러 시점에서 찍는다.
# ----------------------------------------------------------------------------------------------
FREE_LANES = [((-2.8, 0.2), (-11.5, -4.5)), ((4.2, 5.4), (-11.0, -5.0))]   # 데이터 장면에서 로봇이 설 빈 차선 (차 옆, 반대편)


async def robot_batch(rng, n_views, write):
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.types import ArticulationAction
    tl = omni.timeline.get_timeline_interface()
    app = omni.kit.app.get_app()
    tl.stop()
    for _ in range(3):
        await app.next_update_async()
    light_paint(rng)
    set_doors(rng, p_closed=0.4)
    _vis("/World/Vehicles/Sonata", rng.random() < 0.85)
    _vis(K511, False)
    _vis(LYNX, False)
    _vis(ROBOT, True)
    for n in ("SunFuel", "Dagger"):
        _vis(f"/World/Items/{n}", False)
    (x0, x1), (y0, y1) = FREE_LANES[0 if rng.random() < 0.8 else 1]
    rx_, ry_, ryaw = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0, 360)
    p, ops = _st().GetPrimAtPath(ROBOT), {o.GetOpName(): o for o in UsdGeom.Xformable(_st().GetPrimAtPath(ROBOT)).GetOrderedXformOps()}
    ops["xformOp:translate"].Set(Gf.Vec3d(rx_, ry_, 0.0))
    if "xformOp:rotateZ" in ops:
        ops["xformOp:rotateZ"].Set(float(ryaw))
    tl.play()
    for _ in range(10):
        await app.next_update_async()
    a = SingleArticulation(ROBOT + "/base_footprint")
    a.initialize()
    names = list(a.dof_names)
    q = {"lift_joint": rng.uniform(0.0, 0.95), "wrist_yaw_joint": rng.uniform(-1.2, 1.2),
         "wrist_pitch_joint": rng.uniform(-0.6, 0.3), "wrist_roll_joint": rng.uniform(-1.0, 1.0)}
    ext = rng.uniform(0.0, 0.5) if rng.random() < 0.7 else 0.0
    for j in ("arm_l1_joint", "arm_l2_joint", "arm_l3_joint", "arm_l4_joint"):
        q[j] = ext / 4
    g = rng.uniform(0.0, 0.5)
    q["gripper_finger_left_joint"] = q["gripper_finger_right_joint"] = g
    idx = np.array([names.index(k) for k in q if k in names])
    val = np.array([q[k] for k in q if k in names])
    a.set_joint_positions(val, joint_indices=idx)                       # 롤러 제외, joint_indices 지정
    a.apply_action(ArticulationAction(joint_positions=val, joint_indices=idx))
    for _ in range(40):
        await app.next_update_async()
    tl.pause()
    await app.next_update_async()
    B = np.array(UsdGeom.Xformable(_st().GetPrimAtPath(ROBOT + "/base_link")).ComputeLocalToWorldTransform(0)).T
    base, yaw = B[:3, 3], math.atan2(B[1, 0], B[0, 0])
    done_views = {"n": 0}
    for _ in range(n_views * 3):                                        # 버려지는 장면 감안
        if DG2.get("progress", 0) >= DG2.get("total", 0) or done_views["n"] >= n_views:
            break
        # Lynx 앞 카메라: 높이 0.35~0.9 m, 거리 0.8~3.5 m. 70% 는 Stretch 뒤쪽 ±70° (따라갈 때), 나머지 아무 방향
        bear = yaw + math.pi + math.radians(rng.uniform(-70, 70)) if rng.random() < 0.7 else rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.8, 3.5)
        eye = np.array([base[0] + r * math.cos(bear), base[1] + r * math.sin(bear), rng.uniform(0.35, 0.9)])
        tgt = np.array([base[0], base[1], rng.uniform(0.3, 1.0)]) + rng.uniform(-0.35, 0.35, 3) * np.array([1, 1, 0.3])
        negative = rng.random() < 0.04                                  # 4%: 로봇이 안 보이는 장면
        if negative:
            tgt = eye + (eye - tgt)
        DG2["look_at"](eye, tgt, roll_deg=rng.uniform(-5, 5))
        if await write(negative=negative):
            done_views["n"] += 1


# ----------------------------------------------------------------------------------------------
# 촬영·저장
# ----------------------------------------------------------------------------------------------
async def grab(rt_subframes=6, pause=True):
    import omni.replicator.core as rep
    await rep.orchestrator.step_async(rt_subframes=rt_subframes, delta_time=0.0, pause_timeline=pause)
    an = DG2["G"]["annot"]
    rgb = np.asarray(an["rgb"].get_data())[..., :3].copy()
    inst = an["inst"].get_data()
    ids = np.asarray(inst["data"]).astype(np.uint16).copy()
    info = inst["info"]
    sem = {int(k): (v.get("class", "") if isinstance(v, dict) else str(v)) for k, v in info.get("idToSemantics", {}).items()}
    paths = {int(k): str(v) for k, v in info.get("idToLabels", {}).items()}
    return rgb, ids, dict(sem=sem, path=paths)


ITEM_CLASSES = ("water_bottle", "tissue_roll", "sunfuel", "dagger")


def accept(mode, ids, lab, negative):
    """찍은 장면을 쓸지 판정. negative=True 면 대상이 안 보이는 장면(빈 장면)으로 받는다."""
    sem = lab["sem"]
    n_px = ids.size

    def px(pred):
        keys = [k for k, v in sem.items() if pred(v)]
        return int(np.isin(ids, keys).sum()) if keys else 0
    if mode == "items":
        door = px(lambda v: "car_door" in v)
        item = px(lambda v: any(c in v.split(",") for c in ITEM_CLASSES))
        if door > 0.45 * n_px:
            return False
        return item == 0 if negative else item >= 60
    if mode == "vehicle":
        veh = px(lambda v: "sedan" in v or "k511a1" in v or "car_door" in v)
        if veh > 0.97 * n_px:
            return False
        return veh < 200 if negative else veh >= 1500
    if mode == "robot":
        rob = px(lambda v: "stretch" in v.split(","))
        if px(lambda v: "sedan" in v) > 0.85 * n_px:
            return False
        return rob == 0 if negative else rob >= 300
    return True


async def run(mode, n, seed, start_index=0):
    from PIL import Image
    import omni.replicator.core as rep
    out = f"{OUT2}/{mode}"
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    if not str(rep.orchestrator.get_status()).endswith("STOPPED"):
        await rep.orchestrator.stop_async()
    DG2.update(progress=start_index, mode=mode, total=n)
    k = {"i": start_index}

    async def write(negative=False):
        rgb, ids, lab = await grab(pause=(mode != "robot"))
        if not accept(mode, ids, lab, negative):
            DG2["rejected"] = DG2.get("rejected", 0) + 1
            return False
        name = f"{out}/{mode}_{k['i']:05d}"
        Image.fromarray(rgb).save(name + ".jpg", quality=92)
        Image.fromarray(ids).save(name + "_inst.png")
        with open(name + ".json", "w") as f:
            json.dump(dict(lab, doors=DG2.get("door_deg", {})), f)
        k["i"] += 1
        DG2["progress"] = k["i"]
        return True

    if mode == "items":
        omni.timeline.get_timeline_interface().stop()
        items_mode_on()
        while k["i"] < n and not DG2.get("abort"):
            neg = randomize_items(rng)
            await write(negative=neg)
    elif mode == "vehicle":
        omni.timeline.get_timeline_interface().stop()
        vehicle_mode_on(rng)
        while k["i"] < n and not DG2.get("abort"):
            neg = randomize_vehicle(rng)
            await write(negative=neg)
    elif mode == "robot":
        while k["i"] < n and not DG2.get("abort"):
            await robot_batch(rng, min(50, n - k["i"]), write)
        omni.timeline.get_timeline_interface().stop()


def DG2_start(mode, n, seed=None, start_index=0):
    DG2.update(abort=False, err=None, finished=None)
    if not DG2.get("built"):
        build()

    async def _wrap():
        try:
            await run(mode, n, seed if seed is not None else {"items": 11, "vehicle": 22, "robot": 33}[mode], start_index)
            DG2["finished"] = (mode, DG2["progress"])
        except Exception:
            import traceback
            DG2["err"] = traceback.format_exc()
    asyncio.ensure_future(_wrap())


builtins.DG2_start = DG2_start
