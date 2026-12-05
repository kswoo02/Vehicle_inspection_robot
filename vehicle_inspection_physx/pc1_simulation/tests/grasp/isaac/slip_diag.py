# [진단 2026-12-05 사용자 "그래 그렇게 진행해"] 쥔 뒤 미끄러짐 원인 가르기 (시험 코드, 모듈 안 바꿈. Isaac 정답값 사용)
#   쥐기까지는 실제 GraspTask (go_pre, measure, final_in, follow_item, reach, close). 그 뒤 lift_out 대신:
#   S: 정지 4 s -> L: 리프트 +3 cm (1 cm/s) -> H: 4 s 유지 -> 내려놓고 놓고 빈손 후퇴.
#   0.05 s 마다: 손 좌표(grasp_center_link)에서 캔 위치·축 변화, 손가락 각, 패드별 접촉(법선 평균 방향, 위치 평균, 법선 힘),
#   손가락이 캔에 주는 순 힘(손 좌표) = 짜냄 방향 성분 확인. 부호는 롤러-바닥 접촉으로 보정 (로봇이 받는 힘 +z).
import builtins, asyncio, math, json, numpy as np, omni.usd
from omni.physx import get_physx_simulation_interface
from pxr import PhysicsSchemaTools, PhysxSchema
g = builtins.AUTO_NS; A = g['AUTO']
st = omni.usd.get_context().get_stage()
sc = [p for p in st.Traverse() if p.GetTypeName() == "PhysicsScene"][0]
DT = 1.0 / float(PhysxSchema.PhysxSceneAPI(sc).GetTimeStepsPerSecondAttr().Get() or 60.0)
D = builtins.SLIP_DIAG = dict(done=False, err=None, rows=[], sign=[], log=[])
C = dict(now={})
def on_c(headers, data):
    cur = {}
    for h in headers:
        a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)); a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        pts = data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]
        # 부호 보정: 롤러(로봇)-바닥. 롤러가 actor0 일 때와 actor1 일 때 충격량 z 평균
        if ("_roller_" in a0) != ("_roller_" in a1):
            oth = a1 if "_roller_" in a0 else a0
            if not (oth.startswith(g['ROOT']) or oth.startswith("/World/Vehicles") or oth.startswith("/World/Items")) and len(D["sign"]) < 400:
                D["sign"].append((0 if "_roller_" in a0 else 1, float(sum(p.impulse.z for p in pts))))
            continue
        if "SunFuel" in a0 and "finger" in a1: link, can_is0 = a1.split("/")[-1], True
        elif "SunFuel" in a1 and "finger" in a0: link, can_is0 = a0.split("/")[-1], False
        else: continue
        r = cur.setdefault(link, dict(imp=np.zeros(3), nrm=np.zeros(3), pos=np.zeros(3), n=0, fn=0.0, can_is0=can_is0))
        for p in pts:
            im = np.array([p.impulse.x, p.impulse.y, p.impulse.z]); nn = np.array([p.normal.x, p.normal.y, p.normal.z])
            r["imp"] += im; r["nrm"] += nn; r["pos"] += np.array([p.position.x, p.position.y, p.position.z]); r["n"] += 1
            r.setdefault("pts", []).append((p.position.x, p.position.y, p.position.z))   # [2026-12-05] 점 퍼짐 (평균만으로는 한 점/두 점 구분 안 됨)
            r["fn"] += abs(float(im @ nn)) / DT
    C["now"] = cur
builtins.SLIP_DIAG_SUB = get_physx_simulation_interface().subscribe_contact_report_events(on_c)

def truth():
    o, a = g['truth'](); a = np.asarray(a, float); return np.asarray(o, float), a / np.linalg.norm(a)
def hand():
    T = np.asarray(g['pose'](g['ROOT'] + "/grasp_center_link"), float); return T[:3, :3], T[:3, 3]
def sgn_can(can_is0):
    # 롤러가 actor0 일 때 z 충격량 부호가 + 면 "충격량 = actor0 이 받는 힘" 약속. 캔이 받는 힘 부호를 그에 맞춤
    s0 = [z for w, z in D["sign"] if w == 0]; s1 = [z for w, z in D["sign"] if w == 1]
    k = 1.0 if (np.mean(s0) if s0 else -np.mean(s1) if s1 else 1.0) > 0 else -1.0     # actor0 이 받는 힘 = k * impulse
    return k if can_is0 else -k
def snap(tag, ref):
    R, c = hand(); o, a = truth(); ph = R.T @ (o - c); ah = R.T @ a
    q = [float(v) for v in g['GRIPPER'].q()]
    pads = {}; F = np.zeros(3)
    for k, v in C["now"].items():
        if v["n"] == 0: continue
        f_can = sgn_can(v["can_is0"]) * v["imp"] / DT                     # 이 링크가 캔에 준 힘 (월드)
        F += f_can
        pads[k.replace("gripper_", "").replace("_link", "")] = dict(fn=round(v["fn"], 2), n=v["n"], f_hand=np.round(R.T @ f_can, 2).tolist(),
                                                                   nrm_hand=np.round(R.T @ (v["nrm"] / max(np.linalg.norm(v["nrm"]), 1e-9)), 3).tolist(),
                                                                   pos_hand_mm=np.round(R.T @ (v["pos"] / v["n"] - c) * 1000, 1).tolist(),
                                                                   spread_hand_mm=np.round(np.ptp((np.asarray(v["pts"]) - c) @ R, axis=0) * 1000, 1).tolist() if v.get("pts") else None)
    row = dict(t=round(float(A.get("t", 0.0)), 2), tag=tag, lift=round(float(g['q_named']()["lift_joint"]), 4), fing=np.round(q, 4).tolist(),
               can_hand_mm=np.round(ph * 1000, 1).tolist(), axis_hand=np.round(ah, 3).tolist(), F_on_can_hand=np.round(R.T @ F, 2).tolist(), pads=pads)
    if ref is not None:
        row["d_mm"] = round(float(np.linalg.norm(ph - ref[0])) * 1000, 2); row["d_deg"] = round(math.degrees(math.acos(min(1.0, abs(float(ah @ ref[1]))))), 2)
    D["rows"].append(row); return ph, ah

CFG = getattr(builtins, "SLIP_CFG", None) or {}
_scA = PhysxSchema.PhysxSceneAPI(sc); _canA = PhysxSchema.PhysxRigidBodyAPI(st.GetPrimAtPath("/World/Items/SunFuel"))
from pxr import Usd as _Usd, UsdPhysics as _UP
_artA = [PhysxSchema.PhysxArticulationAPI(p) for p in _Usd.PrimRange(st.GetPrimAtPath(g['ROOT']), _Usd.TraverseInstanceProxies()) if p.HasAPI(_UP.ArticulationRootAPI)][0]
ORIG = dict(hz=_scA.GetTimeStepsPerSecondAttr().Get(), can=(_canA.GetSolverPositionIterationCountAttr().Get(), _canA.GetSolverVelocityIterationCountAttr().Get()),
            art=(_artA.GetSolverPositionIterationCountAttr().Get(), _artA.GetSolverVelocityIterationCountAttr().Get()))
def apply(c):
    global DT
    if "hz" in c: _scA.GetTimeStepsPerSecondAttr().Set(int(c["hz"])); DT = 1.0 / float(c["hz"])
    if "can" in c: _canA.GetSolverPositionIterationCountAttr().Set(int(c["can"][0])); _canA.GetSolverVelocityIterationCountAttr().Set(int(c["can"][1]))
    if "art" in c: _artA.GetSolverPositionIterationCountAttr().Set(int(c["art"][0])); _artA.GetSolverVelocityIterationCountAttr().Set(int(c["art"][1]))
D["cfg"] = dict(CFG); D["orig"] = ORIG

async def run():
    try:
        # [2026-12-05 사용자 "그 순서대로"] after_grasp: 접근·쥐기는 원래 설정, 쥔 직후에만 바꿈 (조합 설정이 베이스 정지 위치를 바꿔 맞춤 이동이 막히던 것 분리)
        if not CFG.get("after_grasp"):
            apply(CFG)
        GT = g['GraspTask']
        # 진단 준비: 캔을 7번 자리에 세워 놓음 (시험 배치 함수, tg_gn_body.place). 7번 마지막 내려놓기 뒤 누워 있었음
        D["place"] = str(await g['place'](1.111, -8.648, "U"))[:200]
        o, a = truth()
        D["can0"] = np.round(o, 3).tolist()
        item = dict(center=np.array(o[:2]), radius=0.029, z_bot=float(o[2]), z_top=float(o[2]) + 0.198, zc=float(o[2]) + 0.099, length=0.198,
                    certain=True, axis3=a)
        if CFG.get("zc_off"):            # [2026-12-05 사용자 "잡는 위치 문제"] 측정 오차처럼 물체 높이를 통째로 내림 -> 계획이 더 낮게 잡음 (무게중심 높이에서 잡기 재현)
            dz = float(CFG["zc_off"]); item.update(z_bot=item["z_bot"] + dz, z_top=item["z_top"] + dz, zc=item["zc"] + dz)
        K = A['kin']
        plan, tried = await asyncio.get_event_loop().run_in_executor(None, lambda: g['grasp_search'](dict(item), A['grid'], K, 0.0, yaw_span_deg=55,
                       m_base=g['PRM']['m_base'], m_arm=g['PRM']['m_arm'], discs=g['lynx_discs'](0.1), grip_half=g['GRIPPER'].half_width(0.058)))
        if plan is None:
            from collections import Counter
            D["err"] = "계획 없음 %s" % Counter(str(x[5]).split(' (')[0] for x in tried if len(x) > 5).most_common(4); return
        D["plan"] = plan["grasp"]["name"]
        gt = GT(item, "sunfuel", plan, 0.07)
        for step in (gt.go_pre, gt.measure, gt.final_in, gt.follow_item, gt.reach, gt.close):
            why = await step()
            D["log"].append((step.__name__, why))
            if why:
                D["err"] = "%s: %s" % (step.__name__, why); await gt.retreat_empty("diag_back"); return
        if CFG.get("after_grasp"):
            apply(CFG); D["applied_at"] = round(float(A.get("t", 0.0)), 2)
            await g['sim_sleep'](0.1)
        ref = snap("쥠", None)
        D["grip_vs_com_mm"] = round(float(-snap("쥠", None)[0][2] * 1000 - 78.0), 1) if True else None   # 손 중심이 캔 바닥에서 몇 mm 인가 - 무게중심 78 mm (MassAPI centerOfMass)
        for _ in range(80):                                               # S: 정지 4 s
            await g['sim_sleep'](0.05); snap("S 정지", ref)
        lg = float(g['q_named']()["lift_joint"])
        task = asyncio.ensure_future(g['joints'](vlin=0.01, lift_joint=lg + 0.03))   # L: 3 cm, 1 cm/s
        while not task.done():
            await g['sim_sleep'](0.05); snap("L 들기", ref)
        for _ in range(80):                                               # H: 4 s 유지
            await g['sim_sleep'](0.05); snap("H 유지", ref)
        if CFG.get("full"):                                               # [2026-12-05 사용자 "1m 주행까지 포함"] R: 팔 접기 -> D: 뒤로 1 m
            task = asyncio.ensure_future(g['joints'](vlin=float(CFG.get("v_arm", 0.10)), **g['arm_targets'](ext=0.0)))
            while not task.done():
                await g['sim_sleep'](0.05); snap("R 팔 접기", ref)
            x, y, th = g['base_pose2d']()
            task = asyncio.ensure_future(g['straight']((x - math.cos(th), y - math.sin(th)), th, float(CFG.get("v_base", 0.15)), nose=None, final=True, tag="diag_drive1m"))
            while not task.done():
                await g['sim_sleep'](0.05); snap("D 주행", ref)
            for _ in range(20):
                await g['sim_sleep'](0.05); snap("D 주행", ref)
            A['held'] = None; g['GRIPPER'].open(); await g['sim_sleep'](0.5)
        else:
            await g['joints'](vlin=0.01, lift_joint=lg + 0.003)                # 내려놓기
            A['held'] = None; g['GRIPPER'].open(); await g['sim_sleep'](0.5)
        if not CFG.get("full"):
            await gt.retreat_empty("diag_back")
    except Exception as e:
        import traceback; D["err"] = traceback.format_exc()[-600:]
    finally:
        try:
            apply(ORIG)
        except Exception:
            pass
        def at(tag, last=True):
            rr = [r for r in D["rows"] if r["tag"] == tag]
            return (rr[-1] if last else rr[0]) if rr else {}
        D["summary"] = {k: dict(d_deg=at(k).get("d_deg"), d_mm=at(k).get("d_mm"), fing=at(k).get("fing")) for k in ("S 정지", "L 들기", "H 유지", "R 팔 접기", "D 주행")}
        D["summary_max"] = {k: max([r_.get("d_deg", 0.0) for r_ in D["rows"] if r_["tag"] == k] or [None]) for k in ("S 정지", "L 들기", "H 유지", "R 팔 접기", "D 주행")}
        D["done"] = True
builtins.SLIP_DIAG_TASK = asyncio.ensure_future(run())
print("@@ slip diag started", DT)
