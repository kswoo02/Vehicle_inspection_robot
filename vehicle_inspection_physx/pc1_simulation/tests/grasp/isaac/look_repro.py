# [함수 단위 재현 2026-12-05 사용자 "측면으로 흘겨보듯 봐서 측정값이 틀어진 걸 수도 / 왼쪽 하단 객체를 본 것 같다"]
#   켜진 Isaac 그대로(차·지도·문 상태 유지). 시작 상태만 시험이 만듦: 베이스를 GUI 때 둘러본 자리로 옮기고, 캔을 (2.00,-8.70) 에 세움.
#   보기 자세는 LOOK_VIEW_PRM 후보를 한 개로 좁혀(시험 동안만, 끝나면 되돌림) GUI 때 고른 자세를 그대로 강제. 측정은 원본 _look_here 그대로.
import builtins, asyncio, math, copy, numpy as np
g = builtins.AUTO_NS; M = g["serve_door"].__globals__; A = g["AUTO"]
CASES = getattr(builtins, "LR_CASES", [
    ("GUI blook1 (561mm)", (4.074, -8.647, 3.112), 10, 0.1, 30.0),
    ("GUI bgrasp1 (605mm)", (4.092, -8.709, 3.096), 0, 0.0, 30.0),
    ("GUI bgrasp2 (548mm)", (4.092, -8.709, 3.096), 10, 0.2, 30.0),
    ("HL ok (13mm)", (4.105, -8.755, 3.090), 0, 0.0, 30.0),
    ("oblique -20", (4.092, -8.709, 3.096), -20, 0.1, 30.0),
    ("oblique +20", (4.092, -8.709, 3.096), 20, 0.1, 30.0),
])
builtins.LR = dict(done=False, rows=[], err=None)
async def run():
    P0 = copy.deepcopy(M["LOOK_VIEW_PRM"])
    car = getattr(builtins, "SG_CUR_CAR", None)
    try:
        for name, b, dy, e, pd in CASES:
            r = dict(case=name, base=b, dyaw=dy, ext=e, pitch=pd)
            g["GRIPPER"].open(v=1.0)
            await g["joints"](vrot=0.8, **g["arm_targets"](yaw=0.0, pitch=0.0, roll=0.0)); await g["joints"](**g["arm_targets"](ext=0.0))
            for _ in range(3):                                         # [시험 버그 수정] 첫 경우 옮긴 자리가 0.27 m 밀림 -> 확인 후 다시 옮김
                A["hold"] = None
                a_ = g["art"](); a_.set_world_pose(position=np.array([b[0], b[1], 0.005]), orientation=np.array([math.cos(b[2] / 2), 0, 0, math.sin(b[2] / 2)]))
                a_.set_linear_velocity(np.zeros(3)); a_.set_angular_velocity(np.zeros(3))
                await g["sim_sleep"](1.0); await g["wait_base_still"](tag="lr")
                _bb = g["base_pose2d"]()
                if math.hypot(_bb[0] - b[0], _bb[1] - b[1]) < 0.02 and abs(g["wrap"](_bb[2] - b[2])) < math.radians(1.5):
                    break
            await g["place"](2.00, -8.70, "U"); await g["sim_sleep"](2.0)
            o, ax = g["truth"](); tr = o + 0.0875 * ax; r["truth"] = np.round(tr, 3).tolist()
            r["base_real"] = [round(float(v), 3) for v in g["base_pose2d"]()]
            M["LOOK_VIEW_PRM"].update(dyaw_deg=(dy,), ext=(e,), pitch_deg=(pd,), second=False, min_vis=0.0)
            n0 = len(A["log"])
            items = await g["_look_here"]("sunfuel", car)
            r["found"] = [dict(c=np.round(np.asarray(i["center"])[:2], 3).tolist(), err_mm=round(float(np.linalg.norm(np.asarray(i["center"])[:2] - tr[:2])) * 1000, 1),
                               certain=i.get("certain_why"), conf=i.get("conf")) for i in (items or [])]
            r["log"] = [{k: v for k, v in L.items() if k in ("t", "msg", "top", "ext", "pitch_deg", "yolo", "found", "why")} for L in A["log"][n0:] if isinstance(L, dict) and L.get("msg") in ("보기 자세 계획", "look", "보기 자세: 베이스 회전 실패 -> 이 자세 건너뜀")]
            r["cap_k"] = len(getattr(builtins, "CAP_LOG", [])) - 1
            builtins.LR["rows"].append(r)
    except Exception:
        import traceback; builtins.LR["err"] = traceback.format_exc()
    finally:
        M["LOOK_VIEW_PRM"].clear(); M["LOOK_VIEW_PRM"].update(P0)
        builtins.LR["done"] = True
asyncio.ensure_future(run())
print("@@ look_repro started", len(CASES))
