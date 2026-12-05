# [지표 2026-12-05 사용자 "검출하던 위치하고 나온 뒤에 바구니로봇 호출하는 위치까지 기억하고 테스트 돌리면서 성능 지표 뽑아내자"] 시험 쪽만.
#   1 m 후진 판정(drive1m) 뒤 쥐고 있으면 원본 auto_mission.handover(item) 를 그대로 부름: (진입 직선 후퇴) -> 리프트 이동 높이 -> 스캔
#   -> handover_spot / rendezvous 로 회수 자리 이동 -> Lynx 쪽으로 회전 -> 물품을 바구니 테두리 위로. 'Lynx 부르기'(lynx_goto) 순간에 멈춤:
#   시험 대역(stub)이 그때 Stretch 자세·Lynx 가 올 자리·캔-손 거리를 기록하고 멈춤 신호를 던짐 (Lynx 는 움직이지 않음). 바구니에 넣기는 아직 안 함.
import builtins, math, numpy as np
g = builtins.AUTO_NS; A = g['AUTO']
class StopAtCall(Exception):
    pass
orig = getattr(g['run_grasp'], "_orig_call", g['run_grasp'])          # drive1m 이 감싼 run_grasp
lynx_goto_orig = getattr(g['lynx_goto'], "_orig", g['lynx_goto'])
CALL = {}
def _can_hand():
    p, _ = g['_rp']("/World/Items/SunFuel").get_world_pose(); T = np.asarray(g['pose'](g['ROOT'] + "/grasp_center_link"), float)
    return float(np.linalg.norm(np.asarray(p, float) - T[:3, 3]))
def lynx_goto_stub(path, yaw=None, *a, **k):
    b = g['base_pose2d'](); q = g['q_named']()
    p_end = np.asarray(path, float)[-1] if path is not None and len(path) else None
    CALL.update(stretch=np.round(b, 3).tolist(), lynx_to=None if p_end is None else np.round(p_end[:2], 3).tolist(), lynx_yaw=None if yaw is None else round(float(yaw), 3),
                lift=round(float(q["lift_joint"]), 3), can_hand_mm=round(_can_hand() * 1000, 1), held_flag=A.get("held") is not None, t=round(float(A.get("t", 0.0)), 1))
    raise StopAtCall()
lynx_goto_stub._orig = lynx_goto_orig
async def run_grasp_call(item, K, rec, o0):
    r = await orig(item, K, rec, o0)
    d = rec.get("drive1m") or {}
    if not d.get("held_after"):
        rec["call"] = dict(done=False, why="1 m 판정 실패라 안 함"); return r
    CALL.clear(); t0 = float(A.get("t", 0.0)); d0 = _can_hand()
    full = getattr(builtins, "HC_MODE", "call") == "full"           # [2026-12-05 사용자 "바구니 안에 넣었음 판정으로 성능지표"] full: 원본 handover 를 끝까지 (Lynx 부르기·바구니 재기·놓기·평가)
    if not full:
        g['lynx_goto'] = lynx_goto_stub
    st0 = A.get("state")
    _lp = []                                                         # Lynx 부르기 순간 기록 (full: 감싸서 기록만 하고 원본 실행)
    if full:
        def _goto_rec(path, yaw=None, *a, **k):
            b = g['base_pose2d'](); p_end = np.asarray(path, float)[-1] if path is not None and len(path) else None
            _lp.append(dict(stretch=np.round(b, 3).tolist(), lynx_to=None if p_end is None else np.round(p_end[:2], 3).tolist(), t=round(float(A.get("t", 0.0)), 1),
                            can_hand_mm=round(_can_hand() * 1000, 1), held_flag=A.get("held") is not None))
            return lynx_goto_orig(path, yaw, *a, **k)
        g['lynx_goto'] = _goto_rec
    try:
        ok, why = await g['handover'](A["held"]["item"])
        if full:
            res = dict(done=True, mode="full", in_basket=bool(ok), detail=why if isinstance(why, dict) else str(why), reached=bool(_lp), **({"call": _lp[0]} if _lp else {}))
        else:
            res = dict(done=True, reached=False, why="handover 가 부르기 전에 끝남: %s %s" % (ok, why))
    except StopAtCall:
        res = dict(done=True, reached=True, why="ok", **CALL)
    except Exception as e:
        import traceback; res = dict(done=True, reached=bool(_lp), in_basket=False, why="오류 " + traceback.format_exc()[-300:])
    finally:
        g['lynx_goto'] = lynx_goto_orig
    res["t_s"] = round(float(A.get("t", 0.0)) - t0, 1)
    if res.get("reached") and not full:
        res["held_at_call"] = bool(abs(res["can_hand_mm"] / 1000.0 - d0) < 0.03 and res["held_flag"])
    if full:                                                         # 별도 확인 (Isaac 정답): 2 s 뒤 캔이 바구니 높이 범위에 그대로 있나
        await g['sim_sleep'](2.0)
        try:
            p, _ = g['_rp']("/World/Items/SunFuel").get_world_pose(); lp = g['lynx_pose']()
            res["can_after"] = [round(float(v), 3) for v in p]; res["lynx_after"] = [round(float(v), 3) for v in lp]
            res["can_to_lynx_xy_mm"] = round(float(np.hypot(p[0] - lp[0], p[1] - lp[1])) * 1000, 1)
        except Exception as e:
            res["can_after"] = str(e)[:100]
    rec["call"] = res
    if A.get("held") is not None:                                    # 다음 사례 준비 (시험만): 아직 쥐고 있으면 놓음. 캔은 시험 루프가 치움
        A["held"] = None; g['GRIPPER'].open(); await g['sim_sleep'](0.5)
    A["state"] = st0
    return r
run_grasp_call._orig_call = orig
g['run_grasp'] = run_grasp_call
print("@@ handover_call on", g['run_grasp'].__name__, "inner", orig.__name__)
