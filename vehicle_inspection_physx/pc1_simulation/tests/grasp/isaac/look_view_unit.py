# [함수 단위 시험 2026-12-05] look_view_plan: 지금 B 뒤 둘러보기 자리(로봇 그대로)에서 원본 함수만 불러 판정·점수·시간 확인 (로봇 안 움직임).
#   plan_in_thread 로 부름 (실제와 같음). 비교: 이전 look_pose_safe 가 고른 자세의 점수.
import builtins, asyncio, math, time, numpy as np
g = builtins.AUTO_NS; M = g["serve_door"].__globals__
car = getattr(builtins, "SG_CUR_CAR", None)
async def run():
    t0 = time.time()
    inp = M["look_view_inputs"](1.10); t1 = time.time()
    plan, rec = await M["plan_in_thread"](M["look_view_plan"], 1.10, car, *inp); t2 = time.time()
    out = dict(base=[round(v, 3) for v in inp[0]], turn_ok=inp[2], t_inputs=round(t1 - t0, 2), t_plan=round(t2 - t1, 2), rec=rec)
    # 이전 판정이 고른 자세 (팔 0.2, 손목 0°) 와 원래 자세 (0.3, 45°) 의 점수만 따로
    out["top5"] = [(c["dyaw"], c["ext"], round(math.degrees(c["pitch"])), c["wyaw"], c["vis"], c["in_frame"], c["score"]) for c in plan[:5]]
    out["old_pick_rank"] = [i for i, c in enumerate(plan) if c["dyaw"] == 0 and c["ext"] == 0.2 and abs(math.degrees(c["pitch"]) - 45) < 1]
    builtins.LV_UNIT = out
asyncio.ensure_future(run())
print("@@ started")
