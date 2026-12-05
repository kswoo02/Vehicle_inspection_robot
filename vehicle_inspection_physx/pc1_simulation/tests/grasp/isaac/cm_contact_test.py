# [시험 2026-12-04] 설계 7-③: 새 거리 함수(구 모델 + 라이다 점)의 여유 vs Isaac 실제 접촉.
#   베이스를 차 옆면 앞으로 옮기고, 높이 3 가지에서 팔을 5 mm 씩 천천히 뻗어 PhysX 접촉(차)이 처음 생기는 순간의 예측 여유를 기록.
#   좋은 결과: 접촉 순간 예측 여유 <= 0 (안전 쪽) 이고 너무 음수가 아님 (지나친 보수).
import builtins, asyncio, math
import numpy as np
g = builtins.AUTO_NS; A = g['AUTO']; cm = builtins.CM; T_ = g['T_']
X = builtins.CCT = dict(done=False, trials=[], err=None, phase='init')
async def _go():
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("collision_model", VINSP_SIM + "navigation/collision_model.py")
        cm2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm2); builtins.CM = cm2
        cm_ = cm2
        r, m = cm_.model()
        P = A['grid'].pts3
        cloud = cm_.DoorCloud((0.5, -8.93)); cloud.add(P)
        X['cloud_lidar'] = len(cloud.P)
        USE_DEPTH = getattr(builtins, 'CCT_DEPTH', True)
        await g['joints'](vrot=0.8, **g['arm_targets'](yaw=0.0, pitch=0.0, roll=0.0))
        await g['joints'](vlin=0.1, **g['arm_targets'](ext=0.0))
        X['phase'] = 'base'
        await g['straight'](np.array([-0.15, -8.93]), 0.0, 0.08, tag='cm_test')
        await g['sim_sleep'](1.0)
        a = g['art'](); names = list(a.dof_names)
        if USE_DEPTH:                                   # [2회차] 머리·손목 깊이 점 추가 (실제 흐름: 집기 전 문 앞에서 봄). 높이마다 팔 접은 채 한 번씩
            for lv in (0.35, 0.65, 0.95):
                await g['joints'](vlin=0.1, **g['arm_targets'](lift=lv))
                await g['sim_sleep'](0.5)
                fr = await g['capture'](("wrist", "head"))
                for n_ in ("wrist", "head"):
                    cloud.add(g['depth_points'](fr[n_], stride=1))
            X['cloud_all'] = len(cloud.P)
        sp = cloud.tree()[2]; X['spacing_mm'] = [round(float(np.percentile(sp, q)) * 1000, 1) for q in (10, 50, 90, 99)]
        for lift in (0.35, 0.65, 0.95):
            X['phase'] = 'lift %.2f' % lift
            await g['joints'](vlin=0.1, **g['arm_targets'](ext=0.0))
            await g['joints'](vlin=0.1, **g['arm_targets'](lift=lift))
            await g['sim_sleep'](0.5)
            T_['contacts'] = {}
            tr = dict(lift=lift, steps=[], contact=None)
            e = 0.0
            while e <= 0.52:
                await g['joints'](vlin=0.02, **g['arm_targets'](ext=e))
                await g['sim_sleep'](0.15)
                q = dict(zip(names, [float(v) for v in a.get_joint_positions()]))
                b = g['base_pose2d']()
                C, R, G, L = m.world(r.fk(q, b, A.get('ground_z', 0.0)))
                c = cloud.clearance(C, R)
                i = int(np.argmin(c))
                ext_now = sum(q[n] for n in ('arm_l1_joint', 'arm_l2_joint', 'arm_l3_joint', 'arm_l4_joint'))
                ct = g['contacts']()['car_touch']
                tr['steps'].append((round(ext_now, 4), round(float(c[i]), 4), str(L[i])))
                if ct:
                    _lk = [k.split('|')[0] for k in ct]
                    tr['contact_link_pred'] = {lk: round(float(c[L == lk].min()), 4) for lk in _lk if (L == lk).any()}
                    tr['contact'] = dict(ext=round(ext_now, 4), pred_clear=round(float(c[i]), 4), pred_link=str(L[i]), pred_clear_no_err=round(float(c[i] + cm_.COLL_PRM['err']), 4), touch=ct)
                    break
                e += 0.005
            X['trials'].append(tr)
            await g['joints'](vlin=0.05, **g['arm_targets'](ext=0.0))
        X['phase'] = 'back'
        await g['joints'](vlin=0.1, **g['arm_targets'](lift=0.3))
        await g['straight'](np.array([-0.55, -8.93]), 0.0, 0.08, tag='cm_test')
    except Exception:
        import traceback; X['err'] = traceback.format_exc()[-800:]
    X['done'] = True
asyncio.ensure_future(_go()); print('@@ go')
