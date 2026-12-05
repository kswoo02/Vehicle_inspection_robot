"""옆에서 집기 한 번 (단계별 메서드). setup_auto.py 가 auto_mission.py 다음에 같은 전역 공간으로 exec 한다.
쓰는 전역: auto_mission.py (nav, straight, fold_arm, fold_vlin, ARM_PRM, track_item, TRACK_PRM, wait_base_still, raise_safely,
           _car_touch_count, _attach_prim, approach_grasp, plan_to_car, retract_lift, log, PRM), item_measure.py (measure_best,
           grasp_from_measure), reach_ik.py (reach_solve, tool_world, REACH_PRM), gripper.py (GRIPPER), stretch.py (q_named, pose,
           arm_targets, joints, ROOT).
호출: auto_mission.serve_door -> ok, why = await GraspTask(item, item_cls, plan, up).run()
"""
import asyncio
import math

import numpy as np



# [2026-12-04 사용자 승인 "A안 적용"] 맞춤 보정 이동만의 도착 기준. 주행 기본 tol_xy 1.5 cm 는 맞춤이 요구하는 손끝 오차(side_room 1.25 cm)보다 커서
#   13~24 mm 보정 명령에도 베이스가 거의 안 움직임 (실제 집기 2·3번 실패). 측정 (base_fine_test.py): 기본 기준 남는 오차 6~11 mm, 5 mm 기준 3~8 mm.
ALIGN_TOL_XY = 0.005

# [2026-12-05 사용자] 잘못 쥠 판정: 닿은 각 > 벌림 + over_open 이면 들지 않음. 0.03 = 성공 최대 초과분(0)과 실패(+0.20) 사이, 측정 흔들림 여유
GRIP_REJECT_PRM = dict(use=True, over_open=0.03)

# [2026-12-05 사용자 승인 "미션 코드에 넣고"] 쥐고 있는 동안만 로봇 관절 묶음(articulation) 솔버 반복을 올림. 월드 물리 주기(60 Hz, 팀 공용)는 그대로.
#   근거 (slip_diag, 60 Hz, 쥔 직후 적용, Isaac 정답, test_logs/runs/20261205_slip_diag_60_*.json): 1 m 후진 뒤 손 안 캔 회전
#   그대로 32 / 64.5°, 로봇 64/8 15.8°, 로봇 128/16 5.3 / 3.6°, 캔 64/8 10°. 베이스 1 m 주행·시간 차이 없음.
#   쥐기 전부터 올리지 않는 이유: 로봇 64/8 을 처음부터 켜면 베이스 정지 위치가 달라져 문 근처 맞춤 이동이 막힘 (조합 진단 0/3).
HOLD_SOLVER_PRM = dict(use=True, pos=128, vel=16)
_HOLD_SOLVER = {}


# [2026-12-05 사용자 "속도 낮추기를 해줘"] 쥔 동안 손목 카메라 깊이로 손 안 물품 축을 보고, 쥔 직후보다 thr_deg 넘게 돌면 주행·관절 속도를 slow 배로 낮춤.
#   손 기준으로만 잼: 점 = inv(손 자세) @ 카메라 자세 @ 깊이 점 (카메라는 손에 고정 -> 실물은 손-카메라 보정값. 베이스 위치·Isaac 좌표 안 씀).
#   YOLO 를 쓰지 않는 이유: 쥔 상태는 물품이 카메라 바로 앞에서 손가락에 가려 YOLO 가 못 찾음 (12-05 시험 0/17, 사용자 "이미 여러번 겪었어").
#   근거 (12-05 운전석 뒤 1 회, Isaac 정답 대비, tests/gripper_tests_20261203/wrist_rel_depth.py): 절대값은 손가락 점이 섞여 약 5° 크게 나오지만
#   쥔 직후 대비 변화는 맞음 (정답 3.8 -> 12.2°, 측정 8.3 -> 18.2°; 정답 57.6° 측정 60.0°). 그래서 쥔 직후 값을 기준으로 뺀 변화만 씀.
#   thr_deg 20: [선정] 측정 변화 오차 (약 1.5°) 의 10 배 넘게, 빠짐(약 90°) 전에 잡는 값. slow 0.5: [선정] 표본 없음 - 시험으로 확인할 값.
#   한계: 옆으로 잡은 물품 (물품 축 ~ 손 z) 기준. 손 축 둘레 반지름 r, 길이 ±half 안의 점만 씀.
INHAND_PRM = dict(use=True, period=1.0, thr_deg=20.0, slow=0.5, r=0.045, half=0.13, min_pts=500,
                  base_max_deg=30.0, base_tries=5)
# [2026-12-06 사용자 "2회차 전에 넣자"] 기준(쥔 직후 축) 확인: 옆으로 잡은 물품은 쥔 순간 축이 손 z 와 거의 나란함 -> base_max_deg 넘게 벗어난 기준은 버리고 다시 잼.
#   base_tries 번 다 안 맞으면 이번 집기는 감시 끔 (오탐으로 감속하지 않게, 기록만).
#   근거: 12-06 전체 미션 1회차 기준 축 [-0.018, 0.999, 0.047] (손 z 와 87°, 점 2441) -> 캔은 정답 1.8° 인데 84.6° 로 재서 감속.
#   정상 기준은 손 z 와 1.2°, 1.9° (12-06 지표 기록), 지표 28 회 측정-정답 평균 차 2.4° (기준 정상). [이전] 첫 측정을 그대로 기준


def inhand_axis(frame, T_hw):
    """손목 깊이 영상 -> 손 좌표의 물품 축 (단위 벡터, z 가 + 쪽) 또는 None. T_hw = inv(손 자세) (영상과 같은 순간)."""
    P = INHAND_PRM
    d = np.asarray(frame["depth"], float)
    Ph, _ = PERC["_backproject"](np.isfinite(d), d, np.asarray(T_hw, float) @ np.asarray(frame["T_wc"], float), cam="wrist")
    Ph = np.asarray(Ph, float).reshape(-1, 3)
    Q = Ph[(np.hypot(Ph[:, 0], Ph[:, 1]) < P["r"]) & (np.abs(Ph[:, 2]) < P["half"])]
    if len(Q) < P["min_pts"]:
        return None, len(Q)
    w, V = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
    ax = V[:, -1]
    return (ax if ax[2] >= 0 else -ax), len(Q)


async def inhand_watch(tag=""):
    """쥔 동안 (AUTO["held"] 가 있는 동안) period 마다 손 안 물품 축을 재서 처음보다 thr_deg 넘게 돌면 STRETCH["slow"] = slow. 놓으면 1.0 으로 되돌리고 끝."""
    P = INHAND_PRM
    T_["slow"] = 1.0
    st = AUTO["inhand"] = dict(tag=tag, base=None, n=0, max_deg=0.0, slow=False, last=None, base_rej=0, off=False)
    held0 = AUTO.get("held")
    try:
        while AUTO.get("held") is not None and AUTO.get("held") is held0:
            try:
                fr = await capture(("wrist",))
                T_hw = np.linalg.inv(np.asarray(pose(ROOT + "/grasp_center_link"), float))
                ax, n = inhand_axis(fr["wrist"], T_hw)
            except Exception as e:                                   # noqa: BLE001
                ax, n = None, 0
                st["err"] = str(e)[:80]
            if ax is not None and not st["off"]:
                st["n"] += 1
                if st["base"] is None:
                    a_z = math.degrees(math.acos(min(1.0, abs(float(ax[2])))))
                    if a_z > P["base_max_deg"]:
                        st["base_rej"] += 1
                        log("손 안 회전 감시 기준 버림", tag=tag, axis=np.round(ax, 3).tolist(), deg_to_hand_z=round(a_z, 1), pts=n, k=st["base_rej"])
                        if st["base_rej"] >= P["base_tries"]:
                            st["off"] = True
                            log("손 안 회전 감시 끔 (기준 못 잡음)", tag=tag)
                    else:
                        st["base"] = ax
                        log("손 안 회전 감시 기준", tag=tag, axis=np.round(ax, 3).tolist(), pts=n, deg_to_hand_z=round(a_z, 1))
                else:
                    dg = math.degrees(math.acos(min(1.0, abs(float(ax @ st["base"])))))
                    st["last"] = round(dg, 1); st["max_deg"] = round(max(st["max_deg"], dg), 1)
                    if dg > P["thr_deg"] and not st["slow"]:
                        st["slow"] = True
                        T_["slow"] = P["slow"]
                        log("손 안 회전 -> 속도 낮춤", tag=tag, deg=round(dg, 1), thr=P["thr_deg"], slow=P["slow"], phase=AUTO.get("state"))   # [버그 수정] log 가 state 를 스스로 넣음 -> 같은 이름 겹쳐 TypeError (감시가 죽고 속도 되돌아감)
            await sim_sleep(P["period"])
    finally:
        T_["slow"] = 1.0
        log("손 안 회전 감시 끝", tag=tag, n=st["n"], max_deg=st["max_deg"], slowed=st["slow"])


def hold_solver(on, why=""):
    """on: 로봇 관절 묶음 솔버 반복을 HOLD_SOLVER_PRM 으로, off: 처음 읽어 둔 원래 값으로."""
    if not HOLD_SOLVER_PRM["use"]:
        return
    try:
        if "api" not in _HOLD_SOLVER:
            import omni.usd
            from pxr import Usd, UsdPhysics, PhysxSchema
            st = omni.usd.get_context().get_stage()
            p = [x for x in Usd.PrimRange(st.GetPrimAtPath(ROOT), Usd.TraverseInstanceProxies()) if x.HasAPI(UsdPhysics.ArticulationRootAPI)][0]
            api = PhysxSchema.PhysxArticulationAPI(p)
            _HOLD_SOLVER.update(api=api, orig=(api.GetSolverPositionIterationCountAttr().Get(), api.GetSolverVelocityIterationCountAttr().Get()))
        if _HOLD_SOLVER.get("on", False) == bool(on):
            return
        api = _HOLD_SOLVER["api"]
        pv = (HOLD_SOLVER_PRM["pos"], HOLD_SOLVER_PRM["vel"]) if on else _HOLD_SOLVER["orig"]
        api.GetSolverPositionIterationCountAttr().Set(int(pv[0])); api.GetSolverVelocityIterationCountAttr().Set(int(pv[1]))
        _HOLD_SOLVER["on"] = bool(on)
        log("쥔 동안 관절 솔버", on=bool(on), iters=list(pv), why=why)
    except Exception as e:
        log("쥔 동안 관절 솔버 실패", err=repr(e)[:200])


LINE_AWAY_PRM = dict(use=True, tol=0.002)   # [2026-12-05 사용자] 정렬 이동: 지금보다 여유가 줄지 않으면 허용 (tol: 계산 잡음 2 mm)


class GraspTask:
    """옆에서 집기 한 번: 진입 -> 측정 -> 최종 진입 -> 따라가기 -> 뻗기 -> 닫기 -> 들고 빼기.
    단계 메서드는 실패하면 이유 문자열, 계속하면 None. 손가락은 GRIPPER (robots/robot1/gripper.py)."""

    def __init__(self, item, item_cls, plan, up, direct=False):
        self.item, self.cls, self.plan, self.up = item, item_cls, plan, up
        self.direct = bool(direct)                                   # [2026-12-03 사용자] 위에서 보고 잰 직후: 어프로치 단계(진입 시작점 이동 + 진입점 재측정)를 건너뜀
        self.K = AUTO["kin"]
        self.bx, self.by, self.yaw = plan["base"]
        self.px, self.py, _ = plan["pre_base"]
        self.n0, self.q_open, self.gc = 0, None, None
        self.ext_new, self.used_base = None, None                    # align 결과: 뻗을 길이, 잡은(시도한) 베이스 자세
        # [2026-12-03 사용자] 기운·누운 물체: 손목 (yaw, pitch, roll) 은 물체 축에서 (grasp_search 와 같은 규칙). 서 있으면 (0, 0, 0)
        self.wrist = tuple(plan.get("wrist", (0.0, 0.0, 0.0)))
        # [2026-12-03 사용자] Fetch 후보 계획(plan["grasp"]): 잡는 점(물품 가운데 기준)·손 자세(월드)를 그대로 쓰고, 손목 자세 경로(align_tilt·reach_tilt)로 실행
        self.grasp = plan.get("grasp")
        self.tilt = any(abs(v) > 1e-6 for v in self.wrist) or self.grasp is not None
        self.sol = None
        self.remeasured = None                                       # 기울기가 계획과 달라 다시 계획할 때의 측정
        self.phi = float(plan.get("phi", 0.0))                       # [2026-12-03 B 방식] 축 둘레 접근각 (grasp_search 가 고름)
        self.line = []                                               # reach_tilt 가 지난 (리프트, 팔) 들: 나올 때 거꾸로
        AUTO["obj_views"] = []                                       # 이 집기에서 쌓는 시점 점 (measure_best)
        AUTO["obj_views_base"] = None
        item_clear(item, tag="plan")                                 # [2026-12-03 사용자] 계획에 쓴 물품 자리를 장애물 지도에서 비움

    async def run(self):
        """반환 (성공, 이유)."""
        AUTO["wrist_aim"] = False
        # [2026-12-03 사용자] direct: 가까이에서 위에서 본 측정이 방금 있으므로 go_pre·measure 대신 go_direct (선 자리에서 리프트·벌림만 맞춤) 뒤 바로 최종 진입.
        #   [이전] 항상 go_pre -> measure 부터
        head = (self.go_direct,) if self.direct else (self.go_pre, self.measure)
        for step in head + (self.final_in, self.follow_item, self.reach, self.close, self.lift_out):
            why = await step()
            if why:
                await aim_release()                                  # 숙여 둔 손목이 있으면 수평으로
                return False, why
        return True, "ok"

    async def back(self, tag):
        """들어온 직선으로 진입 시작점까지 물러남."""
        await straight((self.px, self.py), self.yaw, 0.10, nose=None, final=True, tag=tag)

    def pad_error(self):
        """계획 팔 길이로 뻗었을 때 손끝 위치(순기구학: 지금 리프트·IK 손목 yaw 포함)와 물품 중심의 차이. 반환 (팔 방향, 옆 방향, 베이스 자세).
        [수정 2026-12-03 사용자] 손목 yaw 를 넣음. [이전] 베이스 + (PAD_X0 + 팔 길이, PAD_Y) - 손목 yaw 가 빠져 실제 옆 오차와 10~17 mm 다름 (시험)."""
        b = base_pose2d()
        Rb = rot2(b[2])
        q = q_named()
        p = tool_world(pose(ROOT + "/base_link"), q["lift_joint"], self.plan["ext"], q["wrist_yaw_joint"],
                       q["wrist_pitch_joint"], q["wrist_roll_joint"])        # [2026-12-03] 손목 pitch·roll 포함 (0 이면 이전과 같음)
        dv = np.asarray(self.item["center"], float) - p[:2]
        return float(dv @ Rb[:, 0]), float(dv @ Rb[:, 1]), b

    def side_ok(self, d_side):
        """옆 오차가 벌린 손가락 안쪽 여유 안인가 (GRIPPER.side_room: 벌린 컵 간격 - 실제 지름 추정)."""
        return abs(d_side) < GRIPPER.side_room(2 * self.item["radius"])

    async def go_pre(self):
        """진입 시작점까지 (차 모델이 있으면 민코프스키 경로, 아니면 격자 경로) -> 리프트."""
        AUTO["state"] = "approach"
        plan, vm, ok = self.plan, AUTO.get("vehicle_model"), False
        if vm is not None and PRM.get("approach") == "minkowski":
            ok, AUTO["vehicle_model"], pre_w, base_w = await approach_grasp(vm, plan_to_car(vm, plan, self.item))
            if ok:
                d_base = float(np.hypot(base_w[0] - plan["base"][0], base_w[1] - plan["base"][1]))
                if d_base > REACH_PRM["car_jump_max"]:                 # 차 모델이 튀어 목표가 크게 바뀜 -> 그 갱신은 버리고 계획(월드)대로
                    log("집기 목표 갱신 버림 (차 모델 흔들림)", d_base=round(d_base, 3), limit=REACH_PRM["car_jump_max"])
                    ok = False
                else:
                    # 진입 앞 자리만 차 기준. 최종 진입 목표·방향은 물품 기준 그대로 (차 기준 인식 잡음 5 cm, 1.5° 가 팔 끝에 실림: 18회차)
                    self.px, self.py, _ = pre_w
                    log("집기 목표", pre_car=np.round([self.px, self.py], 3).tolist(), base_item=np.round([self.bx, self.by], 3).tolist(),
                        d_base_if_car=round(d_base, 3))
        # [2026-12-03 사용자] 접근 단계에서는 '이동할 때 리프트 최저' 규칙을 쓰지 않음: 가는 길에 코·팔 여유가 되면 둘러보기 높이 그대로 감
        #   (내렸다가 진입점에서 다시 올리는 약 20 s 를 없앰). 여유가 모자라면 이전처럼 내림. [이전] 항상 리프트 최저
        keep = lift_keep_ok((self.px, self.py), self.yaw)
        if not ok and not await nav((self.px, self.py), self.yaw, tag="pre_grasp", face_path=False, keep_lift=keep):   # 차 쪽을 보며
            return "진입 시작점 이동 실패"
        if not await raise_safely(plan["lift"], tag="grasp_lift"):
            return "진입점에서 리프트를 올릴 수 없음"
        if math.hypot(*(np.array(base_pose2d()[:2]) - [self.px, self.py])) > 0.01:
            await straight((self.px, self.py), self.yaw, 0.08, tag="pre_return")

    async def go_direct(self):
        """[2026-12-03 사용자] 어프로치 단계 없이: 선 자리에서 리프트를 잡는 높이로 올리고 벌림·잡는 깊이만 맞춘 뒤 최종 진입으로 넘어감.
        물품 값은 위에서 본 측정 그대로 (최종 진입 뒤 follow_item 이 다시 재서 맞춤)."""
        AUTO["state"] = "approach"
        # [2026-12-04 사용자] 위에서 본 자리에 그대로 서 있음 (top_look_once 가 물러나지 않음): 선 자리 ~ 집는 자리 직선이 비어 있을 때만 바로 들어감.
        #   막혔으면 위에서 보기의 진입 시작점으로 먼저 물러남 (이전 흐름과 같은 출발점). [이전] 검사 없이 선 자리(= 진입 시작점)에서 진입
        pre = AUTO.get("top_look_pre"); AUTO["top_look_pre"] = None
        if pre is not None:
            b_now = tuple(float(v) for v in base_pose2d())
            try:
                ok_line = self.line_ok(b_now, (self.bx, self.by, self.yaw))
            except Exception as e:
                ok_line = False
                log("바로 진입 검사 실패", err=str(e)[:80])
            log("바로 진입 검사", ok=bool(ok_line), at=np.round(b_now, 3).tolist(), base=np.round([self.bx, self.by, self.yaw], 3).tolist())
            if not ok_line:
                await straight(pre[:2], pre[2], 0.10, nose=None, final=True, tag="direct_back")
        self.px, self.py = (float(v) for v in base_pose2d()[:2])     # 물러날 때 돌아올 자리 = 지금 선 자리
        if not await raise_safely(self.plan["lift"], tag="grasp_lift_direct"):
            return "선 자리에서 리프트를 올릴 수 없음"
        w = 2.0 * float(self.item["radius"])
        if self.grasp is not None:
            log("잡는 깊이 (측정 폭 기준)", **GRIPPER.grasp_depth(w, frac=GRASP_RULE.get("depth_frac", 0.6)))
        item_clear(self.item, tag="direct")
        self.q_open = GRIPPER.open_for(w)
        GRIPPER.open(self.q_open, v=1.0)
        log("어프로치 생략: 선 자리에서 바로 진입", at=np.round(base_pose2d(), 3).tolist(), base=np.round([self.bx, self.by, self.yaw], 3).tolist())

    async def measure(self):
        """진입점에서 손목 카메라로 재서 모양·폭·중심 -> 잡는 높이·깊이와 벌림 (못 찾으면 옛 위치로 팔을 뻗지 않음)."""
        # [2026-12-03 사용자] 손목을 숙여 물품을 화면 가운데 쪽에 두고 찍기 (위에서 잡는 계획은 리프트를 먼저 올려 카메라가 물품보다
        #   20 cm 넘게 높아짐 -> 수평으로 보면 물품이 화면 아래 가장자리·문틀에 걸려 YOLO 가 못 찾음: 12-03 앞문 시험). 둘러보기 30° 숙여 보기와 같은 방식.
        #   [2026-12-03 사용자] + 좌우로도 물품을 바라봄 (auto_mission.aim_wrist: 측정 순간에만, 잰 뒤 손목 0 으로)
        #   [이전] pitch 만: atan2(패드 높이 - 물품 높이, 수평 거리), 0 ~ MEASURE_PITCH_MAX
        yaw_a, pitch, why_aim = aim_wrist(self.item)
        if pitch > 0.05 or abs(yaw_a) > 0.0:
            GRIPPER.open(GRIP_MAX, v=1.0)                            # 손가락이 시야를 가리지 않게 (둘러보기와 같음)
            await joints(vrot=0.5, **arm_targets(yaw=yaw_a, pitch=pitch))
            await sim_sleep(0.4)
        me, minfo = await measure_best(self.cls, near_xy=self.item["center"], max_d=TRACK_PRM["max_jump"])
        try:
            fr_ = AUTO.get("last_measure_frame")
            if fr_ is not None:
                save_image("pre_measure_%s" % minfo.get("src", "fail")[:5], fr_["rgb"], fr_.get("masks", []))
        except Exception:
            pass
        # [2026-12-03 사용자] 숙여서 봐야 하는 자리면 최종 진입·정렬의 다시 재기까지 숙인 채 둔다 (지금 자리와 최종 자리 모두 여유가 있을 때만).
        #   [이전] 잰 뒤 바로 수평 (그 뒤 다시 잴 때마다 숙였다 폈다 함)
        AUTO["wrist_aim"] = (pitch > 0.05 or abs(yaw_a) > 0.0) and aim_hold_ok(self.item, yaw_a, pitch, at=(self.bx, self.by))
        if (pitch > 0.05 or abs(yaw_a) > 0.0) and not AUTO["wrist_aim"]:
            await joints(vrot=0.5, **arm_targets(yaw=0.0, pitch=0.0))
        log("집기 전 측정 자세", yaw_deg=round(math.degrees(yaw_a), 1), pitch_deg=round(math.degrees(pitch), 1), aim=why_aim, kept=bool(AUTO.get("wrist_aim")), src=minfo.get("src"))
        if me is not None and minfo.get("src") == "depth":
            # [2026-12-03 사용자] YOLO 가 못 찾고 깊이만으로 잰 값은 물품이라는 보장이 없음 (12-03: 시트를 재서 서 있는 캔을 83° 로 봄)
            #   -> 그 값으로 계획을 바꾸지 않고 원래 계획대로 (위치는 뒤의 정렬 단계 손목 재측정이 맞춤)
            log("집기 전 측정: YOLO 없음 -> 깊이 측정은 쓰지 않고 계획대로", **minfo)
            self.q_open = GRIPPER.open_for(2 * self.item["radius"])   # [수정] 계획대로 갈 때도 벌림 값은 정해야 함 (12-03 시험대: reach_tilt 에서 None)
            if not AUTO.get("wrist_aim"):                             # 숙인 채 두는 동안은 활짝 (시야), 뻗기 전에 reach_tilt 가 q_open 으로
                GRIPPER.open(self.q_open, v=1.0)
            return None
        if me is None:
            log("집기 전 측정 실패 -> 다시 보기", **minfo)
            await fold_arm()
            return "물체를 다시 찾지 못함 (옮겨졌을 수 있음)"
        gr = grasp_from_measure(me)
        if gr["mode"] is None:                                       # [2026-12-03] 모양을 못 정하면 옛 위치로 진행하지 않음. [이전] 조용히 통과
            await fold_arm()
            return "물체 모양을 재지 못함 (%s)" % me.get("shape")
        log("집기 전 측정", found=True, old=np.round(self.item["center"], 3).tolist(), new=np.round(me["center"], 3).tolist(),
            mode=gr["mode"], **minfo)
        # [2026-12-03 사용자] 기울기가 계획과 다르면 (서 있다고 계획했는데 기움 / 기운 정도가 10° 넘게 다름) 그 측정으로 다시 계획
        th_plan = float(self.item.get("theta", 0.0)) if self.tilt else 0.0
        th_meas = float(me.get("theta", 0.0)) if gr["mode"] == "tilt" else 0.0
        if self.grasp is not None:                                   # Fetch 후보: 계획 때 축과 잰 축이 10° 넘게 다르면 다시 계획
            a_p = np.asarray(self.item.get("axis3", (0.0, 0.0, 1.0)), float)
            a_m = np.asarray(gr["axis"], float) if gr["mode"] == "tilt" else np.array([0.0, 0.0, 1.0])
            d_ax = math.degrees(math.acos(min(1.0, abs(float(a_p @ a_m) / max(np.linalg.norm(a_p) * np.linalg.norm(a_m), 1e-9)))))
            replan = d_ax > 10.0
        else:
            replan = (gr["mode"] == "tilt") != self.tilt or abs(th_meas - th_plan) > math.radians(10.0)
        if replan:
            # 다시 계획할 때 쓸 측정 (serve_door 가 이 값으로 grasp_search 를 다시 부름)
            self.remeasured = dict(self.item, center=np.asarray(me["center"], float), radius=me["width"] / 2, z_bot=me["z_bot"], z_top=me["z_top"])
            if gr["mode"] == "tilt":
                self.remeasured.update(axis3=np.asarray(gr["axis"], float), theta=th_meas, zc=float(gr["point"][2]), length=me.get("length_vis", 0.1),
                                       P=me.get("P"))
            else:
                for kk in ("axis3", "theta", "zc", "length"):
                    self.remeasured.pop(kk, None)
            await fold_arm()
            return "물체 기울기 다시 계획 (계획 %.0f°, 측정 %.0f°)" % (math.degrees(th_plan), math.degrees(th_meas))
        if gr["mode"] == "tilt":
            dlt = np.asarray(gr["point"][:2], float) - np.asarray(self.item["center"], float)
            self.bx, self.by = self.bx + dlt[0], self.by + dlt[1]
            self.item = dict(self.item, center=np.asarray(gr["point"][:2], float), zc=float(gr["point"][2]), axis3=np.asarray(gr["axis"], float),
                             theta=th_meas, radius=me["width"] / 2, z_bot=me["z_bot"], z_top=me["z_top"], length=me.get("length_vis", 0.1),
                             P=me.get("P"))
            self.plan = dict(self.plan, z=float(gr["point"][2]))
        if gr["mode"] == "top":                                      # 눕혀진 것으로 재짐 -> 위에서 잡기 없음 (단검 제외 2026-12-02)
            await fold_arm()
            return "눕힌 물체 (위에서 잡기 없음)"
        if gr["mode"] == "side" and self.grasp is not None:          # Fetch 후보 + 서 있음: 가운데만 갱신 (잡는 점 = 가운데 + p_rel)
            dlt = np.asarray(me["center"], float) - np.asarray(self.item["center"], float)
            self.bx, self.by = self.bx + dlt[0], self.by + dlt[1]
            self.item = dict(self.item, center=np.asarray(me["center"], float), radius=me["width"] / 2, z_bot=me["z_bot"], z_top=me["z_top"])
        elif gr["mode"] == "side":
            dlt = np.asarray(me["center"], float) - np.asarray(self.item["center"], float)
            self.bx, self.by = self.bx + dlt[0], self.by + dlt[1]
            self.item = dict(self.item, center=np.asarray(me["center"], float), radius=me["width"] / 2, z_bot=me["z_bot"], z_top=me["z_top"])
            self.plan = dict(self.plan, z=float(gr["point"][2]))
            log("잡는 깊이 (측정 폭 기준)", **GRIPPER.grasp_depth(me["width"]))
        if gr["mode"] == "tilt" or (gr["mode"] == "side" and self.grasp is not None):
            # [2026-12-03 사용자 "좀 더 깊게 들어가서 잡게"] 잡는 깊이 규칙(측정 폭을 쥘 때의 컵 중심선 + depth_off, 12-01 사용자 결정)을
            #   Fetch 후보 경로(기운·누운 물품, 서 있는 물품)에도 적용. [이전] 이 경로는 규칙이 빠져 고정 잡는 점(컵 중심선보다 약 1 cm 손끝 쪽)
            #   -> 규칙보다 약 2 cm 얕게 쥠. 물품 자세와 무관하게 같은 규칙.
            #   [수정 같은 날, 사용자] 깊이 = 두께의 60% 지점 (GRASP_RULE depth_frac). [직전] depth_off 11 mm (썬연료에서 약 67% 지점)
            log("잡는 깊이 (측정 폭 기준)", **GRIPPER.grasp_depth(me["width"], frac=GRASP_RULE.get("depth_frac", 0.6)))
        item_clear(self.item, tag="pre")                             # [2026-12-03 사용자] 새로 잰 자리를 장애물 지도에서 비움
        self.q_open = GRIPPER.open_for(2 * self.item["radius"])
        if not AUTO.get("wrist_aim"):                                # 숙인 채 두는 동안은 활짝 (시야), 뻗기 전에 reach_tilt 가 q_open 으로
            GRIPPER.open(self.q_open, v=1.0)
        try:                                                         # 평가 기록 (시뮬레이터 정답 위치, 판단에 안 씀)
            _ip = _attach_prim(self.cls)[0]
            log("eval before reach", base=np.round(base_pose2d(), 3).tolist(), item_est=np.round(self.item["center"], 3).tolist(),
                item_truth=np.round(item_pose(_ip)[:2], 3).tolist() if _ip else None)
        except Exception:
            pass

    async def final_in(self):
        """손가락이 다 벌어지면 최종 자리로 곧게 들어가고 베이스가 멈출 때까지 기다림."""
        await sim_wait(lambda: T_.get("traj_done"), timeout=10)
        # [수정 2026-12-03 사용자] 1등 자세를 향해 가되 도착을 요구하지 않는다: 중간에 멈춰도 선 자리가 영역 안이면 align 이 받아 준다.
        #   [이전] 도착 못 하면 바로 "최종 진입 정지 (거리 감시)" 로 실패
        if not await straight((self.bx, self.by), self.yaw, PRM["v_final"], nose=None, final=True, tag="final"):
            log("최종 진입: 목표 전에 멈춤 -> 선 자리에서 판단", base=np.round(base_pose2d(), 3).tolist())
        await self.settle("grasp")

    async def settle(self, tag):
        """도착한 실제 자리를 정지 유지 목표로 바꾸고 베이스가 멈출 때까지 기다림.
        [수정 2026-12-03 사용자] 계획점으로 되돌리려는 작은 명령(바퀴 데드밴드 아래)이 도착 뒤 베이스를 돌렸음
        (result_flex_a: 도착 +0.56° -> 2 초 뒤 -2.04°). 정확한 도착점이 필요 없으므로(뒤에서 실제 자세로 다시 풂) 선 자리를 유지.
        [이전] AUTO["hold"] = 계획 목표 (auto_sim 도착 처리 그대로) + wait_base_still"""
        AUTO["hold"] = None                                          # _hold 가 다음 스텝에 지금 자세를 목표로 잡음
        await wait_base_still(tag=tag)

    async def follow_item(self):
        """다시 재고, 물체가 옮겨졌으면 베이스를 그만큼 옮겨 다시 잰다 (최대 max_rounds)."""
        for rnd in range(TRACK_PRM["max_rounds"]):
            new, dmv, _ = await track_item(self.item, self.cls, tag="final_%d" % rnd)
            if new is None:
                await fold_arm()
                await self.back("back_track_lost")
                return "물체를 다시 찾지 못함 (최종 진입 뒤)"
            self.item = new
            d = float(np.hypot(*dmv))
            if d <= TRACK_PRM["move_tol"]:
                break
            if d > TRACK_PRM["base_step_max"]:
                await self.back("back_track_far")
                return "물체 이동 %.2f m (다시 계획)" % d
            x, y, _ = base_pose2d()
            if not await straight((x + dmv[0], y + dmv[1]), self.yaw, PRM["v_final"], nose=None, final=True, tag="track_follow"):
                await self.back("back_track_block")
                return "물체 이동: 따라가는 중 정지 (거리 감시)"
            await wait_base_still(tag="track_follow")

    # ---- 잡을 수 있는 영역 (grasp_search 가 통과시킨 자세들, plan["region"]) ----
    def region(self):
        """영역 자세들을 지금 물체 위치 기준으로 옮겨서 돌려줌: [(bx, by, yaw, 팔 길이, 점수)] (계획 뒤 물체를 다시 잰 만큼 평행 이동)."""
        c0 = self.plan.get("item0")
        d = np.zeros(2) if c0 is None else np.asarray(self.item["center"], float) - np.asarray(c0, float)
        return [(x + d[0], y + d[1], yw, ext, sc) for x, y, yw, ext, sc in self.plan.get("region", [])]

    def in_region(self, b):
        """선 자세가 영역 자세 하나와 격자 간격 안에서 같은가 (그 자세의 충돌 검사를 그대로 믿을 수 있는가)."""
        d_ext, d_yaw = self.plan.get("region_step", (0.02, math.radians(5)))
        return any(math.hypot(b[0] - x, b[1] - y) <= d_ext and abs(wrap(b[2] - yw)) <= d_yaw / 2 for x, y, yw, _, _ in self.region())

    def pose_clear(self, b, ext):
        """자세 b 에서 팔 길이 ext 로 뻗을 때 여유 (베이스, 팔, 손가락): grasp_search 와 같은 검사 (지금 격자, 지금 물체)."""
        g, K, xy = AUTO["grid"], self.K, np.array(b[:2], float)
        c_base = min(base_clear(g, xy, K, lynx_discs(0.1), th=b[2]), carriage_clear(g, xy, K, self.plan["lift"], b[2]))
        c_arm, c_grip = arm_clearance(g.pts3, xy, b[2], self.plan["z"], K["r_base"], K["PAD_X0"] + ext, K["PAD_Y"], self.item,
                                      grip_half=GRIPPER.half_width(2 * self.item["radius"]))
        return float(c_base), float(c_arm), float(c_grip)

    def pose_ok(self, b, ext):
        c_base, c_arm, c_grip = self.pose_clear(b, ext)
        return c_base >= PRM["m_base"] and c_arm >= PRM["m_arm"] and c_grip >= PRM["m_arm"]

    def line_ok(self, b0, b1, n=6):
        """b0 -> b1 로 옮기는 동안 (팔은 접은 채) 몸체와 접은 손이 닿지 않는가: approach_line 과 같은 기준."""
        g, K = AUTO["grid"], self.K
        ex = item_xy_excl(self.item)                                 # [2026-12-03] 기운 물품은 축을 따라 늘인 그림자
        gh = GRIPPER.half_width(2 * self.item["radius"])
        c0 = None
        for t in np.linspace(0.0, 1.0, n):
            xy = np.array(b0[:2], float) * (1 - t) + np.array(b1[:2], float) * t
            yw = b0[2] + wrap(b1[2] - b0[2]) * t
            # [2026-12-05 사용자 "정렬 이동 좀 더 여유롭게 ... 주행쪽의 문제"] 이미 여유 기준 안쪽에 서 있으면(서는 오차 9~19 mm, 뒷문 7번 2회)
            #   지금보다 나빠지지 않는 이동(여유가 줄지 않음, LINE_AWAY_PRM tol 안)은 허용. 주행기(auto_sim._drive_step)가 멀어지는 이동(away)에
            #   최소 속도를 허용하는 것과 같은 규칙. 지금보다 가까워지는 이동은 그대로 막음.
            #   [이전] if min(base_clear(...), carriage_clear(...)) < LINE_MARGIN: (막힘)
            c_t = min(base_clear(g, xy, K, lynx_discs(0.1), th=yw), carriage_clear(g, xy, K, self.plan["lift"], yw))
            if c0 is None:
                c0 = c_t
            if c_t < LINE_MARGIN and LINE_AWAY_PRM["use"] and c_t >= c0 - LINE_AWAY_PRM["tol"]:
                pass
            elif c_t < LINE_MARGIN:
                self.line_why = "몸체: " + why_txt(base_why(g, xy, K, lynx_discs(0.1), th=yw, lift=self.plan["lift"], yaw=yw))   # [2026-12-05 로그]
                self.line_t = float(t)                               # [2026-12-05 로그] 막힌 곳이 직선의 어디인가 (0 = 지금 선 자리)
                return False
            nose = xy + rot2(yw) @ np.array([K["PAD_X0"], K["PAD_Y"]])
            # [2026-12-04 사용자 "필요없는 예외처리 다 빼", GRASP_CRITERIA.md] 통일: 코 높이를 계획(approach_line)과 같게 = 손목 0 자세의 패드 높이 (plan z - pad_off(wrist) z) (P3).
            #   [이전] 잡는 높이 plan["z"] 그대로 -> 기운·위 잡기에서 계획과 off[2] 만큼 다른 높이를 봄
            _pz = float(self.plan["z"]) - float(np.asarray(K["pad_off"](self.plan["wrist"]), float)[2]) if self.plan.get("wrist") is not None else float(self.plan["z"])
            if g.band_clearance(nose, _pz + GRIP_Z[0], _pz + ARM_Z[1], exclude=ex) - gh < PRM["m_arm"]:
                self.line_why = "접은 손(코) 여유 %.3f" % (g.band_clearance(nose, _pz + GRIP_Z[0], _pz + ARM_Z[1], exclude=ex) - gh)   # [2026-12-05 로그]
                return False
        return True

    def region_target(self, b, need, tried):
        """베이스를 옮길 곳: (1) 지금 방향 그대로 손목 0 에서 손끝이 물체에 오는 자리, 안 되면 (2) 영역 자세 중 지금 자리에서 가까운 순.
        이미 가 보고 실패한 자리(tried) 근처와 여유·경로 검사를 통과 못 한 자리는 뺀다. 반환 (x, y, yaw, 종류) 또는 None."""
        K, c = self.K, np.asarray(self.item["center"], float)
        ext_t = float(np.clip(need, K["ext_min"], K["ext_max"] - 0.04))
        keep = c - rot2(b[2]) @ np.array([K["PAD_X0"] + ext_t, K["PAD_Y"]])
        lever = K["PAD_X0"] + ext_t                                   # 방향 차이를 손끝 거리로 환산
        cands = [(float(keep[0]), float(keep[1]), float(b[2]), ext_t, "방향 유지")]
        cands += [(x, y, yw, ext, "영역 자세") for x, y, yw, ext, _ in
                  sorted(self.region(), key=lambda t: math.hypot(t[0] - b[0], t[1] - b[1]) + lever * abs(wrap(t[2] - b[2])))]
        for x, y, yw, ext, kind in cands:
            if math.hypot(x - b[0], y - b[1]) > TRACK_PRM["base_step_max"]:
                continue
            if any(math.hypot(x - tx, y - ty) < 0.02 and abs(wrap(yw - tyw)) < math.radians(2.5) for tx, ty, tyw in tried):
                continue
            if self.pose_ok((x, y, yw), ext) and self.line_ok(b, (x, y, yw)):
                return x, y, yw, kind
        return None

    async def align(self, tz):
        """선 자리에서 손끝을 물체에 맞추는 고리 (보고 -> 풀고 -> 필요하면 영역 안에서 베이스를 옮기고 -> 다시 봄).
        [수정 2026-12-03 사용자] 계획 도착점에 정확히 서는 대신, 실제로 선 자세에서 매번 다시 푼다.
          1) IK: 손목 yaw 는 상한(yaw_hold)까지만 쓰고, 넘는 만큼은 남은 옆 오차로 둔다. [이전] 상한을 넘으면 손목 보정을 통째로 안 함
          2) 판정: 손끝 기준 옆 오차 < side_room (포착 범위), 팔 길이가 범위 안, 선 자세가 영역 안이거나 여유 검사 통과.
             [이전] 옆 오차가 크면 진입 시작점으로 물러남
          3) 벗어나면: region_target 이 고른 자리로 베이스를 옮김 (옴니휠) -> 멈춤 -> 손목 카메라로 다시 잼. 못 간 자리는 빼고 다음 자리.
        근거: 평행 그리퍼는 물체가 포착 범위 안에 있어야 잡힘 (Dogar & Srinivasa 2010 capture region, Brost 1988: 불확실성만큼 줄인 영역),
              제어 오차가 있으면 보면서 고치는 쪽이 한 번에 가는 쪽보다 잘 잡음 (Morrison et al. 2018), 베이스와 팔을 함께 풂 (Haviland et al. 2022),
              물체 기준으로 뒤집은 도달 영역에서 베이스 자세를 고름 (Vahrenkamp et al. 2013).
        횟수·한 번 이동 한도는 TRACK_PRM (max_rounds, base_step_max) 그대로."""
        if self.tilt:
            return await self.align_tilt()
        K, tried = self.K, []
        for k in range(TRACK_PRM["max_rounds"]):
            item = self.item
            sol = reach_solve([float(item["center"][0]), float(item["center"][1]), float(tz)])
            wy = float(np.clip(sol["wrist_yaw"], -REACH_PRM["yaw_hold"], REACH_PRM["yaw_hold"]))
            ext = float(np.clip(sol["arm"], K["ext_min"], K["ext_max"]))
            self.plan = dict(self.plan, ext=ext, ext_pre=max(K["ext_min"], ext - item["radius"] - 0.07), lift=sol["lift"])
            await joints(**arm_targets(lift=sol["lift"], yaw=wy))
            d_along, d_side, b = self.pad_error()
            need = ext + d_along
            ok_side, ok_ext = self.side_ok(d_side), K["ext_min"] <= need <= K["ext_max"] - 0.01
            inside = self.in_region(b)
            clr = self.pose_clear(b, float(np.clip(need, K["ext_min"], K["ext_max"])))
            ok_clear = inside or (clr[1] >= PRM["m_arm"] and clr[2] >= PRM["m_arm"])
            log("align", k=k, base=np.round(b, 3).tolist(), ik_yaw=sol["wrist_yaw"], wrist_yaw=round(wy, 4), d_along=round(d_along, 3),
                d_side=round(d_side, 4), need=round(need, 3), side_room=round(GRIPPER.side_room(2 * item["radius"]), 4),
                side_ok=ok_side, ext_ok=ok_ext, in_region=inside, clear=np.round(clr, 3).tolist(), clear_ok=ok_clear,
                region_n=len(self.plan.get("region", [])))
            if ok_side and ok_ext and ok_clear:
                self.ext_new, self.used_base = float(need), tuple(float(v) for v in b)
                return None
            tgt = self.region_target(b, need, tried)
            if tgt is None:
                log("align: 옮길 자리 없음", k=k, tried=len(tried))
                break
            await joints(**arm_targets(yaw=0.0))
            log("align: 베이스 보정", k=k, kind=tgt[3], to=np.round(tgt[:3], 3).tolist(),
                move_mm=round(math.hypot(tgt[0] - b[0], tgt[1] - b[1]) * 1000, 1), turn_deg=round(math.degrees(wrap(tgt[2] - b[2])), 2))
            if not await straight(tgt[:2], tgt[2], PRM["v_final"], nose=None, final=True, tag="align_fix", tol_xy=ALIGN_TOL_XY):
                tried.append(tgt[:3])                                # 못 간 자리: 빼고 선 자리에서 다시 판단
            await self.settle("align_fix")
            new, _, _ = await track_item(item, self.cls, tag="align_%d" % k)
            if new is not None:
                self.item = new
        self.used_base = tuple(float(v) for v in base_pose2d())
        await self.back("back_side_err")
        return "손끝을 물체에 맞추지 못함 (옆 %.3f m, 팔 %.3f m)" % (d_side, need)

    async def reach(self):
        """선 자리에서 IK -> 손끝 오차 (팔 방향 = 뻗는 길이, 옆 = 손가락 여유) -> 손끝 7 cm 앞 -> 다시 재기 -> 끝까지 뻗기."""
        K, item = self.K, self.item
        tz = self.plan.get("z", item["z_bot"] + item.get("com_h", 0.6 * (item["z_top"] - item["z_bot"])))
        self.n0 = _car_touch_count()
        AUTO["state"] = "reach"
        why = await self.align(tz)
        if why:
            return why
        if self.tilt:
            return await self.reach_tilt()
        item, ext_new = self.item, self.ext_new
        await joints(**arm_targets(ext=max(K["ext_min"], ext_new - item["radius"] - 0.07)))
        new, dmv, _ = await track_item(item, self.cls, tag="pre_close")   # 뻗기 직전 한 번 더 재기
        if new is not None and float(np.hypot(*dmv)) > TRACK_PRM["move_tol"]:
            self.item = new
            d_along, d_side, _ = self.pad_error()
            if not self.side_ok(d_side) or not (K["ext_min"] <= self.plan["ext"] + d_along <= K["ext_max"]):
                await joints(vlin=fold_vlin(), **arm_targets(ext=0.0))
                await self.back("back_track_reach")
                return "물체 이동: 뻗는 중 (다시 계획)"
            ext_new = float(self.plan["ext"] + d_along)
            log("뻗기 직전 다시 맞춤", d_along=round(d_along, 3), d_side=round(d_side, 3), ext_new=round(ext_new, 3))
        await joints(vlin=0.05, **arm_targets(ext=ext_new))
        if _car_touch_count() > self.n0:
            return "뻗는 중 차 접촉"

    async def close(self):
        """물리로 쥐기 -> 잡힘 확인 -> AUTO["held"] 기록."""
        AUTO["state"] = "close"
        # [버그 수정 2026-12-03] 쥐기 직전 손가락이 계획한 벌림(q_open)보다 넓으면 먼저 q_open 으로 맞춤.
        #   측정 때 시야를 위해 활짝(0.5) 벌려 두고 reach_tilt 가 q_open 으로 닫는 명령을 내지만, 바로 뒤 팔 명령에 묻혀 닫히지 않음
        #   -> 접촉 찾기(0.3 N·m, 약 0.03 rad/s, 상한 6 s)가 캔에 닿기 전에 끝나 그 각도를 '닿은 각도'로 씀 -> 쥐는 토크 부족
        #   (12-03 시험대 기록: 0.493 -> 0.321 에서 시간 초과, 실제 닿음 0.25, 설정 5.5 N·m 에 실제 3.9 N·m)
        if self.q_open is not None and float(np.mean(GRIPPER.q())) > self.q_open + 0.02:
            GRIPPER.open(self.q_open, v=1.0)
            await GRIPPER.wait_still()
        gc = self.gc = await GRIPPER.close()
        self.slip_hist = []                                          # [2026-12-05] 새로 쥘 때마다 미끄러짐 속도 기록 비움
        AUTO["grip_check"] = dict(gc, expect_dia=round(2 * self.item["radius"], 4), open=round(self.q_open, 3))
        log("grip close", **AUTO["grip_check"])
        if not gc["held"]:                                           # 휨 < 0.5 δ: 사이에 물체 없음
            GRIPPER.open()
            await sim_sleep(0.5)
            await self.retreat_empty("back_after_fail")              # [수정 2026-12-04] [이전] fold_arm -> back (숙인 손을 들지 않고 수평으로 뺌, 손목도 그대로)
            return "잡기 확인 실패 %s" % AUTO["grip_check"]
        # [2026-12-05 사용자 "1번이랑 2번 둘 다 넣어줘"] 닿은 각이 벌림보다 크면 몸통이 아니라 윗면/모서리에 얹혀 손가락이 밀려 벌어진 것 -> 들지 않음.
        #   근거 (이 세션 집기 18 회): 성공 11 회 닿은 각 0.266~0.293 (벌림 0.294~0.307 이하), 들다 놓친 위에서 잡기 4 회 모두 0.50.
        #   들고 나서 놓치면 캔이 떨어져 자리가 바뀌고 다음 시도까지 망치므로 (뒷문 7번), 들기 전에 놓고 다음 방식으로.
        #   실패 문구는 "잡기 확인 실패" 로 시작 -> 기존 처리(이 방식 제외, 물품 다시 보기, 다른 자세로 재시도)를 그대로 탐.
        q_c = gc.get("q_contact")
        if GRIP_REJECT_PRM["use"] and self.q_open is not None and q_c is not None and float(q_c) > self.q_open + GRIP_REJECT_PRM["over_open"]:
            AUTO["grip_check"] = dict(AUTO["grip_check"], reject="닿은 각 %.3f > 벌림 %.3f + %.2f" % (float(q_c), self.q_open, GRIP_REJECT_PRM["over_open"]))
            log("잘못 쥠: 손가락이 밀려 벌어짐 -> 들지 않고 놓음", q_contact=round(float(q_c), 3), open=round(self.q_open, 3), over=GRIP_REJECT_PRM["over_open"])
            GRIPPER.open()
            await sim_sleep(0.5)
            await self.retreat_empty("back_after_fail")
            return "잡기 확인 실패 (잘못 쥠: 손가락 벌어짐) %s" % AUTO["grip_check"]
        try:
            frg = await capture(("wrist",))
            save_image("grasp_wrist", frg["wrist"]["rgb"])
        except Exception:
            pass
        prim, dpad = _attach_prim(self.cls)                          # 평가 기록용 이름 (붙이지 않음). 물품 원점(바닥)까지 15 cm 넘으면 뺌
        AUTO["held"] = dict(prim=prim if prim is not None and dpad <= 0.15 else None, cls=self.cls, item=self.item, plan=self.plan,
                            q_hold=gc["q"])
        hold_solver(True, "쥠")
        if INHAND_PRM["use"]:                                        # [2026-12-05 사용자 "속도 낮추기"] 쥔 동안 손 안 회전 감시 (놓으면 스스로 끝남)
            AUTO["inhand_task"] = asyncio.ensure_future(inhand_watch(self.cls))

    async def lift_out(self):
        """더 올리고 (최소 lift_out_min, 위쪽 여유 안) -> 손 확인 -> 팔 접기 -> 손목 되돌림 -> 손 확인."""
        AUTO["state"] = "lift_out"
        if self.tilt:
            return await self.exit_tilt()
        _, _, dg = retract_lift(self.item, self.plan, AUTO["grid"], self.K)
        up = float(min(max(self.up, ARM_PRM["lift_out_min"]), max(dg.get("headroom", self.up), self.up)))
        log("lift out", up=round(up, 3), need=dg.get("need"), headroom=dg.get("headroom"))
        await joints(vlin=0.05, **arm_targets(lift=self.plan["lift"] + up))
        why = await self.check_hold("들기 중", "grip slip while lifting")
        if why:
            return why
        await joints(vlin=fold_vlin(), **arm_targets(ext=0.0))       # 들고 있음 -> 0.05 m/s
        if not self.tilt:                                            # [2026-12-03] 기운 물체는 쥔 자세 그대로 (쥔 채 손목을 돌리면 물체가 차에 닿을 수 있음)
            await joints(**arm_targets(yaw=0.0))                     # IK 로 돌린 손목 yaw 되돌림
        why = await self.check_hold("수축 중", "grip slip while retracting")
        if why:
            return why
        if _car_touch_count() > self.n0:
            log("contact while pulling out", touches=_car_touch_count() - self.n0)

    async def check_hold(self, phase, msg):
        """손이 held 가 아니면 손을 열고 팔을 접은 뒤 이유를 돌려준다 (물품은 놓인 자리에서 다시 보고 다시 시도)."""
        hs = GRIPPER.state(self.gc["q"])
        if hs["state"] == "held":
            return None
        log(msg, hand=hs, q_hold=self.gc["q"])
        AUTO["held"] = None
        hold_solver(False, "손 빔")
        GRIPPER.open()
        await sim_sleep(0.5)
        await self.retreat_empty("back_after_drop", replay=(phase == "들기 중"))   # [수정 2026-12-04] [이전] fold_arm 만 (문 안에 손목 숙인 채 남음 -> 다음 주행이 리프트를 내려 넘어짐)
        return "%s %s" % (phase, "놓침" if hs["state"] == "empty" else "미끄러짐")

    # ---- [2026-12-03 사용자] 기운·누운 물체: 같은 흐름 (선 자리에서 다시 풀기 -> 영역 안에서 베이스 보정 -> 다시 재기) 의 손목 자세판 ----
    def tilt_target(self):
        if self.grasp is not None:                                   # [2026-12-03] Fetch 후보: 물품 가운데 + 계획 때 상대 위치
            return item_c3(self.item) + np.asarray(self.grasp["p_rel"], float)
        return np.r_[np.asarray(self.item["center"], float)[:2], float(self.item["zc"])]

    def tilt_wrist(self, yaw):
        if self.grasp is not None:                                   # [2026-12-03] Fetch 후보: 계획 손 자세(월드)를 지금 베이스 방향에서 손목으로
            Rw, Rz_ = np.asarray(self.grasp["R_w"], float), rot3z(-yaw)
            _w0 = self.plan.get("wrist")                             # 계획 때의 손목: 같은 손 자세의 두 풀이(yaw 0° / 180°) 중 계획과 같은 쪽
            return wrist_from_frame(Rz_ @ Rw[:, 0], Rz_ @ Rw[:, 1], near=None if _w0 is None else float(_w0[0]))
        return wrist_for_axis(self.item["axis3"], yaw, phi=self.phi)

    def pose_clear_tilt(self, b, ext, wrist):
        g, K, xy = AUTO["grid"], self.K, np.array(b[:2], float)
        off = np.asarray(K["pad_off"](wrist), float)
        zt = float(self.tilt_target()[2])                            # [2026-12-03] 잡는 점 높이 ([이전] 물품 축 가운데 zc)
        lift = zt - K["base_z"] - K["PAD_DZ"] - off[2]
        c_base = min(base_clear(g, xy, K, lynx_discs(0.1), th=b[2]), carriage_clear(g, xy, K, lift, b[2]))
        c_arm, c_grip = arm_clearance_pose(g.pts3, xy, b[2], (K["PAD_X0"] + ext + off[0], K["PAD_Y"] + off[1], zt),
                                           wrist_rot(wrist), K["grip_len"], K["r_base"], K["PAD_Y"], dict(self.item, axis3=self.item.get("axis3", (0.0, 0.0, 1.0))),
                                           grip_half=GRIPPER.half_width(2 * self.item["radius"]), support_z=self.item["z_bot"])
        return float(c_base), float(c_arm), float(c_grip)

    async def align_tilt(self):
        """손목은 물체 축에서 정하고(서 있는 자리의 베이스 방향 기준), 리프트·팔 길이로 높이·팔 방향을 맞춘다.
        남는 오차는 닫는 방향(손가락 여유 side_room 안이어야 함)과 축 방향(원통 길이 안, 가운데에서 4 cm 안)으로 나눠 본다.
        벗어나면 남은 수평 오차만큼 베이스를 옮기고(옴니휠, 영역 검사 통과 자리만) 멈춘 뒤 다시 잰다 (align 과 같은 고리)."""
        K, tried = self.K, []
        e_c = e_a = need = 0.0
        rot_done = False
        for k in range(TRACK_PRM["max_rounds"]):
            b = base_pose2d()
            wrist = self.tilt_wrist(b[2])
            sol = reach_solve_wrist(self.tilt_target(), wrist)
            Rw = rot3z(b[2]) @ wrist_rot(wrist)
            e = np.asarray(sol["err"], float)
            a = np.asarray(self.item.get("axis3", (0.0, 0.0, 1.0)), float)
            e_c, e_a = float(e @ Rw[:, 1]), float(e @ a)
            need = float(sol["arm"])
            ok_w, why_w, _ = K["wrist_ok"](sol["lift"], need, *wrist)
            ok_side = abs(e_c) < GRIPPER.side_room(2 * self.item["radius"])
            ok_axis = abs(e_a) < TILT_AXIS_TOL
            ok_ext = K["ext_min"] <= need <= K["ext_max"] - 0.01
            clr = self.pose_clear_tilt(b, float(np.clip(need, K["ext_min"], K["ext_max"])), wrist)
            ok_clear = clr[0] >= PRM["m_base"] and clr[1] >= PRM["m_arm"] and clr[2] >= PRM["m_arm"]
            log("align_tilt", k=k, base=np.round(b, 3).tolist(), wrist_deg=[round(math.degrees(v), 1) for v in wrist], lift=sol["lift"],
                arm=round(need, 3), e_close=round(e_c, 4), e_axis=round(e_a, 4), side_room=round(GRIPPER.side_room(2 * self.item["radius"]), 4),
                wrist_ok=ok_w, why=why_w, ext_ok=ok_ext, clear=np.round(clr, 3).tolist(), clear_ok=ok_clear)
            if ok_w and ok_side and ok_axis and ok_ext and ok_clear:
                self.wrist, self.sol = wrist, sol
                self.ext_new, self.used_base = need, tuple(float(v) for v in b)
                return None
            # [2026-12-03] 베이스 방향이 계획과 다르면 먼저 제자리에서 계획 방향으로 돌린다 (한 번). 팔을 뻗은 거리만큼 방향 오차가 손끝의 옆 오차가 됨
            #   (시험대 뚜껑이 로봇 쪽: 계획 0° 인데 -2.3° 로 도착 -> 팔 0.47 m 에서 손끝 27 mm 옆, 옆으로 옮길 자리는 여유 부족으로 막힘 -> 포기).
            #   제자리 회전은 베이스가 선 자리를 바꾸지 않음. [이전] 옆으로 옮기는 보정만
            yaw_p = float(self.plan["base"][2])
            if not rot_done and abs(wrap(b[2] - yaw_p)) > math.radians(0.7):
                rot_done = True
                log("align_tilt: 베이스 방향 보정", k=k, from_deg=round(math.degrees(b[2]), 2), to_deg=round(math.degrees(yaw_p), 2))
                await straight(b[:2], yaw_p, PRM["v_final"], nose=None, final=True, tag="align_rot")
                await self.settle("align_rot")
                continue
            # 베이스 보정: 남은 수평 오차만큼 (팔이 범위를 넘으면 그 넘친 만큼도 팔 방향으로)
            mv = np.array([e[0], e[1]], float)
            hd = np.array([math.cos(b[2]), math.sin(b[2])])
            if need > K["ext_max"] - 0.04:
                mv += hd * (need - (K["ext_max"] - 0.04))
            elif need < K["ext_min"] + 0.02:
                mv -= hd * ((K["ext_min"] + 0.02) - need)
            tgt = (float(b[0] + mv[0]), float(b[1] + mv[1]), float(b[2]))
            step = math.hypot(*mv)
            if step < 0.003 or step > TRACK_PRM["base_step_max"] or any(math.hypot(tgt[0] - tx, tgt[1] - ty) < 0.02 for tx, ty, _ in tried):
                log("align_tilt: 옮길 자리 없음", k=k, move_mm=round(step * 1000, 1))
                break
            self.line_why = None; self.line_t = None
            _lo = self.line_ok(b, tgt)
            _pc = self.pose_clear_tilt(tgt, float(np.clip(need, K["ext_min"], K["ext_max"] - 0.04)), wrist)[0] if _lo else None
            if not (_lo and _pc >= PRM["m_base"]):
                # [2026-12-05 로그] 막은 것: 옮기는 직선(line_why) 또는 도착 자세 베이스 여유. 판정은 그대로. [직전] log(..., k=k, to=...)
                _tw = None if not _lo else why_txt(base_why(AUTO["grid"], tgt[:2], K, lynx_discs(0.1), th=tgt[2], lift=self.plan["lift"], yaw=tgt[2]))
                log("align_tilt: 옮길 자리 막힘", k=k, to=np.round(tgt, 3).tolist(), line_ok=bool(_lo), line_why=getattr(self, "line_why", None),
                    base_at_to=None if _pc is None else round(float(_pc), 3), base_why=_tw,
                    # [2026-12-05 사용자 "그 순서대로" 로그만] 몸체 여유 (min(base_clear, carriage_clear), line_ok 와 같은 식): 지금 선 자리 / 옮길 자리 / 계획 자리, 기준 LINE_MARGIN
                    **self._margin_log(b, tgt))
                break
            log("align_tilt: 베이스 보정", k=k, move_mm=round(step * 1000, 1), to=np.round(tgt, 3).tolist())
            if not await straight(tgt[:2], tgt[2], PRM["v_final"], nose=None, final=True, tag="align_fix", tol_xy=ALIGN_TOL_XY):
                tried.append(tgt)
            await self.settle("align_fix")
            new, _, _ = await track_item(self.item, self.cls, tag="align_tilt_%d" % k)
            if new is not None and (new.get("axis3") is not None or self.grasp is not None):   # Fetch 후보는 서 있는 물품도 갱신
                self.item = dict(self.item, **{kk: new[kk] for kk in ("center", "axis3", "theta", "zc", "radius", "z_bot", "z_top") if kk in new})
        self.used_base = tuple(float(v) for v in base_pose2d())
        await fold_arm()
        await self.back("back_side_err")
        return "손끝을 물체에 맞추지 못함 (닫는 방향 %.3f m, 축 방향 %.3f m, 팔 %.3f m)" % (e_c, e_a, need)

    async def reach_tilt(self):
        """손을 물체 위 진입점으로 (팔 접은 채 리프트 -> 손목 -> 팔), 손가락 방향 직선으로 내려가 잡는 점까지.
        진입점 = 잡는 점 - (반지름 + 7 cm) x 손가락 방향 (옆 잡기의 '손끝 7 cm 앞' 과 같은 값). 직선은 8 단계 IK
        (joints 는 리프트 먼저·팔 나중이라 한 번에 주면 직선이 꺾임: 12-01 시험대 기록). 손목 카메라는 너무 가까워 뻗기 직전 다시 재기는 하지 않음."""
        K, item, wrist = self.K, self.item, self.wrist
        b = base_pose2d()
        Rw = rot3z(b[2]) @ wrist_rot(wrist)
        tgt = self.tilt_target()
        # [2026-12-04 근본 해법 1구간] 진입점·직선은 tilt_approach 하나로 (계획기 _coll_pick 이 같은 함수로 같은 동작을 검사).
        #   [이전] d0 = 반지름 + 0.07, pre = tgt - d0 x 손가락 방향, s_pre = reach_solve_wrist(pre), 직선 8 단계를 여기서 직접 계산 (계획기는 이 동작을 몰랐음)
        Tb_ = pose(ROOT + "/base_link"); bh_ = Tb_[:3, 0].copy(); bh_[2] = 0.0; bh_ /= max(float(np.linalg.norm(bh_)), 1e-9)
        _d0p = (self.grasp or {}).get("d0")                          # [2026-12-05] 계획이 정한 진입점 거리 (물품 끝 + 7 cm). 없으면 이전 식
        ap = tilt_approach(lambda l_, a_: tool_world(Tb_, l_, a_, *wrist), bh_, tgt, Rw[:, 0], float(item["radius"]), d0=_d0p)
        pre = ap["pre_xyz"]
        s_pre = dict(lift=round(ap["pre"][0], 4), arm=round(ap["pre"][1], 4))
        self.line = [(float(s_pre["lift"]), float(np.clip(s_pre["arm"], K["ext_min"], K["ext_max"])))]
        AUTO["wrist_aim"] = False                                    # 아래에서 손목을 잡는 자세로 바꿈
        await joints(vlin=fold_vlin(), **arm_targets(ext=K["ext_min"]))
        await joints(**arm_targets(lift=max(s_pre["lift"], q_named()["lift_joint"])))
        GRIPPER.open(self.q_open, v=1.0)
        await joints(vrot=0.5, **arm_targets(yaw=wrist[0], pitch=wrist[1], roll=wrist[2]))
        await joints(**arm_targets(lift=s_pre["lift"], ext=float(np.clip(s_pre["arm"], K["ext_min"], K["ext_max"]))))
        if _car_touch_count() > self.n0:
            await self.retreat_empty("back_after_touch", replay=False)   # [수정 2026-12-04] [이전] 그 자리에서 바로 return
            return "손 자세 잡는 중 차 접촉"
        if REACH_FIX_PRM["use"]:                                     # [2026-12-05 사용자] 마지막 접근 보정 (진입점에서 다시 재서 잡는 점·손목 yaw 조금)
            await GRIPPER.wait_still()
            await sim_sleep(0.3)
            tgt1, w1, rec = await self.reach_fix_measure(tgt, wrist)
            log("마지막 접근 보정", **{k: v for k, v in rec.items()})
            if tgt1 is not None:
                wrist, tgt = w1, tgt1
                self.wrist = wrist
                Rw = rot3z(b[2]) @ wrist_rot(wrist)
                ap = tilt_approach(lambda l_, a_: tool_world(Tb_, l_, a_, *wrist), bh_, tgt, Rw[:, 0], float(item["radius"]), d0=_d0p)
                pre = ap["pre_xyz"]
                s_pre = dict(lift=round(ap["pre"][0], 4), arm=round(ap["pre"][1], 4))
                self.line = [(float(s_pre["lift"]), float(np.clip(s_pre["arm"], K["ext_min"], K["ext_max"])))]
                await joints(vrot=0.3, **arm_targets(yaw=wrist[0], pitch=wrist[1], roll=wrist[2]))
                await joints(vlin=0.05, **arm_targets(lift=s_pre["lift"], ext=self.line[0][1]))
        for l_t, a_t in ap["line"]:                                   # [2026-12-04] tilt_approach 의 직선 ([이전] 단계마다 reach_solve_wrist)
            s_t = dict(lift=round(l_t, 4), arm=round(a_t, 4))
            self.line.append((float(s_t["lift"]), float(np.clip(s_t["arm"], K["ext_min"], K["ext_max"]))))
            await joints(vlin=0.05, **arm_targets(lift=s_t["lift"], ext=self.line[-1][1]))
            if _car_touch_count() > self.n0:
                await self.retreat_empty("back_after_touch")         # [수정 2026-12-04] [이전] 그 자리에서 바로 return
                return "뻗는 중 차 접촉"
        q = q_named()
        pw = tool_world(pose(ROOT + "/base_link"), q["lift_joint"], sum(q[j] for j in ARM_J), q["wrist_yaw_joint"], q["wrist_pitch_joint"],
                        q["wrist_roll_joint"])
        log("reach_tilt", pre=np.round(pre, 3).tolist(), target=np.round(tgt, 3).tolist(), pad=np.round(pw, 3).tolist(),
            err_mm=round(float(np.linalg.norm(tgt - pw)) * 1000, 1), wrist_deg=[round(math.degrees(v), 1) for v in wrist])


# [2026-12-05 사용자 "마지막 접근 보정단계 추가하면 얼마나 개선될지 테스트"] 진입점(잡는 점 앞 반지름 + 7 cm)에 손을 둔 뒤 손목 카메라로 한 번 더 재서
#   물품 축에 수직인 오차만 잡는 점을 옮김 (축 방향은 가려진 아래쪽 때문에 측정이 15 mm 넘게 틀려 쓰지 않음: 12-05 뻗기 직전 시험 z 16.5 mm).
#   측정은 이 순간 손목 한 장만 (이전 시점·머리 점을 섞지 않음 -> 손 가까이에서 본 값). YOLO 가 못 찾으면 예상 자리 둘레 깊이 점으로 같은 원통 맞추기.
#   옮기는 방법: 팔 방향·높이 = 리프트·팔 (tilt_approach 다시 풂), 닫는 방향 = 손목 yaw 를 조금 (max_yaw 안) 돌려서. 베이스는 움직이지 않음.
#   근거 (12-05 운전석 뒤 시험): 뻗기 직전 손목 측정의 손 기준 수평 오차 1 mm 이하 (Isaac 정답 비교). 효과는 tests/gripper_tests_20261203/reach_err_watch.py 로 잼.
REACH_FIX_PRM = dict(use=True, max_corr=0.03, min_corr=0.002, max_yaw=math.radians(5.0), seed_pad=0.02, min_pts=60)


def circle_fixed_r(Q, a, c0, r, iters=15, trim=0.005):
    """[2026-12-06] 반지름을 아는 원통의 축 위치: 점 Q 를 축 a 에 수직인 평면에 내려 |p - c| = r 최소 제곱 (가우스-뉴턴, c0 에서 시작, 잔차 trim 넘는 점은 빼고 한 번 더).
    한 시점에서는 앞면 호만 보여 반지름까지 풀면 '반지름 <-> 보는 방향 거리' 가 서로 바뀌어 가운데가 보는 방향으로 쏠림 -> 잰 폭(이미 잰 반지름)을 고정.
    반환 (축 위 점 c (c0 높이), 쓴 점 수, 잔차 rms m) 또는 (None, n, None)."""
    a = np.asarray(a, float) / max(float(np.linalg.norm(a)), 1e-9)
    e1 = np.cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.cross(a, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    B = np.stack([e1, e2], 1)
    P2 = (np.asarray(Q, float) - c0) @ B
    c = np.zeros(2); use = np.ones(len(P2), bool)
    for rnd in range(2):
        X = P2[use]
        if len(X) < 30:
            return None, int(len(X)), None
        for _ in range(iters):
            d = X - c; n = np.linalg.norm(d, axis=1); n = np.maximum(n, 1e-9)
            res = n - r; J = -d / n[:, None]
            step = np.linalg.lstsq(J, -res, rcond=None)[0]
            c = c + step
            if float(np.linalg.norm(step)) < 1e-5:
                break
        res_all = np.linalg.norm(P2 - c, axis=1) - r
        use = np.abs(res_all) < trim
    rms = float(np.sqrt(np.mean(res_all[use] ** 2))) if use.any() else None
    return c0 + B @ c, int(use.sum()), rms


async def _reach_fix(self, tgt, wrist):
    """진입점에서 다시 재기 -> (새 잡는 점, 새 손목, 기록) 또는 (None, None, 기록)."""
    P = REACH_FIX_PRM
    rec = dict(src=None)
    self.reach_fix = rec
    try:
        fr = await capture(("wrist",))
        f = fr["wrist"]
    except Exception as e:                                           # noqa: BLE001
        rec["why"] = "촬영 실패 %r" % e
        return None, None, rec
    it = self.item
    c0 = item_c3(it)
    a0 = np.asarray(it.get("axis3", (0.0, 0.0, 1.0)), float); a0 = a0 / max(float(np.linalg.norm(a0)), 1e-9)
    # [2026-12-05 시험 2 회] 깊이 점을 먼저 씀: 1 회차 깊이 -> 손끝 오차 1.7 mm, 2 회차 YOLO 마스크 -> 보정량 0.2 mm 로 재서 손끝 오차 9.0 mm 그대로
    #   (가까이에서 YOLO 마스크가 물품 일부만 덮어 원통 가운데가 계획 자리 쪽으로 쏠린 것으로 봄 - 추정). YOLO 는 깊이가 못 할 때만, 값은 기록으로 같이 남김.
    me = None
    if True:                                                         # 예상 자리 둘레 깊이 점 (물품 반지름 + seed_pad, 길이 반 + seed_pad)
        d = np.asarray(f["depth"], float)
        Pw, _ = PERC["_backproject"](np.isfinite(d), d, np.asarray(f["T_wc"], float), cam="wrist")
        Pw = np.asarray(Pw, float).reshape(-1, 3)
        v = Pw - c0; u = v @ a0
        rr = np.linalg.norm(v - np.outer(u, a0), axis=1)
        L = float(it.get("length", float(it["z_top"]) - float(it["z_bot"])))
        sel = (rr < float(it["radius"]) + P["seed_pad"]) & (np.abs(u) < 0.5 * L + P["seed_pad"])
        rec["n_depth"] = int(sel.sum())
        # [2026-12-06 통합 검증 조수석 뒤] 원통 맞추기(반지름도 풂)가 보는 방향으로 12.7 mm 틀렸는데 계획과 0.7 mm 차이라고 함 (Isaac 정답 비교)
        #   -> 반지름을 이미 잰 값으로 고정한 원 맞추기, 물품 가운데 높이 띠만 (아래 받침면·뚜껑 점 빼기). 원통 맞추기 값은 기록만.
        #   [이전] me = measure_fused(Pw[sel], ...) 를 그대로 씀
        mid = sel & (np.abs(u) < max(0.5 * L - 0.03, 0.02))
        rec["n_mid"] = int(mid.sum())
        if mid.sum() >= P["min_pts"]:
            c_fit, n_fit, rms = circle_fixed_r(Pw[mid], a0, c0, float(it["radius"]))
            rec.update(n_fit=n_fit, rms_mm=None if rms is None else round(rms * 1000, 2))
            if c_fit is not None and rms is not None and rms < 0.004:
                me = dict(center3=c_fit); rec.update(src="depth_r", why="반지름 고정 원")
        if sel.sum() >= P["min_pts"]:
            me_c, why_c = measure_fused(Pw[sel], (), camp=np.asarray(f["T_wc"], float)[:3, 3], n_core=int(sel.sum()))
            if me_c is not None:
                rec["cyl_d_mm"] = np.round((np.asarray(me_c["center3"], float) - c0) * 1000, 1).tolist()
                if me is None:
                    me = me_c; rec.update(src="depth", why=why_c)
    me_y = None
    try:
        PERC["item_masks_yolo"](f)
        dets = [(c, cf, m) for c, cf, m in PERC["S"].get("yolo_items_dets", []) if c == self.cls]
        if dets:
            _, cf, m = max(dets, key=lambda t: t[1])
            sd, nc = seed_points(f, m, with_core=True)
            if len(sd) >= GRASP_RULE["min_pts"]:
                me_y, why_y = measure_fused(sd, (), camp=np.asarray(f["T_wc"], float)[:3, 3], n_core=nc)
                rec.update(yolo_conf=round(float(cf), 3), yolo_why=why_y)
    except Exception as e:                                           # noqa: BLE001
        rec["yolo_err"] = str(e)[:80]
    if me_y is not None:
        rec["yolo_d_mm"] = np.round((np.asarray(me_y["center3"], float) - c0) * 1000, 1).tolist()
        if me is None:
            me = me_y; rec["src"] = "yolo"
    # [2026-12-06 통합 검증 운전석] 측정이 맞아도(1.4 mm) 손끝 오차 12.8 mm: align_tilt 가 닫는 방향 남은 오차 -11.1 mm 를 손가락 여유(12.5 mm) 안이라 받아 줌
    #   (팔·리프트로는 옆을 못 메움, 베이스 맞춤은 5 mm 단위라 안 함). -> 측정 보정이 없거나 작아도 닫는 방향 남은 오차는 손목 yaw 로 메움.
    #   [이전] 측정 보정량이 작거나(min_corr) 측정이 없으면 그대로 돌아감 (손목 yaw 도 안 함)
    dp = np.zeros(3)
    if me is None:
        rec["why"] = rec.get("why") or "측정 없음"
    else:
        c1 = np.asarray(me["center3"], float)
        dv = c1 - c0
        dpm = dv - a0 * float(dv @ a0)                               # 축에 수직인 성분만
        rec.update(d_mm=np.round(dv * 1000, 1).tolist(), d_perp_mm=round(float(np.linalg.norm(dpm)) * 1000, 1))
        if np.linalg.norm(dpm) > P["max_corr"]:
            rec["why"] = "보정량이 상한 %.0f mm 넘음 -> 측정 보정 안 씀" % (P["max_corr"] * 1000)
        elif np.linalg.norm(dpm) < P["min_corr"]:
            rec["why"] = "측정 보정량 작음"
        else:
            dp = dpm
            rec["why"] = "측정 보정"
    tgt1 = np.asarray(tgt, float) + dp
    # 닫는 방향 남는 오차 -> 손목 yaw 로 (두 점 기울기로 한 번 풂)
    w1 = tuple(wrist)
    e0 = np.asarray(reach_solve_wrist(tgt1, w1)["err"], float)
    b = base_pose2d()
    if float(np.linalg.norm(e0[:2])) > P["min_corr"]:
        h = math.radians(1.0)
        e1 = np.asarray(reach_solve_wrist(tgt1, (w1[0] + h, w1[1], w1[2]))["err"], float)
        de = (e1 - e0)[:2] / h
        if float(de @ de) > 1e-9:
            dy = float(np.clip(-(e0[:2] @ de) / float(de @ de), -P["max_yaw"], P["max_yaw"]))
            w1 = (w1[0] + dy, w1[1], w1[2])
            rec["dyaw_deg"] = round(math.degrees(dy), 2)
    s1 = reach_solve_wrist(tgt1, w1)
    ok_w = self.K["wrist_ok"](s1["lift"], s1["arm"], *w1)[0]
    rec.update(res_mm=s1["residual_mm"], wrist_ok=bool(ok_w))
    if not (s1["ok"] and ok_w):
        rec["why"] = "보정 자세가 범위 밖 -> 안 씀"
        return None, None, rec
    if not np.any(dp) and "dyaw_deg" not in rec:
        return None, None, rec
    self.item = dict(it, center=np.asarray(it["center"], float)[:2] + dp[:2])
    if it.get("zc") is not None:
        self.item["zc"] = float(it["zc"]) + float(dp[2])
    else:
        self.item.update(z_bot=float(it["z_bot"]) + float(dp[2]), z_top=float(it["z_top"]) + float(dp[2]))
    rec["why"] = rec.get("why", "") + (" + 손목 yaw" if "dyaw_deg" in rec else "")
    return tgt1, w1, rec

GraspTask.reach_fix_measure = _reach_fix


MEASURE_PITCH_MAX = 0.70  # [선정] 진입점 재확인 때 손목을 숙이는 최대 각 [rad] (40°, 둘러보기 숙여 보기 0.52 보다 조금 큼: 위에서 잡는 높이에서도 화면 안)
TILT_AXIS_TOL = 0.04     # [선정] 축 방향으로 가운데에서 벗어나도 되는 양 [m] (썬연료 길이 198 mm, 컵 지름 36 mm -> 끝에서 6 cm 넘게 안쪽)


def rot3z(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


async def _exit_tilt(self):
    """[2026-12-03 사용자] 기운·누운 물품을 쥔 뒤 나오기: 넓은 곳으로 빼낸 뒤 손목을 수평으로.
    1) lift_up 만큼 들어 받침면에서 뗌 -> 2) 들어간 손가락 방향 직선을 거꾸로 진입점까지 (손목 그대로) -> 3) 팔 접기
    -> 4) 들어온 베이스 직선으로 진입 시작점까지 -> 5) 쥔 물품이 휘둘릴 반경이 비어 있으면 손목 수평 (아니면 더 물러남).
    길 2) 는 계획 때 손 + 쥔 물품으로 검사함 (auto_core.tilt_path_check). 근거: MoveIt pick 의 post_grasp_retreat (잡은 뒤 정해 둔 방향으로 후퇴),
    쥔 물체를 로봇에 붙여 충돌 검사 (MoveIt attached object, cuMotion object attachment)."""
    K, P_ = self.K, TILT_PRM
    up = max(float(P_["lift_up"]), float(self.up or 0.0))
    # [수정 2026-12-04 사용자 "적용해"] 옆 잡기 경로(lift_out)와 같은 최소 상승 ARM_PRM["lift_out_min"] (7 cm, 3.5 cm 로 좌석·문턱에 걸렸던 값)을 여기에도 쓴다.
    #   위쪽 여유(headroom: 지붕·문틀) 안에서만. 12-04 시트 시험: 잡고 꺼냈지만 들린 높이 27~40 mm 로 성공 기준 50 mm 미달. [이전] 위 한 줄만
    try:
        _, _, _dg = retract_lift(self.item, self.plan, AUTO["grid"], K)
        _up0 = up
        up = float(min(max(up, ARM_PRM["lift_out_min"]), max(float(_dg.get("headroom", up)), up)))
        log("tilt exit: 들어 올림", up=round(up, 3), before=round(_up0, 3), need=_dg.get("need"), headroom=_dg.get("headroom"))
    except Exception as _e:
        log("tilt exit: 위쪽 여유 계산 실패 -> 이전 높이", up=round(up, 3), err=str(_e)[:80])
    # [수정 2026-12-04 버그] 계획 때 retract_lift 로 구한 '나가는 길의 받침면 턱을 넘을 높이'(self.up)를 쓰지 않고 고정값만 들었음.
    #   12-04 앞문 시트 세운 캔: 고정값만큼(26 mm) 들고 빼다가 시트 앞끝 턱(캔 바닥보다 40 mm 높음)에 캔이 걸려 36° 기울며 끌려 나옴.
    #   self.up 은 retract_lift 가 위쪽 여유(지붕·문틀) 안으로 이미 자른 값. [이전] up = P_["lift_up"]
    q0 = q_named()
    # [2026-12-05 사용자 "추천안대로 진행해" A] 들기·빼기 동안 손가락 각을 계속 보고, 쥘 때보다 SLIP_GUARD_PRM["dq"] 더 닫히면 멈추고 내려놓음.
    #   [이전] await joints(...) 만, 끝난 뒤 check_hold 로 한 번 확인 (뒷문 7번: 들기 끝에 이미 0.021 닫힘, 확인 규칙의 '휨 60%' 조건에 걸리지 않아 통과 -> 빼는 중 90° 돌아 빠짐)
    self.lift_grasp = float(q0["lift_joint"])
    why = await self.joints_guarded("들기 중", vlin=0.03, **arm_targets(lift=q0["lift_joint"] + up))
    if why:
        return why
    why = await self.check_hold("들기 중", "grip slip while lifting")
    if why:
        return why
    for lf, ar in reversed(self.line):
        why = await self.joints_guarded("빼는 중", vlin=0.05, **arm_targets(lift=lf + up, ext=ar))   # [2026-12-05 A] [이전] await joints(vlin=0.05, ...)
        if why:
            return why
    why = await self.check_hold("빼는 중", "grip slip while backing out")
    if why:
        return why
    await joints(vlin=fold_vlin(), **arm_targets(ext=0.0))
    await self.back("tilt_exit_back")
    # 손목 수평: 쥔 물품 반 길이 + 손끝 거리만큼 둘레가 비었는지 (머리·손목 점으로 갱신된 격자)
    g = AUTO["grid"]
    pw = pad_world()[0]
    need = 0.5 * float(self.item.get("length", 0.2)) + 0.05
    for k in range(3):
        cl = g.band_clearance(pw[:2], pw[2] - need, pw[2] + need)
        if cl >= need:
            break
        b = base_pose2d()
        hd = np.array([math.cos(b[2]), math.sin(b[2])])
        log("손목 수평 전 물러남", k=k, clear=round(cl, 3), need=round(need, 3))
        await straight(tuple(np.array(b[:2]) - hd * 0.2), b[2], 0.10, tag="tilt_exit_more")
        pw = pad_world()[0]
    Rb = pose(ROOT + "/base_link")[:3, :3]
    q = q_named()
    R_before = Rb @ wrist_rot((q["wrist_yaw_joint"], q["wrist_pitch_joint"], q["wrist_roll_joint"]))
    await joints(vrot=0.3, **arm_targets(yaw=0.0, pitch=0.0, roll=0.0))
    why = await self.check_hold("손목 되돌리는 중", "grip slip while leveling wrist")
    if why:
        return why
    # 손목을 되돌린 뒤 쥔 물품 축 방향 -> 넘겨줄 때 쓰는 '패드 아래 물품 바닥까지' (plan z - item z_bot)
    a_now = Rb @ R_before.T @ np.asarray(self.item.get("axis3", (0.0, 0.0, 1.0)), float)
    hang = 0.5 * float(self.item.get("length", 0.2)) if abs(a_now[2]) > 0.7 else float(self.item["radius"])
    if AUTO.get("held"):
        AUTO["held"]["item"] = dict(AUTO["held"]["item"], z_bot=float(AUTO["held"]["plan"]["z"]) - hang)
    log("tilt exit", hang=round(hang, 3), axis_now=np.round(a_now, 2).tolist(), touches=_car_touch_count() - self.n0)

GraspTask.exit_tilt = _exit_tilt


def _margin_log(self, b, tgt):
    """[2026-12-05 로그만] 맞춤 이동이 막혔을 때 몸체 여유를 line_ok 와 같은 식으로: 지금 / 옮길 자리 / 계획 자리. 판정에는 안 씀."""
    g, K = AUTO["grid"], self.K
    def _c(x, y, yw):
        xy = np.array([x, y], float)
        return round(float(min(base_clear(g, xy, K, lynx_discs(0.1), th=yw), carriage_clear(g, xy, K, self.plan["lift"], yw))), 4)
    pb = self.plan["base"]
    try:
        return dict(line_t=getattr(self, "line_t", None), margin=LINE_MARGIN, clear_now=_c(b[0], b[1], b[2]), clear_to=_c(tgt[0], tgt[1], tgt[2]),
                    clear_plan=_c(pb[0], pb[1], pb[2]), stand_err_mm=round(math.hypot(b[0] - pb[0], b[1] - pb[1]) * 1000, 1),
                    stand_err_deg=round(math.degrees(wrap(b[2] - pb[2])), 2))
    except Exception as e:
        return dict(margin_log_err=str(e)[:80])

GraspTask._margin_log = _margin_log


# [2026-12-05 사용자 "추천안대로 진행해" A] 쥔 뒤 움직이는 동안 미끄러짐 감시.
#   근거 (Isaac 접촉 정답값, test_logs/runs/20261205_rear7_force.json): 쥔 뒤 손가락이 닫히는 만큼 쥐는 힘이 줄고 (28 -> 20 N) 더 미끄러지는 악순환.
#   닫힌 양 0.010 에서 손 안 이동 2.7 mm·회전 1° 미만 (아직 안전), 0.020 부터 3 s 안에 90° 회전해 빠짐. 시험대 잘 쥔 경우 최대 0.0076 (gripper.py slip_eps 주석).
#   멈춘 뒤: 쥘 때 리프트 높이 + set_down_gap 까지 천천히 내리고 놓음 -> 물러남. 실패 문구에 "미끄러짐" -> 기존 처리 (물품 다시 보고 다른 자세로).
# [2026-12-05 사용자 "미끄러짐 감시 판정부터 고치고"] 닫힌 '양' 대신 닫히는 '속도'로 판정 (+ 큰 양은 안전 상한).
#   근거 (Isaac 정답값, test_logs/runs/20261205_base_watch.json, 20261205_rear7_force.json):
#   - 반대편 뒷문 6' 1차 (오판): 10 s 동안 0.017 rad 천천히 닫힘, 1.5 s 창 최대 속도 0.0025 rad/s. 캔은 손과 같이 움직임 (리프트 +69 mm, 캔 +67 mm, 기울기 0.7°)
#     -> dq 0.010 에 걸려 빼낸 자리(시트 가장자리)에 내려놓음 -> 시트 경사에서 캔이 차 바닥으로 떨어짐 (3 회 중 3 회 1차 실패).
#   - 같은 자리 2차 (잘 쥠, 1 m 주행까지): 최대 속도 0.0015 rad/s, 총 0.0045.
#   - 아침 뒷문 7 (진짜 미끄러짐, 3 s 뒤 90° 회전해 빠짐): 처음부터 0.0040~0.0047 rad/s, 1.5 s 에 0.006.
#   -> 속도 기준 0.0035 rad/s (1.5 s 창): 진짜 미끄러짐은 1.5 s 쯤(0.006, 손 안 이동 1 mm) 잡고 [이전 기준보다 빠름], 천천히 조이는 것은 통과.
#      안전 상한 dq_max 0.025: 진짜 미끄러짐은 0.022 에서 돌기 시작 -> 속도로 못 잡은 경우의 마지막 방어선. 오판 사례 총량 0.017 은 통과.
#   한계: 진짜 미끄러짐 표본 1 건 (60 Hz 물리), 잘 쥔 표본 2 건. 표본이 늘면 다시 맞춤.
SLIP_GUARD_PRM = dict(use=True, rate=0.0035, win=1.5, dq_max=0.025, set_down_gap=0.01, v_down=0.02)
# [이전] SLIP_GUARD_PRM = dict(use=True, dq=0.010, set_down_gap=0.01, v_down=0.02)   (닫힌 양만: 천천히 조이는 잘 쥔 경우도 걸림)


def slip_check(hist, q_hold, P=None):
    """[2026-12-05] 미끄러짐 판정 (순수 함수, 단위 시험용). hist: [(sim 시간 s, 손가락 평균 각 rad), ...] 시간 순.
    돌려줌: None (계속) 또는 dict(kind, dq, rate). 닫히면 각이 작아짐 -> 닫힌 양 = q_hold - q."""
    P = P or SLIP_GUARD_PRM
    if not hist:
        return None
    t1, q1 = hist[-1]
    dq = q_hold - q1
    if dq > P["dq_max"]:
        return dict(kind="양", dq=dq, rate=None)
    t_from = t1 - P["win"]
    if hist[0][0] > t_from:                                         # 창 길이만큼 쌓이기 전에는 속도 판정 안 함
        return None
    j = 0
    while j + 1 < len(hist) and hist[j + 1][0] <= t_from:
        j += 1
    t0, q0 = hist[j]
    if t1 - t0 <= 0:
        return None
    rate = (q0 - q1) / (t1 - t0)
    if rate > P["rate"]:
        return dict(kind="속도", dq=dq, rate=rate)
    return None


async def _joints_guarded(self, phase, **kw):
    """joints() 와 같은 동작. 동안 손가락 평균 각이 쥘 때(self.gc["q"])보다 dq 넘게 닫히면 그 자리에서 멈추고 내려놓은 뒤 이유를 돌려줌. 아니면 None."""
    P = SLIP_GUARD_PRM
    if not P["use"] or AUTO.get("held") is None:
        await joints(**kw)
        return None
    q_hold = float(np.mean(self.gc["q"]))
    keys = [k for k in kw if k not in ("vlin", "vrot")]
    task = asyncio.ensure_future(joints(**kw))
    hit = None
    hist = self.__dict__.setdefault("slip_hist", [])                 # [2026-12-05] 들기·빼기 구간을 이어서 봄 (구간마다 새로 시작하면 1.5 s 창이 안 쌓임)
    while not task.done():
        await sim_sleep(0.05)
        hist.append((float(AUTO["t"]), float(np.mean(GRIPPER.q()))))
        while len(hist) > 2 and hist[1][0] < hist[-1][0] - 3.0 * P["win"]:
            hist.pop(0)
        r = slip_check(hist, q_hold, P)
        if r is not None:
            hit = r
            break
        # [이전] dq = q_hold - float(np.mean(GRIPPER.q()))
        #        if dq > P["dq"]: hit = dq; break
    if hit is None:
        await task
        return None
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    _q = q_named()
    move(vlin=kw.get("vlin", 0.05), vrot=kw.get("vrot", 0.8), **{k: float(_q[k]) for k in keys})   # 지금 자리에서 멈춤
    log("쥔 뒤 미끄러짐 감지 -> 멈추고 내려놓음", phase=phase, kind=hit["kind"], rate=None if hit["rate"] is None else round(hit["rate"], 5), dq=round(hit["dq"], 4), q_hold=round(q_hold, 4), q=np.round(GRIPPER.q(), 4).tolist(),
        lift=round(float(_q["lift_joint"]), 3), lift_grasp=round(float(getattr(self, "lift_grasp", _q["lift_joint"])), 3))
    await sim_sleep(0.2)
    lg = getattr(self, "lift_grasp", None)
    if lg is not None and float(_q["lift_joint"]) > lg + P["set_down_gap"]:
        await joints(vlin=P["v_down"], lift_joint=lg + P["set_down_gap"])
    AUTO["held"] = None
    hold_solver(False, "미끄러짐 내려놓음")
    GRIPPER.open()
    await sim_sleep(0.5)
    await self.retreat_empty("back_after_drop", replay=(phase == "들기 중"))
    return "%s 미끄러짐 (손가락 %.3f rad 더 닫힘, %s, 내려놓음)" % (phase, hit["dq"], "%.4f rad/s" % hit["rate"] if hit["rate"] is not None else "상한")
    # [이전] return "%s 미끄러짐 (손가락 %.3f rad 더 닫힘, 내려놓음)" % (phase, hit)

GraspTask.joints_guarded = _joints_guarded


async def _retreat_empty(self, tag, replay=True):
    """[2026-12-04 사용자 "다 고치자"] 빈손 후퇴 (쥐기 실패, 놓침, 차 접촉): 들어 올림 -> 들어간 손 직선을 거꾸로 -> 팔 접기
    -> 들어온 베이스 직선으로 진입 시작점까지 -> 손목 수평. 물품을 쥐고 나올 때(_exit_tilt)와 같은 순서.
    근거: 12-04 서순 조사 - 실패 경로마다 손목을 숙인 채 들지 않고 수평으로 빼거나(시트 턱), 문 안에 남은 채 끝나 다음 동작이 리프트를 내림."""
    K = self.K
    up = max(float(TILT_PRM["lift_up"]), float(self.up or 0.0))
    q0 = q_named()
    ext_now = sum(q0[j] for j in ARM_J)
    if ext_now > K["ext_min"] + 0.01:
        await joints(vlin=0.05, **arm_targets(lift=q0["lift_joint"] + up))
        if replay and self.tilt:
            for lf, ar in reversed(self.line):
                if ar <= ext_now + 0.005:
                    await joints(vlin=0.05, **arm_targets(lift=lf + up, ext=ar))
    await fold_arm()
    await self.back(tag)
    AUTO["wrist_aim"] = False
    await joints(vrot=0.5, **arm_targets(yaw=0.0, pitch=0.0, roll=0.0))


GraspTask.retreat_empty = _retreat_empty
