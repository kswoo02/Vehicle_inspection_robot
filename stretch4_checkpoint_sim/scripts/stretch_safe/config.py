"""Stretch 4 검문 시뮬레이션 설정값 (모든 상수는 여기에만 둠)

근거 표기
  [공식]  Hello Robot 공식 사양·예시 값
  [계산]  URDF 질량으로 계산 완료된 값 (다시 계산하지 않음)
  [확정]  대화에서 확정한 값 (변경 금지)
  [URDF]  URDF 원본 값
  [선정]  규칙에 없는 값을 이 구현에서 정함 (이유를 같이 적음)
"""
import math
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

# ---- 패키지 경로: 모든 경로는 패키지 폴더 기준. PC 마다 다른 값은 config/paths.yaml 한 곳에만 ----
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _load_paths():
    p = os.path.join(PKG_ROOT, "config", "paths.yaml")
    try:
        import yaml
        with open(p, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


PATHS = _load_paths()


def pkg(*parts):
    """패키지 폴더 기준 경로 (절대 경로로 바꿔 돌려줌)"""
    return os.path.join(PKG_ROOT, *parts)


def _pkg_or_abs(v, default):
    v = v or default
    return v if os.path.isabs(v) else pkg(v)


@dataclass(frozen=True)
class BaseLimits:
    """베이스: 루트 속도 직접 구동 (바퀴 구동 금지) [확정]"""
    lin_acc: float = 0.25          # [공식][확정] 직선 가속·감속 [m/s²]
    ang_acc: float = 2.0           # [공식][확정] 회전 가속·감속 [rad/s²]
    lin_vmax: float = 0.3          # [확정] 직선 최고 속도 [m/s]
    ang_vmax: float = 0.5          # [확정] 회전 최고 속도 [rad/s]
    door_vmax: float = 0.15        # [확정] 문 구간 속도 [m/s]
    estop_lin_dec: float = 1.0     # [확정] 접촉 급정지 감속 상한 [m/s²]
    estop_ang_dec: float = 2.0     # [공식] 급정지 회전 감속 = 회전 가속 값
    still_v: float = 0.01          # [확정] 정지 판정 속도 [m/s] (팔·리프트·손목은 이보다 느릴 때만 움직임)
    still_w: float = 0.01          # [확정] 같은 수치를 회전에 [rad/s]
    still_hold_s: float = 0.25     # [선정] 정지 판정 연속 시간 (순간 0 통과 배제)


@dataclass(frozen=True)
class TravelPose:
    """[확정] 이동 자세: 팔 연장 0 만 지킨다. 손목(yaw 0, 앞쪽)과 리프트(작업 높이)는 그대로 둔다.
    손목 뒤로 접기(yaw π)·리프트 0.3 m 내리기는 하지 않는다 (이전 수납 자세 규칙을 이것으로 교체).
    근거 [계산]: 팔 접은 상태 넘어짐 가속도 리프트 0.3 m 1.55, 1.2 m 1.31 m/s² -> 가속 제한 0.25 의 5배 이상."""
    arm: float = 0.0               # [확정] 이동 중 팔 연장 [m]
    lift_max: float = 0.6          # [확정] 이동 중 리프트 상한 (작업 높이 0.6 m 이하) [m]
    arm_tol: float = 0.01          # [선정] 팔 수축 확인 허용 [m]


@dataclass(frozen=True)
class StaticCheck:
    """[확정] 경로: 계획기(A*) 없음. 자리·경유점은 차량 좌표계 고정값.
    정적 검사는 이동 자세의 실제 링크 상자로, 열린 문·차체와 3 cm 이상"""
    min_clearance: float = 0.03    # [확정] [m]
    step: float = 0.05             # [선정] 경로 표본 간격 [m]
    box_margin: float = 0.0        # [선정] 링크 상자 여유 (실제 링크 상자 그대로)


@dataclass(frozen=True)
class DoorZone:
    """문 구간: 차 옆면에서 바깥으로 depth 이내 (차 앞뒤 길이 안). 속도 door_vmax [확정]
    옆면 반폭 0.91 m, 반길이 2.4 m [쏘나타 에셋 측정], 문 구간 깊이 1.33 m [확정 = 열린 문 돌출 약 1.08 + 반지름 0.25]"""
    side_half_width: float = 0.91
    half_length: float = 2.4
    depth: float = 1.33


@dataclass(frozen=True)
class PathConfig:
    """자리 사이 경로 추종 [선정]
    corner_radius: 경유점 모서리를 원호로 (멈추지 않고 지남). 구심가속도 v²/r <= lin_acc 로 원호 속도 제한.
    ds: 경로 표본 간격. k_pos, k_yaw: 목표 자세 되먹임 (열린 루프 속도만 주면 위치 오차가 쌓임 - 검증에서 7.7 cm 확인)."""
    corner_radius: float = 0.25
    ds: float = 0.01
    k_pos: float = 1.0             # [1/s]
    k_yaw: float = 1.0             # [1/s]
    max_correction: float = 0.05   # 되먹임 속도 상한 [m/s]
    # [확정 2026-11-29] 모퉁이 감속 허용 옆 오차 (path.corner_limits). 0.3 m/s 직각이면 0.3²/(2x0.25) = 18 cm 밀림 (기록 19.6~23.1 cm 와 맞음)
    corner_tol_door: float = 0.03  # 문 구간 안·문 구간 진입 직전 모퉁이 -> 직각 약 0.12 m/s
    corner_tol_out: float = 0.10   # 문 구간 밖 -> 직각 약 0.22 m/s
    # [확정 2026-11-29] 도착 구간(경로 시간 끝난 뒤) 위치 보정: 오차 > arrive_min_err 이면 보정 속도 크기를 최소 arrive_min_speed (오차 방향),
    #   오차 <= arrive_min_err 이면 위치 보정 0. 최고 속도·가속 제한은 그대로. 이유: 비례 보정만으로는 2 cm 근처 명령(약 0.02 m/s)을 옴니휠이 못 따라감
    #   (도착 오차가 거의 1.99 cm, P1 재진입 2.15 cm 에서 20 s 정체, 2026-11-29)
    arrive_min_speed: float = 0.03 # [확정] [m/s]
    arrive_min_err: float = 0.01   # [확정] [m]
    arrive_tol: float = 0.02       # [확정 2026-11-28] 도착 판정 위치 [m] (1 cm -> 2 cm: 옴니휠이 1.7 cm 에서 작은 보정 명령을 못 따라감.
                                   #   정적 검사 최소 거리 5.8 cm 라 2 cm 오차를 더해도 3 cm 기준 유지)
    arrive_yaw_tol: float = math.radians(1.0)   # [확정 2026-11-28] 도착 판정 방향 [rad] 0.57° -> 1° (P3 에서 0.70° 에 멈춤). 회전 보정 하한은 두지 않음
    place_turn_yaw_tol: float = math.radians(2.0)  # [확정 2026-11-29] 놓기용 제자리 회전(바구니 쪽·자리 쪽)만 방향 판정 2°. 놓기는 회전 뒤 실측 자세로 다시 계산
    tilt_log_deg: float = 2.0      # [확정 2026-11-29] roll/pitch 가 이 값을 넘는 순간 원인 기록 (동작 안 바꿈)
    arrive_timeout: float = 20.0   # [확정] 경로 시간이 끝난 뒤 도착 판정 대기 상한 [s]. 넘으면 [FAIL]
    arrive_settle_s: float = 1.0   # [확정 2026-11-28] 자리 도착 단계 완료: 정지 조건(창 평균 < 0.01 m/s, < 0.01 rad/s)이 1.0 s 연속.
                                   #   도착 직후 0.25 s 정지만 보고 관절을 움직이면 안정 전이라 정지가 다시 깨짐 (3단계 P2). 대기 상한은 arrive_timeout
    move_timeout: float = 240.0    # [선정] 이동 단계 전체 시간 상한 (경로 + 도착 대기를 넘는 안전망) [s]


# [확정 2026-11-28] 위험 물품 클래스 (지금은 흐름 검증용 임시값). 모델을 바꾸면 이 목록과 HazardDetect.weights 만 고침
HAZARD_CLASSES = ["water_bottle"]


# [확정 2026-11-29] 검출기 선택: "ground_truth" (손목 카메라 인스턴스 분할로 생수 prim 의 보이는 픽셀) | "yolo" (subprocess, .venv_yolo)
#   이번 시험은 ground_truth. YOLO 는 위에서 본 병을 거의 못 알아봄 (P1 매트 시점 점수 0.089, 2026-11-29) -> 모델 문제는 따로
DETECTOR = "ground_truth"


@dataclass(frozen=True)
class GroundTruthDetect:
    """[확정 2026-11-29] 정답 분할 검출: instance_id_segmentation_fast 에서 물품 prim 아래 픽셀 (가려진 부분은 자동으로 빠짐)"""
    min_px: int = 300                   # [확정] 보이는 픽셀이 이 이상이면 검출, score 1.0
    item_root: str = "/World/Items"     # scene.build_scene.add_items
    class_of_asset: Tuple[Tuple[str, str], ...] = (("water_bottle", "water_bottle"),)   # (에셋 파일 이름에 든 글자, 클래스)
    annotator: str = "instance_id_segmentation_fast"


@dataclass(frozen=True)
class DetectQuality:
    """[확정 2026-11-29] 검출 품질 (검출기 공통): 마스크가 화면 가장자리 edge_px 안에 닿으면 '잘림(화면 가장자리)' -> 그 시점은 검출 없음, 다음 시점.
    자리의 모든 시점에서 잘림만 나오면 [FAIL] '잘림만 검출'. (이유: 뚜껑만 걸친 마스크로 추정해 수평 오차 1.6 cm -> 집기 비켜 잡음, 2026-11-29)"""
    edge_px: int = 20


@dataclass(frozen=True)
class ViewMargin:
    """[확정 2026-11-29] 시점은 그대로, 영상 가장자리 여유만: 그 자리 생수(바닥·꼭대기)가 영상 가장자리에서 40 px 안쪽에 드는 시점이 하나 이상 (도착 오차 반영)"""
    edge_px: int = 40
    bottle_height: float = 0.196        # [에셋 측정 water_bottle.usda]


@dataclass(frozen=True)
class HazardDetect:
    """[확정] YOLO 추론은 .venv_yolo 파이썬을 subprocess 로 부름 (Isaac 파이썬에는 설치 안 함).
    추론 스크립트·가중치는 팀원 문열기 프로젝트 것을 그대로 씀 [기존 팀원 문열기 프로젝트 yolo_infer.py / bottle_seg]. 실패·시간 초과 -> [FAIL], 재시도 없음"""
    python: str = _pkg_or_abs(PATHS.get("yolo_python"), ".venv_yolo/bin/python")     # config/paths.yaml (선택, setup.sh --yolo)
    script: str = pkg("assets", "models", "yolo", "yolo_infer.py")
    weights: str = pkg("assets", "models", "yolo", "best.pt")
    conf: float = 0.35             # [기존 팀원 문열기 프로젝트 item_masks_yolo]
    timeout_s: float = 10.0        # [확정]
    min_mask_px: int = 60          # [기존 팀원 문열기 프로젝트 item_geometry]
    io_subdir: str = "yolo_io"     # 출력 폴더 아래 입출력 파일


@dataclass(frozen=True)
class BasketRobots:
    """[확정 2026-11-28] 바구니 로봇: 팀원 문열기 프로젝트 setup_stretch.py 의 Lynx+바구니 패키지 장면을 참조로 넣고 정지 상태로 둠 (팀원 미션 로직 안 씀).
    자리(P1 P2 P4 P5)마다 1대씩 처음부터 세워 둠. 호출은 call_basket_robot / wait_basket_arrived 두 함수 (지금은 로그 + 있으면 바로 도착).
    위치 = 그 자리의 문 끝 바깥 경유점(차량 y ±2.63, 문 구간 밖)에서 차 반대쪽: 로봇이 place_heading 으로 돌고 팔 place_arm 을 폈을 때
    그리퍼 중심 아래가 바구니 중심 [계산]. 4대는 이동 경로와 15 cm 이상 + 정적 검사 대상."""
    pkg_scene: str = pkg("assets", "robot", "lynx_basket", "basket_robot_scene.usd")   # 참조 경로만 패키지 구조로 바꾼 사본
    pkg_root: str = "/World"                       # [기존 setup_stretch] 패키지 장면 /World 를 통째로 참조
    deactivate: Tuple[str, ...] = ("GroundPlane", "sonata_trunk_doors")   # [기존 setup_stretch] 패키지 안 지면·차는 끔
    root: str = "/World/BasketRobots"
    z_offset: float = 0.140                        # [기존 setup_stretch] 바퀴 반지름 0.135 + 5 mm
    # 바구니 위치·높이는 USD 상자값이 아니라 물리 시작 후 실제 위치(관절 반영) 기준 [확정 2026-11-28].
    # [에셋 test_picup_truck.usd] 바구니(/World/scene)는 FixedJoint 로 Lynx body_link 에 묶임: localPos0 (0, 0, 0.55), localPos1 0.
    #   USD 에 적힌 바구니 원점은 body_link 위 0.290 이라, 재생하면 관절이 바구니를 0.26 m 위로 옮김 (레이캐스트 0.953 확인, tools/survey_basket_collider.py).
    basket_origin_pkg: Tuple[float, float, float] = (1.4422, 0.0, 0.55)    # [에셋 FixedJoint] 물리에서 바구니 원점 (패키지 좌표 = body_link 원점 + localPos0)
    basket_center_local: Tuple[float, float] = (-0.0004, 0.0)  # [에셋 측정] 바구니 원점 -> 상자 가운데 (1.4255 - 1.4259)
    rim_local_z: float = 0.556 - 0.2898            # [에셋 측정] 바구니 원점 -> 테두리 높이 (상자 위 0.556 - 원점 0.2898)
    basket_half: Tuple[float, float] = (0.2215, 0.221)       # [에셋 측정] 바구니 반 크기 x, y
    rim_z: float = 0.140 + 0.55 + (0.556 - 0.2898)   # [계산] = 0.956 m 테두리 (월드). 실행 때 물리 자세로 다시 계산하고 레이캐스트와 1 cm 넘게 다르면 [FAIL]
    rim_check_tol: float = 0.01                    # [확정]
    rim_ref_z: float = 0.951                       # [확정 2026-11-29] 사전 확인 기준 테두리 높이 (이전 실행 물리 자세 0.951 / 레이캐스트 0.953). +-rim_check_tol 밖이면 [FAIL]
    lynx_box_half: Tuple[float, float, float] = (0.33, 0.28, 0.36)   # [에셋 측정] Lynx+바구니 외곽 반 크기 (맵 물체 겹침 확인용)
    grasp_offset_arm0: Tuple[float, float] = (0.4667, -0.0874)   # [계산 Lula FK tools/survey_step4.py] 팔 0, 손목 0 일 때 그리퍼 중심 (로봇 앞, 왼쪽) [m]. 실행 때 FK 와 1 mm 넘게 다르면 [FAIL]
    place_arm: float = 0.45                        # [선정] 놓을 때 팔 연장 (최대 0.52 - 7 cm). 바구니가 회전 반경(그리퍼 약 0.5 m) 밖에 오도록
    rim_margin: float = 0.05                       # [선정] 병 바닥 - 바구니 테두리 여유
    path_clearance: float = 0.15                   # [확정] 이동 경로와의 최소 거리
    # 자리 -> 놓기 방향 (차를 보는 방향 + 180° + 보정). P4 는 맵 신호봉 Baton_02 (차량 -1.53, -3.35) 를 피해 +20° [계산 tools/survey_step4c.py]
    heading_offset_deg: Dict[str, float] = field(default_factory=lambda: {"P1": 0.0, "P2": 0.0, "P4": 20.0, "P5": 0.0})
    # [계산] 이번 자리 찾기 결과 (실행 때 다시 찾은 자리와 1 cm 넘게 다르면 [FAIL] - 바구니가 그 자리 기준이므로)
    spots_ref: Dict[str, Tuple[float, float]] = field(default_factory=lambda: dict(FIXED_SPOTS))
    spot_tol: float = 0.01


@dataclass(frozen=True)
class Grasp:
    """[확정 2026-11-28] 집기: 손가락 마찰(확정 재질 1.2/1.0, USD 게인) 1회 -> 미끄러지면 Surface Gripper 로 자동 전환 (실행 중 장면에만 추가)
    붙잡기(SG)는 손가락이 물품에 닿아 멈췄을 때만 켬. 집은 뒤 팔 수축·이동 중 물품이 그리퍼 기준 2 cm 이상 움직이면 미끄러짐."""
    # [확정 2026-11-29] 처음부터 Surface Gripper 로 집음 (손가락이 생수에 닿은 것을 확인한 뒤에만 붙잡음).
    #   기록: 손가락 마찰 집기 1회 (2026-11-28, P1 시점4): 손가락 0.265 rad, 양 손가락 끝 각 약 23 N 접촉에도
    #   팔 수축 중 생수가 그리퍼 기준 36 cm 미끄러짐 (마찰 실패). 계산상 23 N x 2 x 1.2 = 약 55 N (약 5 kg) 을 들 수 있어야 함 -> 원인 조사 기록 추가
    #   [확정 2026-11-29] Surface Gripper 도 실패 (닫아도 상태 Open, 잡은 물체 없음) -> 쓰지 않음.
    #   집기는 kinematic 부착(시뮬레이션 처리): 손가락이 생수에 닿은 것을 확인한 뒤 생수를 kinematic 으로 바꿔 그리퍼를 따라가게 하고, 놓을 때 동적 물체로 되돌림.
    #   물리적 집기(마찰)는 미해결 과제. 원인 기록: 띄우기·팔 수축 동안 0.25 s 마다 손가락 각도·링크별 접촉력·생수-차량 접촉
    initial_method: str = "kinematic"
    # [확정 2026-11-29 3차] kinematic 부착·Surface Gripper 끔 (코드는 남김). 생수는 끝까지 동적 물체, 손가락으로 물리적으로 집음.
    #   이유: 손가락이 닿기만 하면 붙여서 실제로 잡지 않았는데도 성공으로 나왔고, 화면의 생수는 바닥에 남아 있었음
    attach_mode: str = "physical"
    # [확정 2026-11-29 5차] 두 손가락 묶음 + 힘(토크) 제어로 닫기. 실행 중 스테이지만 (원본 USD 수정 없음)
    couple_mode: str = "soft"       # "mimic" (PhysX 모방 관절) | "soft" (소프트웨어 결합) | "" (끔)
    #   [2026-11-29] mimic 은 이 관절 구조에서 물리 스텝이 멈춤 (sim t 0.22 s 에서 정지, 멈춤 감시 종료) -> 대체안 soft 사용
    mimic_gearing: float = -1.0     # [계산] 두 관절 한계 모두 0 ~ 28.6° (+ 가 벌림) -> q_R + g*q_L = 0 에서 g = -1 이면 q_R = q_L
    grip_torque: float = 2.0        # [확정] 닫을 때 일정 쥐는 토크 [N·m] (병 5.1 N, 마찰 1.0, 안전율 3 -> 손가락당 약 8 N, 접촉 0.1~0.15 m -> 1~1.2 N·m)
    k_sym: float = 50.0             # [확정] 소프트웨어 결합 대체안의 대칭 강성 [N·m/rad]
    close_settle_max_s: float = 3.0 # [선정] 토크로 닫을 때 손가락이 멈출 때까지 최대 대기   # "physical" | "kinematic"(비활성, 코드만 남김)
    finger_kp: float = 500.0        # [omni_gains.py] 손가락 관절 강성 [N·m/rad] (최대 힘 5 N·m)
    squeeze_torque: float = 3.0     # [확정] 목표 쥐는 토크 -> 조임 각도 = 3 / 500 = 0.006 rad. 닫기 목표 = 지름 각도 - 조임 각도 (0 으로 닫지 않음)
    grasp_depth: float = 0.025      # [확정] 손끝이 아니라 손가락 안쪽(손끝에서 2~3 cm)이 병에 닿도록 팔을 더 넣음
    pre_gap_extra: float = 0.02     # [확정] 접근 전 손끝 간격 >= 지름 + 2 cm
    close_wait_s: float = 0.5       # [확정] 닫은 뒤 대기
    line_tol: float = 0.02          # [확정] 병 중심 - 두 손끝을 잇는 선 거리
    finger_diff_tol: float = 0.05   # [확정] 두 손가락 실제 각도 차이 (함께 돌지 않음)
    lift_test: float = 0.03         # [확정] 집은 뒤 수직 상승
    lift_test_speed: float = 0.02   # [확정] [m/s]
    lift_hold_s: float = 1.0        # [확정] 상승 뒤 대기
    lift_rel_tol: float = 0.005     # [확정] 상승 뒤 병-그리퍼 상대 이동
    retract_speed: float = 0.05     # [확정] 병 든 채 팔 수축 [m/s]
    carry_period: float = 0.25      # [확정] 운반 중 상대 이동 확인 간격
    carry_rel_tol: float = 0.01     # [확정] 운반 중 병-그리퍼 상대 이동
    release_wait_s: float = 1.0     # [확정] 놓은 뒤 대기 후 바구니 안 판정
    settle_s: float = 2.0           # [확정] 물리 시작 후 생수 자리 잡기
    settle_v: float = 0.01          # [확정] 자리 잡은 뒤 속도 < 1 cm/s
    settle_w: float = 0.1           # [확정] 각속도 < 0.1 rad/s
    settle_tilt_deg: float = 5.0    # [확정] 기울기 < 5°
    finger_approximation: str = "convexHull"   # [확정 2026-11-29 4차] 원래대로 convexHull (convexDecomposition 은 닫을 때 622.9 N 튐, 병이 2.5 cm 밀림)   # [확정 2026-11-29] 실행 중 스테이지만: 손가락 충돌체 근사 convexHull -> convexDecomposition
    #   (convexHull 은 손가락 안쪽 오목면을 메워, 현 오프셋 0 이 껍질 모서리 한 점뿐 -> 측정 11.77 mm)
    chord_tol: float = 0.003        # 현 오프셋 (기록만) [확정 2026-11-29: 통과 기준에서 뺌. 이 손가락 모양으로는 지름 방향 접촉이 한 점뿐]
    # [확정 2026-11-29] 잡는 자리 (병 축의 그리퍼 x, quick_connect 기준): 1 안쪽 링크 평탄 구간 / 2 손끝 평탄 구간 (분해 조각 계산 결과)
    grasp_cx: Dict[str, float] = field(default_factory=lambda: {"inner": 0.205, "tip": 0.255})
    grasp_option: str = "tip"       # [확정 2026-11-29 4차] 손끝 자리 (inner 는 벌림 불가). 실패 시 "neck" 한 번
    grasp_collider: Dict[str, str] = field(default_factory=lambda: {"inner": "", "tip": "", "neck": "Neck"})   # "" = 가장 굵은 충돌체(몸통)
    chord_stable_mm: float = 2.0    # [선정] 깊이 선택: 앞뒤 2 mm 안에서도 현 오프셋 <= 3 mm 인 안정 구간의 가운데 (모서리 한 점 해 제외)
    torsional_patch_radius: float = 0.01  # [확정 2026-11-29] 생수·손가락 충돌체 비틀림 마찰 반경 (실행 중 스테이지만). 고무 패드 면 접촉 흉내.
    #   두 점 접촉이면 병이 접촉선을 축으로 돌아 기울며 미끄러짐 (상승 시험 46.9 mm). 버티는 회전력 약 1.0 x 23 N x 0.01 x 2 = 0.46 N·m > 병 무게 회전력 0.06 N·m
    #   [확정 2026-11-29 2차] 마찰 띄우기 뺌. 양쪽 손가락 끝 접촉 확인 직후 부착, 부착 중 생수-로봇 충돌 끔(필터 쌍), 부착 후 손가락 안 벌림.
    #   미해결 원인(추정): 두 손가락이 따로 위치 구동되어 옆 하중에 간격 유지한 채 함께 돎 (왼 0.5 / 오 0.005, 접촉은 손끝만).
    #   나중 방향: 두 손가락 묶어 구동 + 손가락 안쪽까지 깊게 넣어 잡기 (지금은 손대지 않음)
    diag_period: float = 0.25       # [확정] 원인 기록 간격
    finger_open: float = 0.5        # [URDF] 손가락 관절 상한 (약 188 mm). 집기·놓기에서는 쓰지 않음 -> finger_open_for() [확정 2026-11-29]
    # [확정 2026-11-29] 손가락 벌림 = 물품 지름 + 양쪽 여유. 지름은 장면에 들어간 물품 충돌체의 가장 굵은 지름을 실행 때 읽음 (고정값 안 씀)
    #   빈 간격 = 손끝 링크 원점 간격(URDF 평면 기하) - 패드 안쪽 두께
    open_side_margin: float = 0.015 # [확정] 한쪽 여유
    # [확정 2026-11-29] 손목 정면 집기만: 필요한 손목 yaw 가 이 값을 넘으면 집지 않고 '집기 보류(각도)' 기록 후 검문 계속 ([FAIL] 아님)
    #   (P5 손목 0.24 rad 비스듬한 접근에서 손끝이 병을 밀어 집기 실패, 2026-11-29). 시험 생수도 이 안에서 집히는 곳에 둠 (tools/grasp_region.py)
    yaw_hold: float = 0.10          # [확정 2026-11-29 2차] 0.05 -> 0.10 (도착 허용치 + 도착 뒤 방향 변화 2.3° 로 0.05 는 매번 걸림. 0.10 이면 손가락 10 cm 동안 옆 밀림 1 cm < 한쪽 여유 15 mm)
    tip_gap_tol: float = 0.01       # [확정 2026-11-29] 닫은 뒤 두 손끝 접촉점 사이 거리 = 물품 지름 +- 이 값일 때만 kinematic 부착, 아니면 [FAIL] '집기 확인 / 손끝 간격'
    release_open_min: float = 0.005 # [선정] 놓기: 벌림 뒤 손끝 링크 사이 거리가 이만큼 이상 커졌을 때만 부착을 풂
    finger_pivot_y: float = 0.022121            # [URDF gripper_finger_left_joint origin y]
    finger_tip_xy: Tuple[float, float] = (0.191008, -0.022168)   # [URDF gripper_fingertip_left_joint origin (손가락 링크 좌표)]
    contact_angle_ref: float = 0.265            # [측정 2026-11-29] 생수를 양 손끝 접촉(각 약 23 N)으로 잡았을 때 손가락 각도
    contact_item_ref: str = "WaterBottle"       # 그때 잡은 물품 (장면 prim 이름). 패드 안쪽 두께 = 그때 손끝 원점 간격 - 그 물품 충돌체 지름 (실행 때 읽음)
    #   [버그 수정 2026-11-29] 전에는 잡을 물품 지름으로 두께를 계산해 지름이 상쇄됨 (어느 물품이든 같은 각도) -> 기준 물품 지름으로 고정
    finger_close: float = 0.0       # [URDF] 하한
    finger_ramp: Tuple[float, float] = (0.5, 1.0)   # [선정 = 손목 램프 v, a]
    closed_min: float = 0.05        # [기존 팀원 문열기 프로젝트 check_grasp] 닫은 뒤 손가락이 이 각도 이상이면 사이에 물체 있음 (생수 65 mm)
    near_max: float = 0.05          # [기존 팀원 문열기 프로젝트 check_grasp] 그리퍼 중심 - 물품 수평 거리 상한
    close_settle_s: float = 1.0     # [선정] 닫은 뒤 대기
    approach_back: float = 0.10     # [선정] 집기 전 팔을 목표보다 덜 편 위치 (그 뒤 직선으로 밀어 넣음)
    lift_off: float = 0.03          # [선정] 집은 뒤 리프트를 올려 바닥에서 띄움
    slip_fail: float = 0.02         # [확정]
    solve_tol: float = 0.005        # [선정] 도달 계산(팔·손목 yaw·리프트) 잔차 상한. 넘거나 관절 한계 밖이면 '도달 불가' [FAIL]
    item_half_height: float = 0.098  # [에셋 측정 water_bottle.usda] 병 높이 0.196 의 절반 (그리퍼 기준 미끄러짐 측정점)
    release_settle_s: float = 1.5   # [선정] 놓은 뒤 대기 (바구니 안 확인 전)
    depth_range: Tuple[float, float] = (0.05, 4.0)
    depth_band: float = 0.06        # [선정] 마스크 점 중 중앙값 깊이 ±6 cm 만 물체 (병 지름 6.5 cm)
    # Surface Gripper [기존 팀원 문열기 프로젝트 setup_stretch 설정값]
    sg_path: str = "/World/SurfaceGripper/Gripper"
    sg_body_link: str = "quick_connect_interface_link"
    sg_palm_back: float = 0.05      # 잡는 점 5 cm 뒤에서 앞으로 찾음
    sg_max_dist: float = 0.12
    sg_force_limit: float = 1000.0


@dataclass(frozen=True)
class TrackGuard:
    """[확정 2026-11-28] 경로 추종 오차: 진행 방향(뒤처짐)과 옆 방향(벗어남)으로 나눠 봄.
    옆 오차 > 3 cm 면 [FAIL] - 문 구간(0.15 m/s 구간)에서만. 문 구간 밖(0.3 m/s)은 기록만. 뒤처짐은 FAIL 없음 (같은 경로 위)"""
    lat_fail: float = 0.03
    search_back: int = 30          # [선정] 가장 가까운 점 찾기 창 (경로 표본 1 cm 기준 점 수)
    search_ahead: int = 150


@dataclass(frozen=True)
class RunTraceConfig:
    """[확정 HANDOFF 6절] 3단계 원인 추적 기록: 자리 출발·도착 때 문 4개 각도 변화, 0.25 s 간격 경로 추종 오차.
    문은 경첩 구동으로 잡힌 동적 강체 (sonata_isaac_clean.usd) -> 실행 중 각도가 바뀔 수 있음.
    각도 변화 = 재생 직후 대비 문 강체의 월드 z 축 회전 [deg]"""
    period: float = 0.25
    csv_name: str = "trace.csv"


@dataclass(frozen=True)
class ArrivalComp:
    """[확정] 도착 오차 보정: 도착 후 실제 베이스 위치·방향을 읽고, 시점마다 공구점이 계획(목표 자세 기준) 위치에 오도록
    팔 방향 오차는 팔 연장량으로, 옆 방향 오차는 손목 yaw 로 흡수 (Lula FK 로 계산, 시뮬레이션 시험 없음).
    보정 후 작업 자세의 3 cm 기준은 정적 검사(최소 5.8 cm, 도착 오차 2 cm 포함)로 확인된 것으로 보고 다시 검사하지 않음 [확정]."""
    tool_frame: str = "grasp_center_link"   # [선정] 맞출 공구점 (그리퍼 중심 = 손목 카메라가 보는 쪽 끝)
    iters: int = 6                          # [선정] 2변수 뉴턴 반복 (FK 수치 미분)
    fd_step: float = 1e-4                   # [선정] 수치 미분 간격 [m, rad]
    solve_tol: float = 0.002                # [선정] 보정 후 공구점 수평 잔차 상한 [m]. 넘으면 [FAIL]


@dataclass(frozen=True)
class ScanView:
    name: str
    arm: float           # 팔 연장 [m]
    wrist_yaw: float     # [rad] (+: 로봇 왼쪽)
    wrist_pitch: float   # [rad] (+: 아래로, -: 위로)
    lift: Optional[float] = None   # 시점 리프트 [m] (None 이면 자리 작업 리프트)


@dataclass(frozen=True)
class Inspection:
    """문별 검사
    작업 리프트 [확정]: 앞문(P1, P5) 0.70 m, 뒷문(P2, P4) 0.60 m. 자리를 떠나기 전 0.6 m 이하로 내림 (이동 규칙).
    시점 동작 순서 [확정]: 손목 수평·정면 -> 팔 연장 -> 손목 yaw -> 손목 숙임 -> 촬영. 빼낼 때 역순.
    시점 배정 [확정]: 센터 콘솔은 운전석 앞문(P1), 글러브 박스는 조수석 앞문(P5) 에서만.
    시점 값(팔·손목) [선정]: 손목 pitch <= 0.6 rad. 시점 번호 = 목록 순서 (1부터).
    스캔 목표 [선정]: 차 에셋의 실내 기준점(spot__*). 자리마다 목표가 시점 하나 이상에서 손목 카메라 화각·깊이 안이어야 함."""
    work_lift: Dict[str, float] = field(default_factory=lambda: {"P1": 0.70, "P5": 0.70, "P2": 0.60, "P4": 0.60})
    common: Tuple[ScanView, ...] = (
        ScanView("seat_near", 0.25, 0.0, 0.45),
        ScanView("seat_far", 0.45, 0.0, 0.45),
        ScanView("floor_near", 0.25, 0.0, 0.60),
        ScanView("floor_far", 0.45, 0.0, 0.60),
    )
    extra: Dict[str, Tuple[ScanView, ...]] = field(default_factory=lambda: {
        "P1": (ScanView("console", 0.45, 0.0, 0.30),),
        "P5": (ScanView("glovebox", 0.40, -0.6, 0.30),),     # 로봇 오른쪽(-yaw) = 차 앞쪽 (P5 는 차 오른쪽에서 차를 봄)
    })
    # [확정 2026-11-28] 스캔 순서 (자리마다 위 -> 아래, 시점 번호 = 목록 순서, 재개용). 손목 pitch 0.6 rad 제한은 아래(+)로만.
    #   P1 운전석: 천장 -> 대시보드 -> 페달 -> 시트 -> 매트 (센터 콘솔 박스는 문 자리에서 물리적으로 안 보여 뺌:
    #     운전석 쿠션·볼스터와 박스 벽이 시선을 막고, 박스 바닥을 보려면 카메라가 차량 y 0.3 m 까지 들어가야 하나 최대 y 0.80 m [계산])
    #   P5 조수석: 천장 -> 대시보드 -> 글러브 박스 -> 시트 -> 매트 / P2·P4 뒷좌석: 천장 -> 앞좌석 등받이 뒤 -> 시트 -> 매트
    #   시점 자세 [계산 tools/design_views.py]: 대상이 영상 안·손가락 가림 밖·깊이 0.3~4 m, PhysX 시선 안 막힘, 정적 검사 3 cm, 팔 0.05~0.45
    views: Dict[str, Tuple[ScanView, ...]] = field(default_factory=lambda: {
        "P1": (ScanView("ceiling", 0.10, -0.125, -0.40, 0.70), ScanView("dashboard", 0.05, 0.750, 0.20, 0.75),
               ScanView("pedals", 0.15, 0.750, 0.50, 0.75), ScanView("seat", 0.05, -0.125, 0.40, 0.75),
               ScanView("mat", 0.05, 0.0, 0.60, 0.60)),
        "P5": (ScanView("ceiling", 0.15, 0.250, -0.50, 0.70), ScanView("dashboard", 0.05, -0.625, 0.20, 0.75),
               ScanView("glovebox", 0.10, -0.750, 0.40, 0.75), ScanView("seat", 0.05, 0.125, 0.40, 0.70),
               ScanView("mat", 0.05, 0.0, 0.50, 0.45)),
        "P2": (ScanView("ceiling", 0.05, 0.125, -0.50, 0.60), ScanView("seatback", 0.10, 0.375, 0.10, 0.60),
               ScanView("seat", 0.05, 0.0, 0.30, 0.60), ScanView("mat", 0.05, 0.0, 0.60, 0.60)),
        "P4": (ScanView("ceiling", 0.05, 0.125, -0.50, 0.60), ScanView("seatback", 0.05, -0.250, 0.10, 0.60),
               ScanView("seat", 0.05, 0.0, 0.30, 0.60), ScanView("mat", 0.05, 0.0, 0.60, 0.60)),
    })
    # 자리 찾기 카메라 조건 대상 (차 에셋 spot__* 중 새 스캔 대상에 해당하는 것) [확정 스캔 순서에 맞춤]
    targets: Dict[str, Tuple[str, ...]] = field(default_factory=lambda: {
        "P1": ("seat_driver",),
        "P2": ("rear_left",),
        "P4": ("rear_right",),
        "P5": ("seat_passenger", "glovebox"),
    })
    camera_depth: Tuple[float, float] = (0.3, 4.0)       # [기존 팀원 문열기 프로젝트] D415 유효 깊이
    upper_check_links: Tuple[str, ...] = ("lift_link", "arm_l0_link", "arm_l1_link", "arm_l2_link", "arm_l3_link", "arm_l4_link")
    travel_wrist: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # 이동 전 손목 (yaw, pitch, roll): 앞쪽 [확정 이동 자세]
    settle_s: float = 0.5        # [선정] 촬영 전 정착 대기


# [확정 2026-11-28] 검사 자리 고정 (차량 x, y). 자리 찾기는 고르지 않고 이 자리가 조건(모든 자세 3 cm, 카메라 조건)을 만족하는지 확인만.
#   값 = 이전 자리 찾기 결과 (시점·생수·바구니가 이 자리 기준). 새 시점으로 다시 고르면 상한 8 cm 동점 때문에 8~36 cm 움직였음
FIXED_SPOTS = {"P1": (0.199, 1.550), "P2": (-0.736, 1.510), "P4": (-0.863, -1.530), "P5": (0.099, -1.410)}


@dataclass(frozen=True)
class SpotSearch:
    """[확정] 자리 찾기 (정적 계산 1회): 문마다 격자 후보 -> 모든 자세에서 링크<->차량 최소 거리 최대인 곳
    차 길이 방향: 문 개구부 앞끝~뒤끝, 차폭 방향: 기준 거리 ±10 cm, 둘 다 2 cm 간격.
    조건 3 cm (없으면 2 cm 까지, 그 자리 진입 0.1 m/s). 자세: 서 있는 자세, 모든 스캔 동작, 진입·이탈 직선."""
    step: float = 0.02
    side_span: float = 0.10
    clearance: float = 0.03
    fallback_clearance: float = 0.02
    fallback_vmax: float = 0.10
    cap: float = 0.08            # [선정] 거리 비교 상한 (이 이상은 같다고 봄)
    line_step: float = 0.05      # 진입·이탈 직선 표본 [선정 = 정적 검사 간격]
    waypoint_margin: float = 0.05    # [확정] 경유점: 문 끝 + 로봇 돌출 + 5 cm
    fixed: Dict[str, Tuple[float, float]] = field(default_factory=lambda: dict(FIXED_SPOTS))   # [확정] 고정 자리 (확인만)


@dataclass(frozen=True)
class RampLimits:
    v: float
    a: float
    lo: float
    hi: float


@dataclass(frozen=True)
class JointLimits:
    lift: RampLimits = RampLimits(0.1, 0.1, 0.0, 1.2)       # [확정] v, a / [URDF] 0~1.2 m
    arm: RampLimits = RampLimits(0.1, 0.1, 0.0, 0.52)       # [확정] v, a / [URDF] 4 x 0.13 m
    wrist_yaw: RampLimits = RampLimits(0.5, 1.0, -1.135, 4.276)   # [선정] 손목 램프 v, a / [URDF] 한계
    wrist_pitch: RampLimits = RampLimits(0.5, 1.0, -1.135, 4.276) # [선정] 손목 램프 v, a / [URDF] 한계
    gripper: RampLimits = RampLimits(0.5, 1.0, 0.0, 0.5)          # [선정 = 손목 램프 v, a] / [URDF] 손가락 0~0.5 rad


@dataclass(frozen=True)
class RobotAsset:
    """[확정] 로봇 에셋: stretch4_urdf_v6_omni (질량 보정 + 옴니휠 롤러 48개 + 확정 게인이 USD 에 들어 있음)
    URDF import 하지 않고 USD 를 참조로 넣음. 게인은 USD 값을 쓰고 시작할 때 omni_gains.py 와 비교만 함."""
    root_dir: str = pkg("assets", "robot", "stretch4") + os.sep
    usd: str = "usd/stretch4_sg4_omni.usd"
    urdf: str = "urdf/stretch4_sg4_omni.urdf"            # Lula 용 (링크·관절 이름은 원본과 같음)
    gains_module_dir: str = "scripts"                    # omni_gains.py (게인 유일한 기준)
    prim_path: str = "/World/stretch"
    articulation_root: str = "/World/stretch/base_footprint"
    total_mass: float = 58.58                            # [확정] 시작할 때 확인
    below_lift_mass: float = 4.90                        # [확정] 리프트 아래 링크 질량 합
    mass_tol: float = 0.1

    def path(self, rel):
        return self.root_dir + rel


@dataclass(frozen=True)
class OmniDrive:
    """[확정] 내장 HolonomicController 설정 (v6 scripts/test_omni_drive.py 그대로)
    wheel_radius 0.1, mecanum_angles -90 (+90 이면 앞뒤가 뒤집힘), wheel_axis [0,0,1], up_axis [0,0,1],
    linear_gain 1.5, angular_gain -0.0908, max_linear_speed 1.0 (비우면 기본 1e20 으로 계산이 무너짐), max_angular_speed 1.5,
    max_wheel_speed 15. 바퀴 위치·방향은 URDF 바퀴 관절 원점 (base_link 기준, xyz / rpy).
    실제 이동량은 명령의 약 92~98% -> 도착 위치는 피드백으로 보정 (PathConfig)."""
    wheel_radius: float = 0.1
    mecanum_angle: float = -90.0
    wheel_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    up_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    linear_gain: float = 1.5
    angular_gain: float = -0.0908
    max_linear_speed: float = 1.0
    max_angular_speed: float = 1.5
    max_wheel_speed: float = 15.0
    wheels: Tuple[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]], ...] = (
        ("wheel_0_joint", (0.150688, 0.087, 0.072), (-math.pi / 2, 0.0, 2.094395)),
        ("wheel_1_joint", (-0.150688, 0.087, 0.072), (-math.pi / 2, 0.0, -2.094395)),
        ("wheel_2_joint", (0.0, -0.174, 0.072), (-math.pi / 2, 0.0, 0.0)),
    )


@dataclass(frozen=True)
class WheelBrake:
    """[확정 2026-11-29] 정지 중 바퀴 브레이크: 정지 판정을 받으면 바퀴 3개를 속도 구동 -> 위치 유지 (목표 = 그 순간 바퀴 각도).
    다시 이동할 때 속도 구동(강성 0, 감쇠 20)으로 되돌린 뒤 HolonomicController 명령.
    이유: 정지 중 바퀴 명령 0 인데 바퀴가 0.3~0.47 rad/s 돌며 방향이 최대 2.4° 바뀜 (base_drift 기록), 단독 시험에서 0.0125 rad/s 회전으로 관절 진입 실패"""
    kp: float = 600.0              # [확정] [N·m/rad] 0.05 rad 밀리면 30 N·m
    kd: float = 20.0               # [확정]
    max_effort: float = 30.0       # [확정] 기존 바퀴 최대 토크 그대로 [N·m]
    drive_kp: float = 0.0          # [확정] 이동 중 속도 구동
    drive_kd: float = 20.0         # [확정]
    hold_yaw_fail_deg: float = 0.2 # [확정] 브레이크 건 뒤 방향 변화가 이 값을 넘으면 [FAIL] '정지 유지 실패'


@dataclass(frozen=True)
class FingerMaterial:
    """[확정] 손가락 마찰 정지 1.2 / 운동 1.0. v6 USD 에 손가락 재질이 없어 재생 전 손가락 링크에 물리 재질만 묶음 (게인 아님)"""
    static_friction: float = 1.2
    dynamic_friction: float = 1.0
    combine: str = "max"           # [확정 2026-11-29] 마찰 결합 방식 (기본 average 면 생수 0.8 과 평균 -> 1.0)


@dataclass(frozen=True)
class LiftSettle:
    """[확정] 리프트를 움직인 뒤 목표 오차 5 mm 이하가 될 때까지 기다리고 팔을 움직임
    (0 -> 0.6 m 에서 1.5 s 시점 1.1 cm 남음, URDF 속도 제한 0.5 m/s)"""
    tol: float = 0.005
    timeout: float = 5.0


@dataclass(frozen=True)
class Guard:
    """[확정] 접촉 정지: 항상 켠다. 차량과의 접촉이 18 N 을 넘으면 정지 (이동 중이면 감속 1.0 m/s² 이하).
    잡고 있는 물건과 손가락 사이 접촉은 제외."""
    contact_force_n: float = 18.0  # [계산 C] 팔 끝 외력 한계 최소 36 N / 안전율 2
    track_err_m: float = 0.02      # [확정] 관절마다의 추종 오차
    payload_max_kg: float = 2.5    # [공식][확정] 짐 상한
    wrist_payload_kg: float = 1.5  # [확정] 손목 5 N·m 로 들 수 있는 물품 상한
    vehicle_prefixes: Tuple[str, ...] = ("/World/Vehicles", "/World/BasketRobots")   # 판정 대상: 차량 (+ 4단계 바구니 로봇 [선정, 안전 쪽])
    ground_prefixes: Tuple[str, ...] = ("/World/CollisionGround", "/World/Road", "/World/defaultGroundPlane")
    # 바닥과 닿는 것은 롤러(wheel_N_roller_*). 접촉 판정은 차량 상대만 보므로 바닥 접촉은 들어오지 않음


@dataclass(frozen=True)
class Physics:
    """맵의 물리 장면(/World/PhysicsScene)을 그대로 씀. PhysxSceneAPI 가 없어 기본 주기를 씀 [PhysX 기본 60 Hz]"""
    hz: float = 60.0


@dataclass(frozen=True)
class Ground:
    """[확정] 바닥: 평평한 아스팔트 (경사 없음)"""
    static_friction: float = 0.8
    dynamic_friction: float = 0.7
    # [확정 2026-11-29] 4단계: 실행 중 스테이지에서만 /World/Road/Asphalt 충돌 끔 (보조 평면 CollisionGround 하나만, 배수로·연석은 남김).
    #   측정 tools/survey_ground.py: Asphalt 큐브 윗면 z 0.000, CollisionGround 평면 z 0.000 -> 로봇 이동 영역 전체에서 같은 높이로 겹침.
    #   180° 회전 중 롤러 하나가 두 바닥에 동시에 닿아 300~465 N, 기울기 2~4° (2026-11-29 기록)
    #   평면을 끄는 쪽은 실패: 바구니 로봇이 가라앉음 (테두리 0.844~0.910, P1 9.1 cm 밀림, 2026-11-29)
    asphalt_path: str = "/World/Road/Asphalt"
    asphalt_collision_step4: bool = False
    # [확정 2026-11-29] 배수로 충돌도 끔 (윗면 z -0.001, 평면과 1 mm 차 -> P5 놓기 회전 지점 x 4.83 이 Drain_1 위, 롤러 접촉력 5만~25만 N 튐). 연석은 남김
    off_step4: Tuple[str, ...] = ("/World/Road/Drain_0", "/World/Road/Drain_1")
    coplanar_tol: float = 0.005    # [선정] 바닥 검사: 윗면이 평면에서 이 안이면 이중 바닥으로 보고 끔 (배수로 1 mm 포함, 연석 0.135 m 제외)
    drop_fail: float = 0.01        # [확정] 사전 확인: 바구니 로봇·문짝 강체가 재생 전 대비 이만큼 넘게 내려가면 [FAIL]


@dataclass(frozen=True)
class Names:
    lift: str = "lift_joint"
    arm: Tuple[str, ...] = ("arm_l1_joint", "arm_l2_joint", "arm_l3_joint", "arm_l4_joint")
    wrist_yaw: str = "wrist_yaw_joint"
    wrist_pitch: str = "wrist_pitch_joint"
    fingers: Tuple[str, ...] = ("gripper_finger_left_joint", "gripper_finger_right_joint")
    finger_links: Tuple[str, ...] = ("gripper_finger_left_link", "gripper_finger_right_link",
                                     "gripper_fingertip_left_link", "gripper_fingertip_right_link",
                                    "aruco_fingertip_left_link", "aruco_fingertip_right_link")   # [2026-11-29] aruco 손끝 링크도 충돌체가 있어 생수에 닿음 (접촉력 합에 포함)
    grasp_frame: str = "grasp_center_link"
    base_link: str = "base_link"
    head_camera_frame: str = "camera_center_optical_link"
    wrist_camera_frames: Tuple[str, ...] = ("gripper_stereo_camera_color_optical_frame", "gripper_camera_link")


@dataclass(frozen=True)
class Cameras:
    """[기존 팀원 문열기 프로젝트] RGB-D 화각 (YOLO 학습 시점과 같게)"""
    width: int = 640
    height: int = 360
    hfov_deg: float = 69.4         # D415 컬러 수평 화각
    h_aperture_mm: float = 20.955  # USD 기본
    clip: Tuple[float, float] = (0.05, 50.0)

    @property
    def focal_mm(self):
        return (self.h_aperture_mm / 2) / math.tan(math.radians(self.hfov_deg / 2))


@dataclass(frozen=True)
class Scene:
    """[기존 팀원 문열기 프로젝트 setup_stretch.py / setup_auto.py] 장면 구성 (값 그대로 옮김)"""
    data_dir: str = pkg("assets", "scene") + os.sep
    map_file: str = "korean_checkpoint(1).usda"          # 서브레이어로만 얹음 (파일 수정 안 함)
    car_file: str = "sonata_isaac_clean.usd"             # 경첩 문, 손잡이 분리 버전
    items_dir: str = "items/"
    car_path: str = "/World/Vehicles/Sonata"
    car_pos: Tuple[float, float, float] = (2.2, -7.9, 0.0)
    car_yaw_deg: float = 180.0
    doors_open_deg: Dict[str, float] = field(default_factory=lambda: {
        "door_fr": -70.0, "door_rr": -70.0, "door_fl": 70.0, "door_rl": 70.0})
    # 물품: 이름 -> (파일, x, y, z, yaw)  setup_stretch ITEMS + setup_auto EXTRA_ITEMS
    # [확정 2026-11-28] 생수 4개는 각 문의 좌석 앞 바닥(z 0.30) 폭 가운데로 옮김 (좌석 위는 팔 도달 0.987 m 밖 - 기록만).
    #   [계산 tools/survey_step4c.py] 바닥 폭(차량 y): P1 0.64~0.79, P2 0.58~0.79, P4 -0.59~-0.79, P5 -0.64~-0.80.
    #   차량 x = 자리 x + 그리퍼 중심 옆 오프셋(로봇 오른쪽 8.74 cm) 줄. 차량 (x, y) -> 월드 (2.2 - y, -7.9 + x). z = 바닥 0.30 + 0.015 [기존 여유]
    items: Dict[str, Tuple[str, float, float, float, float]] = field(default_factory=lambda: {
        # [확정 2026-11-29] 손목 정면(|yaw| <= 0.05)으로 팔을 뻗으면 바로 잡히는 곳 (tools/grasp_region.py 1 cm 격자, output/grasp_region.log).
        #   가능한 띠(P1 x 0.099~0.119, P5 x 0.179~0.199, y 0.68~0.75) 모두 집기 접근 3 cm 이상 -> 띠 가운데(손목 yaw 약 0)를 고름 (도착·추정 오차 여유)
        #   차량 (x, y) -> 월드 (2.2 - y, -7.9 + x), 받침면 z 0.300 + 낙하 여유 0.015
        "WaterBottle": ("water_bottle.usda", 2.2 - 0.71, -7.9 + 0.109, 0.300 + 0.015, 0.0),       # P1 바닥 (0.109, 0.71)
        "TissueRoll": ("tissue_roll.usda", 1.80, -7.98, 0.581 + 0.015, 0.0),
        # [확정 2026-11-29 3차] 이번에는 P1 에만 생수를 둠 (P1 완성 뒤 넓힘). P5 바닥 (0.189, -0.71) 은 기록만
        # P2, P4: 집기 불가 -> 생수 뺌 (GRASP_INFEASIBLE)
    })
    item_spot: Dict[str, str] = field(default_factory=lambda: {"WaterBottle": "P1"})   # 시험 생수 -> 자리
    # 로봇 에셋·경로는 RobotAsset (v6 omni)
    robot_start: Tuple[float, float, float] = (-0.40, -9.60, 90.0)   # [기존 AUTO_START] x, y, yaw(deg)
    ground_path: str = "/World/CollisionGround"          # [기존] 보이지 않는 지면 충돌 평면 z=0
    output_dir: str = _pkg_or_abs(PATHS.get("output_dir"), "output")


BASE = BaseLimits()
TRAVEL = TravelPose()
STATIC = StaticCheck()
DOOR_ZONE = DoorZone()
PATH = PathConfig()
ARRIVAL = ArrivalComp()
RUN_TRACE = RunTraceConfig()
TRACK_GUARD = TrackGuard()
HAZARD_DETECT = HazardDetect()
GT_DETECT = GroundTruthDetect()
DETECT_QUALITY = DetectQuality()
VIEW_MARGIN = ViewMargin()
BASKETS = BasketRobots()
GRASP = Grasp()
WHEEL_BRAKE = WheelBrake()

# [확정 2026-11-29] 집기 가능 영역 계산 결과 집기 불가인 문 (생수를 놓지 않음, 끝의 처리 개수는 놓인 생수 수에 맞춤)
GRASP_INFEASIBLE = {
    "P2": "손목 정면 수평 접근으로 집을 위치 없음 (받침면·도달·손목 yaw 조건을 통과한 곳은 모두 집기 접근 3 cm 미만, 뒷문 문턱 차체). 위에서 내려 잡기는 나중 과제",
    "P4": "손목 정면 수평 접근으로 집을 위치 없음 (받침면·도달·손목 yaw 조건을 통과한 곳은 모두 집기 접근 3 cm 미만, 뒷문 문턱 차체). 위에서 내려 잡기는 나중 과제",
}


def finger_tip_sep(theta, g=GRASP):
    """손가락 각도 -> 좌우 손끝 링크 원점 간격 [m] (URDF 평면 기하, 좌우 대칭)"""
    return 2.0 * (g.finger_pivot_y + g.finger_tip_xy[0] * math.sin(theta) + g.finger_tip_xy[1] * math.cos(theta))


def finger_gap(theta, ref_diameter, g=GRASP):
    """손가락 각도 -> 빈 간격 [m]. 패드 안쪽 두께 = contact_angle_ref 에서의 손끝 원점 간격 - 기준 물품(contact_item_ref) 지름"""
    return finger_tip_sep(theta, g) - (finger_tip_sep(g.contact_angle_ref, g) - ref_diameter)


def finger_open_for(diameter, ref_diameter, g=GRASP):
    """빈 간격 = 지름 + 양쪽 여유 가 되는 손가락 각도 (이분법, 관절 범위 0 ~ finger_open).
    diameter: 잡을 물품 충돌체 최대 지름, ref_diameter: 기준 물품 충돌체 최대 지름 (둘 다 장면에서 읽음)"""
    want = diameter + 2 * g.open_side_margin
    lo, hi = 0.0, g.finger_open
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if finger_gap(mid, ref_diameter, g) < want else (lo, mid)
    return (lo + hi) / 2
INSPECTION = Inspection()
SPOT_SEARCH = SpotSearch()
JOINTS = JointLimits()
ASSET = RobotAsset()
OMNI = OmniDrive()
LIFT_SETTLE = LiftSettle()
FINGER = FingerMaterial()
GUARD = Guard()
GROUND = Ground()
PHYSICS = Physics()
NAMES = Names()
CAMERAS = Cameras()
SCENE = Scene()
GRIPPER_OPEN_RAD = 0.5             # [URDF] 손가락 관절 상한 (약 188 mm 벌어짐)
