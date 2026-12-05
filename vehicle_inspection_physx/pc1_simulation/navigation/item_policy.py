"""검문 물품 판정 (위험/안전)과 회수 정책. omni 없음.

클래스는 팀 YOLO(grasp_seg_960) 이름. 판정 기준은 pc2_control/web/backend/inspection_rf/risk.py 와 같다.
시나리오 1 목표: 정상(안전) 물품은 집지 않고 위험물만 회수, 다 회수하면 두 로봇 복귀.
"""
CLASSES = {  # 클래스: (판정, 한국어, 잡는 방식)
    "sunfuel": ("danger", "썬연료", "side"),         # 세운 원통 캔 -> 옆에서 감싸 잡기
    "dagger": ("danger", "도검류", "top"),           # [수정 2026-12-02 사용자] 단검 제외: YOLO 라벨·위험 판정만 남김. 잡기 방식 top 은 지원 안 함 -> 검출되면 보고 후 건너뜀
    "water_bottle": ("safe", "생수", "side"),
    "tissue_roll": ("safe", "티슈", "side"),
}
GRASP_SUPPORTED = ("side",)   # [수정 2026-12-02 사용자] 단검 제외: 위에서 잡기(reach_top.py) 제거  [이전] ("side", "top")
# [복사본] 클래스 치수: 지름(충돌체) [m], 잡는 높이 = 바닥에서 무게중심 [m]. 추정 지름 대신 씀 (item_geometry 는 지름을 1~2 cm 작게 냄)
DIMS = {"sunfuel": (0.0644, 0.078)}    # [에셋 실측] SunFuel(1).usdz CollisionBody r 32.2 mm, 무게중심 0.078 m


def dims(cls):
    return DIMS.get(cls)                          # 지금 구현된 잡기 방식
DIAMETER_M = {  # [팀 d8e22ff 되살림] 물품 사양 지름 (m): 손목 깊이로 잰 지름은 마스크 가장자리 깎기 때문에 2 cm 정도 작게 나옴 -> 큰 쪽을 씀
    "sunfuel": 0.066, "water_bottle": 0.066, "tissue_roll": 0.10,
}


def radius(cls, measured):
    """잡기에 쓸 반지름 = max(측정값, 사양 지름/2)."""
    d = DIAMETER_M.get(cls)
    return float(max(measured, d / 2)) if d else float(measured)


def level(cls):
    return CLASSES.get(cls, ("unknown", cls, None))[0]


def label_ko(cls):
    return CLASSES.get(cls, (None, cls, None))[1]


def grasp_mode(cls):
    return CLASSES.get(cls, (None, None, None))[2]


def is_target(cls, policy="danger_only"):
    """회수 대상인가. policy: danger_only (시나리오 1) | all"""
    if policy == "all":
        return cls in CLASSES
    return level(cls) == "danger"


def can_grasp(cls):
    return grasp_mode(cls) in GRASP_SUPPORTED


def split(items, policy="danger_only"):
    """인식된 물품 [{cls, ...}] -> (회수 대상, 보고만 할 것)"""
    tgt = [i for i in items if is_target(i.get("cls"), policy)]
    rest = [i for i in items if not is_target(i.get("cls"), policy)]
    return tgt, rest
