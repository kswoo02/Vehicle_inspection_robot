"""규칙 위반·안전 정지를 나타내는 예외"""


class SafetyError(RuntimeError):
    """넘어짐 방지 규칙을 지킬 수 없어 동작을 멈춘 경우의 공통 부모"""


class TravelPoseError(SafetyError):
    """규칙 3: 이동 자세(팔 0, 리프트 ≤ 0.3 m, 손목 수납)를 만들지 못해 베이스를 움직일 수 없음"""


class MotionInterlockError(SafetyError):
    """규칙 3: 베이스가 움직이는 중 팔·리프트·손목 동작 요청, 또는 그 반대"""


class PayloadError(SafetyError):
    """규칙 7: 짐 2.5 kg 초과"""
