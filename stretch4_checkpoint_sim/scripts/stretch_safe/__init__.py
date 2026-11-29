"""Stretch 4 넘어짐 방지 동작 패키지

config     : 모든 상수와 근거
errors     : 안전 정지 예외
profile    : 사다리꼴 프로파일·감속기
robot      : 관절·자세·바퀴 속도 읽기/쓰기 (joint_indices 지정)
contact    : 링크별 접촉력 감시
joints     : 팔·리프트·손목 램프 + 접촉 정지 (규칙 3·5·6)
wheels     : 옴니휠 HolonomicController (몸체 속도 -> 바퀴 3개)
base       : 베이스 옴니휠 구동·급정지 (규칙 1·2, 추가 규칙 2)
stretch    : 위를 묶은 SafeStretch (move_base, prepare_work, ramp_to)
scene      : 검증용 장면 (바닥 + 문 열린 차량 + 로봇)
geometry   : 정적 충돌 검사 (링크 OBB + Lula FK + PhysX overlap)
"""
from .stretch import SafeStretch
