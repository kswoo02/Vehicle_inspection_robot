# [통합 시험 2026-12-05 사용자 "우리 통합 테스트 가능할까?"] 양쪽 8곳, 원본 미션 흐름 (시작 스캔 -> A 문 접근 -> go_other_side -> B 문 접근).
#   코드: 미끄러짐 속도 판정 + LINE_AWAY_PRM + 시트 평평 (시험 장면). 물리 120 Hz + 캔 64/8 (시험 전용). 바구니 넣기 없음 (1 m 후진까지).
import builtins
builtins.SG_DOORS = [
    dict(name="front", stand=(-0.55, -7.80, 0.0), cases=[('seat', 1.204, -7.918, 'U')]),
    dict(name="rear", stand=(-0.55, -8.65, 0.0), cases=[('seat', 1.084, -8.662, 'U'), ('seat', 1.111, -8.648, 'U'), ('seat', 1.144, -8.798, 'U')]),
    dict(name="front", side="B", stand=(3.75, -7.80, 3.14159), cases=[('seat', 1.996, -7.918, 'U')]),
    dict(name="rear", side="B", stand=(3.75, -8.65, 3.14159), cases=[('seat', 2.116, -8.662, 'U'), ('seat', 2.089, -8.648, 'U'), ('seat', 2.056, -8.798, 'U')]),
]
builtins.SG_TAG = "integ8_20261205"; builtins.SG_DIAG = False; builtins.SG_MISSION_APPROACH = True; builtins.SG_START = (-2.0, -8.2, 0.0)
print("@@ integ8", sum(len(d["cases"]) for d in builtins.SG_DOORS))
