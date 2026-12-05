# [지표 2026-12-05 사용자 "A 앞, 뒤 B 뒤에 하나씩만 압수물품 올려놓고 잡는 걸로 성능지표 뽑자"] 통합 검증 환경 자리 (미션 장면 차 x 2.2 -> 시험 장면 1.6, -0.6 m)
#   앞: 썬연료 (1.80,-7.75) -> (1.20,-7.75) / A 뒤: 물병 자리 (1.85,-8.70) -> (1.25,-8.70) / B 뒤: 썬연료_2 (2.60,-8.70) -> (2.00,-8.70). 각 1회.
#   코드: 원본 grasp_item (시험은 기록만), 미끄러짐 속도 판정, 보기 자세 충돌 판정, 시트 평평. 물리 120 Hz + 캔 64/8 (시험 전용). 1 m 후진 + Lynx 부르기 직전까지.
import builtins
builtins.SG_DOORS = [
    dict(name="front", stand=(-0.55, -7.80, 0.0), cases=[('seat', 1.20, -7.75, 'U')]),
    dict(name="rear", stand=(-0.55, -8.65, 0.0), cases=[('seat', 1.25, -8.70, 'U')]),
    dict(name="rear", side="B", stand=(3.75, -8.65, 3.14159), cases=[('seat', 2.00, -8.70, 'U')]),
]
builtins.HC_MODE = "full"   # 바구니 넣기까지
builtins.SG_TAG = "metric3_20261205"; builtins.SG_DIAG = False; builtins.SG_MISSION_APPROACH = True; builtins.SG_START = (-2.0, -8.2, 0.0)
print("@@ metric3", [(d.get("side", "A"), d["name"], d["cases"][0][1:3]) for d in builtins.SG_DOORS])
