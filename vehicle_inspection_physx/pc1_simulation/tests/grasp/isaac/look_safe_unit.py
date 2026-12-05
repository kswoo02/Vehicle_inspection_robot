# [함수 단위 시험 2026-12-05] look_pose_safe: 로봇을 반대편 뒷문 둘러보기 자리(창유리 접촉이 났던 자세의 베이스)로 옮긴 상태를 만들고,
#   원본 함수만 불러 판정 확인 (팔·리프트는 움직이지 않음). 기대: 팔 0.3·45° 거절, 더 짧은 팔(0.2 또는 0.1)로 줄임.
import builtins, math, numpy as np
g = builtins.AUTO_NS
from isaacsim.core.prims import SingleArticulation
b0 = g["base_pose2d"]()
res = {}
# 지금 베이스 자리에서 (판정만)
res["here"] = (np.round(b0, 3).tolist(), g["look_pose_safe"](1.10, 0.30, math.radians(45.0)))
# 접촉 자리 기준 판정: base_pose2d 를 잠깐 바꿔 원본 함수를 그대로 부름 (시험 대역)
_bp = g["base_pose2d"]
g["base_pose2d"] = lambda: np.array([4.063, -8.655, 3.136])
try:
    res["contact_spot"] = g["look_pose_safe"](1.10, 0.30, math.radians(45.0))
finally:
    g["base_pose2d"] = _bp
for k, v in res.items(): print("@@", k, str(v)[:600])
