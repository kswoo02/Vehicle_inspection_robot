# Stretch 4 옴니휠 USD 관절 게인 (build_omni_usd.py 와 demo_record.py 가 함께 씀)
# 이름 -> (강성, 감쇠, 최대 힘, armature)   직선 N/m, N·s/m, N / 회전 N·m/rad, N·m·s/rad, N·m
#
# 넘어짐 한계(URDF 질량 기준)에서 나온 최대 힘 상한 - 이 값을 넘기지 않는다
#   팔 각 단 <= 30 N  (짐 들고 당길 때 한계 44 N)
#   리프트   <= 100 N (막혔을 때 추가로 누르는 힘이 한계 36 N 을 넘지 않게)
#   손목 3축 <= 5 N·m (손끝까지 0.29 m, 누르는 힘 약 17 N)
CAPS = {"lift": 100.0, "arm": 30.0, "wrist": 5.0}

GAINS = {
    "lift_joint":                 (48100.0, 1200.0, 90.0, 0.0),
    "arm_l1_joint":               (4000.0,  600.0,  20.0, 0.0),   # 감쇠 260 이면 오버슈트 22.6% (20~30 N 모두 같음) -> 600 에서 0%
    "arm_l2_joint":               (4000.0,  600.0,  20.0, 0.0),
    "arm_l3_joint":               (4000.0,  600.0,  20.0, 0.0),
    "arm_l4_joint":               (4000.0,  600.0,  20.0, 0.0),
    "wrist_yaw_joint":            (100.0,   8.0,    5.0,  0.01),
    "wrist_pitch_joint":          (115.0,   7.0,    5.0,  0.01),
    "wrist_roll_joint":           (100.0,   1.5,    5.0,  0.01),
    "gripper_finger_left_joint":  (500.0,   10.0,   5.0,  0.005),
    "gripper_finger_right_joint": (500.0,   10.0,   5.0,  0.005),
}
# 최대 속도 덮어쓰기 [rad/s 또는 m/s]
VMAX = {"wrist_pitch_joint": 3.0}
# 바퀴: 속도 구동(강성 0)
WHEEL_KD, WHEEL_TMAX = 20.0, 30.0
