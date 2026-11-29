"""옴니휠 베이스 구동 [확정 OmniDrive]: 내장 HolonomicController 로 몸체 속도 -> 바퀴 3개 속도

BaseDriver 가 만든 월드 기준 명령 (vx, vy, wz) 를 몸체 기준으로 바꿔 넣음.
가속·회전 가속·최고 속도 제한은 BaseDriver 의 명령 쪽에 이미 적용됨. 롤러에는 아무 명령도 주지 않음.
"""
import math
import numpy as np

from .config import OMNI


def _quat_wxyz(rpy):
    from scipy.spatial.transform import Rotation as R
    q = R.from_euler("xyz", rpy).as_quat()            # x y z w
    return [q[3], q[0], q[1], q[2]]


class OmniBase:
    def __init__(self, robot, cfg=OMNI):
        self.robot, self.cfg = robot, cfg
        self.wheels = [w[0] for w in cfg.wheels]
        self.ctrl = None

    def initialize(self):
        from isaacsim.robot.wheeled_robots.controllers.holonomic_controller import HolonomicController
        c = self.cfg
        n = len(c.wheels)
        self.ctrl = HolonomicController(
            name="stretch_omni", wheel_radius=np.full(n, c.wheel_radius),
            wheel_positions=np.array([w[1] for w in c.wheels]),
            wheel_orientations=np.array([_quat_wxyz(w[2]) for w in c.wheels]),
            mecanum_angles=np.full(n, c.mecanum_angle),
            wheel_axis=np.array(c.wheel_axis), up_axis=np.array(c.up_axis),
            max_linear_speed=c.max_linear_speed, max_angular_speed=c.max_angular_speed,
            max_wheel_speed=c.max_wheel_speed, linear_gain=c.linear_gain, angular_gain=c.angular_gain)

    def command_world(self, vxy, wz):
        """월드 기준 선속도 (vx, vy) 와 yaw 각속도 -> 바퀴 속도"""
        yaw = self.robot.yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        vb = (c * vxy[0] + s * vxy[1], -s * vxy[0] + c * vxy[1])
        if abs(vb[0]) < 1e-9 and abs(vb[1]) < 1e-9 and abs(wz) < 1e-9:
            wheel_v = np.zeros(len(self.wheels))           # 정지 유지: 바퀴 속도 0 (속도 구동 감쇠가 버팀)
        else:
            wheel_v = np.asarray(self.ctrl.forward(np.array([vb[0], vb[1], wz], float)).joint_velocities, float)
        self.robot.wheel_velocities(self.wheels, wheel_v)
        self.last_cmd = wheel_v                        # 원인 기록용
        return wheel_v
