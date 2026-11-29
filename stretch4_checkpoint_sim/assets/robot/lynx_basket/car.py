
import carb
import omni.usd
import math

from pxr import Usd, UsdPhysics, UsdGeom, Gf
from omni.kit.scripting import BehaviorScript


class CarPatrol(BehaviorScript):
    # ==========================================
    # 1. 초기 변수 설정
    # ==========================================
    def on_init(self):
        carb.log_warn("PATROL INIT SUCCESS")

        # 로봇 및 차량 경로
        self.robot_path = "/World/lynx/base_link"
        self.car_path = "/World/sonata_trunk_doors"

        # 차량 외곽에서 로봇 중심까지의 거리(m)
        self.offset = 1.0

        # 최대 바퀴 회전 속도(degree/s)
        self.speed = 360.0
        self.turn_speed = 180.0

        # 최소 회전 속도
        self.min_turn_speed = 20.0

        # 비례 제어 계수
        self.linear_kp = 500.0
        self.angular_kp = 3.0
        self.steering_kp = 2.5

        # 목표 지점 도착 허용 오차(m)
        self.position_tolerance = 0.08

        # 회전 시작 및 종료 기준(degree)
        self.turn_start_angle = 25.0
        self.turn_end_angle = 5.0

        # 로봇 전방 및 회전 방향 보정
        self.heading_offset = 0.0
        self.turn_sign = 1.0

        # 바퀴 가속도 제한(degree/s^2)
        self.acceleration = 600.0

        # 현재 좌우 바퀴 명령 속도
        self.left_speed = 0.0
        self.right_speed = 0.0

        # 로봇 주행 상태
        self.finished = True
        self.turning = True

        # 바퀴 구동 객체 저장
        self.drives = {}

        # 순찰 경유 지점 저장
        self.waypoints = []
        self.waypoint_index = 0

        # 콘솔 출력 설정
        self.log_interval = 0.5
        self.elapsed_time = 0.0

        # 목표 지점별 최대 이동 시간(초)
        self.timeout = 60.0
        self.segment_time = 0.0

    # ==========================================
    # 2. Play 버튼을 누르면 실행
    # ==========================================
    def on_play(self):
        self.finished = True

        # 이전 실행 정보 초기화
        carb.log_warn("SCRIPT STARTED")
        self.finished = True
        self.turning = True
        self.waypoint_index = 0
        self.elapsed_time = 0.0
        self.segment_time = 0.0
        self.drives = {}
        self.waypoints = []

        # 현재 USD 장면 가져오기
        self.usd_stage = omni.usd.get_context().get_stage()

        # 로봇 객체 가져오기
        self.robot = self.usd_stage.GetPrimAtPath(
            self.robot_path
        )

        # 세단 객체 가져오기
        self.car = self.usd_stage.GetPrimAtPath(
            self.car_path
        )

        # 로봇이 존재하는지 확인
        if not self.robot.IsValid():
            carb.log_warn("Robot not found")
            return

        # 세단이 존재하는지 확인
        if not self.car.IsValid():
            carb.log_warn("Car not found")
            return

        # USD 거리 단위를 미터로 변환하는 값
        self.meters_per_unit = (
            UsdGeom.GetStageMetersPerUnit(
                self.usd_stage
            )
        )

        # 제어할 네 바퀴의 관절 이름
        wheel_names = [
            "fl_wheel_joint",
            "fr_wheel_joint",
            "rl_wheel_joint",
            "rr_wheel_joint"
        ]

        # 바퀴 관절의 DriveAPI 연결
        for name in wheel_names:

            path = "/World/lynx/joints/" + name

            prim = self.usd_stage.GetPrimAtPath(path)

            if not prim.IsValid():
                carb.log_warn(f"Joint not found: {name}")
                return

            drive = UsdPhysics.DriveAPI.Get(
                prim, "angular"
            )

            if drive:
                self.drives[name] = drive

        # 네 바퀴가 모두 연결되었는지 확인
        if len(self.drives) != 4:
            carb.log_warn("Wheel connection failed")
            return

        # 로봇을 정지 상태로 초기화
        self.stop_robot()

        # 세단을 기준으로 순찰 경로 생성
        if not self.create_waypoints():
            return

        # 순찰 시작
        self.finished = False

        carb.log_warn("Car patrol started")

    # ==========================================
    # 3. 세단의 외곽 크기 측정 및 경로 생성
    # ==========================================
    def create_waypoints(self):

        # Bounding Box 계산 객체 생성
        # Bounding Box: 물체 전체를 감싸는 범위
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [
                UsdGeom.Tokens.default_,
                UsdGeom.Tokens.render,
                UsdGeom.Tokens.proxy
            ]
        )

        # 차량의 월드 좌표 기준 외곽 범위 계산
        bbox = cache.ComputeWorldBound(self.car)
        bounds = bbox.ComputeAlignedRange()

        # 차량 크기를 가져오지 못한 경우 종료
        if bounds.IsEmpty():
            carb.log_warn("Car bounding box is empty")
            return False

        # 차량 외곽의 최소 및 최대 좌표
        min_point = bounds.GetMin()
        max_point = bounds.GetMax()

        # 차량 중심 좌표 계산
        center_x = (min_point[0] + max_point[0]) / 2.0
        center_y = (min_point[1] + max_point[1]) / 2.0

        # 차량의 실제 크기를 미터 단위로 계산
        size_x = (
            max_point[0] - min_point[0]
        ) * self.meters_per_unit

        size_y = (
            max_point[1] - min_point[1]
        ) * self.meters_per_unit

        # 비정상적인 차량 크기 검사
        if size_x <= 0.0 or size_y <= 0.0:
            carb.log_warn("Invalid car size")
            return False

        # 오프셋을 USD 장면 단위로 변환
        offset = self.offset / self.meters_per_unit

        # 차량의 외곽에 오프셋 추가
        x_min = min_point[0] - offset
        x_max = max_point[0] + offset

        y_min = min_point[1] - offset
        y_max = max_point[1] + offset

        # 차량 주변의 8개 경유 지점 생성
        points = [
            (x_min, center_y),
            (x_min, y_max),
            (center_x, y_max),
            (x_max, y_max),
            (x_max, center_y),
            (x_max, y_min),
            (center_x, y_min),
            (x_min, y_min)
        ]

        # 로봇의 현재 위치 확인
        position, yaw = self.get_pose()

        # 현재 위치에서 가장 가까운 경유 지점 탐색
        nearest = min(
            range(len(points)),
            key=lambda i: math.hypot(
                points[i][0] - position[0],
                points[i][1] - position[1]
            )
        )

        # 가까운 지점부터 순찰하도록 순서 변경
        self.waypoints = (
            points[nearest:] + points[:nearest]
        )

        # 한 바퀴 돌고 출발 경유 지점으로 복귀
        self.waypoints.append(self.waypoints[0])

        # 차량 및 순찰 경로 정보 출력
        carb.log_warn("==========================")

        carb.log_warn(f"Car: {self.car.GetPath()}")

        carb.log_warn(
            f"Car size: X={size_x:.2f} m | "
            f"Y={size_y:.2f} m"
        )

        carb.log_warn(
            f"Car center: "
            f"X={center_x * self.meters_per_unit:.2f} m | "
            f"Y={center_y * self.meters_per_unit:.2f} m"
        )

        carb.log_warn(
            f"Offset: {self.offset:.2f} m"
        )

        carb.log_warn(
            f"Patrol size: "
            f"X={size_x + self.offset * 2:.2f} m | "
            f"Y={size_y + self.offset * 2:.2f} m"
        )

        # 생성한 경유 지점 좌표 출력
        for i, point in enumerate(self.waypoints):

            carb.log_warn(
                f"WP{i + 1}: "
                f"X={point[0] * self.meters_per_unit:.2f} m | "
                f"Y={point[1] * self.meters_per_unit:.2f} m"
            )

        carb.log_warn("==========================")

        return True

    # ==========================================
    # 4. 로봇의 위치 및 방향 측정
    # ==========================================
    def get_pose(self):

        # 현재 좌표 변환 정보 계산
        transform = UsdGeom.XformCache()

        matrix = transform.GetLocalToWorldTransform(
            self.robot
        )

        # 로봇의 현재 위치(x, y, z)
        position = matrix.ExtractTranslation()

        # 로봇의 로컬 X축을 월드 방향으로 변환
        forward = matrix.TransformDir(
            Gf.Vec3d(1.0, 0.0, 0.0)
        )

        # 로봇이 바라보는 방향 계산(radian)
        yaw = math.atan2(
            forward[1],
            forward[0]
        )

        # 로봇 모델의 전방 방향 보정
        yaw += math.radians(self.heading_offset)

        return position, yaw

    # ==========================================
    # 5. 좌우 바퀴 속도 제어
    # ==========================================
    def set_speed(self, left, right):

        # 왼쪽 바퀴 관절 목록
        left_wheels = [
            "fl_wheel_joint",
            "rl_wheel_joint"
        ]

        # 오른쪽 바퀴 관절 목록
        right_wheels = [
            "fr_wheel_joint",
            "rr_wheel_joint"
        ]

        # 왼쪽 바퀴 속도 설정
        for name in left_wheels:

            if name in self.drives:
                self.drives[name].GetTargetVelocityAttr().Set(
                    float(left)
                )

        # 오른쪽 바퀴 속도 설정
        for name in right_wheels:

            if name in self.drives:
                self.drives[name].GetTargetVelocityAttr().Set(
                    float(right)
                )

    # ==========================================
    # 6. 부드러운 가속 및 감속
    # ==========================================
    def smooth_speed(self, left, right, delta_time):

        # 한 번의 업데이트에서 가능한 속도 변화량
        max_change = (
            self.acceleration * max(0.0, delta_time)
        )

        # 현재 속도와 목표 속도의 차이
        left_diff = left - self.left_speed
        right_diff = right - self.right_speed

        # 갑작스러운 속도 변화 제한
        left_diff = max(
            -max_change,
            min(max_change, left_diff)
        )

        right_diff = max(
            -max_change,
            min(max_change, right_diff)
        )

        # 좌우 바퀴 속도 갱신
        self.left_speed += left_diff
        self.right_speed += right_diff

        # 바퀴에 실제 목표 속도 전달
        self.set_speed(
            self.left_speed,
            self.right_speed
        )

    # ==========================================
    # 7. 로봇 정지 명령
    # ==========================================
    def stop_robot(self):

        self.left_speed = 0.0
        self.right_speed = 0.0

        # 네 바퀴의 목표 회전 속도를 0으로 설정
        self.set_speed(0.0, 0.0)

    # ==========================================
    # 8. 각도 오차 정규화
    # ==========================================
    def normalize_angle(self, angle):

        # 각도를 -180도 ~ +180도 범위로 정리
        return math.atan2(
            math.sin(angle),
            math.cos(angle)
        )

    # ==========================================
    # 9. 반복적인 순찰 제어
    # ==========================================
    def on_update(self, current_time, delta_time):

        # 순찰이 종료된 경우 실행하지 않음
        if self.finished:
            return

        # 모든 경유 지점에 도착한 경우
        if self.waypoint_index >= len(self.waypoints):

            self.stop_robot()
            self.finished = True

            carb.log_warn("Car patrol completed")
            return

        # 현재 목표 경유 지점
        target = self.waypoints[
            self.waypoint_index
        ]

        # 로봇의 현재 위치 및 방향
        position, yaw = self.get_pose()

        # 현재 위치와 목표 위치의 차이
        dx = target[0] - position[0]
        dy = target[1] - position[1]

        # 목표 지점까지 남은 거리(m)
        distance = (
            math.hypot(dx, dy)
            * self.meters_per_unit
        )

        # 목표 지점을 바라보는 방향
        target_yaw = math.atan2(dy, dx)

        # 현재 방향과 목표 방향의 차이
        angle_error = self.normalize_angle(
            target_yaw - yaw
        )

        # radian을 degree로 변환
        angle_deg = math.degrees(angle_error)

        # 현재 경유 지점까지 이동한 시간 누적
        self.segment_time += delta_time

        # 제한 시간 초과 시 로봇 정지
        if self.segment_time >= self.timeout:

            self.stop_robot()
            self.finished = True

            carb.log_warn("Waypoint timeout")
            return

        # --------------------------------------
        # 9-1. 목표 위치 도착 확인
        # --------------------------------------
        if distance <= self.position_tolerance:

            self.stop_robot()

            carb.log_warn(
                f"Waypoint {self.waypoint_index + 1} reached"
            )

            # 다음 목표 지점으로 변경
            self.waypoint_index += 1
            self.segment_time = 0.0

            # 다음 지점을 향해 방향 전환
            self.turning = True

            return

        # --------------------------------------
        # 9-2. 회전 상태 확인
        # --------------------------------------
        if self.turning:

            # 목표 방향과 5도 이내로 일치하면
            # 회전을 종료하고 전진 상태로 변경
            if abs(angle_deg) <= self.turn_end_angle:

                self.turning = False
                self.stop_robot()

                return

        else:

            # 방향 오차가 25도 이상이면
            # 전진을 중단하고 회전 시작
            if abs(angle_deg) >= self.turn_start_angle:

                self.turning = True
                self.stop_robot()

                return

        # --------------------------------------
        # 9-3. 제자리 회전
        # --------------------------------------
        if self.turning:

            # 각도 오차에 비례하여 회전 속도 설정
            turn = min(
                self.turn_speed,
                max(
                    self.min_turn_speed,
                    abs(angle_deg) * self.angular_kp
                )
            )

            if angle_deg > 0:

                # 왼쪽 회전
                left = -turn * self.turn_sign
                right = turn * self.turn_sign

            else:

                # 오른쪽 회전
                left = turn * self.turn_sign
                right = -turn * self.turn_sign

            state = "TURNING"

        # --------------------------------------
        # 9-4. 전진 및 방향 보정
        # --------------------------------------
        else:

            # 목표 지점과 가까워지면 감속
            linear = min(
                self.speed,
                distance * self.linear_kp
            )

            # 방향 오차가 크면 전진 속도 감소
            heading_scale = max(
                0.0,
                math.cos(angle_error)
            )

            linear *= heading_scale

            # 좌우 바퀴 속도 차이를 계산
            correction = (
                angle_deg
                * self.steering_kp
                * self.turn_sign
            )

            # 방향 보정량 제한
            correction = max(
                -linear,
                min(linear, correction)
            )

            # 좌우 바퀴 목표 속도 계산
            left = linear - correction
            right = linear + correction

            # 최대 바퀴 속도 제한
            max_wheel = max(
                abs(left),
                abs(right)
            )

            if max_wheel > self.speed:

                scale = self.speed / max_wheel

                left *= scale
                right *= scale

            state = "MOVING"

        # 부드러운 속도 변화를 적용하여 주행
        self.smooth_speed(
            left,
            right,
            delta_time
        )

        # --------------------------------------
        # 9-5. Console에 주행 상태 출력
        # --------------------------------------
        self.elapsed_time += delta_time

        if self.elapsed_time >= self.log_interval:

            carb.log_warn(
                f"WP: {self.waypoint_index + 1}/"
                f"{len(self.waypoints)} | "
                f"State: {state} | "
                f"Remaining: {distance:.3f} m | "
                f"Angle: {angle_deg:.1f} deg | "
                f"L: {self.left_speed:.1f} | "
                f"R: {self.right_speed:.1f}"
            )

            self.elapsed_time = 0.0

    # ==========================================
    # 10. Stop 버튼을 누르면 실행
    # ==========================================
    def on_stop(self):

        self.stop_robot()
        self.finished = True
