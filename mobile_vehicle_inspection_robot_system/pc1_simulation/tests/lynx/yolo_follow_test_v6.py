import threading
import time
import math
from collections import deque

import cv2
import numpy as np
import rclpy

from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data

from yolo_rgb_test import YoloRgbTest, ROOT


# =========================================================
# 설정값 (Configuration)
# =========================================================

# 로그 파일 경로
LOG_PATH = (
    ROOT / "tests" / "lynx"
    / "20261201_yolo_follow_test_v6.txt"
)

# RGB-Depth 타임스탬프 허용 오차 (초)
MAX_TIME_DIFF = 0.05

# 유효한 depth 범위 (m) 및 ROI 내 유효 픽셀 최소 비율
MIN_DEPTH = 0.1
MAX_DEPTH = 10.0
MIN_VALID_RATIO = 0.5

# 바운딩 박스 하단 depth ROI (박스 크기 대비 비율)
ROI_X_START = 0.20
ROI_X_END = 0.80

ROI_Y_START = 0.82
ROI_Y_END = 0.93

# 화면 표시 색상 (BGR)
COLOR_WHITE = (245, 245, 245)
COLOR_GREEN = (160, 240, 160)
COLOR_RED = (80, 80, 255)
COLOR_CYAN = (255, 220, 0)
COLOR_CENTER = (0, 200, 0)
COLOR_PANEL = (20, 20, 20)


# =========================================================
# Follow 컨트롤러 설정
# =========================================================

# 후보(raw) 속도 명령만 publish 한다 (실제 구동은 하위 노드가 결정)
RAW_TOPIC = "/robot2/follow/cmd_vel_raw"
TARGET_DEPTH = 1.5          # 유지하려는 목표 거리 (m)
DEPTH_TOLERANCE = 0.1       # 목표 거리 허용 오차 (m)
MAX_LINEAR = 0.2            # 최대 직진 속도 (m/s)
MAX_ANGULAR = 0.5           # 최대 회전 속도 (rad/s)
KP_LINEAR = 0.2             # 직진 P 게인
KP_ANGULAR = 1.2            # 회전 P 게인

# 히스테리시스: 오차가 0.10 밖이면 정렬 시작, 0.05 안으로 들어와야 정렬 종료
ALIGN_ENTER_THRESHOLD = 0.10
ALIGN_EXIT_THRESHOLD = 0.05
alignment_active = False

# 센서 데이터가 이 시간(초) 이상 오지 않으면 타임아웃으로 판단
SENSOR_TIMEOUT = 0.5

# ---- 깜빡임(flicker) 개선용 설정 ----
# RGB 프레임보다 depth가 아직 도착하지 않았을 때 기다려주는 최대 시간 (초)
SYNC_WAIT = 0.15
# 동기화 실패가 이 시간(초) 이상 "연속"될 때만 정지 화면을 띄운다
SYNC_FAIL_TIMEOUT = 0.5
# 정지(fault) 화면 갱신 및 zero 명령 publish 최소 간격 (초)
FAULT_REFRESH = 0.1


def compute_follow(distance, error, confidence):
    """거리/좌우 오차/신뢰도로 follow 명령을 계산한다 (정렬 히스테리시스 포함).

    Args:
        distance: 타깃까지 거리 (m). 유효하지 않으면 None.
        error: 화면 중심 기준 정규화된 좌우 오차 (-1.0 ~ 1.0).
        confidence: YOLO 검출 신뢰도 (0.5 ~ 1.0).

    Returns:
        (linear, angular, state) 튜플.
        state: INVALID / TOO_CLOSE / ALIGN / HOLD / FOLLOW
    """
    global alignment_active

    # 유효하지 않은 인식 결과는 이전 모션 상태를 절대 유지하지 않는다.
    if distance is None or not all(
        math.isfinite(x) for x in (distance, error, confidence)
    ):
        alignment_active = False
        return 0.0, 0.0, "INVALID"

    # 값의 범위 검사
    if (
        not MIN_DEPTH <= distance <= MAX_DEPTH
        or not -1.0 <= error <= 1.0
        or not 0.5 <= confidence <= 1.0
    ):
        alignment_active = False
        return 0.0, 0.0, "INVALID"

    # 너무 가까우면 정지
    if distance <= TARGET_DEPTH - DEPTH_TOLERANCE:
        alignment_active = False
        return 0.0, 0.0, "TOO_CLOSE"

    abs_error = abs(error)

    # 히스테리시스 상태 전이:
    # 비활성 -> ENTER 임계값을 넘을 때만 ALIGN 시작
    # 활성   -> EXIT 임계값 이하가 되어야 FOLLOW로 복귀
    if alignment_active:
        if abs_error <= ALIGN_EXIT_THRESHOLD:
            alignment_active = False
    elif abs_error > ALIGN_ENTER_THRESHOLD:
        alignment_active = True

    # 정렬 중: 제자리 회전만 수행
    if alignment_active:
        angular = max(
            -MAX_ANGULAR,
            min(MAX_ANGULAR, -KP_ANGULAR * error)
        )
        return 0.0, angular, "ALIGN"

    # 목표 거리 범위 안: 정지 유지
    if distance <= TARGET_DEPTH + DEPTH_TOLERANCE:
        return 0.0, 0.0, "HOLD"

    # 목표 거리보다 멀면 직진으로 따라간다
    linear = min(
        MAX_LINEAR,
        KP_LINEAR * (distance - TARGET_DEPTH - DEPTH_TOLERANCE)
    )
    return linear, 0.0, "FOLLOW"


# =========================================================
# 타임스탬프 변환
# =========================================================

def stamp_sec(msg):
    """ROS 메시지 header.stamp를 초(float) 단위로 변환한다."""
    return (
        msg.header.stamp.sec
        + msg.header.stamp.nanosec * 1e-9
    )


# =========================================================
# YOLO RGB-D Test Node
# =========================================================

class YoloDepthTest(YoloRgbTest):
    """YOLO(RGB) + Depth 를 결합해 타깃(stretch)을 따라가는 raw 명령을 생성하는 노드.

    구조 요약
      - ROS 콜백(image_callback / depth_callback)은 별도 스레드(executor)에서 실행
      - process_frame() 은 메인 스레드에서 실행 (YOLO 추론 + OpenCV 화면 표시)
      - 두 스레드가 공유하는 데이터는 self.lock 으로 보호
    """

    def __init__(self):
        """publisher/subscriber, 공유 버퍼, 로그 파일을 초기화한다."""

        super().__init__()

        # raw 속도 명령 publisher
        self.raw_publisher = self.create_publisher(Twist, RAW_TOPIC, 10)

        # 콜백 스레드 <-> 메인 스레드 간 공유 데이터 보호용 락
        self.lock = threading.Lock()

        # --- RGB 관련 공유 상태 ---
        self.latest_frame = None        # 아직 처리하지 않은 최신 RGB 프레임
        self.last_raw_frame = None      # 정지 화면 배경용 (가장 최근 실제 카메라 프레임)
        self.rgb_stamp = None
        self.rgb_frame_id = None
        self.rgb_received_at = None     # 수신 시각 (time.monotonic)
        self.rgb_fault = None           # 콜백 변환 오류 사유
        self.depth_fault = None         # depth 인코딩/변환 오류 사유

        # --- 메인 스레드 전용 상태 ---
        self.last_status_log = 0.0
        self.last_fault_refresh = 0.0
        self.sync_fail_since = None     # 동기화 실패가 시작된 시각 (성공하면 None)

        # depth 버퍼: (stamp, frame_id, depth_image, 수신시각)
        self.depth_buffer = deque(maxlen=15)

        self.depth_subscription = self.create_subscription(
            Image,
            "/robot2/camera/depth",
            self.depth_callback,
            qos_profile_sensor_data
        )

        self.log_file = LOG_PATH.open(
            "a",
            encoding="utf-8",
            buffering=1
        )

        self.log_file.write(
            "\n=== YOLO RGB-D FOLLOW TEST V6 - RAW COMMAND TEST ===\n"
        )

        self.get_logger().info(
            "YOLO Follow V6 started - RAW COMMAND TEST"
        )

        self.get_logger().info(
            f"Log file: {LOG_PATH}"
        )

    # =====================================================
    # RGB callback
    # =====================================================

    def image_callback(self, msg):
        """RGB 이미지를 수신해 최신 프레임으로 저장한다 (executor 스레드에서 실행).

        주의: 이 콜백에서는 imshow/report_stop 을 호출하지 않는다.
        (OpenCV GUI 는 메인 스레드에서만 호출해야 하므로 fault 플래그만 세운다.)
        """

        try:

            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8"
            )

            with self.lock:
                self.latest_frame = frame
                self.last_raw_frame = frame
                self.rgb_stamp = stamp_sec(msg)
                self.rgb_frame_id = msg.header.frame_id
                self.rgb_received_at = time.monotonic()
                self.rgb_fault = None

        except Exception as e:
            with self.lock:
                self.latest_frame = None
                self.rgb_received_at = None
                self.rgb_fault = "RGB_CONVERSION_ERROR"
            self.get_logger().error(str(e), throttle_duration_sec=1.0)

    # =====================================================
    # Depth callback
    # =====================================================

    def depth_callback(self, msg):
        """Depth 이미지(32FC1)를 수신해 타임스탬프와 함께 버퍼에 저장한다."""

        try:

            if msg.encoding != "32FC1":

                self.get_logger().error(
                    f"Unexpected encoding: {msg.encoding}",
                    throttle_duration_sec=1.0
                )

                with self.lock:
                    self.depth_buffer.clear()
                    self.depth_fault = "DEPTH_ENCODING_ERROR"
                return

            depth = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="passthrough"
            )

            with self.lock:
                self.depth_buffer.append(
                    (
                        stamp_sec(msg),
                        msg.header.frame_id,
                        depth,
                        time.monotonic()
                    )
                )
                self.depth_fault = None

        except Exception as e:
            with self.lock:
                self.depth_buffer.clear()
                self.depth_fault = "DEPTH_CONVERSION_ERROR"
            self.get_logger().error(str(e), throttle_duration_sec=1.0)

    # =====================================================
    # Information panel
    # =====================================================

    def draw_panel(
        self,
        image,
        labels,
        distance_valid=True
    ):
        """이미지 좌측 상단에 반투명 정보 패널과 텍스트 목록을 그린다.

        Args:
            image: 패널을 그릴 BGR 이미지.
            labels: 한 줄씩 표시할 문자열 리스트.
            distance_valid: False 이면 첫 줄을 빨간색으로 표시.

        Returns:
            패널이 합성된 새 이미지.
        """

        overlay = image.copy()

        panel_width = 360
        panel_height = 15 + len(labels) * 25

        cv2.rectangle(
            overlay,
            (5, 5),
            (panel_width, panel_height),
            COLOR_PANEL,
            -1
        )

        image = cv2.addWeighted(
            overlay,
            0.85,
            image,
            0.15,
            0
        )

        for i, label in enumerate(labels):

            color = COLOR_WHITE

            if i == 0:

                color = (
                    COLOR_GREEN
                    if distance_valid
                    else COLOR_RED
                )

            cv2.putText(
                image,
                label,
                (15, 27 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA
            )

        return image

    # =====================================================
    # Command publish / safe stop
    # =====================================================

    def publish_raw(self, linear=0.0, angular=0.0):
        """raw 속도 명령(Twist)을 publish 한다. 인자 없이 호출하면 정지 명령."""
        msg = Twist()
        msg.linear.x = float(linear)
        msg.angular.z = float(angular)
        self.raw_publisher.publish(msg)

    def report_stop(self, reason):
        """센서 이상(타임아웃/동기화 실패 등) 시 정지 명령 + 정지 화면을 출력한다.

        - 호출 빈도가 높아도 FAULT_REFRESH 간격으로만 publish/imshow 하므로
          화면이 깜빡이거나 토픽이 과도하게 발행되지 않는다.
        - 배경은 검은 화면 대신 마지막 실제 카메라 프레임을 사용한다.
        - 메인 스레드에서만 호출해야 한다 (cv2.imshow 사용).
        """
        now = time.monotonic()

        if now - self.last_fault_refresh < FAULT_REFRESH:
            return
        self.last_fault_refresh = now

        # 데이터가 불안정할 때는 항상 zero 명령을 보낸다.
        self.publish_raw()

        # 로그는 1초에 한 번만 기록
        if now - self.last_status_log >= 1.0:
            self.last_status_log = now
            line = f"State={reason} | Linear=0.000 | Angular=0.000 | RawOnly=True"
            self.get_logger().warning(line)
            self.log_file.write(time.strftime("%H:%M:%S") + " | " + line + "\n")

        # 첫 카메라 프레임이 오기 전에는 중립 회색 배경 사용
        with self.lock:
            base = self.last_raw_frame

        if base is not None:
            display = base.copy()
        else:
            display = np.full((360, 640, 3), 55, dtype=np.uint8)

        display = self.draw_panel(
            display,
            [reason, "Linear: 0.000 m/s", "Angular: 0.000 rad/s", "SAFE STOP - waiting for fresh RGB-D"],
            False
        )
        cv2.imshow("Lynx YOLO Follow V6 - RAW COMMAND TEST", display)

    def drop_frame(self, frame):
        """처리가 끝났거나 버리기로 한 RGB 프레임을 비운다 (그 사이 새 프레임이 왔다면 유지)."""
        with self.lock:
            if self.latest_frame is frame:
                self.latest_frame = None

    # =====================================================
    # Frame processing
    # =====================================================

    def process_frame(self):
        """메인 루프에서 반복 호출되는 핵심 함수.

        순서:
          1) 공유 상태 스냅샷 -> 2) 센서 오류/타임아웃 검사
          -> 3) RGB-Depth 동기화 -> 4) YOLO 추론
          -> 5) 타깃 선택/depth 측정 -> 6) follow 명령 계산/publish
          -> 7) 화면 표시 및 1초 주기 로그

        깜빡임 개선 포인트:
          - 일시적인 동기화 실패(depth가 약간 늦게 도착)는 정지 화면을 띄우지 않고
            조용히 기다리거나 해당 프레임만 버린다.
          - 동기화 실패가 SYNC_FAIL_TIMEOUT 이상 연속될 때만 정지 화면을 표시한다.
        """

        now = time.monotonic()

        # ---- 1) 콜백 스레드와 공유하는 값을 한 번에 복사 (스냅샷) ----
        with self.lock:
            frame = self.latest_frame
            rgb_stamp = self.rgb_stamp
            rgb_frame_id = self.rgb_frame_id
            rgb_received_at = self.rgb_received_at
            rgb_fault = self.rgb_fault
            depth_fault = self.depth_fault
            depth_items = list(self.depth_buffer)

        # ---- 2) 실제 센서 오류 / 타임아웃 ----
        if rgb_fault:
            self.report_stop(rgb_fault)
            return

        if depth_fault:
            self.report_stop(depth_fault)
            return

        if rgb_received_at is None or now - rgb_received_at > SENSOR_TIMEOUT:
            self.report_stop("RGB_TIMEOUT")
            return

        if not depth_items:
            self.report_stop("WAITING_DEPTH")
            return

        # depth 스트림 자체가 끊겼는지는 "가장 최근 depth" 기준으로 판단
        newest_depth_received = max(item[3] for item in depth_items)
        if now - newest_depth_received > SENSOR_TIMEOUT:
            self.report_stop("DEPTH_TIMEOUT")
            return

        # 이미 처리한 프레임이면 새 프레임이 올 때까지 대기 (화면은 그대로 유지)
        if frame is None:
            return

        # ---- 3) RGB-Depth 타임스탬프 동기화 ----
        depth_stamp, depth_frame_id, depth, depth_received_at = min(
            depth_items,
            key=lambda item: abs(item[0] - rgb_stamp)
        )

        time_diff = abs(depth_stamp - rgb_stamp)

        if time_diff > MAX_TIME_DIFF:

            newest_depth_stamp = max(item[0] for item in depth_items)

            # 아직 RGB 이후의 depth가 도착하지 않은 경우: 프레임을 유지한 채 잠시 대기
            if newest_depth_stamp < rgb_stamp and now - rgb_received_at < SYNC_WAIT:
                return

            # 맞는 depth를 찾지 못함: 이 프레임만 버리고 다음 프레임을 기다린다.
            # (정지 화면을 바로 띄우지 않는 것이 깜빡임 제거의 핵심)
            self.drop_frame(frame)

            if self.sync_fail_since is None:
                self.sync_fail_since = now
            elif now - self.sync_fail_since > SYNC_FAIL_TIMEOUT:
                self.report_stop("DEPTH_SYNC_FAIL")
            return

        # 동기화 성공
        self.sync_fail_since = None
        self.drop_frame(frame)

        height, width = frame.shape[:2]

        # RGB-D 해상도 확인
        if depth.shape != (height, width):

            self.get_logger().error(
                "RGB and Depth dimensions differ",
                throttle_duration_sec=1.0
            )
            self.report_stop("DIMENSION_MISMATCH")
            return

        # 카메라 frame_id 확인
        if depth_frame_id != rgb_frame_id:

            self.get_logger().error(
                "RGB and Depth frame IDs differ",
                throttle_duration_sec=1.0
            )
            self.report_stop("FRAME_MISMATCH")
            return

        # =================================================
        # 4) YOLO 추론
        # =================================================

        result = self.model.predict(
            source=frame,
            conf=0.5,
            imgsz=416,
            device=self.device,
            verbose=False
        )[0]

        annotated = result.plot()

        self.frame_count += 1

        image_cx = width / 2.0

        # 화면 중앙선 표시
        cv2.line(
            annotated,
            (int(image_cx), 0),
            (int(image_cx), height - 1),
            COLOR_CENTER,
            2
        )

        # =================================================
        # 5) Stretch 4 타깃 선택 (신뢰도가 가장 높은 박스)
        # =================================================

        candidates = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(
                    box.cls.item()
                )

                if self.model.names[class_id] == "stretch":

                    candidates.append(box)

        message = "State=TARGET_LOST | Linear=0.000 | Angular=0.000 | RawOnly=True"

        if candidates:

            target = max(
                candidates,
                key=lambda box: float(
                    box.conf.item()
                )
            )

            confidence = float(
                target.conf.item()
            )

            x1, y1, x2, y2 = (
                target.xyxy[0].cpu().tolist()
            )

            # =============================================
            # 바운딩 박스 중심 및 좌우 오차
            # =============================================

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            error_x = cx - image_cx

            normalized = error_x / image_cx

            u = int(cx)
            v = int(cy)

            # =============================================
            # 박스 하단 depth ROI 계산
            # =============================================

            box_width = x2 - x1
            box_height = y2 - y1

            left = max(
                0,
                int(x1 + box_width * ROI_X_START)
            )

            right = min(
                width,
                int(x1 + box_width * ROI_X_END)
            )

            top = max(
                0,
                int(y1 + box_height * ROI_Y_START)
            )

            bottom = min(
                height,
                int(y1 + box_height * ROI_Y_END)
            )

            roi = depth[
                top:bottom,
                left:right
            ]

            # =============================================
            # 유효하지 않은 depth 값 제거
            # =============================================

            valid_mask = (
                np.isfinite(roi)
                & (roi >= MIN_DEPTH)
                & (roi <= MAX_DEPTH)
            )

            valid_depth = roi[valid_mask]

            valid_ratio = (
                valid_depth.size / roi.size
                if roi.size > 0
                else 0.0
            )

            distance = None

            # 유효 비율이 충분할 때만 중앙값을 거리로 사용
            if (
                valid_depth.size > 0
                and valid_ratio >= MIN_VALID_RATIO
            ):

                distance = float(
                    np.median(valid_depth)
                )

            # =============================================
            # 타깃 중심점 표시
            # =============================================

            cv2.circle(
                annotated,
                (u, v),
                5,
                COLOR_RED,
                -1,
                cv2.LINE_AA
            )

            # =============================================
            # depth ROI 표시
            # =============================================

            if right > left and bottom > top:

                cv2.rectangle(
                    annotated,
                    (left, top),
                    (right - 1, bottom - 1),
                    COLOR_CYAN,
                    2
                )

            # =============================================
            # 측정 결과 문자열
            # =============================================

            if distance is not None:

                distance_text = (
                    f"{distance:.3f} m"
                )

            else:

                distance_text = "INVALID"

            # =============================================
            # 6) follow 명령 계산 및 publish
            # =============================================

            linear, angular, state = compute_follow(distance, normalized, confidence)

            # 추론이 오래 걸려 입력이 낡았다면 정지 (콜백이 갱신한 self 값이 아니라
            # 이 프레임을 받은 시점의 지역 변수로 판단)
            if time.monotonic() - min(rgb_received_at, depth_received_at) > SENSOR_TIMEOUT:
                linear, angular, state = 0.0, 0.0, "STALE_RESULT"

            self.publish_raw(linear, angular)

            message = (
                f"Confidence={confidence:.3f} | "
                f"Center=({cx:.1f}, {cy:.1f}) | "
                f"ErrorX={error_x:+.1f}px | "
                f"Normalized={normalized:+.3f} | "
                f"Depth={distance_text} | "
                f"Valid={valid_ratio * 100:.1f}% | "
                f"Sync={time_diff * 1000:.1f}ms | "
                f"State={state} | Linear={linear:.3f} | Angular={angular:.3f} | RawOnly=True"
            )

            # =============================================
            # 정보 패널 표시
            # =============================================

            labels = [
                f"Depth: {distance_text}",
                f"ErrorX: {error_x:+.1f} px",
                f"Normalized: {normalized:+.3f}",
                f"Valid Depth: {valid_ratio * 100:.1f}%",
                f"Sync: {time_diff * 1000:.1f} ms",
                f"Confidence: {confidence * 100:.1f}%",
                f"State: {state}",
                f"Linear: {linear:.3f} m/s",
                f"Angular: {angular:.3f} rad/s",
                "RAW CMD -> FOLLOW MOTION"
            ]

            annotated = self.draw_panel(
                annotated,
                labels,
                distance_valid=(distance is not None)
            )

        else:

            # =============================================
            # 타깃을 놓친 경우: 정지 명령
            # =============================================

            self.publish_raw()
            annotated = self.draw_panel(
                annotated,
                ["TARGET LOST", "Linear: 0.000 m/s", "Angular: 0.000 rad/s", "RAW CMD -> FOLLOW MOTION"],
                distance_valid=False
            )

        # =================================================
        # 7) 결과 화면 표시
        # =================================================

        cv2.imshow(
            "Lynx YOLO Follow V6 - RAW COMMAND TEST",
            annotated
        )

        # =================================================
        # 1초마다 로그 저장
        # =================================================

        now = time.monotonic()

        if now - self.last_log >= 1.0:

            self.last_log = now

            line = (
                f"Frame={self.frame_count} | "
                + message
            )

            self.get_logger().info(line)

            self.log_file.write(
                time.strftime("%H:%M:%S")
                + " | "
                + line
                + "\n"
            )


# =========================================================
# Main
# =========================================================

def main():
    """노드를 생성하고 ROS 콜백(별도 스레드)과 화면 처리(메인 스레드)를 실행한다.

    - ROS 콜백: SingleThreadedExecutor 를 백그라운드 스레드에서 spin
      -> YOLO 추론 중에도 RGB/Depth 메시지가 밀리지 않고 계속 수신된다.
    - 메인 스레드: process_frame() + cv2.waitKey() ('q' 키로 종료)
    """

    rclpy.init()

    node = None
    executor = None
    spin_thread = None

    try:

        node = YoloDepthTest()

        executor = SingleThreadedExecutor()
        executor.add_node(node)

        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()

        while rclpy.ok():

            node.process_frame()

            # waitKey(5): GUI 갱신 + 루프가 CPU를 독점하지 않도록 짧게 대기
            if cv2.waitKey(5) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:

        pass

    finally:

        cv2.destroyAllWindows()

        # 종료 시 반드시 정지 명령을 한 번 보낸다.
        if node is not None and rclpy.ok():
            node.publish_raw()

        if executor is not None:
            executor.shutdown()

        if spin_thread is not None:
            spin_thread.join(timeout=1.0)

        if node is not None:

            node.log_file.close()

            node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
