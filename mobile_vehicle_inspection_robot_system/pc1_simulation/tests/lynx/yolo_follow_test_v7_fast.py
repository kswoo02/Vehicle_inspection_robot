import threading
import time
import math
from collections import deque

import cv2
import numpy as np
import rclpy
import ultralytics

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
# 거리 측정에만 쓰이므로 넉넉하게 둔다 (0.2 m/s 에서 0.15초 = 3cm 오차)
MAX_TIME_DIFF = 0.15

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
MAX_ANGULAR = 1.0           # 최대 회전 속도 (rad/s)  ※ 로봇 하드웨어 한계에 맞게 조정
MIN_ANGULAR = 0.20          # 정렬 중 최소 회전 속도 (rad/s) - 정지마찰/데드밴드 극복용
KP_LINEAR = 0.2             # 직진 P 게인
KP_ANGULAR = 2.0            # 정렬(제자리 회전) P 게인
KP_FOLLOW_ANGULAR = 0.8     # 직진 중 보조 조향 P 게인

MIN_CONFIDENCE = 0.5        # 이 값 미만의 검출은 무시

# 히스테리시스: 오차가 ENTER 밖이면 정렬 시작, EXIT 안으로 들어와야 정렬 종료
ALIGN_ENTER_THRESHOLD = 0.08
ALIGN_EXIT_THRESHOLD = 0.04
alignment_active = False

# 센서 데이터가 이 시간(초) 이상 오지 않으면 타임아웃으로 판단
SENSOR_TIMEOUT = 0.5

# 정지(fault) 화면 갱신 및 zero 명령 publish 최소 간격 (초)
FAULT_REFRESH = 0.1


# GPU 사용 시 FP16 추론 사용 여부 (경고/오류가 나면 False 로 두면 FP32 로 동작)
USE_FP16 = True


def build_precision_kwargs(enable_fp16):
    """Ultralytics 버전에 맞는 추론 정밀도 인자를 만든다.

    Ultralytics 8.4.80 이상은 half 대신 quantize(16=FP16)를 사용하고,
    그보다 낮은 버전은 half=True 를 사용한다.
    FP16 을 쓰지 않으면 빈 dict 를 반환한다 (기본 정밀도).
    """
    if not enable_fp16:
        return {}

    try:
        version = tuple(int(x) for x in ultralytics.__version__.split(".")[:3])
    except ValueError:
        version = (0, 0, 0)

    if version >= (8, 4, 80):
        return {"quantize": 16}
    return {"half": True}


def compute_follow(distance, error, confidence):
    """거리/좌우 오차/신뢰도로 follow 명령을 계산한다.

    핵심: 회전(ALIGN)은 depth 와 무관하게 좌우 오차만으로 결정한다.
    depth 가 무효이거나 너무 가까워도 타깃을 향해 회전할 수 있고,
    직진(FOLLOW)만 유효한 depth 를 요구한다.

    Args:
        distance: 타깃까지 거리 (m). 측정 불가이면 None.
        error: 화면 중심 기준 정규화된 좌우 오차 (-1.0 ~ 1.0).
        confidence: YOLO 검출 신뢰도.

    Returns:
        (linear, angular, state) 튜플.
        state: INVALID / ALIGN / NO_DEPTH / TOO_CLOSE / HOLD / FOLLOW
    """
    global alignment_active

    # 오차/신뢰도가 비정상이면 정지 (이전 모션 상태를 유지하지 않는다)
    if (
        not all(math.isfinite(x) for x in (error, confidence))
        or not -1.0 <= error <= 1.0
        or not MIN_CONFIDENCE <= confidence <= 1.0
    ):
        alignment_active = False
        return 0.0, 0.0, "INVALID"

    abs_error = abs(error)

    # 정렬 히스테리시스 (depth 와 무관)
    if alignment_active:
        if abs_error <= ALIGN_EXIT_THRESHOLD:
            alignment_active = False
    elif abs_error > ALIGN_ENTER_THRESHOLD:
        alignment_active = True

    # 정렬 중: 제자리 회전. 최소 속도를 보장해서 작은 오차에서도 실제로 움직이게 한다.
    if alignment_active:
        speed = min(MAX_ANGULAR, max(MIN_ANGULAR, KP_ANGULAR * abs_error))
        angular = -math.copysign(speed, error)
        return 0.0, angular, "ALIGN"

    # 여기부터는 직진 판단 -> 유효한 거리가 필요
    if (
        distance is None
        or not math.isfinite(distance)
        or not MIN_DEPTH <= distance <= MAX_DEPTH
    ):
        return 0.0, 0.0, "NO_DEPTH"

    if distance <= TARGET_DEPTH - DEPTH_TOLERANCE:
        return 0.0, 0.0, "TOO_CLOSE"

    if distance <= TARGET_DEPTH + DEPTH_TOLERANCE:
        return 0.0, 0.0, "HOLD"

    # 목표 거리보다 멀면 직진 + 약한 보조 조향
    linear = min(
        MAX_LINEAR,
        KP_LINEAR * (distance - TARGET_DEPTH - DEPTH_TOLERANCE)
    )
    angular = max(
        -MAX_ANGULAR,
        min(MAX_ANGULAR, -KP_FOLLOW_ANGULAR * error)
    )
    return linear, angular, "FOLLOW"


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

        # 새 RGB 프레임이 도착하면 메인 루프를 즉시 깨우기 위한 이벤트 (폴링 지연 제거)
        self.frame_event = threading.Event()

        # GPU 사용 시 FP16 추론으로 속도 향상 (버전별 인자 자동 선택)
        dev = str(self.device)
        on_gpu = ("cuda" in dev) or dev.isdigit()
        self.precision_kwargs = build_precision_kwargs(USE_FP16 and on_gpu)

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

            # 메인 루프를 깨워 즉시 추론 시작
            self.frame_event.set()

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
          1) 공유 상태 스냅샷 -> 2) RGB 오류/타임아웃 검사
          -> 3) Depth 매칭 (실패해도 계속 진행) -> 4) YOLO 추론
          -> 5) 타깃 선택/depth 측정 -> 6) follow 명령 계산/publish
          -> 7) 화면 표시 및 1초 주기 로그

        속도/회전 개선 포인트:
          - YOLO 추론은 depth 를 기다리지 않고 최신 RGB 로 즉시 수행한다.
          - depth 가 없거나 동기화가 안 되면 distance=None 으로 두고,
            회전(ALIGN)은 그대로 수행하며 직진만 막는다 (NO_DEPTH).
          - 정지 화면은 RGB 가 끊긴 경우에만 표시한다.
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

        # ---- 2) RGB 오류 / 타임아웃: 이미지가 없으면 YOLO 불가 -> 정지 ----
        if rgb_fault:
            self.report_stop(rgb_fault)
            return

        if rgb_received_at is None or now - rgb_received_at > SENSOR_TIMEOUT:
            self.report_stop("RGB_TIMEOUT")
            return

        # 새 프레임이 없으면 대기 (화면은 그대로 유지)
        if frame is None:
            return

        # 이 프레임을 소비 처리 (다음 새 프레임만 처리)
        self.drop_frame(frame)

        height, width = frame.shape[:2]

        # ---- 3) Depth 매칭: 실패해도 회전 제어는 계속 수행 ----
        depth = None
        depth_received_at = None
        time_diff = float("nan")
        depth_note = ""

        if depth_fault:
            depth_note = depth_fault
        elif not depth_items:
            depth_note = "WAITING_DEPTH"
        elif now - max(item[3] for item in depth_items) > SENSOR_TIMEOUT:
            depth_note = "DEPTH_TIMEOUT"
        else:
            d_stamp, d_frame_id, d_img, d_recv = min(
                depth_items,
                key=lambda item: abs(item[0] - rgb_stamp)
            )
            diff = abs(d_stamp - rgb_stamp)

            if diff > MAX_TIME_DIFF:
                depth_note = "DEPTH_SYNC"
            elif d_img.shape != (height, width):
                depth_note = "DIMENSION_MISMATCH"
                self.get_logger().error(
                    "RGB and Depth dimensions differ",
                    throttle_duration_sec=1.0
                )
            elif d_frame_id != rgb_frame_id:
                depth_note = "FRAME_MISMATCH"
                self.get_logger().error(
                    "RGB and Depth frame IDs differ",
                    throttle_duration_sec=1.0
                )
            else:
                depth = d_img
                depth_received_at = d_recv
                time_diff = diff

        # =================================================
        # 4) YOLO 추론
        # =================================================

        result = self.model.predict(
            source=frame,
            conf=MIN_CONFIDENCE,
            imgsz=416,
            device=self.device,
            max_det=5,
            verbose=False,
            **self.precision_kwargs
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

            distance = None
            valid_ratio = 0.0

            # depth 가 없으면 거리 측정은 건너뛰고 회전 제어만 수행한다.
            if depth is not None:

                roi = depth[top:bottom, left:right]

                # 유효하지 않은 depth 값 제거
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

                # 유효 비율이 충분할 때만 중앙값을 거리로 사용
                if (
                    valid_depth.size > 0
                    and valid_ratio >= MIN_VALID_RATIO
                ):
                    distance = float(np.median(valid_depth))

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
            received = [t for t in (rgb_received_at, depth_received_at) if t is not None]
            if time.monotonic() - min(received) > SENSOR_TIMEOUT:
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
                f"DepthNote={depth_note or 'OK'} | "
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
                f"DepthStatus: {depth_note or 'OK'}",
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

            # 새 RGB 프레임이 오면 즉시 깨어난다 (최대 20ms 대기 -> 타임아웃 검사도 계속 수행)
            node.frame_event.wait(timeout=0.02)
            node.frame_event.clear()

            node.process_frame()

            if cv2.waitKey(1) & 0xFF == ord("q"):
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
