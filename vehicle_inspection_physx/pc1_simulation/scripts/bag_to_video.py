"""녹화한 bag -> 영상 2개 (시뮬레이션 다시 돌리지 않음). ROS 2 Jazzy Python 으로 실행.

    env -u LD_LIBRARY_PATH bash -c 'source /opt/ros/jazzy/setup.bash && python3 bag_to_video.py <bag 폴더> <출력 폴더>'

구간: /mission/state 로 '차 접근 시작(approach_car)' 부터 '첫 회수 완료(picked=1)' + 4 s 까지.
  1) <이름>_접근_집기_넣기.mp4 : 머리 카메라(바로 세움) + 위에서 본 지도(라이다, 두 로봇, 민코프스키 경로) + 상태
  2) <이름>_YOLO_카메라.mp4   : 머리 카메라 | 차량 YOLO 판정 | 물품 YOLO 판정 | 위에서 본 지도 (판정 화면은 다음 판정까지 유지)
"""
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

FONT = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"
STATE_KO = {"init": "준비", "scan": "주변 스캔", "approach_car": "차량 YOLO 로 차 찾기·접근", "goto_door": "문 앞으로 이동",
            "look": "손목 YOLO 로 물품 판정", "plan": "집기 계획", "approach": "집기 자리로 이동 (민코프스키)",
            "reach": "팔 뻗기", "close": "잡기", "lift_out": "들어 올림", "back_out": "차 밖으로", "rendezvous": "Lynx 쪽으로",
            "face_lynx": "Lynx 쪽으로 회전", "call_lynx": "Lynx 호출", "measure_basket": "바구니 위치 측정",
            "place": "바구니에 넣기", "return_home": "복귀", "done": "완료", "go_around": "반대편으로"}


def font(n):
    try:
        return ImageFont.truetype(FONT, n)
    except Exception:
        return ImageFont.load_default()


def read_bag(path):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types()}
    want = {"/camera/head/image_raw", "/yolo/vehicle/image", "/yolo/items/image", "/lidar/points", "/robot/pose",
            "/lynx/pose", "/minkowski/path", "/mission/state"}
    out = {k: [] for k in want}
    while r.has_next():
        topic, data, t_ns = r.read_next()
        if topic not in want:
            continue
        m = deserialize_message(data, types[topic])
        t = t_ns * 1e-9
        if topic.endswith("image") or topic.endswith("image_raw"):
            a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
            out[topic].append((t, a))
        elif topic == "/lidar/points":
            P = np.frombuffer(bytes(m.data), np.float32).reshape(-1, 3)
            out[topic].append((t, P))
        elif topic.endswith("/pose"):
            q = m.pose.orientation
            out[topic].append((t, (m.pose.position.x, m.pose.position.y, 2 * math.atan2(q.z, q.w))))
        elif topic == "/minkowski/path":
            out[topic].append((t, np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses])))
        elif topic == "/mission/state":
            out[topic].append((t, json.loads(m.data)))
    return out


def latest(seq, t):
    """t 이전 마지막 값 (없으면 None)."""
    best = None
    for tt, v in seq:
        if tt <= t:
            best = v
        else:
            break
    return best


# [수정] 판정 화면(YOLO)은 판정할 때만 들어옴 -> 오래된 사진은 어둡게 + "마지막 판정 N초 전" 표시 (멈춘 화면을 실시간으로 오해하지 않게)
def latest_fresh(seq, t, fresh=15.0):
    best = None
    for tt, v in seq:
        if tt <= t:
            best = (tt, v)
        else:
            break
    if best is None:
        return None
    age = t - best[0]
    a = best[1]
    if age <= fresh:
        return a
    img = Image.fromarray((np.asarray(a) * 0.45).astype(np.uint8))
    dr = ImageDraw.Draw(img)
    w, h = img.size
    f = font(max(16, w // 22))
    dr.text((w * 0.05, h * 0.42), "마지막 판정 %d초 전 (판정할 때만 갱신)" % int(age), fill=(255, 230, 90), font=f)
    return np.asarray(img)
# [원본] (없음)


def topview(D, t, size=(560, 560), x_rng=(-3.0, 5.0), y_rng=(-17.0, -3.0)):
    W, H = size
    s = min(W / (x_rng[1] - x_rng[0]), H / (y_rng[1] - y_rng[0]))
    img = Image.new("RGB", size, (250, 250, 250))
    dr = ImageDraw.Draw(img)

    def px(x, y):
        return ((x - x_rng[0]) * s, H - (y - y_rng[0]) * s)
    P = latest(D["/lidar/points"], t)
    if P is not None and len(P):
        Q = P[(P[:, 2] > 0.05) & (P[:, 2] < 1.8)]
        for x, y, z in Q[:: max(1, len(Q) // 6000)]:
            u, v = px(x, y)
            c = int(np.clip(200 - z * 100, 40, 200))
            dr.point((u, v), fill=(c, c, c))
    path = latest(D["/minkowski/path"], t)
    if path is not None and len(path) > 1:
        dr.line([px(*p) for p in path], fill=(20, 170, 40), width=3)
    for topic, col, r in (("/lynx/pose", (240, 140, 20), 0.42), ("/robot/pose", (30, 80, 230), 0.22)):
        p = latest(D[topic], t)
        if p is not None:
            u, v = px(p[0], p[1])
            rr = r * s
            dr.ellipse([u - rr, v - rr, u + rr, v + rr], outline=col, width=3)
            dr.line([u, v, u + rr * 1.6 * math.cos(p[2]), v - rr * 1.6 * math.sin(p[2])], fill=col, width=3)
    dr.text((8, 6), "위에서 본 지도  파랑=Stretch  주황=Lynx  초록=민코프스키 경로", fill=(0, 0, 0), font=font(15))
    return np.asarray(img)


def fit(a, w, h, bg=(0, 0, 0)):
    """비율 유지해 w x h 안에 넣기."""
    if a is None:
        return np.full((h, w, 3), bg, np.uint8)
    ih, iw = a.shape[:2]
    k = min(w / iw, h / ih)
    b = cv2.resize(a, (max(1, int(iw * k)), max(1, int(ih * k))), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), bg, np.uint8)
    y0, x0 = (h - b.shape[0]) // 2, (w - b.shape[1]) // 2
    out[y0:y0 + b.shape[0], x0:x0 + b.shape[1]] = b
    return out


def label(a, text, size=18, color=(255, 255, 0)):
    img = Image.fromarray(a)
    dr = ImageDraw.Draw(img)
    f = font(size)
    dr.rectangle([0, 0, a.shape[1], size + 10], fill=(0, 0, 0))
    dr.text((6, 3), text, fill=color, font=f)
    return np.asarray(img)


def header(w, h, st, t_rel):
    img = Image.new("RGB", (w, h), (20, 24, 32))
    dr = ImageDraw.Draw(img)
    s = st or {}
    ko = STATE_KO.get(s.get("state"), s.get("state"))
    dr.text((14, 8), "차량 검문 로봇 (메인, PhysX)  |  %s" % ko, fill=(255, 255, 255), font=font(26))
    dr.text((14, 44), "시뮬레이션 %.1f s   녹화 경과 %.1f s   회수 %s   건너뜀 %s   차 접촉 %s" % (
        s.get("t", 0.0), t_rel, s.get("picked"), s.get("skipped"),
        sum(v.get("n", 0) for v in (s.get("car_touch") or {}).values())), fill=(180, 220, 255), font=font(20))
    return np.asarray(img)


# [수정] 화면 녹화(GNOME Screencast webm) 를 bag 시간에 맞춰 넣기. bag 메시지 시간 = 받은 시각(벽시계, epoch),
#        화면 녹화 시작 시각 = 파일 이름 "Screencast from YYYY-MM-DD HH-MM-SS". webm 은 가변 프레임이라 앞에서부터 읽으며 시각으로 고름.
class ScreenCursor:
    def __init__(self, path, offset=0.0):
        import datetime
        import re
        m = re.search(r"(\d{4}-\d{2}-\d{2}) (\d{2})-(\d{2})-(\d{2})", os.path.basename(path))
        self.t0 = datetime.datetime.strptime("%s %s:%s:%s" % m.groups(), "%Y-%m-%d %H:%M:%S").timestamp() + offset   # [수정] offset: 움직임 상관으로 잰 보정 (화면 = bag + offset)
        self.cap = cv2.VideoCapture(path)
        self.cur, self.cur_t, self.nxt, self.nxt_t = None, -1.0, None, -1.0
        self._read()

    def _read(self):
        ok, f = self.cap.read()
        if not ok:
            self.nxt, self.nxt_t = None, float("inf")
            return
        self.nxt, self.nxt_t = f, self.t0 + self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def at(self, t):
        """벽시계 t 직전 화면 프레임 (RGB). 녹화 범위 밖이면 None."""
        while self.nxt is not None and self.nxt_t <= t:
            self.cur, self.cur_t = self.nxt, self.nxt_t
            self._read()
        return None if self.cur is None else cv2.cvtColor(self.cur, cv2.COLOR_BGR2RGB)
# [원본] (없음)


def main(bag, out_dir, span="pick", screen=None, offset=0.0):
    D = read_bag(bag)
    S = D["/mission/state"]
    t0 = next((t for t, s in S if s.get("state") == "approach_car"), S[0][0])
    t_pick = next((t for t, s in S if (s.get("picked") or 0) >= 1), S[-1][0])
    t1 = t_pick + 4.0
    # [수정] span="full": 차 접근부터 녹화 끝(복귀 시작 + 5 s)까지 - A쪽 집기, 반대편 B쪽 검사 포함 (24회차)
    if span == "full":
        t1 = S[-1][0]
    # [원본] (없음 - 첫 회수 + 4 s 까지만)
    heads = [(t, a) for t, a in D["/camera/head/image_raw"] if t0 <= t <= t1]
    name = os.path.basename(os.path.normpath(bag)).split("_")[0]
    os.makedirs(out_dir, exist_ok=True)
    fps = 8
    v1 = cv2.VideoWriter(os.path.join(out_dir, "%s_접근_집기_넣기.mp4" % name), cv2.VideoWriter_fourcc(*"avc1"), fps, (1280, 720))
    v2 = cv2.VideoWriter(os.path.join(out_dir, "%s_YOLO_카메라.mp4" % name), cv2.VideoWriter_fourcc(*"avc1"), fps, (1280, 720))
    v3 = cv2.VideoWriter(os.path.join(out_dir, "%s_전체.mp4" % name), cv2.VideoWriter_fourcc(*"avc1"), fps, (1920, 1080))
    # [수정] 화면 녹화가 있으면 4번째 영상: Isaac 화면(크게) + 머리/차량 YOLO/물품 YOLO/지도
    sc = ScreenCursor(screen, offset) if screen else None
    v4 = cv2.VideoWriter(os.path.join(out_dir, "%s_전체_화면녹화.mp4" % name), cv2.VideoWriter_fourcc(*"avc1"), fps, (1920, 1080)) if sc else None
    # [원본] (없음)
    for t, raw in heads:
        st = latest(S, t)
        head = np.ascontiguousarray(np.rot90(raw, 3))                 # 머리 카메라가 옆으로 누워 달려 있음 -> 바로 세움
        tv = topview(D, t)
        hd = header(1280, 80, st, t - t0)
        # 1) 접근·집기·넣기
        f1 = np.zeros((720, 1280, 3), np.uint8)
        f1[:80] = hd
        f1[80:, :360] = label(fit(head, 360, 640), "머리 카메라")
        f1[80:, 360:1000] = label(fit(tv, 640, 640, (250, 250, 250)), "위에서 본 지도", color=(255, 255, 255))
        yv = latest_fresh(D["/yolo/vehicle/image"], t)              # [수정] ([원본] latest(...))
        yi = latest_fresh(D["/yolo/items/image"], t)                # [수정] ([원본] latest(...))
        f1[80:400, 1000:] = label(fit(yv, 280, 320), "차량 YOLO", 15)
        f1[400:, 1000:] = label(fit(yi, 280, 320), "물품 YOLO", 15)
        v1.write(cv2.cvtColor(f1, cv2.COLOR_RGB2BGR))
        # 2) YOLO·카메라 합친 화면
        f2 = np.zeros((720, 1280, 3), np.uint8)
        f2[:80] = hd
        f2[80:, :360] = label(fit(head, 360, 640), "머리 카메라 (원본)")
        f2[80:, 360:720] = label(fit(yv, 360, 640), "차량 YOLO (vehicle_det)")
        f2[80:400, 720:] = label(fit(yi, 560, 320), "물품 YOLO (grasp_seg_960) 빨강=위험 초록=정상")
        f2[400:, 720:] = label(fit(tv, 560, 320, (250, 250, 250)), "위에서 본 지도", color=(255, 255, 255))
        v2.write(cv2.cvtColor(f2, cv2.COLOR_RGB2BGR))
        # 3) 전체 (1 + 2 합침, 1920x1080): 머리 카메라 | 차량 YOLO | 물품 YOLO + 큰 지도
        f3 = np.zeros((1080, 1920, 3), np.uint8)
        f3[:90] = cv2.resize(header(1280, 80, st, t - t0), (1920, 90), interpolation=cv2.INTER_LINEAR)
        f3[90:, :560] = label(fit(head, 560, 990), "머리 카메라", 24)
        f3[90:, 560:1120] = label(fit(yv, 560, 990), "차량 YOLO (vehicle_det)", 24)
        f3[90:540, 1120:] = label(fit(yi, 800, 450), "물품 YOLO (grasp_seg_960)  빨강=위험  초록=정상", 22)
        f3[540:, 1120:] = label(fit(topview(D, t, size=(800, 540)), 800, 540, (250, 250, 250)), "위에서 본 지도", 22, (255, 255, 255))
        v3.write(cv2.cvtColor(f3, cv2.COLOR_RGB2BGR))
        # [수정] 4) 화면 녹화 합침 (1920x1080): 왼쪽 Isaac 화면 1200x990, 오른쪽 2x2 (머리 | 차량 YOLO / 물품 YOLO | 지도)
        if v4 is not None:
            f4 = np.zeros((1080, 1920, 3), np.uint8)
            f4[:90] = f3[:90]
            f4[90:, :1200] = label(fit(sc.at(t), 1200, 990), "Isaac Sim 화면 녹화 (bag 시각에 맞춤)", 22)
            f4[90:585, 1200:1560] = label(fit(head, 360, 495), "머리 카메라", 16)
            f4[90:585, 1560:] = label(fit(yv, 360, 495), "차량 YOLO", 16)
            f4[585:, 1200:1560] = label(fit(yi, 360, 495), "물품 YOLO 빨강=위험 초록=정상", 16)
            f4[585:, 1560:] = label(fit(topview(D, t, size=(360, 495)), 360, 495, (250, 250, 250)), "위에서 본 지도", 16, (255, 255, 255))
            v4.write(cv2.cvtColor(f4, cv2.COLOR_RGB2BGR))
        # [원본] (없음)
    v1.release()
    v2.release()
    v3.release()
    if v4 is not None:
        v4.release()
    print("구간 %.1f s (approach_car -> %s), 프레임 %d, %d fps -> 영상 %.1f s" % (
        t1 - t0, "녹화 끝" if span == "full" else "picked=1 +4 s", len(heads), fps, len(heads) / fps))


if __name__ == "__main__":
    # [수정] 3번째 인자 full, 4번째 인자 화면 녹화 webm ([원본] main(sys.argv[1], sys.argv[2]))
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "pick", sys.argv[4] if len(sys.argv) > 4 else None,
         float(sys.argv[5]) if len(sys.argv) > 5 else 0.0)                     # [수정] 5번째 인자 화면 시간 보정 (s)
