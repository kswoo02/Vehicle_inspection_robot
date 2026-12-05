"""YOLO 추론 서버 (.venv_yolo 에서 계속 실행). 모델은 처음 쓸 때 한 번만 올린다.

입력 (stdin, 한 줄 JSON):  {"id": 1, "model": "items", "img": "/path/rgb.png", "out": "/path/pred.npz", "conf": 0.35}
출력 (stdout, 한 줄 JSON): {"id": 1, "ok": true, "n": 2, "log": "sunfuel:0.91, water_bottle:0.88"}  또는 {"id":1,"ok":false,"err":"..."}
npz: cls (N,), conf (N,), boxes (N,4: x1 y1 x2 y2 px), names, masks (N,H,W) uint8 (분할 모델만)

모델 (shared/models):
  items    team_v1/grasp_seg_960  분할  water_bottle, tissue_roll, sunfuel, dagger   (손목 카메라)
  vehicle  team_v1/vehicle_det    검출  sedan, k511a1, car_door                    (머리 카메라)
  robot    team_v1/robot_det      검출  stretch                                    (Lynx 카메라)
"""
import json
import os
import sys
import traceback

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared", "models")
MODELS = {
    # [사용자 2026-12-04 "개선된 모델이고 돌아간 상도 검출하는거 확인했으니까 적용해"] 같은 4 클래스(water_bottle, tissue_roll, sunfuel, dagger, 순서 같음),
    #   기울어진 썬연료 추가 학습 (Isaac SDG 데이터, 다른 PC). 학습 설정: imgsz 960, 30 epoch, degrees 15, flipud 0.3, fliplr 0.5 (2026-12-04 11:09)
    "items": ("team_v1/grasp_seg_960_sunfuel_tilt/best.pt", 960),
    # [이전] "items": ("team_v1/grasp_seg_960/best.pt", 960),   (12 epoch, 회전 증강 없음)
    "vehicle": ("team_v1/vehicle_det/best.pt", 640),
    "robot": ("team_v1/robot_det/best.pt", 640),
}
_loaded = {}


def model(name):
    if name not in _loaded:
        from ultralytics import YOLO
        path, imgsz = MODELS[name]
        _loaded[name] = (YOLO(os.path.join(ROOT, path)), imgsz)
    return _loaded[name]


def infer(req):
    m, imgsz = model(req["model"])
    r = m.predict(req["img"], device=0, conf=float(req.get("conf", 0.35)), imgsz=imgsz, retina_masks=True, verbose=False)[0]
    h, w = r.orig_shape
    n = 0 if r.boxes is None else len(r.boxes)
    cls = r.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int)
    conf = r.boxes.conf.cpu().numpy() if n else np.zeros(0)
    boxes = r.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4))
    if r.masks is not None and n:
        masks = (r.masks.data.cpu().numpy() > 0.5).astype(np.uint8)
    else:
        masks = np.zeros((0, h, w), np.uint8)
    names = np.array([r.names[i] for i in range(len(r.names))])
    np.savez_compressed(req["out"], cls=cls, conf=conf, boxes=boxes, masks=masks, names=names)
    return n, ", ".join("%s:%.2f" % (names[c], s) for c, s in zip(cls, conf))


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("model") == "__ping__":
                out = {"id": req.get("id"), "ok": True, "n": 0, "log": "pong"}
            else:
                n, log = infer(req)
                out = {"id": req.get("id"), "ok": True, "n": int(n), "log": log}
        except Exception as e:
            out = {"id": None, "ok": False, "err": "%s\n%s" % (e, traceback.format_exc()[-600:])}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
