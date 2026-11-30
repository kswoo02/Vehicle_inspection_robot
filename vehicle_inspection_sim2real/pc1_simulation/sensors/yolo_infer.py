"""YOLO 분할 추론 (.venv_yolo 에서 실행). Isaac 쪽 perception.py 가 subprocess 로 부른다.

사용: python yolo_infer.py <weights.pt> <rgb.png> <out.npz> [conf]
출력 npz: masks (N,H,W) uint8, cls (N,), conf (N,), names
"""
import sys

import numpy as np
from ultralytics import YOLO


def main():
    weights, img, out = sys.argv[1:4]
    conf = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25
    m = YOLO(weights)
    r = m.predict(img, device=0, conf=conf, retina_masks=True, verbose=False)[0]
    h, w = r.orig_shape
    if r.masks is None:
        masks = np.zeros((0, h, w), np.uint8)
        cls = np.zeros((0,), int)
        cf = np.zeros((0,), float)
    else:
        masks = (r.masks.data.cpu().numpy() > 0.5).astype(np.uint8)
        cls = r.boxes.cls.cpu().numpy().astype(int)
        cf = r.boxes.conf.cpu().numpy()
    np.savez_compressed(out, masks=masks, cls=cls, conf=cf, names=np.array([r.names[i] for i in range(len(r.names))]))
    print(f"{len(cls)} instances: " + ", ".join(f"{r.names[c]}:{s:.2f}" for c, s in zip(cls, cf)))


if __name__ == "__main__":
    main()
