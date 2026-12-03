"""YOLO 추론 클라이언트 (Isaac 쪽). yolo_server.py 를 .venv_yolo 로 한 번 띄워 두고 요청만 보낸다.

    from pc1_simulation.sensors.yolo_client import get_client
    r = get_client().detect("items", rgb)      # dict(cls_names [N], conf [N], boxes (N,4), masks (N,H,W) bool 또는 None, log)
"""
import json
import os
import subprocess
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
YOLO_PY = os.path.expanduser("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/.venv_yolo/bin/python")   # 공유 venv (ultralytics)
IO_DIR = os.path.join(HERE, "..", "..", "output", "yolo_io")


class YoloClient:
    def __init__(self, timeout=120.0):
        self.timeout = timeout
        self.proc = None
        self.n = 0
        self.lock = threading.Lock()

    def _start(self):
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        self.proc = subprocess.Popen([YOLO_PY, "-u", os.path.join(HERE, "yolo_server.py")], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, bufsize=1)
        os.makedirs(IO_DIR, exist_ok=True)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def _call(self, req):
        if not self.alive():
            self._start()
        self.n += 1
        req["id"] = self.n
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("YOLO 서버가 응답 없이 종료됨")
        out = json.loads(line)
        if not out.get("ok"):
            raise RuntimeError("YOLO 추론 실패: %s" % out.get("err"))
        return out

    def detect(self, model, rgb, conf=0.35, tag=None):
        """model: items | vehicle | robot. rgb: (H,W,3) uint8."""
        from PIL import Image
        with self.lock:
            if not self.alive():
                self._start()
            tag = tag or model
            img = os.path.join(IO_DIR, "%s_rgb.png" % tag)
            out = os.path.join(IO_DIR, "%s_pred.npz" % tag)
            Image.fromarray(np.asarray(rgb)[..., :3]).save(img)
            r = self._call({"model": model, "img": img, "out": out, "conf": conf})
            z = np.load(out)
            names = [str(s) for s in z["names"]]
            masks = z["masks"].astype(bool) if z["masks"].shape[0] else None
            return dict(cls_names=[names[c] for c in z["cls"]], conf=z["conf"].astype(float), boxes=z["boxes"],
                        masks=masks, log=r["log"], n=r["n"])

    def close(self):
        if self.alive():
            self.proc.stdin.close()
            self.proc.terminate()
        self.proc = None


def get_client():
    """세션 전역 클라이언트 하나만 (모듈을 다시 불러와도 서버를 새로 띄우지 않음 - 24회차: 서버 10여 개가 GPU 메모리를 채움)."""
    import builtins
    c = builtins.__dict__.get("VINSP_YOLO_CLIENT")
    if c is None:
        c = builtins.VINSP_YOLO_CLIENT = YoloClient()
    return c
