"""[확정 2026-11-29] 시연 녹화: 위에서 내려다본 전체 카메라 + 손목 카메라를 좌우로 붙여 시뮬레이션 시간 10 fps 로 JPEG 저장
인코딩(webm)은 실행 뒤 tools/encode_video.py (패키지 .venv_video 의 OpenCV (setup.sh --video), Isaac 파이썬에 설치 안 함)"""
import csv
import math
import os

import numpy as np

from stretch_safe.config import SCENE


class Recorder:
    def __init__(self, cams, out_dir, fps=10.0, size=(640, 360), center=None, height=7.0, width_m=8.0):
        self.cams, self.fps, self.size = cams, fps, size
        self.dir = os.path.join(out_dir, "video_frames")
        os.makedirs(self.dir, exist_ok=True)
        for f in os.listdir(self.dir):
            os.remove(os.path.join(self.dir, f))
        self.center = center or (SCENE.car_pos[0], SCENE.car_pos[1] - 0.3)
        self.height, self.width_m = height, width_m
        self.rows = []
        self.next_t = 0.0
        self.sim = None
        self.annot = None

    def create(self):
        """재생 전: 위 카메라 (아래를 봄, 영상 위쪽 = 월드 +Y)"""
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom
        st = omni.usd.get_context().get_stage()
        cam = UsdGeom.Camera.Define(st, "/World/RecCam/top")
        xf = UsdGeom.Xformable(cam)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(self.center[0], self.center[1], self.height))
        ha = 20.955
        cam.CreateHorizontalApertureAttr(ha)
        cam.CreateVerticalApertureAttr(ha * self.size[1] / self.size[0])
        cam.CreateFocalLengthAttr(float((ha / 2) / ((self.width_m / 2) / self.height)))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 100.0))
        rp = rep.create.render_product("/World/RecCam/top", self.size)
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach(rp)
        return "/World/RecCam/top"

    def attach(self, sim):
        self.sim = sim
        self.next_t = sim.t
        sim.after_update.append(self.tick)

    def tick(self):
        if self.sim.t + 1e-9 < self.next_t:
            return
        import omni.replicator.core as rep
        from PIL import Image
        self.next_t += 1.0 / self.fps
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        top = np.asarray(self.annot.get_data())
        wr = np.asarray(self.cams.cams["wrist"].annot["rgb"].get_data())
        if top.ndim != 3 or wr.ndim != 3 or top.size == 0 or wr.size == 0:
            return
        top, wr = top[..., :3].astype(np.uint8), wr[..., :3].astype(np.uint8)
        if wr.shape[:2] != top.shape[:2]:
            wr = np.asarray(Image.fromarray(wr).resize((top.shape[1], top.shape[0])))
        img = np.concatenate([top, wr], axis=1)
        i = len(self.rows)
        Image.fromarray(img).save(os.path.join(self.dir, f"{i:05d}.jpg"), quality=85)
        try:
            from mission.states import Executor
            stage = getattr(Executor, "last_stage", "") or ""
        except Exception:                              # noqa: BLE001
            stage = ""
        self.rows.append((i, round(self.sim.t, 2), stage))

    def finish(self):
        with open(os.path.join(self.dir, "index.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t", "stage"])
            w.writerows(self.rows)
        return len(self.rows)
