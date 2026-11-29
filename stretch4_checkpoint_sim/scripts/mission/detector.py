"""위험 물품 검출 인터페이스 [확정 2026-11-29]: detect(rgb, depth, cam) -> [ {class, mask, score} ]

구현 두 개, config.DETECTOR 로 고름:
  "yolo"         : 손목 RGB -> YOLO 분할 (별도 가상환경 subprocess). 실패·시간 초과는 DetectorError (호출 쪽 [FAIL], 재시도 없음)
  "ground_truth" : 손목 카메라 인스턴스 분할에서 물품 prim 의 보이는 픽셀 (가려진 부분 자동 제외). min_px 이상이면 score 1.0
위치 추정은 어느 쪽이든 마스크 + 깊이로 계산 (정답 좌표를 쓰지 않음).
"""
import os
import subprocess

import numpy as np

from stretch_safe.config import HAZARD_DETECT, HAZARD_CLASSES, GT_DETECT, SCENE, DETECTOR


class DetectorError(RuntimeError):
    pass


class Detector:
    """인터페이스. 반환 원소: dict(class=str, mask=bool HxW, score=float)"""
    name = "base"

    def detect(self, rgb, depth, cam, tag=None):
        raise NotImplementedError


class YoloDetector(Detector):
    name = "yolo"

    def detect(self, rgb, depth, cam, tag=None):
        return [dict({"class": d["cls"], "mask": d["mask"], "score": d["conf"]}) for d in self(dict(rgb=rgb, depth=depth), tag)]

    def __init__(self, out_dir, cfg=HAZARD_DETECT, classes=None, log=print):
        self.cfg, self.log = cfg, log
        self.classes = list(HAZARD_CLASSES if classes is None else classes)
        self.io = os.path.join(out_dir, cfg.io_subdir)
        os.makedirs(self.io, exist_ok=True)
        self.n = 0
        self.last = None             # 마지막 호출 결과 (로그용)

    def __call__(self, frame, tag=None):
        """frame: dict(rgb, depth). 반환: [dict(cls, conf, mask(bool HxW), px)]  위험 클래스이고 min_mask_px 이상만. 없으면 []"""
        from PIL import Image
        self.n += 1
        tag = tag or f"det{self.n:03d}"
        img, out = os.path.join(self.io, f"{tag}_rgb.png"), os.path.join(self.io, f"{tag}_pred.npz")
        Image.fromarray(np.asarray(frame["rgb"]).astype(np.uint8)).save(img)
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")}
        env["HOME"] = os.path.expanduser("~")
        cmd = [self.cfg.python, self.cfg.script, self.cfg.weights, img, out, str(self.cfg.conf)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=self.cfg.timeout_s)
        except subprocess.TimeoutExpired:
            raise DetectorError(f"YOLO 시간 초과 {self.cfg.timeout_s:.0f} s ({tag})")
        except OSError as e:
            raise DetectorError(f"YOLO 실행 불가: {e!r}")
        if r.returncode != 0:
            raise DetectorError(f"YOLO 종료 코드 {r.returncode}: {r.stderr.strip()[-600:]}")
        z = np.load(out)
        names = [str(n) for n in z["names"]]
        dets = []
        for m, c, cf in zip(z["masks"], z["cls"], z["conf"]):
            name = names[int(c)]
            px = int(m.sum())
            if name in self.classes and px >= self.cfg.min_mask_px:
                dets.append(dict(cls=name, conf=round(float(cf), 3), mask=m.astype(bool), px=px))
        self.last = dict(tag=tag, stdout=r.stdout.strip(), hazards=[(d["cls"], d["conf"], d["px"]) for d in dets])
        self.log(f"[검출] {tag}: {self.last['stdout']} -> 위험 {self.last['hazards']}")
        return dets


class GroundTruthDetector(Detector):
    """cam: RgbdCamera.read() 결과 dict 의 "instance" (id 영상, id -> prim 경로) 를 받음"""
    name = "ground_truth"

    def __init__(self, cfg=GT_DETECT, scene=SCENE, classes=None, log=print):
        self.cfg, self.log = cfg, log
        self.classes = list(HAZARD_CLASSES if classes is None else classes)
        self.prims = {}                                # 물품 prim 경로 -> 클래스
        for name, it in scene.items.items():
            for key, cls in cfg.class_of_asset:
                if key in it[0] and cls in self.classes:
                    self.prims[f"{cfg.item_root}/{name}"] = cls
        self.last = None

    def detect(self, rgb, depth, cam, tag=None):
        if cam is None or "instance" not in cam:
            raise DetectorError("정답 분할 영상 없음 (손목 카메라에 %s 애노테이터 필요)" % self.cfg.annotator)
        ids, id2path = cam["instance"]
        dets, seen = [], []
        for root, cls in self.prims.items():
            hit = [int(k) for k, p in id2path.items() if str(p) == root or str(p).startswith(root + "/")]
            mask = np.isin(ids, hit) if hit else np.zeros(ids.shape, bool)
            px = int(mask.sum())
            if px:
                seen.append((root.split("/")[-1], px))
            if px >= self.cfg.min_px:
                dets.append({"class": cls, "mask": mask, "score": 1.0, "prim": root})
        self.last = dict(tag=tag, visible=seen, hazards=[(d["class"], d["prim"].split("/")[-1], int(d["mask"].sum())) for d in dets])
        self.log(f"[검출 GT] {tag}: 보이는 물품 px {seen} -> 검출 (>= {self.cfg.min_px} px) {self.last['hazards']}")
        return dets


def split_cut(dets, edge_px):
    """[확정 2026-11-29] 마스크가 화면 가장자리 edge_px 안에 닿는 검출을 분리. 반환 (온전한 것, 잘린 것)"""
    keep, cut = [], []
    for d in dets:
        m = np.asarray(d["mask"], bool)
        e = edge_px
        touches = m[:e, :].any() or m[-e:, :].any() or m[:, :e].any() or m[:, -e:].any()
        (cut if touches else keep).append(d)
    return keep, cut


def make_detector(out_dir, kind=DETECTOR, log=print):
    if kind == "ground_truth":
        return GroundTruthDetector(log=log)
    if kind == "yolo":
        return YoloDetector(out_dir, log=log)
    raise ValueError("DETECTOR = %r (ground_truth | yolo)" % kind)
