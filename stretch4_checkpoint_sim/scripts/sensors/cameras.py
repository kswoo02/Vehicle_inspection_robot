"""RGB-D 카메라 (팀원 문열기 프로젝트 auto_sim.setup_cams / capture 를 전역 변수 없이 옮김)

- 머리: camera_center_optical_link, 손목: gripper_stereo_camera_color_optical_frame (없으면 gripper_camera_link)
- 광학 프레임(z 앞, y 아래) -> USD 카메라(-z 앞, y 위): X 축 180° 회전
- 영상: rgb + distance_to_image_plane (omni.replicator 애노테이터)
"""
import numpy as np

from stretch_safe.config import CAMERAS, NAMES


class RgbdCamera:
    def __init__(self, name, prim_path, rp, annot):
        self.name, self.prim_path, self.rp, self.annot = name, prim_path, rp, annot

    def read(self):
        rgb = np.asarray(self.annot["rgb"].get_data())
        depth = np.asarray(self.annot["depth"].get_data()).astype(np.float32)
        out = dict(rgb=rgb[..., :3].copy() if rgb.ndim == 3 else rgb, depth=depth.copy())
        if "instance" in self.annot:                   # 정답 분할 (ground_truth 검출기용): id 영상 + id -> prim 경로
            d = self.annot["instance"].get_data()
            out["instance"] = (np.asarray(d["data"]).copy(), dict(d["info"].get("idToLabels", {})))
        return out


class RgbdCameras:
    """정지(재생 전) 상태에서 생성. capture() 는 렌더만 돌려 영상을 받음"""

    def __init__(self, robot_root, spec=CAMERAS, names=NAMES, instance=(), instance_annotator="instance_id_segmentation_fast"):
        self.root, self.spec, self.names = robot_root, spec, names
        self.instance, self.instance_annotator = tuple(instance), instance_annotator   # 정답 분할을 붙일 카메라 이름
        self.cams = {}

    def _find_link(self, stage, candidates):
        from pxr import Usd
        for name in candidates:
            for p in Usd.PrimRange(stage.GetPrimAtPath(self.root)):
                if p.GetName() == name:
                    return str(p.GetPath())
        raise KeyError("카메라 프레임 없음: %s" % (candidates,))

    def create(self):
        import carb
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom
        stage = omni.usd.get_context().get_stage()
        carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
        s = self.spec
        frames = {"head": (self.names.head_camera_frame,), "wrist": self.names.wrist_camera_frames}
        for name, cand in frames.items():
            link = self._find_link(stage, cand)
            path = link + "/rgbd"
            cam = UsdGeom.Camera.Define(stage, path)
            xf = UsdGeom.Xformable(cam)
            xf.ClearXformOpOrder()
            xf.AddRotateXOp().Set(180.0)
            cam.CreateFocalLengthAttr(float(s.focal_mm))
            cam.CreateHorizontalApertureAttr(s.h_aperture_mm)
            cam.CreateVerticalApertureAttr(s.h_aperture_mm * s.height / s.width)
            cam.CreateClippingRangeAttr(Gf.Vec2f(*s.clip))
            rp = rep.create.render_product(path, (s.width, s.height))
            an = {"rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
                  "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")}
            if name in self.instance:
                an["instance"] = rep.AnnotatorRegistry.get_annotator(self.instance_annotator)
            for a in an.values():
                a.attach(rp)
            self.cams[name] = RgbdCamera(name, path, rp, an)
        return {n: c.prim_path for n, c in self.cams.items()}

    def capture(self, names=("head", "wrist"), rt_subframes=4):
        """렌더를 한 번 돌리고 영상을 읽음 (독립 실행 스크립트용 동기 방식)"""
        import omni.replicator.core as rep
        rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0, pause_timeline=False)
        return {n: self.cams[n].read() for n in names}

    @staticmethod
    def save(frames, out_dir, tag):
        import os
        from PIL import Image
        os.makedirs(out_dir, exist_ok=True)
        paths = []
        for n, f in frames.items():
            if "instance" in f:                        # 정답 인스턴스 분할: id 영상 + id -> prim 경로 (YOLO 학습 라벨용)
                import json
                np.save(os.path.join(out_dir, f"{tag}_{n}_instance.npy"), f["instance"][0])
                with open(os.path.join(out_dir, f"{tag}_{n}_instance_labels.json"), "w") as fh:
                    json.dump({str(k): str(v) for k, v in f["instance"][1].items()}, fh, ensure_ascii=False)
            p_rgb = os.path.join(out_dir, f"{tag}_{n}_rgb.png")
            Image.fromarray(f["rgb"].astype(np.uint8)).save(p_rgb)
            d = np.nan_to_num(f["depth"], nan=0.0, posinf=0.0)
            vis = (np.clip(d / 4.0, 0, 1) * 255).astype(np.uint8)
            p_d = os.path.join(out_dir, f"{tag}_{n}_depth.png")
            Image.fromarray(vis).save(p_d)
            np.save(os.path.join(out_dir, f"{tag}_{n}_depth.npy"), f["depth"])
            paths += [p_rgb, p_d]
        return paths
