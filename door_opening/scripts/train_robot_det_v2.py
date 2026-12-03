"""robot_det 재학습: Stretch 4 새 도색(inspection livery, 2026-12-01) 데이터 2000장 (.venv_yolo 에서 실행).
시작 가중치 = 기존 팀 robot_det (yolo11s detect, 'stretch' 1클래스) -> 새 외관으로 미세조정. 설정은 팀 원본과 같게 (60 에폭, 640, batch 8).
    env -u LD_LIBRARY_PATH /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/.venv_yolo/bin/python ~/door_opening/scripts/train_robot_det_v2.py
결과: ~/door_opening/models/robot_det_v2/weights/best.pt
"""
from ultralytics import YOLO

BASE = "/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/shared/models/team_v1/robot_det/best.pt"
DATA = "/home/rokey/door_opening/dataset_v2/yolo/robot_following/data.yaml"

if __name__ == "__main__":
    m = YOLO(BASE)
    m.train(data=DATA, epochs=60, imgsz=640, batch=8, device=0, workers=4,
            project="/home/rokey/door_opening/models", name="robot_det_v2", exist_ok=True,
            fliplr=0.5, hsv_v=0.4, mosaic=1.0, close_mosaic=10, patience=20, plots=True, verbose=False)
    r = m.val(data=DATA, split="test", device=0, verbose=False)
    print("TEST box mAP50: %.3f  mAP50-95: %.3f  P: %.3f  R: %.3f" % (r.box.map50, r.box.map, r.box.mp, r.box.mr))
