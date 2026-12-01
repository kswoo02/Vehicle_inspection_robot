"""inspection_rf/risk.py (팀 Roboflow 판정) 응답 해석 시험. 실행: python3 -I /home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/pc2_control/web/backend/inspection_rf/test_inspection_rf.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from risk import classify_output  # noqa: E402


def resp(preds, w=640, h=480):
    return [{"predictions": {"image": {"width": w, "height": h}, "predictions": preds}}]


def test_danger_and_safe():
    r = classify_output(resp([
        {"class": "Dagger", "confidence": 0.9, "x": 300, "y": 200, "width": 40, "height": 80},
        {"class": "water bottle", "confidence": 0.8, "x": 100, "y": 100, "width": 30, "height": 60,
         "points": [{"x": 90, "y": 70}, {"x": 110, "y": 70}, {"x": 110, "y": 130}]},
    ]))
    assert r["decision"] == "danger"
    assert [(d["class"], d["level"]) for d in r["detections"]] == [("dagger", "danger"), ("water_bottle", "safe")]
    rob = r["robot"]["detections"]
    assert rob[0]["bbox"] == [300.0, 200.0, 40.0, 80.0] and rob[0]["outline"] is None
    assert rob[1]["outline"] == [[90.0, 70.0], [110.0, 70.0], [110.0, 130.0]]
    assert r["robot"]["image_size"] == [640, 480]


def test_safe_only_low_conf_unknown():
    assert classify_output(resp([{"class": "생수", "confidence": 0.7}]))["decision"] == "safe"
    low = classify_output(resp([{"class": "sunfuel", "confidence": 0.2}]))
    assert low["decision"] == "undetermined" and low["uncertain_danger"] and low["detections"] == []
    unk = classify_output(resp([{"class": "cat", "confidence": 0.9}]))
    assert unk["decision"] == "undetermined" and unk["unmapped_classes"] == ["cat"]
    assert classify_output(resp([]))["decision"] == "undetermined"


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
    print("ALL OK")
