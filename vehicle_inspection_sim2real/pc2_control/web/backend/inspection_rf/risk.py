"""Decode the item prediction output and apply the inspection policy."""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

DEFAULT_WORKSPACE = "1213-qgwp3"
DEFAULT_WORKFLOW = (
    "isaac-sim-vehicle-detection-1-yolo11n-t1-visaac-sim-vehicle-detection-1-yolo11n-t1-logic"
)
CLASSES = {
    "sunfuel": ("danger", "썬연료", ("sunfuel", "sun_fuel", "썬연료", "썬 연료", "sunfuel_butane")),
    "dagger": ("danger", "도검류", ("dagger", "knife", "blade", "sword", "도검", "도검류", "대검", "칼")),
    "water_bottle": ("safe", "생수", ("water_bottle", "water", "water bottle", "생수", "생수병", "물")),
    "tissue_roll": ("safe", "티슈", ("tissue_roll", "tissue", "toilet paper", "toilet_paper",
                                     "티슈", "휴지", "두루마리 휴지")),
}


def normalize(label):
    label = unicodedata.normalize("NFKC", label).casefold()
    return re.sub(r"[\s_-]+", "", label)


ALIASES = {normalize(a): name for name, (_, _, aliases) in CLASSES.items() for a in aliases}


class InspectionError(ValueError):
    pass


def pixel_geometry(row):
    def values(data, fields):
        try:
            result = [float(data[field]) for field in fields]
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        return result if all(math.isfinite(x) and abs(x) <= 100_000 for x in result) else None

    box = values(row, ("x", "y", "width", "height"))
    if box is not None and min(box[2:]) <= 0:
        box = None
    points = row.get("points")
    outline = [values(p, ("x", "y")) for p in points] if isinstance(points, list) and 3 <= len(points) <= 4096 else []
    return {"bbox": box, "outline": outline if outline and all(outline) else None}


def classify_output(response, output_name="predictions", min_confidence=0.35):
    if not isinstance(response, list) or len(response) != 1 or not isinstance(response[0], dict):
        raise InspectionError("워크플로 응답에서 이미지 한 장의 결과를 확인할 수 없습니다.")
    value = response[0].get(output_name)
    image = value.get("image") if isinstance(value, dict) else response[0].get("image")
    image_size = [image.get("width"), image.get("height")] if isinstance(image, dict) else None
    if image_size is not None and not all(type(v) is int and v > 0 for v in image_size):
        image_size = None
    if isinstance(value, dict):
        value = value.get("predictions")
    if not isinstance(value, list):
        raise InspectionError("워크플로 출력에 물품 predictions 배열이 없습니다.")
    detections = []
    robot_detections = []
    unknown = set()
    uncertain_danger = False
    for row in value:
        if not isinstance(row, dict) or not isinstance(row.get("class"), str):
            raise InspectionError("예측 항목에서 클래스명을 확인할 수 없습니다.")
        label = row["class"].strip()
        canonical = ALIASES.get(normalize(label))
        if canonical is None:
            unknown.add(label[:100] or "(클래스명 없음)")
            continue
        try:
            score = float(row["confidence"])
        except (KeyError, ValueError, TypeError):
            raise InspectionError("예측 항목에서 신뢰도를 확인할 수 없습니다.") from None
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise InspectionError("예측 신뢰도가 0~1 범위를 벗어났습니다.")
        level, title, _ = CLASSES[canonical]
        if score < min_confidence:
            uncertain_danger |= level == "danger"
            continue
        detection = {"class": canonical, "label_ko": title, "level": level, "confidence": score}
        detections.append(detection)
        robot_detections.append({**detection, **pixel_geometry(row)})
    if any(d["level"] == "danger" for d in detections):
        decision, reason = "danger", "위험 물품을 감지했습니다."
    elif unknown:
        decision, reason = "undetermined", "안전·위험에 매핑되지 않은 클래스가 반환됐습니다."
    elif uncertain_danger:
        decision, reason = "undetermined", "위험 물품 후보의 신뢰도가 기준보다 낮습니다."
    elif detections:
        decision, reason = "safe", "이 화면에서 안전 물품만 감지했습니다."
    else:
        decision, reason = "undetermined", "확인된 검사 대상 물품이 없습니다."
    return {"decision": decision, "reason": reason, "detections": detections,
            "unmapped_classes": sorted(unknown), "uncertain_danger": uncertain_danger,
            "robot": {"detections": robot_detections, "image_size": image_size}}


@dataclass(frozen=True)
class Workflow:
    client: object
    workspace: str
    workflow: str
    output_name: str
    confidence: float

    @classmethod
    def from_env(cls):
        from inference_sdk import InferenceConfiguration, InferenceHTTPClient

        key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not key:
            raise InspectionError("ROBOFLOW_API_KEY를 설정하세요.")
        confidence = float(os.environ.get("INSPECTION_MIN_CONFIDENCE", "0.35"))
        if not 0 < confidence <= 1:
            raise InspectionError("INSPECTION_MIN_CONFIDENCE는 0 초과 1 이하로 설정하세요.")
        client = InferenceHTTPClient(
            api_url=os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com"),
            api_key=key,
        ).configure(InferenceConfiguration(api_key_transport="header"))
        return cls(client, os.getenv("ROBOFLOW_WORKSPACE", DEFAULT_WORKSPACE),
                   os.getenv("ROBOFLOW_WORKFLOW_ID", DEFAULT_WORKFLOW),
                   os.getenv("ROBOFLOW_PREDICTIONS_KEY", "predictions"), confidence)

    def inspect(self, jpeg):
        with TemporaryDirectory(prefix="stretch-inspection-") as directory:
            image = Path(directory, "wrist.png" if jpeg.startswith(b"\x89PNG\r\n\x1a\n") else "wrist.jpg")
            image.write_bytes(jpeg)
            try:
                response = self.client.run_workflow(
                    workspace_name=self.workspace,
                    workflow_id=self.workflow,
                    images={"image": str(image)},
                    use_cache=True,
                )
            except Exception as error:
                status = getattr(error, "status_code", None) or getattr(
                    getattr(error, "response", None), "status_code", None
                )
                suffix = f" (HTTP {status})" if isinstance(status, int) else ""
                raise InspectionError("Roboflow 워크플로 요청에 실패했습니다" + suffix + ".") from None
        return classify_output(response, self.output_name, self.confidence)
