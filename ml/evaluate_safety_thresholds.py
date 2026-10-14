from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import yaml

from laboratory_monitoring.constants import SAFETY_CLASSES
from laboratory_monitoring.dataset_validation import collect_images, label_path


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Sweep confidence thresholds for a trained safety YOLO detector."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace
        / "ml"
        / "artifacts"
        / "lab-monitor"
        / "safety-public-seed"
        / "threshold-evaluation.json",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument(
        "--thresholds",
        default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.60,0.70,0.80",
    )
    parser.add_argument("--update-config", type=Path)
    return parser.parse_args()


def resolve_root(value: object, base: Path) -> Path:
    if not isinstance(value, str):
        raise ValueError("data.yaml path must be a string")
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def validation_images(data_yaml: Path) -> list[Path]:
    raw = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, Mapping):
        raise ValueError("data.yaml must contain a mapping")
    root = resolve_root(raw.get("path", "."), data_yaml.parent)
    return collect_images(raw.get("val"), root)


def ground_truth(path: Path) -> list[dict[str, float | int]]:
    annotation = label_path(path)
    if not annotation.is_file():
        return []
    boxes: list[dict[str, float | int]] = []
    for line in annotation.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if not fields:
            continue
        class_id = int(fields[0])
        center_x, center_y, width, height = (float(value) for value in fields[1:])
        boxes.append(
            {
                "class_id": class_id,
                "x1": center_x - width / 2,
                "y1": center_y - height / 2,
                "x2": center_x + width / 2,
                "y2": center_y + height / 2,
            }
        )
    return boxes


def iou(left: Mapping[str, float | int], right: Mapping[str, float | int]) -> float:
    x1 = max(float(left["x1"]), float(right["x1"]))
    y1 = max(float(left["y1"]), float(right["y1"]))
    x2 = min(float(left["x2"]), float(right["x2"]))
    y2 = min(float(left["y2"]), float(right["y2"]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left["x2"]) - float(left["x1"])) * max(
        0.0, float(left["y2"]) - float(left["y1"])
    )
    right_area = max(0.0, float(right["x2"]) - float(right["x1"])) * max(
        0.0, float(right["y2"]) - float(right["y1"])
    )
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def score_class(
    samples: list[dict[str, object]], class_id: int, threshold: float, iou_threshold: float
) -> dict[str, float | int]:
    tp = 0
    fp = 0
    fn = 0
    negative_images = 0
    false_positive_negative_images = 0
    for sample in samples:
        truth = [
            item
            for item in sample["truth"]  # type: ignore[index]
            if int(item["class_id"]) == class_id
        ]
        predictions = sorted(
            (
                item
                for item in sample["predictions"]  # type: ignore[index]
                if int(item["class_id"]) == class_id
                and float(item["confidence"]) >= threshold
            ),
            key=lambda item: float(item["confidence"]),
            reverse=True,
        )
        if not truth:
            negative_images += 1
            if predictions:
                false_positive_negative_images += 1
        matched: set[int] = set()
        for prediction in predictions:
            candidates = [
                (index, iou(prediction, target))
                for index, target in enumerate(truth)
                if index not in matched
            ]
            best = max(candidates, key=lambda item: item[1], default=None)
            if best and best[1] >= iou_threshold:
                matched.add(best[0])
                tp += 1
            else:
                fp += 1
        fn += len(truth) - len(matched)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "truePositive": tp,
        "falsePositive": fp,
        "falseNegative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "negativeImages": negative_images,
        "falsePositiveNegativeImages": false_positive_negative_images,
        "negativeImageFalsePositiveRate": (
            false_positive_negative_images / negative_images if negative_images else 0.0
        ),
    }


def recommend(
    rows: list[dict[str, float | int]], precision_floor: float, recall_floor: float
) -> dict[str, float | int]:
    qualified = [
        row
        for row in rows
        if float(row["precision"]) >= precision_floor
        and float(row["recall"]) >= recall_floor
        and float(row["negativeImageFalsePositiveRate"]) <= 0.05
    ]
    pool = qualified or rows
    result = dict(max(
        pool,
        key=lambda row: (
            float(row["f1"]),
            float(row["precision"]),
            -float(row["threshold"]),
        ),
    ))
    result["precisionFloor"] = precision_floor
    result["recallFloor"] = recall_floor
    result["meetsPolicy"] = bool(qualified)
    return result


def update_config(path: Path, recommendations: dict[str, dict[str, float | int]]) -> None:
    config = json.loads(path.read_text(encoding="utf-8"))
    classes = config.get("classes")
    if not isinstance(classes, list):
        raise ValueError("detector config classes are invalid")
    for item in classes:
        if not isinstance(item, dict):
            continue
        prompt = item.get("prompt")
        recommendation = recommendations.get(str(prompt))
        if recommendation:
            item["minimumConfidence"] = recommendation["threshold"]
            item["enabled"] = recommendation["meetsPolicy"]
    config["thresholdCalibration"] = {
        "source": "threshold-evaluation.json",
        "iou": 0.5,
        "policy": "per-class precision and recall floors plus <=5% false-positive negative images",
        "disabledClassesFallBackToGenericDetector": True,
    }
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    thresholds = sorted({float(value) for value in args.thresholds.split(",")})
    if any(value <= 0 or value >= 1 for value in thresholds):
        raise ValueError("thresholds must be between 0 and 1")
    data = args.data.resolve()
    images = validation_images(data)

    from ultralytics import YOLO

    model = YOLO(str(args.model.resolve()))
    results = model.predict(
        source=[str(path) for path in images],
        imgsz=args.imgsz,
        conf=min(0.01, thresholds[0]),
        iou=0.7,
        max_det=100,
        device=args.device,
        verbose=False,
        stream=False,
    )
    samples: list[dict[str, object]] = []
    for image, result in zip(images, results):
        predictions: list[dict[str, float | int]] = []
        if result.boxes is not None:
            classes = result.boxes.cls.cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            boxes = result.boxes.xyxyn.cpu().tolist()
            for class_id, confidence, box in zip(classes, confidences, boxes):
                predictions.append(
                    {
                        "class_id": int(class_id),
                        "confidence": float(confidence),
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3]),
                    }
                )
        samples.append(
            {"image": str(image), "truth": ground_truth(image), "predictions": predictions}
        )

    evaluations: dict[str, list[dict[str, float | int]]] = {}
    recommendations: dict[str, dict[str, float | int]] = {}
    precision_floors = {0: 0.85, 1: 0.90}
    recall_floors = {0: 0.40, 1: 0.50}
    for class_id, class_name in enumerate(SAFETY_CLASSES):
        rows = [score_class(samples, class_id, threshold, args.iou) for threshold in thresholds]
        evaluations[class_name] = rows
        recommendations[class_name] = recommend(
            rows, precision_floors[class_id], recall_floors[class_id]
        )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": str(args.model.resolve()),
        "data": str(data),
        "images": len(images),
        "iouThreshold": args.iou,
        "evaluations": evaluations,
        "recommendations": recommendations,
        "warning": "Recommendations remain provisional until tested on independent laboratory-camera positives.",
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.update_config:
        update_config(args.update_config.resolve(), recommendations)
    print(json.dumps({"output": str(output), "recommendations": recommendations}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
