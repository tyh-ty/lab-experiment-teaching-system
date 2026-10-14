from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import onnxruntime as ort


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run an exported YOLO detector with the same letterbox, threshold, "
            "geometry filtering, and class-aware NMS used by the browser worker."
        )
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--label",
        action="append",
        default=[],
        help="Requested browser label. Repeat for multiple labels; omit for all classes.",
    )
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def image_paths(inputs: Iterable[Path]) -> list[Path]:
    discovered: list[Path] = []
    for raw_path in inputs:
        path = raw_path.resolve()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            discovered.append(path)
        elif path.is_dir():
            discovered.extend(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES
            )
        else:
            raise FileNotFoundError(path)
    unique = {path.resolve(): path.resolve() for path in discovered}
    return sorted(unique.values(), key=lambda path: str(path).lower())


def selected_class_ids(config: dict[str, Any], labels: list[str]) -> set[int]:
    if not labels:
        return {int(class_config["id"]) for class_config in config["classes"]}
    requested = set(labels)
    selected: set[int] = set()
    for class_config in config["classes"]:
        names = {str(class_config["prompt"]), *map(str, class_config.get("aliases", []))}
        if requested.intersection(names):
            selected.add(int(class_config["id"]))
    return selected


def geometry_passes(class_config: dict[str, Any], box: np.ndarray) -> bool:
    width = float(box[2] - box[0])
    height = float(box[3] - box[1])
    if width <= 0 or height <= 0:
        return False
    geometry = class_config.get("geometry", {})
    area = width * height
    aspect = width / height
    elongation = max(aspect, 1 / aspect)
    return (
        float(geometry.get("minAreaRatio", 0))
        <= area
        <= float(geometry.get("maxAreaRatio", 1))
        and float(geometry.get("minAspectRatio", 0))
        <= aspect
        <= float(geometry.get("maxAspectRatio", 100))
        and float(geometry.get("minElongation", 1))
        <= elongation
        <= float(geometry.get("maxElongation", 100))
    )


def intersection_over_union(left: np.ndarray, right: np.ndarray) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2] - left[0])) * max(
        0.0, float(left[3] - left[1])
    )
    right_area = max(0.0, float(right[2] - right[0])) * max(
        0.0, float(right[3] - right[1])
    )
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def infer_image(
    session: ort.InferenceSession,
    config: dict[str, Any],
    path: Path,
    selected_ids: set[int],
    requested_labels: list[str],
    requested_threshold: float,
) -> list[dict[str, Any]]:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    height, width = image.shape[:2]
    input_size = int(config["input"]["size"])
    scale = min(input_size / width, input_size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    pad_x = (input_size - resized_width) // 2
    pad_y = (input_size - resized_height) // 2
    pad_value = int(config["input"].get("padValue", 114))
    canvas = np.full((input_size, input_size, 3), pad_value, dtype=np.uint8)
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    tensor = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None] / 255.0
    input_name = config["input"].get("name") or session.get_inputs()[0].name
    output_name = config["output"].get("name") or session.get_outputs()[0].name
    output = session.run([output_name], {input_name: tensor})[0]
    if output.ndim != 3 or output.shape[0] != 1:
        raise ValueError(f"Unexpected output shape: {output.shape}")
    values = output[0]
    classes = config["classes"]
    expected_channels = 4 + len(classes)
    if values.shape[0] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} output channels, received {values.shape[0]}"
        )

    label_by_id: dict[int, str] = {}
    for class_config in classes:
        class_id = int(class_config["id"])
        names = [str(class_config["prompt"]), *map(str, class_config.get("aliases", []))]
        label_by_id[class_id] = next(
            (label for label in requested_labels if label in names), names[0]
        )

    candidates: list[tuple[float, int, np.ndarray]] = []
    candidate_count = values.shape[1]
    for candidate_index in range(candidate_count):
        scores = values[4:, candidate_index]
        class_id = int(scores.argmax())
        score = float(scores[class_id])
        if class_id not in selected_ids:
            continue
        class_config = classes[class_id]
        threshold = max(
            float(config.get("defaultConfidenceThreshold", 0)),
            float(class_config.get("minimumConfidence", 0)),
            clamp(requested_threshold, 0.001, 0.99),
        )
        if score < threshold:
            continue
        center_x, center_y, box_width, box_height = map(
            float, values[:4, candidate_index]
        )
        box = np.array(
            [
                clamp((center_x - box_width / 2 - pad_x) / scale / width),
                clamp((center_y - box_height / 2 - pad_y) / scale / height),
                clamp((center_x + box_width / 2 - pad_x) / scale / width),
                clamp((center_y + box_height / 2 - pad_y) / scale / height),
            ],
            dtype=np.float32,
        )
        if geometry_passes(class_config, box):
            candidates.append((score, class_id, box))

    candidates.sort(reverse=True, key=lambda item: item[0])
    kept: list[tuple[float, int, np.ndarray]] = []
    iou_threshold = float(config.get("nms", {}).get("iouThreshold", 0.45))
    max_detections = int(config.get("nms", {}).get("maxDetections", 12))
    for candidate in candidates:
        if any(
            candidate[1] == existing[1]
            and intersection_over_union(candidate[2], existing[2]) > iou_threshold
            for existing in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) >= max_detections:
            break

    return [
        {
            "label": label_by_id[class_id],
            "classId": class_id,
            "score": round(score, 6),
            "bbox": [round(float(value), 6) for value in box],
            "areaRatio": round(float((box[2] - box[0]) * (box[3] - box[1])), 6),
            "aspectRatio": round(float((box[2] - box[0]) / (box[3] - box[1])), 6),
        }
        for score, class_id, box in kept
    ]


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    config_path = args.config.resolve()
    paths = image_paths(args.images)
    if not paths:
        raise ValueError("No images found")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selected_ids = selected_class_ids(config, args.label)
    if not selected_ids:
        raise ValueError(f"Requested labels are not covered by the config: {args.label}")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    results = [
        {
            "image": str(path),
            "detections": infer_image(
                session,
                config,
                path,
                selected_ids,
                args.label,
                args.threshold,
            ),
        }
        for path in paths
    ]
    images_with_detections = sum(bool(item["detections"]) for item in results)
    payload = {
        "model": str(model_path),
        "config": str(config_path),
        "requestedLabels": args.label,
        "requestedThreshold": args.threshold,
        "imageCount": len(results),
        "imagesWithDetections": images_with_detections,
        "detections": sum(len(item["detections"]) for item in results),
        "results": results,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
