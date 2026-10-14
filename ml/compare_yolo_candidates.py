from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare YOLO checkpoints on validation, hard negatives, and positives."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--negative-images", type=Path, required=True)
    parser.add_argument("--positive-images", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Candidate in NAME=PATH form; repeat for multiple candidates.",
    )
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--max-area-ratio", type=float, default=0.2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def parse_models(values: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --model value: {value}")
        name, raw_path = value.split("=", 1)
        path = Path(raw_path).resolve()
        if not name.strip() or not path.is_file():
            raise ValueError(f"Invalid --model value: {value}")
        parsed.append((name.strip(), path))
    return parsed


def images(path: Path) -> list[Path]:
    root = path.resolve()
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(
        candidate
        for candidate in root.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES
    )


def accepted_pendulum_stand_images(
    model: YOLO,
    paths: list[Path],
    confidence: float,
    max_area_ratio: float,
    device: str,
) -> dict[str, object]:
    accepted_images = 0
    best_scores: list[float] = []
    results = model.predict(
        [str(path) for path in paths],
        imgsz=640,
        conf=0.001,
        iou=0.45,
        max_det=12,
        device=device,
        verbose=False,
    )
    for result in results:
        image_accepted = False
        image_height, image_width = result.orig_shape
        for class_id, score, box in zip(
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.xyxy.tolist(),
        ):
            if int(class_id) != 0 or float(score) < confidence:
                continue
            width = max(0.0, float(box[2] - box[0])) / image_width
            height = max(0.0, float(box[3] - box[1])) / image_height
            area_ratio = width * height
            if area_ratio > max_area_ratio:
                continue
            image_accepted = True
            best_scores.append(float(score))
        accepted_images += int(image_accepted)
    return {
        "images": len(paths),
        "acceptedImages": accepted_images,
        "acceptanceRate": accepted_images / max(1, len(paths)),
        "meanAcceptedScore": (
            sum(best_scores) / len(best_scores) if best_scores else None
        ),
    }


def main() -> None:
    args = parse_args()
    negative_paths = images(args.negative_images)
    positive_paths = images(args.positive_images)
    report: dict[str, object] = {
        "data": str(args.data.resolve()),
        "confidence": args.confidence,
        "maxAreaRatio": args.max_area_ratio,
        "candidates": {},
    }
    candidates: dict[str, object] = {}
    for name, path in parse_models(args.model):
        model = YOLO(str(path))
        validation = model.val(
            data=str(args.data.resolve()),
            imgsz=640,
            batch=8,
            device=args.device,
            workers=0,
            plots=False,
            verbose=False,
            project=str((Path("output") / "equipment-hard-negative-round1" / "candidate-val").resolve()),
            name=name,
            exist_ok=True,
        )
        candidates[name] = {
            "path": str(path),
            "validation": {
                key: float(value)
                for key, value in validation.results_dict.items()
                if key.startswith("metrics/") or key == "fitness"
            },
            "negatives": accepted_pendulum_stand_images(
                model,
                negative_paths,
                args.confidence,
                args.max_area_ratio,
                args.device,
            ),
            "positives": accepted_pendulum_stand_images(
                model,
                positive_paths,
                args.confidence,
                args.max_area_ratio,
                args.device,
            ),
        }
    report["candidates"] = candidates
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
