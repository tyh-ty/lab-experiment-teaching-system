from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLOE, YOLOWorld


DEFAULT_CLASSES = [
    "laboratory support stand",
    "retort stand",
    "pendulum apparatus",
    "pendulum bob",
    "metal ball",
    "meter ruler",
    "meter stick",
    "vernier caliper",
    "dial stopwatch",
    "stopwatch",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe YOLO-World prompts on pendulum experiment frames."
    )
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        help=(
            "Optional dataset review manifest. Every unique source_image row is "
            "added to the positional image list."
        ),
    )
    parser.add_argument("--source-filter", help="Keep paths containing this text.")
    parser.add_argument("--frame-min", type=int)
    parser.add_argument("--frame-max", type=int)
    parser.add_argument(
        "--crop",
        help="Optional x1,y1,x2,y2 crop. JSON boxes are mapped back to the original image.",
    )
    parser.add_argument("--model", default="yolov8s-worldv2.pt")
    parser.add_argument(
        "--architecture",
        choices=("world", "yoloe"),
        default="world",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.08)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    return parser.parse_args()


def resolve_images(args: argparse.Namespace) -> list[Path]:
    images = list(args.images)
    if args.manifest_csv is not None:
        with args.manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                source_image = row.get("source_image", "").strip()
                if source_image:
                    images.append(Path(source_image))

    unique_images: list[Path] = []
    seen: set[str] = set()
    for image in images:
        if args.source_filter and args.source_filter.lower() not in str(image).lower():
            continue
        match = __import__("re").search(r"frame_(\d+)$", image.stem)
        frame_index = int(match.group(1)) if match else None
        if args.frame_min is not None and (
            frame_index is None or frame_index < args.frame_min
        ):
            continue
        if args.frame_max is not None and (
            frame_index is None or frame_index > args.frame_max
        ):
            continue
        key = str(image.resolve()).lower()
        if key not in seen:
            unique_images.append(image)
            seen.add(key)
    if not unique_images:
        raise ValueError("provide positional images or --manifest-csv")
    return unique_images


def parse_crop(value: str | None) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--crop expects x1,y1,x2,y2")
    x1, y1, x2, y2 = parts
    if x2 <= x1 or y2 <= y1:
        raise ValueError("--crop must have x2>x1 and y2>y1")
    return x1, y1, x2, y2


def main() -> None:
    args = parse_args()
    images = resolve_images(args)
    requested_crop = parse_crop(args.crop)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLOE(args.model) if args.architecture == "yoloe" else YOLOWorld(args.model)
    model.set_classes(args.classes)
    sources: list[str | object] = []
    offsets: list[tuple[int, int]] = []
    if requested_crop is None:
        sources = [str(path) for path in images]
        offsets = [(0, 0)] * len(images)
    else:
        requested_x1, requested_y1, requested_x2, requested_y2 = requested_crop
        for image_path in images:
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            x1 = max(0, min(image.shape[1] - 1, requested_x1))
            y1 = max(0, min(image.shape[0] - 1, requested_y1))
            x2 = max(x1 + 1, min(image.shape[1], requested_x2))
            y2 = max(y1 + 1, min(image.shape[0], requested_y2))
            sources.append(image[y1:y2, x1:x2])
            offsets.append((x1, y1))

    results = model.predict(
        source=sources,
        conf=args.confidence,
        imgsz=args.image_size,
        device=args.device,
        verbose=False,
    )

    report: list[dict[str, object]] = []
    for source_path, result, (x_offset, y_offset) in zip(
        images, results, offsets, strict=True
    ):
        detections: list[dict[str, object]] = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                raw_xyxy = [float(value) for value in box.xyxy[0].tolist()]
                xyxy = [
                    round(raw_xyxy[0] + x_offset, 2),
                    round(raw_xyxy[1] + y_offset, 2),
                    round(raw_xyxy[2] + x_offset, 2),
                    round(raw_xyxy[3] + y_offset, 2),
                ]
                detections.append(
                    {
                        "label": args.classes[class_id],
                        "confidence": round(float(box.conf.item()), 4),
                        "xyxy": xyxy,
                    }
                )

        source_group = source_path.parent.parent.name
        annotated_path = (
            args.output_dir / f"{source_group}_{source_path.stem}_pred.jpg"
        )
        cv2.imwrite(str(annotated_path), result.plot())
        report.append(
            {
                "image": str(source_path),
                "annotated": str(annotated_path),
                "detections": detections,
            }
        )

    report_path = args.output_dir / "predictions.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report_path)


if __name__ == "__main__":
    main()
