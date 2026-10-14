from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the strongest matching prediction from each image."
    )
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--label", required=True, help="Case-insensitive regex.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--source", help="Only include paths containing this source id.")
    parser.add_argument("--frame-min", type=int)
    parser.add_argument("--frame-max", type=int)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--tile-width", type=int, default=320)
    parser.add_argument("--tile-height", type=int, default=220)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matcher = re.compile(args.label, re.IGNORECASE)
    rows = json.loads(args.predictions.read_text(encoding="utf-8"))

    selected: list[tuple[float, Path, dict[str, object]]] = []
    for row in rows:
        image_path = Path(row["image"])
        if args.source and args.source.lower() not in str(image_path).lower():
            continue
        frame_match = re.search(r"frame_(\d+)$", image_path.stem)
        frame_index = int(frame_match.group(1)) if frame_match else None
        if args.frame_min is not None and (
            frame_index is None or frame_index < args.frame_min
        ):
            continue
        if args.frame_max is not None and (
            frame_index is None or frame_index > args.frame_max
        ):
            continue
        matches = [
            detection
            for detection in row.get("detections", [])
            if matcher.search(str(detection.get("label", "")))
            and float(detection.get("confidence", 0.0)) >= args.min_confidence
        ]
        if not matches:
            continue
        strongest = max(matches, key=lambda item: float(item["confidence"]))
        selected.append((float(strongest["confidence"]), image_path, strongest))

    selected.sort(key=lambda item: item[0], reverse=True)
    selected = selected[: args.top_k]
    if not selected:
        raise ValueError("No matching predictions")

    tiles: list[np.ndarray] = []
    for confidence, image_path, detection in selected:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        x1, y1, x2, y2 = (round(float(value)) for value in detection["xyxy"])
        x1 = max(0, min(image.shape[1] - 1, x1))
        x2 = max(0, min(image.shape[1] - 1, x2))
        y1 = max(0, min(image.shape[0] - 1, y1))
        y2 = max(0, min(image.shape[0] - 1, y2))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 230, 255), 3)

        target_height = args.tile_height - 30
        scale = min(args.tile_width / image.shape[1], target_height / image.shape[0])
        resized = cv2.resize(
            image,
            (
                max(1, round(image.shape[1] * scale)),
                max(1, round(image.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
        tile = np.full((args.tile_height, args.tile_width, 3), 24, dtype=np.uint8)
        x_offset = (args.tile_width - resized.shape[1]) // 2
        y_offset = 28 + (target_height - resized.shape[0]) // 2
        tile[
            y_offset : y_offset + resized.shape[0],
            x_offset : x_offset + resized.shape[1],
        ] = resized
        title = f"{image_path.parent.parent.name}/{image_path.stem} {confidence:.2f}"
        cv2.putText(
            tile,
            title,
            (5, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    rows_count = math.ceil(len(tiles) / args.columns)
    blank = np.full((args.tile_height, args.tile_width, 3), 24, dtype=np.uint8)
    tiles.extend(blank.copy() for _ in range(rows_count * args.columns - len(tiles)))
    sheet = np.vstack(
        [
            np.hstack(tiles[row * args.columns : (row + 1) * args.columns])
            for row in range(rows_count)
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise OSError(f"Unable to write {args.output}")
    print(args.output)


if __name__ == "__main__":
    main()
