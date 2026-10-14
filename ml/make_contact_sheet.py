from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a labeled image contact sheet.")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--tile-width", type=int, default=320)
    parser.add_argument("--tile-height", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.columns < 1:
        raise ValueError("--columns must be positive")

    tiles: list[np.ndarray] = []
    for image_path in args.images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        target_height = args.tile_height - 28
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
        x = (args.tile_width - resized.shape[1]) // 2
        y = 26 + (target_height - resized.shape[0]) // 2
        tile[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        cv2.putText(
            tile,
            image_path.stem,
            (6, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    rows = math.ceil(len(tiles) / args.columns)
    blank = np.full((args.tile_height, args.tile_width, 3), 24, dtype=np.uint8)
    tiles.extend(blank.copy() for _ in range(rows * args.columns - len(tiles)))
    sheet = np.vstack(
        [np.hstack(tiles[row * args.columns : (row + 1) * args.columns]) for row in range(rows)]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise OSError(f"Unable to write {args.output}")
    print(args.output)


if __name__ == "__main__":
    main()
