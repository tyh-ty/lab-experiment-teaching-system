"""Sample a video at a fixed interval and build a timestamped contact sheet."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--tile-width", type=int, default=320)
    parser.add_argument("--tile-height", type=int, default=200)
    parser.add_argument(
        "--crop",
        nargs=4,
        type=float,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help=(
            "Optional normalized crop rectangle. Values are fractions of the "
            "source frame, for example --crop 0.45 0.05 0.5 0.9."
        ),
    )
    return parser.parse_args()


def timestamp_text(seconds: float) -> str:
    total_seconds = max(0, round(seconds))
    return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"


def crop_frame(frame: np.ndarray, crop: list[float] | None) -> np.ndarray:
    if crop is None:
        return frame
    x, y, width, height = crop
    if not (0 <= x < 1 and 0 <= y < 1 and width > 0 and height > 0):
        raise ValueError("--crop requires 0 <= X,Y < 1 and positive WIDTH,HEIGHT")
    if x + width > 1.000001 or y + height > 1.000001:
        raise ValueError("--crop rectangle must stay inside the source frame")
    frame_height, frame_width = frame.shape[:2]
    left = min(frame_width - 1, max(0, round(x * frame_width)))
    top = min(frame_height - 1, max(0, round(y * frame_height)))
    right = min(frame_width, max(left + 1, round((x + width) * frame_width)))
    bottom = min(frame_height, max(top + 1, round((y + height) * frame_height)))
    return frame[top:bottom, left:right]


def main() -> None:
    args = parse_args()
    if args.interval <= 0 or args.columns <= 0:
        raise ValueError("--interval and --columns must be positive")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise FileNotFoundError(args.video)
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else 0
    if duration <= 0:
        raise ValueError(f"Unable to read duration from {args.video}")

    target_height = args.tile_height - 28
    tiles: list[np.ndarray] = []
    timestamp = max(0.0, args.start)
    end_timestamp = min(duration, args.end) if args.end is not None else duration
    while timestamp < end_timestamp:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        ok, frame = capture.read()
        if not ok:
            timestamp += args.interval
            continue
        frame = crop_frame(frame, args.crop)
        scale = min(args.tile_width / frame.shape[1], target_height / frame.shape[0])
        resized = cv2.resize(
            frame,
            (
                max(1, round(frame.shape[1] * scale)),
                max(1, round(frame.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
        tile = np.full((args.tile_height, args.tile_width, 3), 24, dtype=np.uint8)
        x = (args.tile_width - resized.shape[1]) // 2
        y = 26 + (target_height - resized.shape[0]) // 2
        tile[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        cv2.putText(
            tile,
            timestamp_text(timestamp),
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
        timestamp += args.interval
    capture.release()

    rows = math.ceil(len(tiles) / args.columns)
    blank = np.full((args.tile_height, args.tile_width, 3), 24, dtype=np.uint8)
    tiles.extend(blank.copy() for _ in range(rows * args.columns - len(tiles)))
    sheet = np.vstack(
        [
            np.hstack(tiles[row * args.columns : (row + 1) * args.columns])
            for row in range(rows)
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise OSError(f"Unable to write {args.output}")
    print(args.output)


if __name__ == "__main__":
    main()
