"""Locate hands on the audited 5 FPS frames with the local MediaPipe model.

Runs in .venv-mediapipe. Writes one [frames, 4] array of normalized boxes per video, NaN
where no hand was found. Every second frame is searched, so the rest stay NaN and are filled
later from their neighbours.
"""

from __future__ import annotations

import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "backend/models/hand_landmarker.task"
SEARCH_EVERY = 2
FRAME_MILLISECONDS = 200
MINIMUM_HAND_CONFIDENCE = 0.3
WORKERS = 6


def union_box(hands: list[list[tuple[float, float]]]) -> np.ndarray:
    """Normalized [x0, y0, x1, y1] around all points, NaN when there are no hands."""
    if not hands:
        return np.full(4, np.nan, np.float32)
    points = np.asarray([point for hand in hands for point in hand], np.float32).clip(0, 1)
    return np.asarray([*points.min(0), *points.max(0)], np.float32)


def process(task: tuple[str, str, str]) -> tuple[str, int, int]:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    video_id, frames_dir, output = task
    paths = sorted(Path(frames_dir).glob("frame_*.jpg"))
    boxes = np.full((len(paths), 4), np.nan, np.float32)
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=MINIMUM_HAND_CONFIDENCE, min_hand_presence_confidence=MINIMUM_HAND_CONFIDENCE)
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for index in range(0, len(paths), SEARCH_EVERY):
            image = cv2.imread(str(paths[index]))
            if image is None:
                raise ValueError(f"Unreadable frame {paths[index]}")
            frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(frame, index * FRAME_MILLISECONDS)
            boxes[index] = union_box([[(p.x, p.y) for p in hand] for hand in result.hand_landmarks])
    temporary = Path(output).with_suffix(".tmp.npy")
    np.save(temporary, boxes)
    temporary.replace(output)
    return video_id, int(np.isfinite(boxes[:, 0]).sum()), len(paths[::SEARCH_EVERY])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", help="Process one video id, to measure speed")
    parser.add_argument(
        "--backend",
        choices=("mediapipe", "rtmw"),
        default=os.environ.get("LAB_HAND_BOX_BACKEND", "mediapipe").strip().lower() or "mediapipe",
        help="Hand box backend (default: LAB_HAND_BOX_BACKEND or mediapipe)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.list.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    tasks = [(row["video_id"], row["frames_dir"], str(args.output / f"{row['video_id']}.npy")) for row in rows
             if not (args.output / f"{row['video_id']}.npy").exists() and (not args.only or row["video_id"] == args.only)]
    if args.backend == "rtmw":
        import rtmw_hand_boxes

        model = rtmw_hand_boxes.get_wholebody_model()
        for task in tasks:
            video_id, found, searched = rtmw_hand_boxes.process(task, model=model)
            print(video_id, "hands in", found, "of", searched, flush=True)
        return
    with Pool(WORKERS) as pool:
        for video_id, found, searched in pool.imap_unordered(process, tasks):
            print(video_id, "hands in", found, "of", searched, flush=True)


if __name__ == "__main__":
    main()
