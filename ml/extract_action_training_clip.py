"""Extract a fixed-FPS action clip and matching object-detection frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def crop_frame(frame, crop: list[float] | None):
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--output-video", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--video-fps", type=float, default=10.0)
    parser.add_argument("--frames-fps", type=float, default=5.0)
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


def main() -> None:
    args = parse_args()
    if args.start < 0 or args.end <= args.start:
        raise ValueError("Expected 0 <= --start < --end")
    if args.video_fps <= 0 or args.frames_fps <= 0:
        raise ValueError("FPS values must be positive")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise FileNotFoundError(args.video)
    source_width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if args.crop is None:
        width, height = source_width, source_height
    else:
        x, y, crop_width, crop_height = args.crop
        if not (
            0 <= x < 1
            and 0 <= y < 1
            and crop_width > 0
            and crop_height > 0
            and x + crop_width <= 1.000001
            and y + crop_height <= 1.000001
        ):
            raise ValueError("--crop rectangle must stay inside the source frame")
        width = max(1, round(crop_width * source_width))
        height = max(1, round(crop_height * source_height))
    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    args.frames_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.video_fps,
        (width, height),
    )
    if not writer.isOpened():
        raise OSError(f"Unable to create {args.output_video}")

    video_frame_count = round((args.end - args.start) * args.video_fps)
    next_object_time = 0.0
    object_index = 0
    written = 0
    for frame_index in range(video_frame_count):
        relative_time = frame_index / args.video_fps
        capture.set(cv2.CAP_PROP_POS_MSEC, (args.start + relative_time) * 1000)
        ok, frame = capture.read()
        if not ok:
            continue
        frame = crop_frame(frame, args.crop)
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        writer.write(frame)
        written += 1
        if relative_time + 1e-6 >= next_object_time:
            frame_path = args.frames_dir / f"frame_{object_index:06d}.jpg"
            if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(f"Unable to write {frame_path}")
            object_index += 1
            next_object_time = object_index / args.frames_fps

    writer.release()
    capture.release()
    if written != video_frame_count:
        raise RuntimeError(
            f"Expected {video_frame_count} video frames, wrote {written}"
        )
    print(
        f"video_frames={written} object_frames={object_index} "
        f"video={args.output_video} frames={args.frames_dir}"
    )


if __name__ == "__main__":
    main()
