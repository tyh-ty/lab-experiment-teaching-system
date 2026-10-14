from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2


VARIANTS = (
    ("original", "原始视频"),
    ("flip", "水平翻转"),
    ("bright", "增亮"),
    ("dim", "变暗"),
    ("zoom", "中心放大"),
    ("rotate", "轻微旋转"),
)


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build reproducible synthetic posture regression videos."
    )
    parser.add_argument("--normal-source", type=Path, required=True)
    parser.add_argument("--risk-source", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "ml" / "output" / "lab-monitor" / "posture-test-suite",
    )
    return parser.parse_args()


def transform(frame, variant: str):
    if variant == "original":
        return frame
    if variant == "flip":
        return cv2.flip(frame, 1)
    if variant == "bright":
        return cv2.convertScaleAbs(frame, alpha=1.0, beta=26)
    if variant == "dim":
        return cv2.convertScaleAbs(frame, alpha=0.72, beta=-4)
    if variant == "zoom":
        height, width = frame.shape[:2]
        crop_width = max(2, round(width * 0.88))
        crop_height = max(2, round(height * 0.88))
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        cropped = frame[top : top + crop_height, left : left + crop_width]
        return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
    if variant == "rotate":
        height, width = frame.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 4.0, 1.0)
        return cv2.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    raise ValueError(f"unknown variant: {variant}")


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    for codec in ("mp4v", "avc1", "XVID"):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*codec), fps, size
        )
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"unable to open video writer: {path}")


def build_video(
    source: Path,
    destination: Path,
    variant: str,
) -> dict[str, object]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"unable to open video: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 12.0)
    if not math.isfinite(fps) or fps <= 0:
        fps = 12.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"invalid video dimensions: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = open_writer(destination, fps, (width, height))
    frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(transform(frame, variant))
            frame_count += 1
    finally:
        capture.release()
        writer.release()
    if frame_count == 0:
        raise RuntimeError(f"video contains no decodable frames: {source}")
    return {
        "source": str(source.resolve()),
        "video": str(destination.resolve()),
        "variant": variant,
        "frameCount": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
    }


def main() -> None:
    args = parse_args()
    normal = args.normal_source.resolve()
    risk = args.risk_source.resolve()
    if not normal.is_file() or not risk.is_file():
        raise FileNotFoundError("both --normal-source and --risk-source must exist")
    output_dir = args.output_dir.resolve()
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for source, expected_risk, expected_class, group in (
        (normal, False, "upright", "normal-fixture"),
        (risk, True, "posture-risk", "risk-fixture"),
    ):
        for variant, variant_label in VARIANTS:
            destination = videos_dir / f"{group}__{variant}.mp4"
            record = build_video(source, destination, variant)
            records.append(
                {
                    **record,
                    "id": destination.stem,
                    "sourceGroup": group,
                    "variantLabel": variant_label,
                    "expectedRisk": expected_risk,
                    "expectedClass": expected_class,
                    "labelBasis": (
                        "existing normal regression fixture"
                        if not expected_risk
                        else "existing sustained-lean regression fixture"
                    ),
                }
            )
    manifest = {
        "schemaVersion": 1,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "task": "posture-video-regression-suite",
        "warning": (
            "These are transformed regression fixtures, not independent laboratory "
            "measurements or new people. Expected labels are inherited from the two "
            "source fixtures and are intended to catch runtime regressions."
        ),
        "variants": [
            {"name": name, "label": label} for name, label in VARIANTS
        ],
        "videos": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
