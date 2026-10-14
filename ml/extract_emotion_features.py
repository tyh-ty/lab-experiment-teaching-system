from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp

from laboratory_monitoring.constants import (
    BLENDSHAPE_NAMES,
    EMOTION_CLASSES,
    EMOTION_METADATA_COLUMNS,
)


REQUIRED_MANIFEST_COLUMNS = {
    "source",
    "split",
    "label",
    "start_s",
    "end_s",
    "sample_fps",
}


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe face blendshapes from labelled video segments."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=workspace / "projects" / "public" / "models" / "mediapipe" / "face_landmarker.task",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace / "ml" / "data" / "lab_monitor" / "emotion-features.csv",
    )
    parser.add_argument("--max-faces", type=int, default=1)
    parser.add_argument("--min-face-confidence", type=float, default=0.5)
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_MANIFEST_COLUMNS - columns
        if missing:
            raise ValueError(f"manifest missing columns: {sorted(missing)}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("manifest has no labelled segments")
    return rows


def validate_rows(rows: list[dict[str, str]], manifest: Path) -> list[dict[str, object]]:
    parsed: list[dict[str, object]] = []
    source_splits: dict[Path, set[str]] = defaultdict(set)
    for line_number, row in enumerate(rows, start=2):
        source_value = (row.get("source") or "").strip()
        split = (row.get("split") or "").strip().lower()
        label = (row.get("label") or "").strip().lower()
        if split not in {"train", "val"}:
            raise ValueError(f"line {line_number}: split must be train or val")
        if label not in EMOTION_CLASSES:
            raise ValueError(
                f"line {line_number}: label must be one of {list(EMOTION_CLASSES)}"
            )
        source = Path(source_value)
        source = source.resolve() if source.is_absolute() else (manifest.parent / source).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"line {line_number}: video not found: {source}")
        try:
            start_s = float(row["start_s"])
            end_s = float(row["end_s"])
            sample_fps = float(row["sample_fps"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"line {line_number}: invalid numeric value") from error
        if start_s < 0 or end_s <= start_s or sample_fps <= 0:
            raise ValueError(f"line {line_number}: invalid time range or sample_fps")
        source_splits[source].add(split)
        parsed.append(
            {
                "source": source,
                "split": split,
                "label": label,
                "start_s": start_s,
                "end_s": end_s,
                "sample_fps": sample_fps,
            }
        )
    leaked = [str(source) for source, splits in source_splits.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"the same source appears in train and val: {leaked}")
    return parsed


def main() -> None:
    args = parse_args()
    manifest = args.manifest.resolve()
    model = args.model.resolve()
    output = args.output.resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Face Landmarker model not found: {model}")
    if args.max_faces <= 0:
        raise ValueError("--max-faces must be positive")

    segments = validate_rows(read_manifest(manifest), manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [*EMOTION_METADATA_COLUMNS, *BLENDSHAPE_NAMES]
    counts: Counter[str] = Counter()
    missed_frames = 0

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=RunningMode.VIDEO,
        num_faces=args.max_faces,
        min_face_detection_confidence=args.min_face_confidence,
        min_face_presence_confidence=args.min_face_confidence,
        min_tracking_confidence=args.min_face_confidence,
        output_face_blendshapes=True,
    )

    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        with FaceLandmarker.create_from_options(options) as landmarker:
            landmarker_timestamp_ms = 0
            for segment in segments:
                source = segment["source"]
                assert isinstance(source, Path)
                capture = cv2.VideoCapture(str(source))
                if not capture.isOpened():
                    raise RuntimeError(f"cannot open video: {source}")
                start_s = float(segment["start_s"])
                end_s = float(segment["end_s"])
                sample_fps = float(segment["sample_fps"])
                capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
                next_sample_s = start_s
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    timestamp_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if timestamp_s > end_s:
                        break
                    if timestamp_s + 1e-6 < next_sample_s:
                        continue
                    next_sample_s += 1 / sample_fps
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    landmarker_timestamp_ms += max(1, round(1000 / sample_fps))
                    source_timestamp_ms = round(timestamp_s * 1000)
                    result = landmarker.detect_for_video(
                        mp_image, landmarker_timestamp_ms
                    )
                    if not result.face_blendshapes:
                        missed_frames += 1
                        continue
                    for face_index, categories in enumerate(result.face_blendshapes):
                        scores = {
                            item.category_name: float(item.score)
                            for item in categories
                            if item.category_name
                        }
                        row = {
                            "source": str(source),
                            "split": segment["split"],
                            "label": segment["label"],
                            "timestamp_ms": source_timestamp_ms,
                            "face_index": face_index,
                            **{name: scores.get(name, 0.0) for name in BLENDSHAPE_NAMES},
                        }
                        writer.writerow(row)
                        counts[f"{segment['split']}:{segment['label']}"] += 1
                capture.release()

    print(
        json.dumps(
            {
                "output": str(output),
                "rows": sum(counts.values()),
                "counts": dict(sorted(counts.items())),
                "framesWithoutFace": missed_frames,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
