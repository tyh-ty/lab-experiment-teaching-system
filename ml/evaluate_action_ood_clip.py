"""Measure action-model confidence on an independently sourced OOD clip.

The clip contains teaching, gesturing, paper handling, and some apparatus
interaction.  It is intentionally not used as ordinary six-class accuracy
data because many moments do not have a valid pendulum-action label.  Instead,
the manually reviewed non-action intervals measure whether the confidence
threshold successfully rejects unrelated behaviour.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from train_pendulum_action_model import (
    FEATURE_SIZE,
    FEATURE_SCHEMAS,
    FEATURE_SCHEMA_V1,
    LABELS,
    OBJECT_FPS,
    TARGET_FPS,
    infer_object_features,
    apply_feature_schema,
    read_hand_features,
    read_pose_features,
)


THRESHOLDS = (0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)


@dataclass(frozen=True)
class NonActionSegment:
    start_s: float
    end_s: float
    description: str


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("datasets/simple-pendulum/BV1RbLxzpEBr-ood"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("projects/public/models/action/action.onnx"),
    )
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument(
        "--feature-schema", choices=FEATURE_SCHEMAS, default=FEATURE_SCHEMA_V1
    )
    parser.add_argument("--minimum-confidence", type=float, default=0.8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/action-model/ood-BV1RbLxzpEBr"),
    )
    parser.add_argument(
        "--source-id",
        default=None,
        help="Optional source identifier written to the report instead of the legacy default.",
    )
    parser.add_argument("--rebuild-object-cache", action="store_true")
    return parser.parse_args()


def resolve_path(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def video_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(path)
    count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if count <= 0 or abs(fps - TARGET_FPS) > 0.05:
        raise ValueError(
            f"Expected a readable {TARGET_FPS} FPS clip, got frames={count}, fps={fps}"
        )
    return count


def read_non_action_segments(path: Path) -> list[NonActionSegment]:
    segments = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            segments.append(
                NonActionSegment(
                    start_s=float(row["start_s"]),
                    end_s=float(row["end_s"]),
                    description=row["description"].strip(),
                )
            )
    return segments


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def confidence_summary(
    rows: list[dict], threshold: float, expected_rejection: bool = False
) -> dict:
    accepted = [row for row in rows if row["confidence"] >= threshold]
    summary = {
        "windows": len(rows),
        "accepted_windows": len(accepted),
        "coverage": round(len(accepted) / max(1, len(rows)), 4),
        "prediction_counts": dict(Counter(row["predicted"] for row in accepted)),
    }
    if expected_rejection:
        summary["rejection_rate"] = round(1 - len(accepted) / max(1, len(rows)), 4)
    return summary


def accepted_runs(rows: list[dict], threshold: float) -> list[dict]:
    runs = []
    active = None
    for row in rows:
        accepted = row["confidence"] >= threshold
        same_run = (
            accepted
            and active is not None
            and active["predicted"] == row["predicted"]
            and active["last_frame"] + 1 == row["frame_index"]
        )
        if same_run:
            active["last_frame"] = row["frame_index"]
            active["confidences"].append(row["confidence"])
            continue
        if active is not None:
            runs.append(active)
            active = None
        if accepted:
            active = {
                "predicted": row["predicted"],
                "first_frame": row["frame_index"],
                "last_frame": row["frame_index"],
                "confidences": [row["confidence"]],
            }
    if active is not None:
        runs.append(active)

    output = []
    for run in runs:
        duration_s = (run["last_frame"] - run["first_frame"] + 1) / TARGET_FPS
        if duration_s < 0.5:
            continue
        output.append(
            {
                "predicted": run["predicted"],
                "start_s": round(run["first_frame"] / TARGET_FPS, 3),
                "end_s": round((run["last_frame"] + 1) / TARGET_FPS, 3),
                "duration_s": round(duration_s, 3),
                "mean_confidence": round(float(np.mean(run["confidences"])), 4),
                "max_confidence": round(float(max(run["confidences"])), 4),
            }
        )
    return output


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    dataset_dir = resolve_path(root, args.dataset_dir)
    model_path = resolve_path(root, args.model_path)
    output_dir = resolve_path(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = dataset_dir / "pendulum_pose_input_10fps.mp4"
    media_dir = dataset_dir / "mediapipe_action_lite_hands"
    frames_dir = dataset_dir / "frames_5fps"
    frame_count = video_frame_count(video_path)

    pose = read_pose_features(media_dir / "mediapipe_pose_full33.csv", frame_count)
    hands = read_hand_features(
        media_dir / "skeleton_hands42.csv", frame_count, pose
    )
    detector_path = (
        root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy.onnx"
    )
    detector_config_path = (
        root
        / "projects"
        / "public"
        / "models"
        / "lab-yolo"
        / "detector-legacy-config.json"
    )
    object_cache_path = dataset_dir / "action_object_features_5fps.npz"
    if object_cache_path.exists() and not args.rebuild_object_cache:
        object_features = np.load(object_cache_path)["features"].astype(np.float32)
    else:
        object_features = infer_object_features(
            frames_dir, detector_path, detector_config_path, object_cache_path
        )

    features = np.zeros((frame_count, FEATURE_SIZE), dtype=np.float32)
    features[:, :132] = pose
    features[:, 132:260] = hands
    for frame_index in range(frame_count):
        object_index = min(
            len(object_features) - 1,
            round(frame_index * OBJECT_FPS / TARGET_FPS),
        )
        features[frame_index, 260:] = object_features[object_index]
    features = apply_feature_schema(features, args.feature_schema)

    onnx_model = onnx.load(str(model_path))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    if input_meta.shape != [1, FEATURE_SIZE, args.sequence_length]:
        raise RuntimeError(f"Unexpected model input shape: {input_meta.shape}")

    rows = []
    for frame_index in range(args.sequence_length - 1, frame_count):
        values = features[
            frame_index - args.sequence_length + 1 : frame_index + 1
        ].T.astype(np.float32, copy=False)[None]
        logits = session.run(None, {input_meta.name: values})[0][0]
        probabilities = softmax(logits)
        predicted_index = int(probabilities.argmax())
        rows.append(
            {
                "frame_index": frame_index,
                "timestamp_s": round(frame_index / TARGET_FPS, 3),
                "predicted": LABELS[predicted_index],
                "confidence": round(float(probabilities[predicted_index]), 6),
            }
        )

    non_action_segments = read_non_action_segments(
        dataset_dir / "non_action_segments.csv"
    )
    non_action_rows = [
        row
        for row in rows
        if any(
            segment.start_s <= row["timestamp_s"] < segment.end_s
            for segment in non_action_segments
        )
    ]

    timeline_path = output_dir / "ood-timeline.csv"
    with timeline_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "frame_index",
                "timestamp_s",
                "predicted",
                "confidence",
                "displayed_action",
                "known_non_action",
            ],
        )
        writer.writeheader()
        for row in rows:
            known_non_action = any(
                segment.start_s <= row["timestamp_s"] < segment.end_s
                for segment in non_action_segments
            )
            writer.writerow(
                {
                    **row,
                    "displayed_action": (
                        row["predicted"]
                        if row["confidence"] >= args.minimum_confidence
                        else "不确定"
                    ),
                    "known_non_action": known_non_action,
                }
            )

    report = {
        "status": "independent-ood-test",
        "model": {
            "path": str(model_path),
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "input_shape": input_meta.shape,
        },
        "clip": {
            "source_id": args.source_id or dataset_dir.name,
            "source_interval": "09:25-10:45",
            "duration_s": round(frame_count / TARGET_FPS, 3),
            "frames": frame_count,
            "used_for_training": False,
        },
        "minimum_confidence": args.minimum_confidence,
        "feature_schema": args.feature_schema,
        "overall_thresholds": {
            str(threshold): confidence_summary(rows, threshold)
            for threshold in THRESHOLDS
        },
        "known_non_action": {
            "segments": [segment.__dict__ for segment in non_action_segments],
            "thresholds": {
                str(threshold): confidence_summary(
                    non_action_rows, threshold, expected_rejection=True
                )
                for threshold in THRESHOLDS
            },
        },
        "accepted_runs": accepted_runs(rows, args.minimum_confidence),
        "timeline_csv": str(timeline_path),
        "warning": (
            "Only manually reviewed non-action intervals have a rejection target. "
            "The remaining apparatus-interaction frames do not have reliable six-class labels."
        ),
    }
    report_path = output_dir / "ood-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
