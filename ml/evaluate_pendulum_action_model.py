"""Verify the exported action ONNX model and evaluate all labelled timelines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from train_pendulum_action_model import (
    FEATURE_SIZE,
    LABELS,
    TARGET_FPS,
    DatasetSpec,
    load_dataset_features,
)


THRESHOLDS = (0.55, 0.65, 0.70, 0.75, 0.80)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("projects/public/models/action/action.onnx"),
    )
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument("--output-name", default="pendulum-motion-seq12-v2")
    parser.add_argument("--minimum-confidence", type=float, default=0.8)
    return parser.parse_args()


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def expected_label(timestamp_s: float, segments) -> str | None:
    for segment in segments:
        if segment.start_s <= timestamp_s < segment.end_s:
            return LABELS[segment.label_index]
    return None


def summarize(rows: list[dict], threshold: float) -> dict:
    labelled = [row for row in rows if row["expected"]]
    accepted = [row for row in labelled if row["confidence"] >= threshold]
    correct = [row for row in labelled if row["predicted"] == row["expected"]]
    accepted_correct = [
        row for row in accepted if row["predicted"] == row["expected"]
    ]
    return {
        "windows": len(labelled),
        "raw_accuracy": round(len(correct) / max(1, len(labelled)), 4),
        "coverage": round(len(accepted) / max(1, len(labelled)), 4),
        "accepted_accuracy": round(
            len(accepted_correct) / max(1, len(accepted)), 4
        ),
        "accepted_windows": len(accepted),
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    datasets_root = root / "datasets" / "simple-pendulum"
    specs = [
        DatasetSpec(
            dataset_id="BV14hNhzcEFi",
            dataset_dir=datasets_root / "BV14hNhzcEFi",
            media_dir=datasets_root
            / "BV14hNhzcEFi"
            / "mediapipe_action_lite_hands",
            frames_dir=datasets_root / "BV14hNhzcEFi" / "frames_5fps",
            segments_csv=datasets_root / "BV14hNhzcEFi" / "action_segments.csv",
        ),
        DatasetSpec(
            dataset_id="BV1Zo4y1d7qV",
            dataset_dir=datasets_root / "BV1Zo4y1d7qV",
            media_dir=datasets_root
            / "BV1Zo4y1d7qV"
            / "mediapipe_action_lite_hands",
            frames_dir=datasets_root
            / "BV1Zo4y1d7qV"
            / "operation_frames_5fps",
            segments_csv=datasets_root / "BV1Zo4y1d7qV" / "action_segments.csv",
        ),
        DatasetSpec(
            dataset_id="BV1Zo4y1d7qV-late",
            dataset_dir=datasets_root / "BV1Zo4y1d7qV-late",
            media_dir=datasets_root
            / "BV1Zo4y1d7qV-late"
            / "mediapipe_action_lite_hands",
            frames_dir=datasets_root / "BV1Zo4y1d7qV-late" / "frames_5fps",
            segments_csv=datasets_root
            / "BV1Zo4y1d7qV-late"
            / "action_segments.csv",
        ),
    ]
    action_path = (
        args.model_path.resolve()
        if args.model_path.is_absolute()
        else (root / args.model_path).resolve()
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
    output_dir = root / "output" / "action-model" / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_model = onnx.load(str(action_path))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(action_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    expected_input_shape = [1, FEATURE_SIZE, args.sequence_length]
    if input_meta.shape != expected_input_shape:
        raise RuntimeError(
            f"Expected input shape {expected_input_shape}, got {input_meta.shape}"
        )
    if output_meta.shape != [1, len(LABELS)]:
        raise RuntimeError(
            f"Expected output shape {[1, len(LABELS)]}, got {output_meta.shape}"
        )

    all_rows: list[dict] = []
    dataset_summaries = []
    for spec in specs:
        print(f"evaluating {spec.dataset_id}")
        features, segments = load_dataset_features(
            spec, detector_path, detector_config_path, rebuild_object_cache=False
        )
        dataset_rows = []
        for frame_index in range(args.sequence_length - 1, len(features)):
            values = features[
                frame_index - args.sequence_length + 1 : frame_index + 1
            ].T.astype(np.float32, copy=False)[None]
            logits = session.run(None, {input_meta.name: values})[0][0]
            probabilities = softmax(logits)
            predicted_index = int(probabilities.argmax())
            timestamp_s = frame_index / TARGET_FPS
            row = {
                "dataset": spec.dataset_id,
                "timestamp_s": round(timestamp_s, 3),
                "expected": expected_label(timestamp_s, segments) or "",
                "predicted": LABELS[predicted_index],
                "confidence": round(float(probabilities[predicted_index]), 6),
            }
            dataset_rows.append(row)
            all_rows.append(row)
        dataset_summaries.append(
            {
                "dataset": spec.dataset_id,
                "duration_s": round(len(features) / TARGET_FPS, 3),
                "prediction_counts": dict(Counter(row["predicted"] for row in dataset_rows)),
                "thresholds": {
                    str(threshold): summarize(dataset_rows, threshold)
                    for threshold in THRESHOLDS
                },
            }
        )

    timeline_path = output_dir / "timeline-predictions.csv"
    with timeline_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "timestamp_s",
                "expected",
                "predicted",
                "confidence",
                "displayed_action",
            ],
        )
        writer.writeheader()
        for row in all_rows:
            writer.writerow(
                {
                    **row,
                    "displayed_action": (
                        row["predicted"]
                        if row["confidence"] >= args.minimum_confidence
                        else "不确定"
                    ),
                }
            )

    report = {
        "status": "proof-of-concept",
        "onnx": {
            "path": str(action_path),
            "sha256": hashlib.sha256(action_path.read_bytes()).hexdigest(),
            "size_bytes": action_path.stat().st_size,
            "checker": "passed",
            "input_name": input_meta.name,
            "input_shape": input_meta.shape,
            "output_name": output_meta.name,
            "output_shape": output_meta.shape,
        },
        "labels": LABELS,
        "selected_minimum_confidence": args.minimum_confidence,
        "overall_thresholds": {
            str(threshold): summarize(all_rows, threshold) for threshold in THRESHOLDS
        },
        "datasets": dataset_summaries,
        "timeline_csv": str(timeline_path),
        "warning": (
            "These timelines reuse the same three source clips used for training. "
            "They verify integration and confidence behaviour, not generalization."
        ),
    }
    report_path = output_dir / "timeline-evaluation.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
