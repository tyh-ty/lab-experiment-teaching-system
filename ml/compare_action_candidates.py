"""Compare pendulum action ONNX candidates on identical validation windows.

This script intentionally reuses the same segment-level 80/20 split as the
training script.  It is useful for choosing between local proof-of-concept
models, but it is not a substitute for testing on independently recorded
videos.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from train_pendulum_action_model import (
    FEATURE_SIZE,
    LABELS,
    TARGET_FPS,
    DatasetSpec,
    Segment,
    load_dataset_features,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument("--minimum-confidence", type=float, default=0.8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/action-model/candidate-comparison"),
    )
    parser.add_argument(
        "--model",
        nargs=2,
        action="append",
        metavar=("NAME", "PATH"),
        help="Model name and ONNX path. May be repeated.",
    )
    return parser.parse_args()


def dataset_specs(root: Path) -> list[DatasetSpec]:
    datasets_root = root / "datasets" / "simple-pendulum"
    return [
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


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def default_models(root: Path) -> list[ModelSpec]:
    return [
        ModelSpec(
            "current-2clips-s17",
            root / "projects" / "public" / "models" / "action" / "action.onnx",
        ),
        ModelSpec(
            "candidate-3clips-s15",
            root
            / "output"
            / "action-model"
            / "pendulum-motion-3clips-s15"
            / "candidate.onnx",
        ),
        ModelSpec(
            "candidate-3clips-s18",
            root
            / "output"
            / "action-model"
            / "pendulum-motion-3clips-s18"
            / "candidate.onnx",
        ),
    ]


def validation_windows(
    features: np.ndarray,
    segments: list[Segment],
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    windows: list[np.ndarray] = []
    labels: list[int] = []
    metadata: list[dict] = []
    for segment_index, segment in enumerate(segments):
        start = round(segment.start_s * TARGET_FPS)
        end = min(len(features), round(segment.end_s * TARGET_FPS))
        split = start + max(sequence_length, round((end - start) * 0.8))
        for window_end in range(split + sequence_length - 1, end):
            windows.append(
                features[window_end - sequence_length + 1 : window_end + 1].T
            )
            labels.append(segment.label_index)
            metadata.append(
                {
                    "segment_index": segment_index,
                    "step": segment.step_label,
                    "timestamp_s": round(window_end / TARGET_FPS, 3),
                }
            )
    if not windows:
        return (
            np.empty((0, FEATURE_SIZE, sequence_length), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            metadata,
        )
    return (
        np.stack(windows).astype(np.float32, copy=False),
        np.asarray(labels, dtype=np.int64),
        metadata,
    )


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def metrics(
    expected: np.ndarray,
    predicted: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
) -> dict:
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for expected_index, predicted_index in zip(expected, predicted):
        confusion[int(expected_index), int(predicted_index)] += 1

    per_class = {}
    recalls = []
    for index, label in enumerate(LABELS):
        support = int(confusion[index].sum())
        predicted_count = int(confusion[:, index].sum())
        true_positive = int(confusion[index, index])
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted_count if predicted_count else 0.0
        recalls.append(recall)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "support": support,
        }

    accepted = confidences >= threshold
    accepted_count = int(accepted.sum())
    correct = predicted == expected
    return {
        "windows": int(len(expected)),
        "accuracy": round(float(correct.mean()) if len(correct) else 0.0, 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "coverage": round(float(accepted.mean()) if len(accepted) else 0.0, 4),
        "accepted_accuracy": round(
            float(correct[accepted].mean()) if accepted_count else 0.0, 4
        ),
        "accepted_windows": accepted_count,
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_dir = resolve_path(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.model:
        models = [
            ModelSpec(name, resolve_path(root, path)) for name, path in args.model
        ]
    else:
        models = default_models(root)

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

    prepared = []
    for spec in dataset_specs(root):
        print(f"preparing {spec.dataset_id}")
        features, segments = load_dataset_features(
            spec, detector_path, detector_config_path, rebuild_object_cache=False
        )
        windows, expected, metadata = validation_windows(
            features, segments, args.sequence_length
        )
        prepared.append((spec, windows, expected, metadata))

    report_models = []
    timeline_rows = []
    for model in models:
        print(f"evaluating {model.name}")
        onnx_model = onnx.load(str(model.path))
        onnx.checker.check_model(onnx_model)
        session = ort.InferenceSession(
            str(model.path), providers=["CPUExecutionProvider"]
        )
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        expected_shape = [1, FEATURE_SIZE, args.sequence_length]
        if input_meta.shape != expected_shape:
            raise RuntimeError(
                f"{model.name}: expected input {expected_shape}, got {input_meta.shape}"
            )
        if output_meta.shape != [1, len(LABELS)]:
            raise RuntimeError(
                f"{model.name}: expected output {[1, len(LABELS)]}, "
                f"got {output_meta.shape}"
            )

        all_expected = []
        all_predicted = []
        all_confidences = []
        dataset_results = []
        for spec, windows, expected, metadata in prepared:
            if len(windows):
                logits = np.concatenate(
                    [
                        session.run(
                            None, {input_meta.name: window[None].astype(np.float32)}
                        )[0]
                        for window in windows
                    ],
                    axis=0,
                )
                probabilities = softmax(logits)
                predicted = probabilities.argmax(axis=1)
                confidences = probabilities.max(axis=1)
            else:
                predicted = np.empty((0,), dtype=np.int64)
                confidences = np.empty((0,), dtype=np.float32)

            dataset_results.append(
                {
                    "dataset": spec.dataset_id,
                    "metrics": metrics(
                        expected, predicted, confidences, args.minimum_confidence
                    ),
                }
            )
            all_expected.append(expected)
            all_predicted.append(predicted)
            all_confidences.append(confidences)
            for row_meta, expected_index, predicted_index, confidence in zip(
                metadata, expected, predicted, confidences
            ):
                timeline_rows.append(
                    {
                        "model": model.name,
                        "dataset": spec.dataset_id,
                        **row_meta,
                        "expected": LABELS[int(expected_index)],
                        "predicted": LABELS[int(predicted_index)],
                        "confidence": round(float(confidence), 6),
                        "accepted": bool(confidence >= args.minimum_confidence),
                        "correct": bool(expected_index == predicted_index),
                    }
                )

        combined_expected = np.concatenate(all_expected)
        combined_predicted = np.concatenate(all_predicted)
        combined_confidences = np.concatenate(all_confidences)
        report_models.append(
            {
                "name": model.name,
                "path": str(model.path),
                "sha256": hashlib.sha256(model.path.read_bytes()).hexdigest(),
                "size_bytes": model.path.stat().st_size,
                "overall": metrics(
                    combined_expected,
                    combined_predicted,
                    combined_confidences,
                    args.minimum_confidence,
                ),
                "datasets": dataset_results,
            }
        )

    timeline_path = output_dir / "comparison-timeline.csv"
    with timeline_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(timeline_rows[0]))
        writer.writeheader()
        writer.writerows(timeline_rows)

    report = {
        "status": "proof-of-concept",
        "sequence_length": args.sequence_length,
        "minimum_confidence": args.minimum_confidence,
        "labels": LABELS,
        "split": (
            "Identical segment-level validation windows: final 20% of each "
            "labelled segment, after a full sequence-length warm-up."
        ),
        "models": report_models,
        "timeline_csv": str(timeline_path),
        "limitations": [
            "All validation windows come from the same three source videos used during model development.",
            "The third clip was not used to train the current two-clip model, but it was used to train both three-clip candidates.",
            "A final accuracy claim requires independently recorded videos from different people and camera angles.",
        ],
    }
    report_path = output_dir / "comparison-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
