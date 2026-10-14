"""Evaluate action ONNX models on the frozen simple-pendulum benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from action_benchmark_manifest import (
    BenchmarkDataset,
    file_sha256,
    load_benchmark_manifest,
    resolve_path,
    verify_file_hash,
)
from train_pendulum_action_model import (
    FEATURE_SIZE,
    FEATURE_SCHEMAS,
    LABEL_MODES,
    TARGET_FPS,
    DatasetSpec,
    Segment,
    labels_for_mode,
    load_dataset_features,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path
    expected_sha256: str | None = None


@dataclass(frozen=True)
class EvaluationDataset:
    spec: DatasetSpec
    role: str
    expected_annotation_sha256: str | None


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("ml/benchmarks/simple-pendulum-v1.json"),
    )
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--feature-schema", choices=FEATURE_SCHEMAS)
    parser.add_argument("--label-mode", choices=LABEL_MODES, default="legacy")
    parser.add_argument("--minimum-confidence", type=float)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        metavar=("NAME", "DIRECTORY"),
        help="Dataset name and directory. May be repeated.",
    )
    parser.add_argument(
        "--model",
        nargs=2,
        action="append",
        metavar=("NAME", "PATH"),
        help="Model name and ONNX path. May be repeated.",
    )
    parser.add_argument("--rebuild-object-cache", action="store_true")
    parser.add_argument(
        "--allow-hash-mismatch",
        action="store_true",
        help="Run even if a frozen annotation, model, or config hash changed.",
    )
    return parser.parse_args()


def make_dataset_spec(name: str, directory: Path) -> DatasetSpec:
    return DatasetSpec(
        dataset_id=name,
        dataset_dir=directory,
        media_dir=directory / "mediapipe_action_lite_hands",
        frames_dir=directory / "frames_5fps",
        segments_csv=directory / "action_segments.csv",
    )


def manifest_dataset(dataset: BenchmarkDataset) -> EvaluationDataset:
    return EvaluationDataset(
        spec=dataset.to_dataset_spec(),
        role=dataset.role_for("model1") or "unspecified",
        expected_annotation_sha256=dataset.annotation_sha256,
    )


def labelled_windows(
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
        for window_end in range(start + sequence_length - 1, end):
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
        raise ValueError("No labelled windows were produced")
    return (
        np.stack(windows).astype(np.float32, copy=False),
        np.asarray(labels, dtype=np.int64),
        metadata,
    )


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def infer_windows(
    session: ort.InferenceSession,
    input_name: str,
    windows: np.ndarray,
    progress_label: str,
) -> np.ndarray:
    outputs = []
    for index, window in enumerate(windows, start=1):
        outputs.append(session.run(None, {input_name: window[None]})[0])
        if index % 500 == 0 or index == len(windows):
            print(f"  {progress_label}: {index}/{len(windows)}", flush=True)
    return np.concatenate(outputs, axis=0)


def calculate_metrics(
    expected: np.ndarray,
    predicted: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
    report_labels: list[str],
) -> dict:
    confusion = np.zeros(
        (len(report_labels), len(report_labels)), dtype=np.int64
    )
    for expected_index, predicted_index in zip(expected, predicted):
        confusion[int(expected_index), int(predicted_index)] += 1

    per_class = {}
    supported_recalls = []
    for index, label in enumerate(report_labels):
        support = int(confusion[index].sum())
        predicted_count = int(confusion[:, index].sum())
        true_positive = int(confusion[index, index])
        recall = true_positive / support if support else None
        precision = true_positive / predicted_count if predicted_count else None
        if recall is not None:
            supported_recalls.append(recall)
        per_class[label] = {
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "support": support,
        }

    accepted = confidences >= threshold
    correct = predicted == expected
    accepted_count = int(accepted.sum())
    return {
        "windows": int(len(expected)),
        "accuracy": round(float(correct.mean()), 4),
        "macro_recall_supported_classes": round(
            float(np.mean(supported_recalls)) if supported_recalls else 0.0, 4
        ),
        "coverage": round(float(accepted.mean()), 4),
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
    manifest = load_benchmark_manifest(
        args.benchmark,
        root,
        allow_hash_mismatch=args.allow_hash_mismatch,
    )
    model_config = manifest.model("model1")
    report_labels = labels_for_mode(args.label_mode)

    if args.label_mode == "legacy" and tuple(report_labels) != manifest.labels:
        raise RuntimeError("Benchmark labels do not match train_pendulum_action_model")
    if TARGET_FPS != manifest.target_fps:
        raise RuntimeError(
            f"Benchmark target FPS is {manifest.target_fps}, evaluator uses {TARGET_FPS}"
        )

    sequence_length = args.sequence_length or int(model_config["sequenceLength"])
    feature_schema = args.feature_schema or manifest.feature_schema
    minimum_confidence = (
        args.minimum_confidence
        if args.minimum_confidence is not None
        else float(model_config["minimumConfidence"])
    )
    output_dir = (
        resolve_path(root, args.output_dir)
        if args.output_dir
        else root
        / "output"
        / "action-benchmark"
        / manifest.benchmark_id
        / "model1"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset:
        datasets = [
            EvaluationDataset(
                spec=make_dataset_spec(name, resolve_path(root, directory)),
                role="custom",
                expected_annotation_sha256=None,
            )
            for name, directory in args.dataset
        ]
        selection_mode = "custom"
    else:
        datasets = [
            manifest_dataset(dataset)
            for dataset in manifest.datasets_for("model1", "independent-test")
        ]
        selection_mode = "frozen-manifest"
    if not datasets:
        raise RuntimeError("No model-1 evaluation datasets were selected")

    if args.model:
        models = [
            ModelSpec(name, resolve_path(root, path)) for name, path in args.model
        ]
    else:
        model_path = resolve_path(root, model_config["path"])
        config_path = resolve_path(root, model_config["configPath"])
        verify_file_hash(
            config_path,
            model_config["configSha256"],
            "model-1 config",
            allow_mismatch=args.allow_hash_mismatch,
        )
        models = [
            ModelSpec(
                "deployed-model-1",
                model_path,
                expected_sha256=model_config["sha256"],
            )
        ]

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
    dataset_metadata = []
    for dataset in datasets:
        spec = dataset.spec
        print(f"preparing {spec.dataset_id}", flush=True)
        annotation_sha256 = file_sha256(spec.segments_csv)
        if (
            dataset.expected_annotation_sha256
            and annotation_sha256 != dataset.expected_annotation_sha256
            and not args.allow_hash_mismatch
        ):
            raise RuntimeError(f"Annotation hash changed for {spec.dataset_id}")
        features, segments = load_dataset_features(
            spec,
            detector_path,
            detector_config_path,
            rebuild_object_cache=args.rebuild_object_cache,
            feature_schema=feature_schema,
            label_mode=args.label_mode,
        )
        windows, expected, metadata = labelled_windows(
            features, segments, sequence_length
        )
        prepared.append((spec, windows, expected, metadata))
        dataset_metadata.append(
            {
                "dataset": spec.dataset_id,
                "role": dataset.role,
                "directory": str(spec.dataset_dir),
                "annotation_sha256": annotation_sha256,
                "labelled_windows": int(len(expected)),
            }
        )

    report_models = []
    timeline_rows = []
    for model in models:
        print(f"evaluating {model.name}", flush=True)
        if model.expected_sha256:
            actual_model_sha256 = verify_file_hash(
                model.path,
                model.expected_sha256,
                model.name,
                allow_mismatch=args.allow_hash_mismatch,
            )
        else:
            actual_model_sha256 = file_sha256(model.path)
        onnx_model = onnx.load(str(model.path))
        onnx.checker.check_model(onnx_model)
        session = ort.InferenceSession(
            str(model.path), providers=["CPUExecutionProvider"]
        )
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        expected_input_shape = [1, FEATURE_SIZE, sequence_length]
        if input_meta.shape != expected_input_shape:
            raise RuntimeError(
                f"{model.name}: expected input {expected_input_shape}, got {input_meta.shape}"
            )
        if output_meta.shape != [1, len(report_labels)]:
            raise RuntimeError(
                f"{model.name}: expected output {[1, len(report_labels)]}, got {output_meta.shape}"
            )

        all_expected = []
        all_predicted = []
        all_confidences = []
        dataset_reports = []
        for spec, windows, expected, metadata in prepared:
            logits = infer_windows(
                session,
                input_meta.name,
                windows,
                spec.dataset_id,
            )
            probabilities = softmax(logits)
            predicted = probabilities.argmax(axis=1)
            confidences = probabilities.max(axis=1)
            metrics = calculate_metrics(
                expected,
                predicted,
                confidences,
                minimum_confidence,
                report_labels,
            )
            dataset_reports.append({"dataset": spec.dataset_id, "metrics": metrics})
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
                        "expected": report_labels[int(expected_index)],
                        "predicted": report_labels[int(predicted_index)],
                        "confidence": round(float(confidence), 6),
                        "accepted": bool(confidence >= minimum_confidence),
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
                "sha256": actual_model_sha256,
                "expected_sha256": model.expected_sha256,
                "size_bytes": model.path.stat().st_size,
                "overall": calculate_metrics(
                    combined_expected,
                    combined_predicted,
                    combined_confidences,
                    minimum_confidence,
                    report_labels,
                ),
                "datasets": dataset_reports,
            }
        )

    timeline_path = output_dir / "independent-timeline.csv"
    with timeline_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(timeline_rows[0]))
        writer.writeheader()
        writer.writerows(timeline_rows)

    report = {
        "status": (
            "frozen-independent-public-video-test"
            if selection_mode == "frozen-manifest"
            else "custom-labelled-dataset-evaluation"
        ),
        "benchmark": {
            "id": manifest.benchmark_id,
            "path": str(manifest.path),
            "sha256": manifest.sha256,
            "frozen_at": manifest.frozen_at,
            "selection_mode": selection_mode,
        },
        "sequence_length": sequence_length,
        "feature_schema": feature_schema,
        "label_mode": args.label_mode,
        "minimum_confidence": minimum_confidence,
        "labels": report_labels,
        "dataset_manifest": dataset_metadata,
        "models": report_models,
        "timeline_csv": str(timeline_path),
        "limitations": [
            "The videos are public teaching videos rather than recordings from the final classroom camera.",
            "The clips contain edits and close-ups, so this is a difficult cross-video test rather than a production accuracy claim.",
            "Only manually reviewed action segments are scored; transitions and teaching slides remain unlabelled.",
        ],
    }
    report_path = output_dir / "independent-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "benchmark": manifest.benchmark_id,
        "datasets": len(datasets),
        "report": str(report_path),
        "models": [
            {"name": model["name"], **model["overall"]} for model in report_models
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
