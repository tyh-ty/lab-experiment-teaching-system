"""Evaluate weighted logit ensembles on the frozen action benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from action_benchmark_manifest import file_sha256, load_benchmark_manifest, resolve_path
from evaluate_action_independent_datasets import (
    calculate_metrics,
    infer_windows,
    labelled_windows,
)
from train_pendulum_action_model import (
    FEATURE_SCHEMAS,
    LABEL_MODES,
    FEATURE_SIZE,
    DatasetSpec,
    labels_for_mode,
    load_dataset_features,
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("ml/benchmarks/simple-pendulum-v1.json"),
    )
    parser.add_argument("--model", nargs=2, action="append", required=True)
    parser.add_argument(
        "--blend-weight",
        type=float,
        action="append",
        default=[0.25, 0.5, 0.75],
        help="Weight assigned to the first model; the second gets 1-weight.",
    )
    parser.add_argument("--feature-schema", choices=FEATURE_SCHEMAS)
    parser.add_argument("--label-mode", choices=LABEL_MODES, default="legacy")
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--minimum-confidence", type=float)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rebuild-object-cache", action="store_true")
    return parser.parse_args()


def validate_model(path: Path, sequence_length: int, label_count: int) -> None:
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    expected_input = [1, FEATURE_SIZE, sequence_length]
    expected_output = [1, label_count]
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_shape = session.get_inputs()[0].shape
    output_shape = session.get_outputs()[0].shape
    if input_shape != expected_input:
        raise RuntimeError(f"{path}: expected input {expected_input}, got {input_shape}")
    if output_shape != expected_output:
        raise RuntimeError(f"{path}: expected output {expected_output}, got {output_shape}")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    manifest = load_benchmark_manifest(args.benchmark, root)
    labels = labels_for_mode(args.label_mode)
    sequence_length = args.sequence_length or int(manifest.model("model1")["sequenceLength"])
    feature_schema = args.feature_schema or manifest.feature_schema
    minimum_confidence = (
        args.minimum_confidence
        if args.minimum_confidence is not None
        else float(manifest.model("model1")["minimumConfidence"])
    )
    if len(args.model) != 2:
        raise ValueError("Exactly two --model values are required")
    if not 0 < minimum_confidence < 1:
        raise ValueError("--minimum-confidence must be between 0 and 1")
    weights = sorted(set(float(value) for value in args.blend_weight))
    if not weights or any(value < 0 or value > 1 for value in weights):
        raise ValueError("Every --blend-weight must be between 0 and 1")

    model_specs = []
    sessions = []
    for name, path_value in args.model:
        path = resolve_path(root, path_value)
        if not path.is_file():
            raise FileNotFoundError(path)
        validate_model(path, sequence_length, len(labels))
        model_specs.append({"name": name, "path": path, "sha256": file_sha256(path)})
        sessions.append(ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]))

    detector_path = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy.onnx"
    detector_config_path = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy-config.json"
    prepared = []
    for benchmark_dataset in manifest.datasets_for("model1", "independent-test"):
        spec = benchmark_dataset.to_dataset_spec()
        print(f"preparing {spec.dataset_id}", flush=True)
        features, segments = load_dataset_features(
            spec,
            detector_path,
            detector_config_path,
            args.rebuild_object_cache,
            feature_schema=feature_schema,
            label_mode=args.label_mode,
        )
        windows, expected, metadata = labelled_windows(features, segments, sequence_length)
        prepared.append((spec, windows, expected, metadata, benchmark_dataset.annotation_sha256))

    model_logits = []
    for model_spec, session in zip(model_specs, sessions):
        input_name = session.get_inputs()[0].name
        per_dataset = []
        for spec, windows, expected, metadata, annotation_sha256 in prepared:
            logits = infer_windows(session, input_name, windows, f"{model_spec['name']} {spec.dataset_id}")
            per_dataset.append((logits, expected))
        model_logits.append(per_dataset)

    output_dir = resolve_path(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_models = []
    timeline_rows = []
    for weight in weights:
        name = f"ensemble-{weight:.2f}"
        all_expected = []
        all_predicted = []
        all_confidences = []
        dataset_reports = []
        for dataset_index, (spec, windows, expected, metadata, annotation_sha256) in enumerate(prepared):
            logits = weight * model_logits[0][dataset_index][0] + (1 - weight) * model_logits[1][dataset_index][0]
            probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            predicted = probabilities.argmax(axis=1)
            confidences = probabilities.max(axis=1)
            metrics = calculate_metrics(expected, predicted, confidences, minimum_confidence, labels)
            dataset_reports.append({"dataset": spec.dataset_id, "metrics": metrics})
            all_expected.append(expected)
            all_predicted.append(predicted)
            all_confidences.append(confidences)
            for row_meta, expected_index, predicted_index, confidence in zip(metadata, expected, predicted, confidences):
                timeline_rows.append(
                    {
                        "model": name,
                        "dataset": spec.dataset_id,
                        **row_meta,
                        "expected": labels[int(expected_index)],
                        "predicted": labels[int(predicted_index)],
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
                "name": name,
                "blend_weight_first_model": weight,
                "blend_weight_second_model": 1 - weight,
                "source_models": [
                    {**item, "path": str(item["path"])} for item in model_specs
                ],
                "overall": calculate_metrics(
                    combined_expected,
                    combined_predicted,
                    combined_confidences,
                    minimum_confidence,
                    labels,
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
        "status": "frozen-independent-logit-ensemble-evaluation",
        "benchmark": {
            "id": manifest.benchmark_id,
            "path": str(manifest.path),
            "sha256": manifest.sha256,
            "frozen_at": manifest.frozen_at,
            "selection_mode": "frozen-manifest",
        },
        "sequence_length": sequence_length,
        "feature_schema": feature_schema,
        "label_mode": args.label_mode,
        "minimum_confidence": minimum_confidence,
        "labels": labels,
        "dataset_manifest": [
            {
                "dataset": spec.dataset_id,
                "role": "independent-test",
                "directory": str(spec.dataset_dir),
                "annotation_sha256": annotation_sha256,
                "labelled_windows": int(len(expected)),
            }
            for spec, windows, expected, metadata, annotation_sha256 in prepared
        ],
        "models": report_models,
        "timeline_csv": str(timeline_path),
    }
    report_path = output_dir / "independent-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "models": [{"name": item["name"], **item["overall"]} for item in report_models]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
