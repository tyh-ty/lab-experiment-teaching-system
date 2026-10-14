"""Evaluate record-gate parameter variants without retraining the gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from action_benchmark_manifest import load_benchmark_manifest, resolve_path
from evaluate_action_independent_datasets import calculate_metrics, infer_windows, labelled_windows
from train_pendulum_action_model import FEATURE_SCHEMAS, LABEL_MODES, labels_for_mode, load_dataset_features


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--benchmark", type=Path, default=Path("ml/benchmarks/simple-pendulum-v1.json"))
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--gated-model", type=Path, required=True)
    parser.add_argument("--base-record-gain", type=float, default=2.25)
    parser.add_argument("--base-record-bias", type=float, default=0.0)
    parser.add_argument("--feature-schema", choices=FEATURE_SCHEMAS, default="pendulum-person-pose-hand-hybrid-v3")
    parser.add_argument("--label-mode", choices=LABEL_MODES, default="legacy")
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument("--minimum-confidence", type=float, default=0.75)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rebuild-object-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    manifest = load_benchmark_manifest(args.benchmark, root)
    labels = labels_for_mode(args.label_mode)
    base_path = resolve_path(root, args.base_model)
    gated_path = resolve_path(root, args.gated_model)
    base_session = ort.InferenceSession(str(base_path), providers=["CPUExecutionProvider"])
    gated_session = ort.InferenceSession(str(gated_path), providers=["CPUExecutionProvider"])
    base_input = base_session.get_inputs()[0].name
    gated_input = gated_session.get_inputs()[0].name
    detector = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy.onnx"
    detector_config = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy-config.json"
    base_logits_all: list[np.ndarray] = []
    gated_logits_all: list[np.ndarray] = []
    expected_all: list[np.ndarray] = []
    for benchmark_dataset in manifest.datasets_for("model1", "independent-test"):
        spec = benchmark_dataset.to_dataset_spec()
        print(f"preparing {spec.dataset_id}", flush=True)
        features, segments = load_dataset_features(
            spec,
            detector,
            detector_config,
            args.rebuild_object_cache,
            feature_schema=args.feature_schema,
            label_mode=args.label_mode,
        )
        windows, expected, _ = labelled_windows(features, segments, args.sequence_length)
        base_logits_all.append(infer_windows(base_session, base_input, windows, f"base {spec.dataset_id}"))
        gated_logits_all.append(infer_windows(gated_session, gated_input, windows, f"gate {spec.dataset_id}"))
        expected_all.append(expected)
    base_logits = np.concatenate(base_logits_all)
    gated_logits = np.concatenate(gated_logits_all)
    expected = np.concatenate(expected_all)
    if args.base_record_gain == 0:
        raise ValueError("--base-record-gain cannot be zero")
    gate_score = (gated_logits[:, 5] - base_logits[:, 5]) / args.base_record_gain - args.base_record_bias
    reports = []
    for gain in (0.0, 0.5, 1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 4.0):
        for bias in (-2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0):
            logits = base_logits.copy()
            logits[:, 5] += gain * (gate_score + bias)
            probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            metrics = calculate_metrics(
                expected,
                logits.argmax(axis=1),
                probabilities.max(axis=1),
                args.minimum_confidence,
                labels,
            )
            reports.append({"record_gain": gain, "record_bias": bias, "metrics": metrics})
    reports.sort(
        key=lambda item: (
            float(item["metrics"]["accepted_accuracy"]) >= 0.5,
            float(item["metrics"]["coverage"]),
            float(item["metrics"]["accepted_accuracy"]),
            float(item["metrics"]["accuracy"]),
        ),
        reverse=True,
    )
    output_dir = resolve_path(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "frozen-independent-record-gate-variant-sweep",
        "base_model": str(base_path),
        "gated_model": str(gated_path),
        "base_record_gain": args.base_record_gain,
        "base_record_bias": args.base_record_bias,
        "feature_schema": args.feature_schema,
        "sequence_length": args.sequence_length,
        "minimum_confidence": args.minimum_confidence,
        "reports": reports,
    }
    report_path = output_dir / "record-gate-variants.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "top": reports[:20]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
