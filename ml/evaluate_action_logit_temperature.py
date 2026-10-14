"""Sweep scalar logit temperatures on the frozen action benchmark.

This is an offline diagnostic for models whose argmax predictions are already
acceptable.  A temperature below one sharpens the existing probabilities and
can increase the number of results accepted at a fixed confidence threshold
without changing the predicted class.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from action_benchmark_manifest import load_benchmark_manifest, resolve_path
from evaluate_action_independent_datasets import calculate_metrics, infer_windows, labelled_windows, softmax
from train_pendulum_action_model import (
    FEATURE_SCHEMAS,
    LABEL_MODES,
    FEATURE_SIZE,
    TARGET_FPS,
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
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--feature-schema", choices=FEATURE_SCHEMAS)
    parser.add_argument("--label-mode", choices=LABEL_MODES, default="legacy")
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--minimum-confidence", type=float)
    parser.add_argument("--temperature", type=float, action="append")
    parser.add_argument(
        "--class-bias",
        nargs=6,
        type=float,
        metavar=("PREP", "LENGTH", "DIAMETER", "RELEASE", "OBSERVE", "RECORD"),
        help="Optional additive logit bias in label order.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rebuild-object-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    manifest = load_benchmark_manifest(args.benchmark, root)
    model_config = manifest.model("model1")
    labels = labels_for_mode(args.label_mode)
    sequence_length = args.sequence_length or int(model_config["sequenceLength"])
    feature_schema = args.feature_schema or manifest.feature_schema
    minimum_confidence = (
        args.minimum_confidence
        if args.minimum_confidence is not None
        else float(model_config["minimumConfidence"])
    )
    temperatures = sorted(
        set(
            args.temperature
            or [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0, 1.15, 1.35]
        )
    )
    if any(value <= 0 for value in temperatures):
        raise ValueError("Every --temperature must be greater than zero")
    if not 0 < minimum_confidence < 1:
        raise ValueError("--minimum-confidence must be between 0 and 1")

    model_path = resolve_path(root, args.model)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    detector_path = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy.onnx"
    detector_config_path = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy-config.json"

    all_logits: list[np.ndarray] = []
    all_expected: list[np.ndarray] = []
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
        windows, expected, _ = labelled_windows(features, segments, sequence_length)
        logits = infer_windows(session, input_name, windows, spec.dataset_id)
        all_logits.append(logits)
        all_expected.append(expected)

    logits = np.concatenate(all_logits)
    expected = np.concatenate(all_expected)
    class_bias = np.asarray(args.class_bias or [0.0] * len(labels), dtype=np.float32)
    if len(class_bias) != len(labels):
        raise ValueError("--class-bias must contain one value per label")
    reports = []
    for temperature in temperatures:
        probabilities = softmax(logits / temperature + class_bias[None, :])
        predicted = probabilities.argmax(axis=1)
        confidences = probabilities.max(axis=1)
        reports.append(
            {
                "temperature": temperature,
                "metrics": calculate_metrics(
                    expected,
                    predicted,
                    confidences,
                    minimum_confidence,
                    labels,
                ),
            }
        )

    output_dir = resolve_path(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "frozen-independent-temperature-sweep",
        "model": str(model_path),
        "benchmark": manifest.benchmark_id,
        "feature_schema": feature_schema,
        "label_mode": args.label_mode,
        "sequence_length": sequence_length,
        "minimum_confidence": minimum_confidence,
        "class_bias": class_bias.tolist(),
        "reports": reports,
    }
    report_path = output_dir / "temperature-sweep.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "results": [
                    {
                        "temperature": item["temperature"],
                        **{
                            key: item["metrics"][key]
                            for key in (
                                "accuracy",
                                "macro_recall_supported_classes",
                                "accepted_accuracy",
                                "coverage",
                            )
                        },
                    }
                    for item in reports
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
