"""Fit and export a reproducible affine logit calibration for an action model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from evaluate_action_independent_datasets import calculate_metrics, labelled_windows, softmax
from train_pendulum_action_model import (
    FEATURE_SCHEMA_V3,
    FEATURE_SCHEMAS,
    FEATURE_SIZE,
    LABEL_MODES,
    TARGET_FPS,
    DatasetSpec,
    labels_for_mode,
    load_dataset_features,
)


@dataclass(frozen=True)
class DatasetLogits:
    name: str
    directory: Path
    logits: np.ndarray
    labels: np.ndarray


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--feature-schema", choices=FEATURE_SCHEMAS, default=FEATURE_SCHEMA_V3
    )
    parser.add_argument("--label-mode", choices=LABEL_MODES, default="universal")
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        metavar=("NAME", "DIRECTORY"),
        help="Backward-compatible alias for --calibration-dataset.",
    )
    parser.add_argument(
        "--calibration-dataset",
        nargs=2,
        action="append",
        metavar=("NAME", "DIRECTORY"),
        help="Dataset used to fit temperature and class bias. May be repeated.",
    )
    parser.add_argument(
        "--validation-dataset",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "DIRECTORY"),
        help="Held-out dataset used only to verify the calibration. May be repeated.",
    )
    parser.add_argument(
        "--fit",
        choices=("temperature", "affine"),
        default="affine",
        help="Fit only a scalar temperature or temperature plus class bias.",
    )
    parser.add_argument("--bias-regularization", type=float, default=0.02)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--minimum-confidence", type=float, default=0.75)
    parser.add_argument("--rebuild-object-cache", action="store_true")
    return parser.parse_args()


def resolve(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_logits(
    model_path: Path,
    datasets: list[tuple[str, Path]],
    root: Path,
    feature_schema: str,
    label_mode: str,
    sequence_length: int,
    batch_size: int,
    rebuild_object_cache: bool,
    report_labels: list[str],
) -> list[DatasetLogits]:
    detector = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy.onnx"
    detector_config = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy-config.json"
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    fixed_batch = input_meta.shape[0] if input_meta.shape else None
    inference_batch_size = 1 if isinstance(fixed_batch, int) and fixed_batch == 1 else batch_size
    output_size = len(report_labels)
    collected: list[DatasetLogits] = []
    for name, directory in datasets:
        spec = DatasetSpec(
            dataset_id=name,
            dataset_dir=directory,
            media_dir=directory / "mediapipe_action_lite_hands",
            frames_dir=directory / "frames_5fps",
            segments_csv=directory / "action_segments.csv",
        )
        print(f"preparing {name}", flush=True)
        features, segments = load_dataset_features(
            spec,
            detector,
            detector_config,
            rebuild_object_cache,
            feature_schema=feature_schema,
            label_mode=label_mode,
        )
        windows, labels, _ = labelled_windows(features, segments, sequence_length)
        outputs: list[np.ndarray] = []
        step = max(1, inference_batch_size)
        for start in range(0, len(windows), step):
            batch = windows[start : start + step]
            output = np.asarray(session.run(None, {input_name: batch})[0], dtype=np.float64)
            if output.ndim == 1:
                output = output[None, :]
            if output.shape != (len(batch), output_size):
                raise RuntimeError(
                    f"{name}: expected logits {(len(batch), output_size)}, got {output.shape}"
                )
            outputs.append(output)
            end = min(start + len(batch), len(windows))
            if end == len(windows) or end % 1000 == 0:
                print(f"  {name}: {end}/{len(windows)}", flush=True)
        collected.append(
            DatasetLogits(
                name=name,
                directory=directory,
                logits=np.concatenate(outputs, axis=0),
                labels=labels,
            )
        )
    return collected


def nll(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
    bias: np.ndarray,
) -> float:
    scaled = logits / temperature + bias[None, :]
    normalizer = np.logaddexp.reduce(scaled, axis=1)
    return float(np.mean(normalizer - scaled[np.arange(len(labels)), labels]))


def fit_calibration(
    logits: np.ndarray,
    labels: np.ndarray,
    fit_bias: bool,
    bias_regularization: float,
    max_iterations: int,
    report_labels: list[str],
) -> tuple[float, np.ndarray, dict[str, float]]:
    if len(logits) == 0:
        raise ValueError("Calibration dataset produced no labelled windows")
    if bias_regularization < 0:
        raise ValueError("--bias-regularization cannot be negative")
    if max_iterations <= 0:
        raise ValueError("--max-iterations must be positive")

    import torch
    import torch.nn.functional as F

    torch.set_num_threads(min(8, max(1, os.cpu_count() or 1)))
    x = torch.from_numpy(logits.astype(np.float64, copy=False))
    y = torch.from_numpy(labels.astype(np.int64, copy=False))
    log_temperature = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    bias = torch.nn.Parameter(torch.zeros(len(report_labels), dtype=torch.float64))
    parameters = [log_temperature, bias] if fit_bias else [log_temperature]
    optimizer = torch.optim.LBFGS(
        parameters,
        lr=0.5,
        max_iter=max_iterations,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        temperature = torch.exp(log_temperature).clamp(0.1, 10.0)
        values = x / temperature + (bias[None, :] if fit_bias else 0.0)
        loss = F.cross_entropy(values, y)
        if fit_bias:
            centered_bias = bias - bias.mean()
            loss = loss + bias_regularization * centered_bias.square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        log_temperature.clamp_(math.log(0.1), math.log(10.0))
        if fit_bias:
            bias.sub_(bias.mean()).clamp_(-5.0, 5.0)
            bias.sub_(bias.mean())
        else:
            bias.zero_()
    temperature_value = float(torch.exp(log_temperature).item())
    bias_value = bias.detach().cpu().numpy().astype(np.float64, copy=False)
    return temperature_value, bias_value, {
        "baselineNll": nll(logits, labels, 1.0, np.zeros(len(report_labels))),
        "calibratedNll": nll(logits, labels, temperature_value, bias_value),
    }


def evaluate_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    report_labels: list[str],
) -> dict:
    probabilities = softmax(logits)
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    metrics = calculate_metrics(
        labels, predictions, confidences, threshold, report_labels
    )
    metrics["nll"] = round(nll(logits, labels, 1.0, np.zeros(len(report_labels))), 6)
    return metrics


def evaluate_calibrated_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
    bias: np.ndarray,
    threshold: float,
    report_labels: list[str],
) -> dict:
    calibrated = logits / temperature + bias[None, :]
    probabilities = softmax(calibrated)
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    metrics = calculate_metrics(
        labels, predictions, confidences, threshold, report_labels
    )
    metrics["nll"] = round(nll(logits, labels, temperature, bias), 6)
    return metrics


def threshold_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
    bias: np.ndarray,
    thresholds: list[float],
    report_labels: list[str],
) -> dict[str, dict]:
    return {
        str(threshold): evaluate_calibrated_logits(
            logits, labels, temperature, bias, threshold, report_labels
        )
        for threshold in thresholds
    }


def write_calibrated_model(
    source: Path,
    destination: Path,
    temperature: float,
    bias: np.ndarray,
    report_labels: list[str],
    sequence_length: int,
) -> None:
    model = onnx.load(str(source))
    if len(model.graph.output) != 1:
        raise RuntimeError("Expected one action-model output")
    original_name = model.graph.output[0].name
    raw_name = f"{original_name}_raw_before_calibration"
    producer_found = False
    for node in model.graph.node:
        for index, value in enumerate(node.output):
            if value == original_name:
                node.output[index] = raw_name
                producer_found = True
    if not producer_found:
        raise RuntimeError(f"Could not find the producer for ONNX output {original_name!r}")

    existing_names = {item.name for item in model.graph.initializer}
    temperature_name = "action_calibration_temperature"
    bias_name = "action_calibration_bias"
    if temperature_name in existing_names or bias_name in existing_names:
        raise RuntimeError("The source model already contains calibration initializers")
    scaled_name = f"{original_name}_temperature_scaled"
    model.graph.initializer.extend(
        [
            onnx.helper.make_tensor(
                name=temperature_name,
                data_type=onnx.TensorProto.FLOAT,
                dims=[1],
                vals=[float(temperature)],
            ),
            onnx.helper.make_tensor(
                name=bias_name,
                data_type=onnx.TensorProto.FLOAT,
                dims=[len(bias)],
                vals=[float(value) for value in bias],
            ),
        ]
    )
    model.graph.node.extend(
        [
            onnx.helper.make_node(
                "Div",
                inputs=[raw_name, temperature_name],
                outputs=[scaled_name],
                name="action_temperature_scaling",
            ),
            onnx.helper.make_node(
                "Add",
                inputs=[scaled_name, bias_name],
                outputs=[original_name],
                name="action_class_bias",
            ),
        ]
    )
    onnx.checker.check_model(model)
    metadata = {
        "action_calibration_schema": "affine-logit-v1",
        "action_calibration_temperature": f"{temperature:.12g}",
        "action_calibration_bias": json.dumps(
            [float(value) for value in bias], separators=(",", ":")
        ),
    }
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(destination))

    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_value = session.run(
        None,
        {
            input_meta.name: np.zeros(
                (1, FEATURE_SIZE, sequence_length), dtype=np.float32
            )
        },
    )[0]
    if tuple(output_value.shape) != (1, len(report_labels)):
        raise RuntimeError(f"Calibrated ONNX output shape is {output_value.shape}")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    model = resolve(root, args.model)
    output = resolve(root, args.output)
    if not model.is_file():
        raise FileNotFoundError(model)
    if not 2 <= args.sequence_length <= 60:
        raise ValueError("--sequence-length must be between 2 and 60")
    if not 0 < args.minimum_confidence < 1:
        raise ValueError("--minimum-confidence must be between 0 and 1")
    report_labels = labels_for_mode(args.label_mode)
    calibration_pairs = args.calibration_dataset or args.dataset or []
    if not calibration_pairs:
        raise ValueError("At least one --calibration-dataset is required")
    validation_pairs = args.validation_dataset or []
    calibration = [
        (name, resolve(root, Path(directory))) for name, directory in calibration_pairs
    ]
    validation = [
        (name, resolve(root, Path(directory))) for name, directory in validation_pairs
    ]
    all_names = [name for name, _ in calibration + validation]
    if len(all_names) != len(set(all_names)):
        raise ValueError("Calibration and validation dataset names must be unique")

    calibration_sets = collect_logits(
        model,
        calibration,
        root,
        args.feature_schema,
        args.label_mode,
        args.sequence_length,
        args.batch_size,
        args.rebuild_object_cache,
        report_labels,
    )
    validation_sets = collect_logits(
        model,
        validation,
        root,
        args.feature_schema,
        args.label_mode,
        args.sequence_length,
        args.batch_size,
        args.rebuild_object_cache,
        report_labels,
    )
    calibration_logits = np.concatenate([item.logits for item in calibration_sets])
    calibration_labels = np.concatenate([item.labels for item in calibration_sets])
    temperature, bias, fit_metrics = fit_calibration(
        calibration_logits,
        calibration_labels,
        fit_bias=args.fit == "affine",
        bias_regularization=args.bias_regularization,
        max_iterations=args.max_iterations,
        report_labels=report_labels,
    )
    write_calibrated_model(
        model,
        output,
        temperature,
        bias,
        report_labels,
        args.sequence_length,
    )

    calibration_names = {item.name for item in calibration_sets}
    evaluation_sets = calibration_sets + validation_sets
    thresholds = sorted({0.5, 0.6, 0.7, args.minimum_confidence, 0.8, 0.9})
    dataset_reports = []
    for item in evaluation_sets:
        calibrated_logits = item.logits / temperature + bias[None, :]
        dataset_reports.append(
            {
                "dataset": item.name,
                "directory": str(item.directory),
                "role": "calibration" if item.name in calibration_names else "validation",
                "windows": int(len(item.labels)),
                "baseline": evaluate_logits(
                    item.logits, item.labels, args.minimum_confidence, report_labels
                ),
                "calibrated": evaluate_calibrated_logits(
                    item.logits,
                    item.labels,
                    temperature,
                    bias,
                    args.minimum_confidence,
                    report_labels,
                ),
                "calibratedByThreshold": threshold_metrics(
                    item.logits,
                    item.labels,
                    temperature,
                    bias,
                    thresholds,
                    report_labels,
                ),
                "argmaxChangedWindows": int(
                    np.sum(item.logits.argmax(axis=1) != calibrated_logits.argmax(axis=1))
                ),
            }
        )

    report: dict[str, object] = {
        "schemaVersion": 2,
        "status": "calibrated-candidate",
        "sourceModel": str(model),
        "sourceModelSha256": file_sha256(model),
        "outputModel": str(output),
        "outputModelSha256": file_sha256(output),
        "featureSchema": args.feature_schema,
        "labelMode": args.label_mode,
        "sequenceLength": args.sequence_length,
        "targetFps": TARGET_FPS,
        "calibration": {
            "method": "temperature" if args.fit == "temperature" else "affine-logit-v1",
            "temperature": temperature,
            "classBias": [float(value) for value in bias],
            "biasRegularization": args.bias_regularization,
            "maxIterations": args.max_iterations,
            "fitWindows": int(len(calibration_labels)),
            **fit_metrics,
        },
        "minimumConfidence": args.minimum_confidence,
        "calibrationDatasets": [
            {"name": item.name, "directory": str(item.directory), "windows": int(len(item.labels))}
            for item in calibration_sets
        ],
        "validationDatasets": [
            {"name": item.name, "directory": str(item.directory), "windows": int(len(item.labels))}
            for item in validation_sets
        ],
        "datasets": dataset_reports,
    }
    if validation_sets:
        validation_logits = np.concatenate([item.logits for item in validation_sets])
        validation_labels = np.concatenate([item.labels for item in validation_sets])
        report["validationOverall"] = {
            "baseline": evaluate_logits(
                validation_logits,
                validation_labels,
                args.minimum_confidence,
                report_labels,
            ),
            "calibrated": evaluate_calibrated_logits(
                validation_logits,
                validation_labels,
                temperature,
                bias,
                args.minimum_confidence,
                report_labels,
            ),
            "calibratedByThreshold": threshold_metrics(
                validation_logits,
                validation_labels,
                temperature,
                bias,
                thresholds,
                report_labels,
            ),
        }
    report_path = output.with_suffix(".calibration.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
