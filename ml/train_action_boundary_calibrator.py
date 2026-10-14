"""Train and validate a domain-robust linear temporal model-2 calibrator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from train_action_boundary_model import dataset_specs, independent_specs
from train_pendulum_action_model import (
    LABELS,
    SEQUENCE_LENGTH as ACTION_SEQUENCE_LENGTH,
    TARGET_FPS,
    DatasetSpec,
    load_dataset_features,
)


FEATURE_SIZE = len(LABELS) + 3
BOUNDARY_LABELS = ["持续", "动作切换"]


@dataclass(frozen=True)
class PreparedSequence:
    dataset_id: str
    features: np.ndarray
    labels: np.ndarray


class LinearTemporalCalibrator(nn.Module):
    def __init__(
        self,
        mean: np.ndarray,
        scale: np.ndarray,
        coefficients: np.ndarray,
        intercept: np.ndarray,
    ):
        super().__init__()
        self.register_buffer("feature_mean", torch.from_numpy(mean).float())
        self.register_buffer("feature_scale", torch.from_numpy(scale).float())
        self.action = nn.Linear(coefficients.shape[1], coefficients.shape[0])
        with torch.no_grad():
            self.action.weight.copy_(torch.from_numpy(coefficients).float())
            self.action.bias.copy_(torch.from_numpy(intercept).float())
        self.register_buffer(
            "boundary_logits", torch.tensor([[5.0, -5.0]], dtype=torch.float32)
        )

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flattened = values.flatten(start_dim=1)
        normalized = (flattened - self.feature_mean) / self.feature_scale
        action_logits = self.action(normalized)
        return action_logits, self.boundary_logits.expand(values.shape[0], -1)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--action-model",
        type=Path,
        default=Path("projects/public/models/action/action.onnx"),
    )
    parser.add_argument("--run-name", default="boundary-v4-calibrated")
    parser.add_argument("--max-iter", type=int, default=800)
    return parser.parse_args()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exponentials = np.exp(shifted)
    return exponentials / max(1e-8, float(exponentials.sum()))


def probability_features(probabilities: np.ndarray) -> np.ndarray:
    output = np.zeros((len(probabilities), FEATURE_SIZE), dtype=np.float32)
    output[:, : len(LABELS)] = probabilities
    output[:, len(LABELS)] = probabilities.max(axis=1)
    entropy = -np.sum(
        probabilities * np.log(np.maximum(probabilities, 1e-8)), axis=1
    )
    output[:, len(LABELS) + 1] = entropy / math.log(len(LABELS))
    output[1:, len(LABELS) + 2] = (
        np.abs(probabilities[1:] - probabilities[:-1]).sum(axis=1) / 2
    )
    return output


def infer_model_1(
    dataset_id: str,
    raw_features: np.ndarray,
    session: ort.InferenceSession,
    cache_dir: Path,
    action_hash: str,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{dataset_id}-{action_hash[:12]}.npz"
    if cache_path.exists():
        cached = np.load(cache_path)["probabilities"].astype(np.float32)
        if len(cached) == len(raw_features):
            return cached
    probabilities = np.full(
        (len(raw_features), len(LABELS)), 1 / len(LABELS), dtype=np.float32
    )
    input_name = session.get_inputs()[0].name
    for frame_index in range(ACTION_SEQUENCE_LENGTH - 1, len(raw_features)):
        window = raw_features[
            frame_index - ACTION_SEQUENCE_LENGTH + 1 : frame_index + 1
        ].T[None]
        logits = session.run(None, {input_name: window.astype(np.float32)})[0][0]
        probabilities[frame_index] = softmax(logits)
    np.savez_compressed(cache_path, probabilities=probabilities)
    return probabilities


def prepare_sequences(
    root: Path,
    specs: list[DatasetSpec],
    action_session: ort.InferenceSession,
    action_hash: str,
) -> list[PreparedSequence]:
    detector_path = root / "projects/public/models/lab-yolo/detector-legacy.onnx"
    detector_config_path = (
        root / "projects/public/models/lab-yolo/detector-legacy-config.json"
    )
    cache_dir = root / "output/action-boundary-model/probability-cache"
    output = []
    for spec in specs:
        print(f"preparing {spec.dataset_id}")
        raw_features, segments = load_dataset_features(
            spec, detector_path, detector_config_path, False
        )
        probabilities = infer_model_1(
            spec.dataset_id,
            raw_features,
            action_session,
            cache_dir,
            action_hash,
        )
        labels = np.full(len(raw_features), -1, dtype=np.int64)
        for segment in segments:
            start = max(0, round(segment.start_s * TARGET_FPS))
            end = min(len(labels), round(segment.end_s * TARGET_FPS))
            labels[start:end] = segment.label_index
        output.append(
            PreparedSequence(
                dataset_id=spec.dataset_id,
                features=probability_features(probabilities),
                labels=labels,
            )
        )
    return output


def build_windows(
    sequences: list[PreparedSequence], sequence_length: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    output = {}
    minimum_frame = ACTION_SEQUENCE_LENGTH - 1 + sequence_length - 1
    for sequence in sequences:
        windows = []
        labels = []
        for frame_index in range(minimum_frame, len(sequence.features)):
            label = int(sequence.labels[frame_index])
            if label < 0:
                continue
            window = sequence.features[
                frame_index - sequence_length + 1 : frame_index + 1
            ].T
            windows.append(window.reshape(-1))
            labels.append(label)
        output[sequence.dataset_id] = (
            np.stack(windows).astype(np.float32),
            np.asarray(labels, dtype=np.int64),
        )
    return output


def class_weights(labels: np.ndarray, power: float) -> dict[int, float] | None:
    if power <= 0:
        return None
    counts = Counter(labels.tolist())
    total = len(labels)
    return {
        index: (total / (len(LABELS) * max(1, counts.get(index, 0)))) ** power
        for index in range(len(LABELS))
    }


def metrics(expected: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for target, prediction in zip(expected.tolist(), predictions.tolist()):
        confusion[target, prediction] += 1
    recalls = []
    per_class = {}
    for index, label in enumerate(LABELS):
        support = int(confusion[index].sum())
        recall = float(confusion[index, index]) / support if support else None
        if recall is not None:
            recalls.append(recall)
        per_class[label] = {
            "support": support,
            "recall": round(recall, 4) if recall is not None else None,
        }
    selective = []
    confidences = probabilities.max(axis=1)
    for threshold in np.arange(0.4, 0.91, 0.05):
        accepted = confidences >= threshold
        selective.append(
            {
                "threshold": round(float(threshold), 2),
                "coverage": round(float(accepted.mean()), 4),
                "accepted_accuracy": round(
                    float((predictions[accepted] == expected[accepted]).mean())
                    if accepted.any()
                    else 0.0,
                    4,
                ),
            }
        )
    return {
        "accuracy": round(float((predictions == expected).mean()), 4),
        "macro_recall_supported": round(float(np.mean(recalls)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "selective": selective,
    }


def fit_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    c_value: float,
    balance_power: float,
    max_iter: int,
) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    normalized = scaler.fit_transform(train_x)
    classifier = LogisticRegression(
        C=c_value,
        class_weight=class_weights(train_y, balance_power),
        max_iter=max_iter,
        solver="lbfgs",
        multi_class="multinomial",
        random_state=20260821,
    )
    classifier.fit(normalized, train_y)
    return scaler, classifier


def predict(
    scaler: StandardScaler, classifier: LogisticRegression, values: np.ndarray
) -> np.ndarray:
    probabilities = classifier.predict_proba(scaler.transform(values))
    if probabilities.shape[1] != len(LABELS):
        output = np.zeros((len(values), len(LABELS)), dtype=np.float64)
        output[:, classifier.classes_.astype(int)] = probabilities
        return output
    return probabilities


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    action_path = (
        args.action_model.resolve()
        if args.action_model.is_absolute()
        else (root / args.action_model).resolve()
    )
    action_hash = file_hash(action_path)
    action_session = ort.InferenceSession(
        str(action_path), providers=["CPUExecutionProvider"]
    )
    original_specs = dataset_specs(root)
    held_out_specs = independent_specs(root)
    specs = original_specs + held_out_specs
    sequences = prepare_sequences(root, specs, action_session, action_hash)
    original_ids = {spec.dataset_id for spec in original_specs}
    held_out_ids = [spec.dataset_id for spec in held_out_specs]

    candidates = []
    best = None
    best_oof = None
    for sequence_length in (8, 12, 16):
        windows = build_windows(sequences, sequence_length)
        for c_value in (0.02, 0.05, 0.1, 0.25, 0.5):
            for balance_power in (0.0, 0.2, 0.35, 0.5):
                fold_metrics = []
                oof_expected = []
                oof_probabilities = []
                for held_out_id in held_out_ids:
                    train_ids = original_ids | (set(held_out_ids) - {held_out_id})
                    train_x = np.concatenate([windows[name][0] for name in train_ids])
                    train_y = np.concatenate([windows[name][1] for name in train_ids])
                    validation_x, validation_y = windows[held_out_id]
                    scaler, classifier = fit_model(
                        train_x,
                        train_y,
                        c_value,
                        balance_power,
                        args.max_iter,
                    )
                    probabilities = predict(scaler, classifier, validation_x)
                    fold_metrics.append(
                        {
                            "dataset": held_out_id,
                            "metrics": metrics(validation_y, probabilities),
                        }
                    )
                    oof_expected.append(validation_y)
                    oof_probabilities.append(probabilities)
                expected = np.concatenate(oof_expected)
                probabilities = np.concatenate(oof_probabilities)
                aggregate = metrics(expected, probabilities)
                score = (
                    0.65 * aggregate["macro_recall_supported"]
                    + 0.35 * aggregate["accuracy"]
                )
                candidate = {
                    "sequence_length": sequence_length,
                    "c": c_value,
                    "balance_power": balance_power,
                    "score": round(score, 6),
                    "aggregate": aggregate,
                    "folds": fold_metrics,
                }
                candidates.append(candidate)
                if best is None or score > best[0]:
                    best = (score, sequence_length, c_value, balance_power)
                    best_oof = (expected, probabilities)
                print(
                    f"seq={sequence_length} C={c_value} balance={balance_power} "
                    f"macro={aggregate['macro_recall_supported']:.4f} "
                    f"accuracy={aggregate['accuracy']:.4f}"
                )
    if best is None or best_oof is None:
        raise RuntimeError("parameter search did not produce a candidate")
    _, sequence_length, c_value, balance_power = best
    windows = build_windows(sequences, sequence_length)
    all_x = np.concatenate([values[0] for values in windows.values()])
    all_y = np.concatenate([values[1] for values in windows.values()])
    scaler, classifier = fit_model(
        all_x, all_y, c_value, balance_power, args.max_iter
    )

    expected, probabilities = best_oof
    oof_metrics = metrics(expected, probabilities)
    threshold_candidates = [
        item for item in oof_metrics["selective"] if item["coverage"] >= 0.12
    ]
    selected_threshold = max(
        threshold_candidates,
        key=lambda item: (item["accepted_accuracy"], item["coverage"]),
    )["threshold"]

    model = LinearTemporalCalibrator(
        scaler.mean_.astype(np.float32),
        scaler.scale_.astype(np.float32),
        classifier.coef_.astype(np.float32),
        classifier.intercept_.astype(np.float32),
    )
    model.eval()
    output_dir = root / "output/action-boundary-model" / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "action-boundary.onnx"
    state_path = output_dir / "action-boundary.pt"
    config_path = output_dir / "action-boundary-config.json"
    torch.save(model.state_dict(), state_path)
    dummy = torch.zeros(1, FEATURE_SIZE, sequence_length, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["action_output", "boundary_output"],
        opset_version=17,
        dynamo=False,
    )
    verification = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    outputs = verification.run(None, {"input": dummy.numpy()})
    if outputs[0].shape != (1, len(LABELS)) or outputs[1].shape != (
        1,
        len(BOUNDARY_LABELS),
    ):
        raise RuntimeError(f"unexpected ONNX outputs: {[value.shape for value in outputs]}")

    config = {
        "version": 2,
        "status": "proof-of-concept",
        "model": "action-boundary.onnx",
        "featureSchema": "action-probability-sequence-v1",
        "actionLabels": LABELS,
        "boundaryLabels": BOUNDARY_LABELS,
        "input": {
            "name": "input",
            "sequenceLength": sequence_length,
            "featureSize": FEATURE_SIZE,
            "layout": "BCT",
        },
        "outputs": {
            "action": "action_output",
            "boundary": "boundary_output",
            "activation": "softmax",
        },
        "minimumActionConfidence": selected_threshold,
        "minimumBoundaryConfidence": 0.95,
        "transitionLabel": "动作切换",
        "minimumStepDurationMs": 800,
        "stableActionCount": 2,
    }
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "status": "proof-of-concept",
        "action_model_sha256": action_hash,
        "search_scope": {
            "sequence_lengths": [8, 12, 16],
            "c_values": [0.02, 0.05, 0.1, 0.25, 0.5],
            "balance_powers": [0.0, 0.2, 0.35, 0.5],
            "validation": "three whole-video leave-one-out folds",
        },
        "best": {
            "sequence_length": sequence_length,
            "c": c_value,
            "balance_power": balance_power,
            "minimum_action_confidence": selected_threshold,
            "out_of_fold_metrics": oof_metrics,
        },
        "training_datasets": sorted(windows),
        "training_windows": len(all_x),
        "candidates": sorted(
            candidates, key=lambda item: item["score"], reverse=True
        ),
        "artifacts": {
            "state": str(state_path),
            "onnx": str(onnx_path),
            "config": str(config_path),
        },
        "limitations": [
            "The final model uses all currently labelled videos.",
            "Leave-one-video-out validation is stronger than same-video splitting but is still based on public edited videos.",
            "The learned transition head is deliberately disabled; stable action changes provide boundaries until more true boundary recordings are available.",
        ],
    }
    (output_dir / "training-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("best", json.dumps(report["best"], ensure_ascii=False, indent=2))
    print(output_dir)


if __name__ == "__main__":
    main()
