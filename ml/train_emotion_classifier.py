from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from laboratory_monitoring.constants import (
    BLENDSHAPE_NAMES,
    EMOTION_CLASSES,
    EMOTION_CLASS_METADATA,
)


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Train a browser-native standardized softmax emotion classifier."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=workspace / "ml" / "data" / "lab_monitor" / "emotion-features.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace / "ml" / "artifacts" / "lab-monitor" / "emotion",
    )
    parser.add_argument("--epochs", type=int, default=1800)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--l2", type=float, default=0.002)
    parser.add_argument("--patience", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-missing-val-classes", action="store_true")
    return parser.parse_args()


def load_features(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"feature CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(BLENDSHAPE_NAMES) | {"split", "label", "source"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"feature CSV missing columns: {sorted(missing)}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("feature CSV is empty")
    features: list[list[float]] = []
    labels: list[int] = []
    splits: list[str] = []
    for line_number, row in enumerate(rows, start=2):
        split = (row.get("split") or "").strip().lower()
        label = (row.get("label") or "").strip().lower()
        if split not in {"train", "val"}:
            raise ValueError(f"line {line_number}: split must be train or val")
        if label not in EMOTION_CLASSES:
            raise ValueError(f"line {line_number}: invalid label {label!r}")
        try:
            vector = [float(row[name]) for name in BLENDSHAPE_NAMES]
        except (TypeError, ValueError) as error:
            raise ValueError(f"line {line_number}: invalid blendshape value") from error
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"line {line_number}: non-finite blendshape value")
        features.append(vector)
        labels.append(EMOTION_CLASSES.index(label))
        splits.append(split)
    return (
        np.asarray(features, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(splits),
        rows,
    )


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / np.sum(values, axis=1, keepdims=True)


def cross_entropy(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    class_weights: np.ndarray,
    l2: float,
) -> float:
    probabilities = softmax(x @ weights.T + bias)
    selected = probabilities[np.arange(len(y)), y]
    sample_weights = class_weights[y]
    loss = -np.sum(sample_weights * np.log(np.clip(selected, 1e-12, 1))) / np.sum(sample_weights)
    return float(loss + 0.5 * l2 * np.sum(weights * weights))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    size = len(EMOTION_CLASSES)
    matrix = np.zeros((size, size), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        matrix[int(truth), int(prediction)] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for index, label in enumerate(EMOTION_CLASSES):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        support = int(matrix[index, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else 0.0,
        "macroF1": float(np.mean(f1_values)),
        "perClass": per_class,
        "confusionMatrix": {
            "labels": list(EMOTION_CLASSES),
            "values": matrix.tolist(),
        },
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.learning_rate <= 0 or args.l2 < 0 or args.patience <= 0:
        raise ValueError("invalid training hyperparameters")
    features_path = args.features.resolve()
    output = args.output.resolve()
    x, y, splits, rows = load_features(features_path)
    train_mask = splits == "train"
    val_mask = splits == "val"
    if not np.any(train_mask) or not np.any(val_mask):
        raise ValueError("both train and val rows are required")

    source_splits: dict[str, set[str]] = {}
    for row in rows:
        source_splits.setdefault(row["source"], set()).add(row["split"])
    leaked = sorted(source for source, values in source_splits.items() if len(values) > 1)
    if leaked:
        raise ValueError(f"source leakage between train and val: {leaked[:8]}")

    train_counts = Counter(y[train_mask].tolist())
    val_counts = Counter(y[val_mask].tolist())
    missing_train = [EMOTION_CLASSES[i] for i in range(len(EMOTION_CLASSES)) if train_counts[i] == 0]
    missing_val = [EMOTION_CLASSES[i] for i in range(len(EMOTION_CLASSES)) if val_counts[i] == 0]
    if missing_train:
        raise ValueError(f"training split missing classes: {missing_train}")
    if missing_val and not args.allow_missing_val_classes:
        raise ValueError(f"validation split missing classes: {missing_val}")

    x_train = x[train_mask]
    y_train = y[train_mask]
    x_val = x[val_mask]
    y_val = y[val_mask]
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-6] = 1.0
    train_standardized = (x_train - mean) / scale
    val_standardized = (x_val - mean) / scale

    rng = np.random.default_rng(args.seed)
    weights = rng.normal(0, 0.01, (len(EMOTION_CLASSES), len(BLENDSHAPE_NAMES)))
    bias = np.zeros(len(EMOTION_CLASSES), dtype=np.float64)
    inverse = np.asarray(
        [len(y_train) / (len(EMOTION_CLASSES) * train_counts[i]) for i in range(len(EMOTION_CLASSES))],
        dtype=np.float64,
    )
    best_loss = float("inf")
    best_weights = weights.copy()
    best_bias = bias.copy()
    best_epoch = 0
    stale = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        logits = train_standardized @ weights.T + bias
        probabilities = softmax(logits)
        target = np.zeros_like(probabilities)
        target[np.arange(len(y_train)), y_train] = 1
        sample_weights = inverse[y_train]
        normalizer = np.sum(sample_weights)
        gradient_logits = (probabilities - target) * sample_weights[:, None] / normalizer
        gradient_weights = gradient_logits.T @ train_standardized + args.l2 * weights
        gradient_bias = gradient_logits.sum(axis=0)
        learning_rate = args.learning_rate / np.sqrt(1 + epoch / 500)
        weights -= learning_rate * gradient_weights
        bias -= learning_rate * gradient_bias

        val_loss = cross_entropy(
            val_standardized, y_val, weights, bias, inverse, args.l2
        )
        if epoch == 1 or epoch % 50 == 0:
            history.append({"epoch": epoch, "validationLoss": val_loss})
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_epoch = epoch
            best_weights = weights.copy()
            best_bias = bias.copy()
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    weights = best_weights
    bias = best_bias
    train_prediction = np.argmax(train_standardized @ weights.T + bias, axis=1)
    val_logits = val_standardized @ weights.T + bias
    val_probabilities = softmax(val_logits)
    val_prediction = np.argmax(val_probabilities, axis=1)

    model = {
        "schemaVersion": 1,
        "modelType": "standardized-softmax-regression",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "featureNames": list(BLENDSHAPE_NAMES),
        "classes": [
            {"kind": name, **EMOTION_CLASS_METADATA[name]} for name in EMOTION_CLASSES
        ],
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "classifier": {"weights": weights.tolist(), "bias": bias.tolist()},
        "minimumConfidence": 0.38,
        "privacy": {
            "identityRecognition": False,
            "faceStorage": False,
            "outputMeaning": "expression candidate, not psychological diagnosis",
        },
    }
    model_path = output / "emotion-model.json"
    write_json(model_path, model)
    summary = {
        "schemaVersion": 1,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "task": "emotion-candidate-classification",
        "modelType": model["modelType"],
        "sourceFeatures": str(features_path),
        "seed": args.seed,
        "bestEpoch": best_epoch,
        "bestValidationLoss": best_loss,
        "effectiveEpochs": epoch,
        "counts": {
            "train": {EMOTION_CLASSES[i]: train_counts[i] for i in range(len(EMOTION_CLASSES))},
            "val": {EMOTION_CLASSES[i]: val_counts[i] for i in range(len(EMOTION_CLASSES))},
        },
        "trainMetrics": metrics(y_train, train_prediction),
        "validationMetrics": metrics(y_val, val_prediction),
        "validationConfidence": {
            "mean": float(np.mean(np.max(val_probabilities, axis=1))),
            "minimum": float(np.min(np.max(val_probabilities, axis=1))),
        },
        "history": history,
        "artifact": {
            "path": model_path.name,
            "bytes": model_path.stat().st_size,
            "sha256": sha256(model_path),
        },
        "warning": "Metrics are meaningful only when validation people and source videos are independent of training data.",
    }
    metrics_path = output / "metrics-summary.json"
    write_json(metrics_path, summary)
    print(
        json.dumps(
            {
                "model": str(model_path),
                "metrics": str(metrics_path),
                "validation": summary["validationMetrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
