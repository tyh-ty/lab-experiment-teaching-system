from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from laboratory_monitoring.constants import (
    POSTURE_CLASSES,
    POSTURE_CLASS_METADATA,
    POSTURE_FEATURE_NAMES,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a browser-native posture classification MLP."
    )
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hidden-sizes", default="16,32,64")
    parser.add_argument("--epochs", type=int, default=700)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=0.0008)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--patience", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


class PostureMlp(nn.Module):
    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.hidden = nn.Linear(len(POSTURE_FEATURE_NAMES), hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, len(POSTURE_CLASSES))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.output(self.dropout(torch.relu(self.hidden(inputs))))


def load_features(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, str]]]:
    rows: list[dict[str, str]] = []
    values: list[list[float]] = []
    labels: list[int] = []
    splits: list[str] = []
    class_indices = {name: index for index, name in enumerate(POSTURE_CLASSES)}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [name for name in POSTURE_FEATURE_NAMES if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"feature CSV missing columns: {missing[:8]}")
        for row in reader:
            label = row.get("label", "")
            split = row.get("split", "")
            if label not in class_indices or split not in {"train", "val"}:
                raise ValueError(f"invalid label or split: {label!r}, {split!r}")
            current = [float(row[name]) for name in POSTURE_FEATURE_NAMES]
            if not np.all(np.isfinite(current)):
                raise ValueError(f"non-finite feature row: {row.get('source', '?')}")
            rows.append(row)
            values.append(current)
            labels.append(class_indices[label])
            splits.append(split)
    if not rows:
        raise ValueError("feature CSV is empty")
    return (
        np.asarray(values, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(splits),
        rows,
    )


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    class_count = len(POSTURE_CLASSES)
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    for expected, predicted in zip(y_true, y_pred):
        matrix[int(expected), int(predicted)] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for index, name in enumerate(POSTURE_CLASSES):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        support = int(matrix[index, :].sum())
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        f1_values.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macroF1": float(np.mean(f1_values)),
        "perClass": per_class,
        "confusionMatrix": {
            "labels": list(POSTURE_CLASSES),
            "values": matrix.tolist(),
        },
    }


def binary_metrics(expected: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    true_positive = int(np.sum(expected & predicted))
    false_positive = int(np.sum(~expected & predicted))
    false_negative = int(np.sum(expected & ~predicted))
    true_negative = int(np.sum(~expected & ~predicted))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "accuracy": (true_positive + true_negative) / max(1, len(expected)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "truePositive": true_positive,
        "falsePositive": false_positive,
        "falseNegative": false_negative,
        "trueNegative": true_negative,
    }


def calibrate_thresholds(
    probabilities: np.ndarray, labels: np.ndarray
) -> tuple[float, float, float, dict[str, object]]:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    confidence_rows: list[dict[str, float | int]] = []
    for threshold in np.arange(0.34, 0.91, 0.01):
        accepted = confidence >= threshold
        count = int(accepted.sum())
        confidence_rows.append(
            {
                "threshold": round(float(threshold), 2),
                "accuracy": float(np.mean(predictions[accepted] == labels[accepted])) if count else 0.0,
                "coverage": count / len(labels),
                "accepted": count,
            }
        )
    qualified_confidence = [
        row
        for row in confidence_rows
        if float(row["accuracy"]) >= 0.8 and float(row["coverage"]) >= 0.4
    ]
    confidence_policy = max(
        qualified_confidence or confidence_rows,
        key=lambda row: (
            float(row["coverage"]) if qualified_confidence else float(row["accuracy"]),
            float(row["accuracy"]),
            -float(row["threshold"]),
        ),
    )

    risk_index = POSTURE_CLASSES.index("posture-risk")
    expected_risk = labels == risk_index
    risk_rows: list[dict[str, float | int]] = []
    for threshold in np.arange(0.35, 0.96, 0.01):
        current = binary_metrics(expected_risk, probabilities[:, risk_index] >= threshold)
        risk_rows.append({"threshold": round(float(threshold), 2), **current})
    qualified_risk = [row for row in risk_rows if float(row["precision"]) >= 0.8]
    risk_policy = max(
        qualified_risk or risk_rows,
        key=lambda row: (
            float(row["recall"]) if qualified_risk else float(row["f1"]),
            float(row["precision"]),
            -float(row["threshold"]),
        ),
    )

    non_risk_prediction = predictions != risk_index
    safe_rows: list[dict[str, float | int]] = []
    for threshold in np.arange(0.5, 0.96, 0.01):
        accepted = non_risk_prediction & (confidence >= threshold)
        count = int(accepted.sum())
        safe_rows.append(
            {
                "threshold": round(float(threshold), 2),
                "accuracy": float(np.mean(predictions[accepted] == labels[accepted])) if count else 0.0,
                "coverage": count / len(labels),
                "accepted": count,
            }
        )
    qualified_safe = [
        row
        for row in safe_rows
        if float(row["accuracy"]) >= 0.85 and int(row["accepted"]) >= 3
    ]
    safe_policy = max(
        qualified_safe or safe_rows,
        key=lambda row: (
            float(row["coverage"]) if qualified_safe else float(row["accuracy"]),
            int(row["accepted"]),
            -float(row["threshold"]),
        ),
    )
    return (
        float(confidence_policy["threshold"]),
        float(risk_policy["threshold"]),
        float(safe_policy["threshold"]),
        {
            "acceptedPrediction": confidence_policy,
            "riskPrediction": risk_policy,
            "safeSuppression": safe_policy,
        },
    )


def train_candidate(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden_size: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, object]:
    random.seed(args.seed + hidden_size)
    np.random.seed(args.seed + hidden_size)
    torch.manual_seed(args.seed + hidden_size)
    model = PostureMlp(hidden_size, args.dropout).to(device)
    train_x = torch.tensor(x_train, dtype=torch.float32, device=device)
    train_y = torch.tensor(y_train, dtype=torch.long, device=device)
    val_x = torch.tensor(x_val, dtype=torch.float32, device=device)
    val_y = torch.tensor(y_val, dtype=torch.long, device=device)
    counts = Counter(y_train.tolist())
    weights = torch.tensor(
        [len(y_train) / (len(POSTURE_CLASSES) * counts[index]) for index in range(len(POSTURE_CLASSES))],
        dtype=torch.float32,
        device=device,
    )
    loss_function = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        training_loss = loss_function(model(train_x), train_y)
        training_loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_function(model(val_x), val_y).item())
        if epoch == 1 or epoch % 20 == 0:
            history.append(
                {
                    "epoch": epoch,
                    "trainingLoss": float(training_loss.item()),
                    "validationLoss": validation_loss,
                }
            )
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_logits = model(train_x).cpu().numpy()
        val_logits = model(val_x).cpu().numpy()
    train_predictions = train_logits.argmax(axis=1)
    val_probabilities = torch.softmax(torch.tensor(val_logits), dim=1).numpy()
    val_predictions = val_probabilities.argmax(axis=1)
    return {
        "hiddenSize": hidden_size,
        "bestEpoch": best_epoch,
        "bestValidationLoss": best_loss,
        "effectiveEpochs": epoch,
        "model": model,
        "trainMetrics": classification_metrics(y_train, train_predictions),
        "validationMetrics": classification_metrics(y_val, val_predictions),
        "validationProbabilities": val_probabilities,
        "history": history,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    hidden_sizes = sorted({int(value.strip()) for value in args.hidden_sizes.split(",") if value.strip()})
    if (
        not hidden_sizes
        or min(hidden_sizes) <= 0
        or args.epochs <= 0
        or args.learning_rate <= 0
        or args.weight_decay < 0
        or not 0 <= args.dropout < 1
        or args.patience <= 0
    ):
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
    missing = [
        POSTURE_CLASSES[index]
        for index in range(len(POSTURE_CLASSES))
        if train_counts[index] == 0 or val_counts[index] == 0
    ]
    if missing:
        raise ValueError(f"train or val split missing classes: {missing}")

    x_train = x[train_mask]
    y_train = y[train_mask]
    x_val = x[val_mask]
    y_val = y[val_mask]
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x_train = (x_train - mean) / scale
    x_val = (x_val - mean) / scale
    device = torch.device(args.device)
    candidates = [
        train_candidate(x_train, y_train, x_val, y_val, hidden_size, args, device)
        for hidden_size in hidden_sizes
    ]
    selected = max(
        candidates,
        key=lambda item: (
            float(item["validationMetrics"]["macroF1"]),
            float(item["validationMetrics"]["accuracy"]),
            -float(item["bestValidationLoss"]),
            -int(item["hiddenSize"]),
        ),
    )
    minimum_confidence, risk_confidence, safe_confidence, confidence_policy = calibrate_thresholds(
        selected["validationProbabilities"], y_val
    )
    model = selected["model"]
    assert isinstance(model, PostureMlp)
    artifact = {
        "schemaVersion": 1,
        "modelType": "standardized-mlp-classifier",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "featureNames": list(POSTURE_FEATURE_NAMES),
        "classes": [
            {"kind": name, **POSTURE_CLASS_METADATA[name]} for name in POSTURE_CLASSES
        ],
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "classifier": {
            "layers": [
                {
                    "weights": model.hidden.weight.detach().cpu().numpy().tolist(),
                    "bias": model.hidden.bias.detach().cpu().numpy().tolist(),
                    "activation": "relu",
                },
                {
                    "weights": model.output.weight.detach().cpu().numpy().tolist(),
                    "bias": model.output.bias.detach().cpu().numpy().tolist(),
                    "activation": "linear",
                },
            ]
        },
        "minimumConfidence": minimum_confidence,
        "riskConfidence": risk_confidence,
        "safeConfidence": safe_confidence,
        "fallback": "existing geometric posture rules",
    }
    model_path = output / "posture-model.json"
    write_json(model_path, artifact)
    candidate_summaries = []
    for candidate in candidates:
        candidate_summaries.append(
            {
                key: value
                for key, value in candidate.items()
                if key not in {"model", "validationProbabilities", "history"}
            }
        )
    summary = {
        "schemaVersion": 1,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "task": "posture-classification",
        "modelType": artifact["modelType"],
        "sourceFeatures": str(features_path),
        "seed": args.seed,
        "selectedHiddenSize": selected["hiddenSize"],
        "bestEpoch": selected["bestEpoch"],
        "bestValidationLoss": selected["bestValidationLoss"],
        "counts": {
            "trainRows": {POSTURE_CLASSES[i]: train_counts[i] for i in range(len(POSTURE_CLASSES))},
            "validationSources": {POSTURE_CLASSES[i]: val_counts[i] for i in range(len(POSTURE_CLASSES))},
        },
        "sourceLeakage": leaked,
        "candidateComparison": candidate_summaries,
        "trainMetrics": selected["trainMetrics"],
        "validationMetrics": selected["validationMetrics"],
        "validationPostureDeviationMetrics": binary_metrics(
            y_val != POSTURE_CLASSES.index("upright"),
            np.asarray(selected["validationProbabilities"]).argmax(axis=1)
            != POSTURE_CLASSES.index("upright"),
        ),
        "confidencePolicy": confidence_policy,
        "history": selected["history"],
        "artifact": {
            "path": model_path.name,
            "bytes": model_path.stat().st_size,
            "sha256": sha256(model_path),
        },
        "independentPersonEvaluation": False,
        "independentLaboratoryEvaluation": False,
        "warning": (
            "This public baseline contains one consenting subject and only 15 "
            "source-disjoint validation images. It is not an independent-person "
            "or laboratory-camera accuracy estimate."
        ),
    }
    metrics_path = output / "metrics-summary.json"
    write_json(metrics_path, summary)
    print(
        json.dumps(
            {
                "model": str(model_path),
                "metrics": str(metrics_path),
                "selectedHiddenSize": selected["hiddenSize"],
                "validation": selected["validationMetrics"],
                "confidencePolicy": confidence_policy,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
