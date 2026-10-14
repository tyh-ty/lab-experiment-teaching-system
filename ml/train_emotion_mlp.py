from __future__ import annotations

import argparse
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
    BLENDSHAPE_NAMES,
    EMOTION_CLASSES,
    EMOTION_CLASS_METADATA,
)
from train_emotion_classifier import load_features, metrics


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Train a browser-native standardized MLP emotion classifier."
    )
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument(
        "--accepted-accuracy-floor",
        type=float,
        default=0.80,
        help="Minimum validation accuracy for confidence-gated predictions.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


class EmotionMlp(nn.Module):
    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.hidden = nn.Linear(len(BLENDSHAPE_NAMES), hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, len(EMOTION_CLASSES))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.output(self.dropout(torch.relu(self.hidden(inputs))))


def sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def confidence_threshold(
    probabilities: np.ndarray, labels: np.ndarray, accuracy_floor: float
) -> tuple[float, dict[str, float | int]]:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    candidates: list[dict[str, float | int]] = []
    for threshold in np.arange(0.35, 0.81, 0.01):
        selected = confidence >= threshold
        count = int(selected.sum())
        accuracy = float(np.mean(predictions[selected] == labels[selected])) if count else 0.0
        coverage = count / len(labels)
        candidates.append(
            {
                "threshold": round(float(threshold), 2),
                "accuracy": accuracy,
                "coverage": coverage,
                "accepted": count,
            }
        )
    qualified = [
        row
        for row in candidates
        if float(row["accuracy"]) >= accuracy_floor and float(row["coverage"]) >= 0.25
    ]
    selected = max(
        qualified or candidates,
        key=lambda row: (
            float(row["coverage"]) if qualified else float(row["accuracy"]),
            float(row["accuracy"]),
            -float(row["threshold"]),
        ),
    )
    return float(selected["threshold"]), selected


def main() -> None:
    args = parse_args()
    if (
        args.hidden_size <= 0
        or args.epochs <= 0
        or args.learning_rate <= 0
        or args.weight_decay < 0
        or not 0 <= args.dropout < 1
        or args.patience <= 0
        or not 0 < args.accepted_accuracy_floor <= 1
    ):
        raise ValueError("invalid training hyperparameters")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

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
    leaked = [source for source, values in source_splits.items() if len(values) > 1]
    if leaked:
        raise ValueError(f"source leakage between train and val: {leaked[:8]}")

    train_counts = Counter(y[train_mask].tolist())
    val_counts = Counter(y[val_mask].tolist())
    missing = [
        EMOTION_CLASSES[index]
        for index in range(len(EMOTION_CLASSES))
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

    train_x = torch.tensor(x_train, dtype=torch.float32, device=device)
    train_y = torch.tensor(y_train, dtype=torch.long, device=device)
    val_x = torch.tensor(x_val, dtype=torch.float32, device=device)
    val_y = torch.tensor(y_val, dtype=torch.long, device=device)
    class_weights = torch.tensor(
        [len(y_train) / (len(EMOTION_CLASSES) * train_counts[index]) for index in range(len(EMOTION_CLASSES))],
        dtype=torch.float32,
        device=device,
    )

    model = EmotionMlp(args.hidden_size, args.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_function(model(val_x), val_y).item())
        if epoch == 1 or epoch % 10 == 0:
            history.append(
                {
                    "epoch": epoch,
                    "trainingLoss": float(loss.item()),
                    "validationLoss": val_loss,
                }
            )
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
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
        raise RuntimeError("training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_logits = model(train_x).cpu().numpy()
        val_logits = model(val_x).cpu().numpy()
    train_prediction = train_logits.argmax(axis=1)
    val_probabilities = torch.softmax(torch.tensor(val_logits), dim=1).numpy()
    val_prediction = val_probabilities.argmax(axis=1)
    threshold, threshold_metrics = confidence_threshold(
        val_probabilities, y_val, args.accepted_accuracy_floor
    )

    hidden_weight = model.hidden.weight.detach().cpu().numpy()
    hidden_bias = model.hidden.bias.detach().cpu().numpy()
    output_weight = model.output.weight.detach().cpu().numpy()
    output_bias = model.output.bias.detach().cpu().numpy()
    artifact = {
        "schemaVersion": 1,
        "modelType": "standardized-mlp-classifier",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "featureNames": list(BLENDSHAPE_NAMES),
        "classes": [
            {"kind": name, **EMOTION_CLASS_METADATA[name]} for name in EMOTION_CLASSES
        ],
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "classifier": {
            "layers": [
                {
                    "weights": hidden_weight.tolist(),
                    "bias": hidden_bias.tolist(),
                    "activation": "relu",
                },
                {
                    "weights": output_weight.tolist(),
                    "bias": output_bias.tolist(),
                    "activation": "linear",
                },
            ]
        },
        "minimumConfidence": threshold,
        "privacy": {
            "identityRecognition": False,
            "faceStorage": False,
            "outputMeaning": "expression candidate, not psychological diagnosis",
        },
    }
    model_path = output / "emotion-model.json"
    write_json(model_path, artifact)
    summary = {
        "schemaVersion": 1,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "task": "emotion-candidate-classification",
        "modelType": artifact["modelType"],
        "sourceFeatures": str(features_path),
        "seed": args.seed,
        "hiddenSize": args.hidden_size,
        "acceptedAccuracyFloor": args.accepted_accuracy_floor,
        "bestEpoch": best_epoch,
        "bestValidationLoss": best_loss,
        "effectiveEpochs": epoch,
        "counts": {
            "train": {EMOTION_CLASSES[i]: train_counts[i] for i in range(len(EMOTION_CLASSES))},
            "val": {EMOTION_CLASSES[i]: val_counts[i] for i in range(len(EMOTION_CLASSES))},
        },
        "trainMetrics": metrics(y_train, train_prediction),
        "validationMetrics": metrics(y_val, val_prediction),
        "confidencePolicy": threshold_metrics,
        "history": history,
        "artifact": {
            "path": model_path.name,
            "bytes": model_path.stat().st_size,
            "sha256": sha256(model_path),
        },
        "independentLaboratoryEvaluation": False,
        "warning": "FER2013 metrics are a public facial-expression baseline, not laboratory-camera accuracy.",
    }
    metrics_path = output / "metrics-summary.json"
    write_json(metrics_path, summary)
    print(
        json.dumps(
            {
                "model": str(model_path),
                "metrics": str(metrics_path),
                "validation": summary["validationMetrics"],
                "confidencePolicy": threshold_metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
