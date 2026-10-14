"""Train the browser-native temporal safety behavior baseline.

The first artifact is intentionally lightweight and runs on features already
available from MediaPipe Pose.  It can be retrained later from a CSV with the
same feature columns and ``label``/``split`` fields after real clips are
annotated.
"""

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


CLASSES = ("normal", "fight", "push", "fall", "run")
CLASS_METADATA = {
    "normal": {
        "label": "正常实验行为",
        "summary": "连续画面中的人员运动未形成危险行为候选。",
        "safetyDisposition": "safe",
    },
    "fight": {
        "label": "疑似打架或冲突",
        "summary": "多人近距离快速运动和上肢剧烈变化接近冲突行为样本。",
        "safetyDisposition": "risk",
    },
    "push": {
        "label": "疑似推搡",
        "summary": "多人距离快速缩短并伴随明显身体位移。",
        "safetyDisposition": "risk",
    },
    "fall": {
        "label": "疑似摔倒",
        "summary": "人员躯干角度和垂直位移在连续画面中出现明显变化。",
        "safetyDisposition": "risk",
    },
    "run": {
        "label": "疑似快速奔跑",
        "summary": "人员整体位移速度持续高于普通实验操作。",
        "safetyDisposition": "review",
    },
}

FEATURE_NAMES = (
    "person_count_mean",
    "person_count_max",
    "minimum_pair_distance",
    "pair_approach_speed",
    "max_wrist_speed",
    "mean_wrist_speed",
    "max_body_speed",
    "mean_body_speed",
    "max_vertical_speed",
    "max_torso_angle",
    "max_torso_angle_change",
    "max_vertical_drop",
    "max_horizontal_displacement",
    "duration_seconds",
    "valid_frame_ratio",
)


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train a browser-native temporal safety behavior classifier."
    )
    parser.add_argument(
        "--features",
        type=Path,
        help="Optional CSV with feature columns, label, and split=train|val.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace / "projects" / "public" / "models" / "lab-behavior",
    )
    parser.add_argument("--samples-per-class", type=int, default=1200)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument(
        "--risk-confidence",
        type=float,
        default=0.75,
        help="Minimum confidence for a non-normal behavior alert.",
    )
    parser.add_argument("--seed", type=int, default=20260830)
    return parser.parse_args()


class BehaviorMlp(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(len(FEATURE_NAMES), hidden_size)
        self.output = nn.Linear(hidden_size, len(CLASSES))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.output(torch.relu(self.hidden(inputs)))


def clipped_normal(
    rng: np.random.Generator,
    mean: float,
    std: float,
    low: float,
    high: float,
    size: int,
) -> np.ndarray:
    return np.clip(rng.normal(mean, std, size), low, high)


def synthetic_class(
    label: str, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Create a separable motion baseline for the first browser artifact.

    These are feature-level fixtures, not a substitute for annotated camera
    clips.  The generated model is useful for validating the full runtime
    contract before real behavior labels are available.
    """

    person_count = clipped_normal(rng, 1.2, 0.22, 1, 3, count)
    person_max = clipped_normal(rng, 1.6, 0.45, 1, 4, count)
    pair_distance = clipped_normal(rng, 3.0, 0.45, 1.2, 4.5, count)
    approach = clipped_normal(rng, 0.05, 0.08, 0, 0.5, count)
    wrist = clipped_normal(rng, 0.35, 0.18, 0, 1.2, count)
    mean_wrist = clipped_normal(rng, 0.18, 0.09, 0, 0.8, count)
    body = clipped_normal(rng, 0.22, 0.12, 0, 0.9, count)
    mean_body = clipped_normal(rng, 0.14, 0.07, 0, 0.7, count)
    vertical_speed = clipped_normal(rng, 0.18, 0.1, 0, 0.8, count)
    angle = clipped_normal(rng, 22, 9, 0, 65, count)
    angle_change = clipped_normal(rng, 12, 6, 0, 50, count)
    vertical_drop = clipped_normal(rng, 0.12, 0.08, 0, 0.7, count)
    horizontal = clipped_normal(rng, 0.2, 0.12, 0, 0.9, count)
    duration = clipped_normal(rng, 1.5, 0.25, 0.9, 2.5, count)
    valid_ratio = clipped_normal(rng, 0.98, 0.015, 0.75, 1, count)

    if label == "fight":
        person_count = clipped_normal(rng, 2.1, 0.3, 2, 4, count)
        person_max = clipped_normal(rng, 2.4, 0.45, 2, 4, count)
        pair_distance = clipped_normal(rng, 1.05, 0.3, 0.35, 1.8, count)
        approach = clipped_normal(rng, 0.55, 0.25, 0.05, 1.4, count)
        wrist = clipped_normal(rng, 1.35, 0.35, 0.65, 2.4, count)
        mean_wrist = clipped_normal(rng, 0.85, 0.25, 0.35, 1.7, count)
        body = clipped_normal(rng, 0.75, 0.28, 0.25, 1.8, count)
        mean_body = clipped_normal(rng, 0.45, 0.18, 0.15, 1.2, count)
        angle_change = clipped_normal(rng, 32, 9, 8, 65, count)
        horizontal = clipped_normal(rng, 0.7, 0.25, 0.2, 1.6, count)
    elif label == "push":
        person_count = clipped_normal(rng, 2.0, 0.25, 2, 3, count)
        person_max = clipped_normal(rng, 2.1, 0.3, 2, 3, count)
        pair_distance = clipped_normal(rng, 0.9, 0.25, 0.3, 1.6, count)
        approach = clipped_normal(rng, 1.0, 0.3, 0.35, 1.8, count)
        wrist = clipped_normal(rng, 0.8, 0.28, 0.25, 1.7, count)
        mean_wrist = clipped_normal(rng, 0.42, 0.16, 0.12, 1, count)
        body = clipped_normal(rng, 1.0, 0.3, 0.35, 2.0, count)
        mean_body = clipped_normal(rng, 0.6, 0.2, 0.2, 1.3, count)
        horizontal = clipped_normal(rng, 1.0, 0.3, 0.35, 2, count)
    elif label == "fall":
        person_count = clipped_normal(rng, 1.2, 0.3, 1, 2, count)
        person_max = clipped_normal(rng, 1.4, 0.4, 1, 3, count)
        pair_distance = clipped_normal(rng, 3.0, 0.4, 1.5, 4.5, count)
        body = clipped_normal(rng, 1.1, 0.3, 0.4, 2.2, count)
        mean_body = clipped_normal(rng, 0.55, 0.2, 0.2, 1.3, count)
        vertical_speed = clipped_normal(rng, 1.25, 0.35, 0.45, 2.5, count)
        angle = clipped_normal(rng, 72, 10, 48, 90, count)
        angle_change = clipped_normal(rng, 48, 12, 18, 80, count)
        vertical_drop = clipped_normal(rng, 1.1, 0.3, 0.45, 2, count)
        horizontal = clipped_normal(rng, 0.55, 0.2, 0.1, 1.3, count)
    elif label == "run":
        person_count = clipped_normal(rng, 1.3, 0.35, 1, 3, count)
        person_max = clipped_normal(rng, 1.7, 0.45, 1, 4, count)
        body = clipped_normal(rng, 1.5, 0.35, 0.7, 2.5, count)
        mean_body = clipped_normal(rng, 0.95, 0.25, 0.35, 1.8, count)
        wrist = clipped_normal(rng, 0.85, 0.3, 0.25, 1.8, count)
        mean_wrist = clipped_normal(rng, 0.55, 0.2, 0.15, 1.3, count)
        vertical_speed = clipped_normal(rng, 0.8, 0.25, 0.25, 1.7, count)
        horizontal = clipped_normal(rng, 1.4, 0.35, 0.55, 2.5, count)

    return np.column_stack(
        [
            person_count,
            person_max,
            pair_distance,
            approach,
            wrist,
            mean_wrist,
            body,
            mean_body,
            vertical_speed,
            angle,
            angle_change,
            vertical_drop,
            horizontal,
            duration,
            valid_ratio,
        ]
    ).astype(np.float32)


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values: list[list[float]] = []
    labels: list[int] = []
    splits: list[str] = []
    class_indices = {name: index for index, name in enumerate(CLASSES)}
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [
            name for name in (*FEATURE_NAMES, "label", "split")
            if name not in (reader.fieldnames or [])
        ]
        if missing:
            raise ValueError(f"feature CSV missing columns: {missing}")
        for row in reader:
            label = row["label"]
            split = row["split"]
            if label not in class_indices or split not in {"train", "val"}:
                raise ValueError(f"invalid label or split: {label!r}, {split!r}")
            current = [float(row[name]) for name in FEATURE_NAMES]
            if not np.all(np.isfinite(current)):
                raise ValueError("feature CSV contains non-finite values")
            values.append(current)
            labels.append(class_indices[label])
            splits.append(split)
    return (
        np.asarray(values, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(splits),
    )


def make_dataset(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if args.features:
        x, y, splits = load_csv(args.features.resolve())
        return x, y, splits, str(args.features.resolve())
    if args.samples_per_class <= 0:
        raise ValueError("--samples-per-class must be positive")
    rng = np.random.default_rng(args.seed)
    train_values: list[np.ndarray] = []
    train_labels: list[np.ndarray] = []
    val_values: list[np.ndarray] = []
    val_labels: list[np.ndarray] = []
    for index, label in enumerate(CLASSES):
        generated = synthetic_class(label, args.samples_per_class, rng)
        rng.shuffle(generated, axis=0)
        split_at = max(1, int(len(generated) * 0.8))
        train_values.append(generated[:split_at])
        train_labels.append(np.full(split_at, index, dtype=np.int64))
        val_values.append(generated[split_at:])
        val_labels.append(np.full(len(generated) - split_at, index, dtype=np.int64))
    return (
        np.concatenate(train_values + val_values),
        np.concatenate(train_labels + val_labels),
        np.asarray(
            ["train"] * sum(len(item) for item in train_values)
            + ["val"] * sum(len(item) for item in val_values)
        ),
        "synthetic-motion-baseline",
    )


def metrics(expected: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for left, right in zip(expected, predicted):
        matrix[int(left), int(right)] += 1
    recalls = []
    per_class: dict[str, dict[str, float | int]] = {}
    for index, label in enumerate(CLASSES):
        true_positive = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        recalls.append(recall)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "accuracy": float(np.mean(expected == predicted)),
        "macroRecall": float(np.mean(recalls)),
        "perClass": per_class,
        "confusionMatrix": {"labels": list(CLASSES), "values": matrix.tolist()},
    }


def main() -> None:
    args = parse_args()
    if (
        args.hidden_size <= 0
        or args.epochs <= 0
        or args.learning_rate <= 0
        or args.weight_decay < 0
        or not 0 < args.risk_confidence <= 1
    ):
        raise ValueError("invalid training hyperparameters")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))

    x, y, splits, source = make_dataset(args)
    train_mask = splits == "train"
    val_mask = splits == "val"
    if not np.any(train_mask) or not np.any(val_mask):
        raise ValueError("both train and val rows are required")
    for index, label in enumerate(CLASSES):
        if not np.any(y[train_mask] == index) or not np.any(y[val_mask] == index):
            raise ValueError(f"train or val split missing class {label}")

    mean = x[train_mask].mean(axis=0)
    scale = x[train_mask].std(axis=0)
    scale[scale < 1e-6] = 1.0
    x_scaled = (x - mean) / scale
    train_x = torch.tensor(x_scaled[train_mask], dtype=torch.float32)
    train_y = torch.tensor(y[train_mask], dtype=torch.long)
    val_x = torch.tensor(x_scaled[val_mask], dtype=torch.float32)
    val_y = torch.tensor(y[val_mask], dtype=torch.long)
    counts = Counter(train_y.tolist())
    class_weights = torch.tensor(
        [len(train_y) / (len(CLASSES) * counts[index]) for index in range(len(CLASSES))],
        dtype=torch.float32,
    )
    model = BehaviorMlp(args.hidden_size)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    for _ in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_function(model(val_x), val_y).item())
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_predictions = model(train_x).argmax(dim=1).numpy()
        val_predictions = model(val_x).argmax(dim=1).numpy()

    artifact = {
        "schemaVersion": 1,
        "modelType": "standardized-temporal-mlp-classifier",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "status": "baseline-synthetic" if not args.features else "trained-csv",
        "windowLength": 12,
        "featureNames": list(FEATURE_NAMES),
        "classes": [
            {"kind": label, **CLASS_METADATA[label]} for label in CLASSES
        ],
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "classifier": {
            "layers": [
                {
                    "weights": model.hidden.weight.detach().numpy().tolist(),
                    "bias": model.hidden.bias.detach().numpy().tolist(),
                    "activation": "relu",
                },
                {
                    "weights": model.output.weight.detach().numpy().tolist(),
                    "bias": model.output.bias.detach().numpy().tolist(),
                    "activation": "linear",
                },
            ]
        },
        "minimumConfidence": 0.55,
        "riskConfidence": args.risk_confidence,
        "stabilizationMs": 1200,
        "training": {
            "source": source,
            "seed": args.seed,
            "trainRows": int(train_mask.sum()),
            "validationRows": int(val_mask.sum()),
            "bestValidationLoss": best_loss,
        },
        "warning": (
            "The initial artifact is trained on feature-level synthetic motion "
            "fixtures. Annotated multi-person camera clips are required before "
            "claiming real laboratory behavior accuracy."
        ),
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "behavior-model.json"
    model_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "schemaVersion": 1,
        "task": "temporal-safety-behavior-classification",
        "modelType": artifact["modelType"],
        "source": source,
        "classes": list(CLASSES),
        "trainMetrics": metrics(y[train_mask], train_predictions),
        "validationMetrics": metrics(y[val_mask], val_predictions),
        "artifact": {
            "path": model_path.name,
            "bytes": model_path.stat().st_size,
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        },
        "warning": artifact["warning"],
    }
    (output / "metrics-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
