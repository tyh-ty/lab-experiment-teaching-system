"""Small temporal classification head; the pretrained backbone is never optimized."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


class TemporalHead(nn.Module):
    def __init__(self, feature_size: int, class_count: int, hidden_size: int = 128):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(feature_size, hidden_size), nn.GELU())
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 3, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, class_count),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = self.projection(features)
        summary = torch.cat(
            (projected.mean(1), projected[:, -1], projected[:, -1] - projected[:, 0]),
            dim=-1,
        )
        return self.classifier(summary)


def standardize(train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if train.ndim != 3 or not len(train) or not np.isfinite(train).all():
        raise ValueError("Expected nonempty finite N,T,D features")
    mean = train.mean(axis=(0, 1))
    std = np.maximum(train.std(axis=(0, 1)), 1e-5)
    return (train - mean) / std, mean, std


def classification_metrics(
    truth: np.ndarray | list[int],
    predicted: np.ndarray | list[int],
    *,
    class_count: int,
) -> dict:
    truth, predicted = (
        np.asarray(truth, dtype=np.int64),
        np.asarray(predicted, dtype=np.int64),
    )
    if (
        truth.ndim != 1
        or truth.shape != predicted.shape
        or not len(truth)
        or (truth < 0).any()
        or (truth >= class_count).any()
        or (predicted < 0).any()
        or (predicted >= class_count).any()
    ):
        raise ValueError("Nonempty equally-sized valid class indices required")
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    per_class = []
    for index in range(class_count):
        support, selected, correct = (
            matrix[index].sum(),
            matrix[:, index].sum(),
            matrix[index, index],
        )
        precision, recall = correct / max(1, selected), correct / max(1, support)
        per_class.append(
            {
                "class_id": index,
                "support": int(support),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(2 * precision * recall / max(1e-12, precision + recall)),
            }
        )
    present = [item["f1"] for item in per_class if item["support"]]
    return {
        "samples": len(truth),
        "accuracy": float(np.trace(matrix) / len(truth)),
        "macro_f1_all_classes": float(np.mean([item["f1"] for item in per_class])),
        "macro_f1_supported_classes": float(np.mean(present)),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def probabilities(model: nn.Module, features: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(features, dtype=torch.float32)).softmax(-1).numpy()


def fit_head(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    *,
    class_count: int = 6,
    epochs: int = 60,
    seed: int = 20261019,
    learning_rate: float = 0.001,
    hidden_size: int = 128,
) -> tuple[TemporalHead, dict]:
    if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Positive epochs and learning rate required")
    if (
        train_x.ndim != 3
        or validation_x.ndim != 3
        or train_x.shape[1:] != validation_x.shape[1:]
        or not len(train_x)
        or not len(validation_x)
        or not np.isfinite(train_x).all()
        or not np.isfinite(validation_x).all()
    ):
        raise ValueError("Compatible nonempty finite N,T,D features required")
    train_y, validation_y = np.asarray(train_y), np.asarray(validation_y)
    if (
        len(train_y) != len(train_x)
        or len(validation_y) != len(validation_x)
        or set(train_y.tolist()) != set(range(class_count))
        or not set(validation_y.tolist()).issubset(set(range(class_count)))
    ):
        raise ValueError("Invalid class labels or a training class is missing")
    torch.manual_seed(seed)
    model = TemporalHead(train_x.shape[-1], class_count, hidden_size)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01
    )
    counts = np.bincount(train_y, minlength=class_count)
    weights = torch.as_tensor(
        len(train_y) / (class_count * counts), dtype=torch.float32
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    inputs = torch.as_tensor(train_x, dtype=torch.float32)
    targets = torch.as_tensor(train_y, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, best_metrics, history, best_epoch = -1.0, None, None, [], 0
    for epoch in range(epochs):
        model.train()
        losses = []
        for indices in torch.randperm(len(inputs), generator=generator).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs[indices]), targets[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = classification_metrics(
            validation_y,
            probabilities(model, validation_x).argmax(-1),
            class_count=class_count,
        )
        score = metrics["macro_f1_all_classes"]
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)),
                "validation_macro_f1": score,
            }
        )
        if score > best:
            best, best_state, best_metrics, best_epoch = (
                score,
                copy.deepcopy(model.state_dict()),
                metrics,
                epoch + 1,
            )
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "selection_split": "validation",
        "trainable_scope": "head-only",
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation": best_metrics,
        "epochs": history,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
    }
