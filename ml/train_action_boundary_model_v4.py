"""Train a more domain-robust probability-only action boundary model.

The deployed model-2 v2 overfits edited source videos.  This trainer keeps a
rolling model-1 probability average as a residual baseline, learns only a
bounded correction, uses weaker class balancing, and supports whole-video
hold-out evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from action_benchmark_manifest import load_benchmark_manifest
from train_action_boundary_model import dataset_specs as baseline_dataset_specs
from train_pendulum_action_model import (
    LABELS,
    UNIVERSAL_LABELS,
    TARGET_FPS,
    DatasetSpec,
    Segment,
    load_dataset_features,
)


BOUNDARY_LABELS = ["持续", "动作切换"]
FEATURE_SCHEMA = "action-probability-sequence-v1"
FEATURE_SIZE = len(LABELS) + 3
TRANSITION_FRAMES = 5


@dataclass(frozen=True)
class PreparedDataset:
    spec: DatasetSpec
    frame_indices: np.ndarray
    features: np.ndarray
    segments: list[Segment]


@dataclass(frozen=True)
class WindowGroup:
    dataset_id: str
    segment_index: int
    label_index: int
    features: np.ndarray
    action_labels: np.ndarray
    boundary_labels: np.ndarray


class BoundaryDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        action_labels: np.ndarray,
        boundary_labels: np.ndarray,
        augment: bool,
    ):
        self.features = torch.from_numpy(features.astype(np.float32, copy=False))
        self.action_labels = torch.from_numpy(action_labels.astype(np.int64, copy=False))
        self.boundary_labels = torch.from_numpy(
            boundary_labels.astype(np.int64, copy=False)
        )
        self.augment = augment

    def __len__(self) -> int:
        return len(self.action_labels)

    def __getitem__(self, index: int):
        values = self.features[index].clone()
        if self.augment:
            probability_count = len(LABELS)
            probabilities = values[:probability_count]
            if random.random() < 0.7:
                probabilities += torch.randn_like(probabilities) * random.uniform(
                    0.004, 0.02
                )
            if random.random() < 0.25:
                uniform_weight = random.uniform(0.02, 0.12)
                probabilities.mul_(1 - uniform_weight).add_(
                    uniform_weight / probability_count
                )
            if random.random() < 0.12:
                frame_index = random.randrange(values.shape[1])
                source_index = max(0, frame_index - 1)
                values[:, frame_index] = values[:, source_index]
            probabilities.clamp_(1e-5, 1)
            probabilities.div_(probabilities.sum(dim=0, keepdim=True).clamp_min(1e-6))
            values[probability_count] = probabilities.max(dim=0).values
            entropy = -(
                probabilities * probabilities.clamp_min(1e-8).log()
            ).sum(dim=0) / math.log(probability_count)
            values[probability_count + 1] = entropy
            changes = torch.zeros(values.shape[1], dtype=values.dtype)
            changes[1:] = (
                (probabilities[:, 1:] - probabilities[:, :-1]).abs().sum(dim=0)
                / 2
            )
            values[probability_count + 2] = changes
        return values, self.action_labels[index], self.boundary_labels[index]


class RobustActionBoundaryNet(nn.Module):
    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        correction_scale: float,
    ):
        super().__init__()
        self.register_buffer("feature_mean", torch.from_numpy(mean).float())
        self.register_buffer("feature_std", torch.from_numpy(std).float())
        self.correction_scale = correction_scale
        self.temporal = nn.Sequential(
            nn.Conv1d(FEATURE_SIZE, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Dropout(0.12),
        )
        pooled_size = 32 * 3
        self.action_correction = nn.Sequential(
            nn.Linear(pooled_size, 40),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(40, len(LABELS)),
            nn.Tanh(),
        )
        self.boundary_head = nn.Sequential(
            nn.Linear(pooled_size + 1, 24),
            nn.GELU(),
            nn.Linear(24, len(BOUNDARY_LABELS)),
        )

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities = values[:, : len(LABELS)]
        weights = torch.linspace(
            0.45,
            1.0,
            probabilities.shape[2],
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
        averaged = (probabilities * weights[None, None]).sum(dim=2) / weights.sum()
        base_logits = averaged.clamp_min(1e-5).log()
        normalized = (values - self.feature_mean) / self.feature_std
        encoded = self.temporal(normalized)
        pooled = torch.cat(
            (encoded[:, :, -1], encoded.mean(dim=2), encoded.amax(dim=2)), dim=1
        )
        action_logits = base_logits + self.correction_scale * self.action_correction(
            pooled
        )
        latest_change = values[:, len(LABELS) + 2, -1:].clamp(0, 1)
        boundary_logits = self.boundary_head(torch.cat((pooled, latest_change), dim=1))
        return action_logits, boundary_logits


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--action-model",
        type=Path,
        default=Path("projects/public/models/action/action.onnx"),
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("ml/benchmarks/simple-pendulum-v1.json"),
    )
    parser.add_argument("--held-out", default="BV1nq4y1U7VZ-online-review")
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--correction-scale", type=float, default=0.35)
    parser.add_argument("--class-balance-power", type=float, default=0.35)
    parser.add_argument("--boundary-loss-scale", type=float, default=1.0)
    parser.add_argument("--transition-class-weight", type=float, default=40.0)
    parser.add_argument("--transition-sample-weight", type=float, default=6.0)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--run-name", default="boundary-v4")
    return parser.parse_args()


def boundary_training_specs(root: Path) -> list[DatasetSpec]:
    """Return reviewed, source-level training videos for model 2.

    The original model-2 trainer only reused the six early development clips.
    These additional sources were already downloaded and manually segmented,
    but were never added to its input list. Frozen benchmark datasets are kept
    out by the manifest check in ``main``.
    """
    datasets_root = root / "datasets" / "simple-pendulum"
    specs = baseline_dataset_specs(root)
    extra_names = (
        "BV14z4y197g3-independent-round9",
        "BV1BP4y1Z7Lt-online-train",
        "BV1dHo6BUEQG-train-round6",
        "BV1DM4y1i78L-train",
        "BV1JT4y1Y75v-train",
        "BV1Na4y1i7MT-online-review",
        "BV1nq4y1U7VZ-online-review",
        "BV1Qy421q75E-full-operation-train-round10",
        "BV1t54y1j7pr-train-round10",
        "BV1ox4y1j7QQ-classroom-observe-train",
        "BV1ox4y1j7QQ-classroom-prepare-train",
        "BV1ox4y1j7QQ-classroom-record-train",
    )
    for name in extra_names:
        directory = datasets_root / name
        specs.append(
            DatasetSpec(
                dataset_id=name,
                dataset_dir=directory,
                media_dir=directory / "mediapipe_action_lite_hands",
                frames_dir=directory / "frames_5fps",
                segments_csv=directory / "action_segments.csv",
            )
        )
    return specs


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


def model_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_1_probabilities(
    dataset_id: str,
    raw_features: np.ndarray,
    session: ort.InferenceSession,
    cache_dir: Path,
    action_hash: str,
    feature_schema: str,
    action_sequence_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / (
        f"{dataset_id}-{action_hash[:12]}-{feature_schema}-seq{action_sequence_length}-browser-v1.npz"
    )
    if cache_path.exists():
        cached = np.load(cache_path)
        probabilities = cached["probabilities"].astype(np.float32)
        frame_indices = cached["frame_indices"].astype(np.int64)
        if len(frame_indices) and int(frame_indices[-1]) < len(raw_features):
            return frame_indices, probabilities
    frame_indices = np.arange(
        action_sequence_length - 1, len(raw_features), dtype=np.int64
    )
    probabilities = np.empty((len(frame_indices), len(LABELS)), dtype=np.float32)
    input_name = session.get_inputs()[0].name
    for output_index, frame_index in enumerate(frame_indices):
        window = raw_features[
            frame_index - action_sequence_length + 1 : frame_index + 1
        ].T[None]
        logits = session.run(None, {input_name: window.astype(np.float32)})[0][0]
        probabilities[output_index] = softmax(logits)
    np.savez_compressed(
        cache_path,
        frame_indices=frame_indices,
        probabilities=probabilities,
    )
    return frame_indices, probabilities


def prepare_datasets(
    specs: list[DatasetSpec],
    action_session: ort.InferenceSession,
    detector_path: Path,
    detector_config_path: Path,
    cache_dir: Path,
    action_hash: str,
    feature_schema: str,
    action_sequence_length: int,
) -> list[PreparedDataset]:
    prepared = []
    for spec in specs:
        print(f"preparing {spec.dataset_id}")
        raw_features, segments = load_dataset_features(
            spec,
            detector_path,
            detector_config_path,
            False,
            feature_schema=feature_schema,
        )
        frame_indices, probabilities = model_1_probabilities(
            spec.dataset_id,
            raw_features,
            action_session,
            cache_dir,
            action_hash,
            feature_schema,
            action_sequence_length,
        )
        prepared.append(
            PreparedDataset(
                spec=spec,
                frame_indices=frame_indices,
                features=probability_features(probabilities),
                segments=segments,
            )
        )
    return prepared


def build_groups(
    prepared: list[PreparedDataset], sequence_length: int
) -> list[WindowGroup]:
    groups = []
    for dataset in prepared:
        for segment_index, segment in enumerate(dataset.segments):
            start = round(segment.start_s * TARGET_FPS)
            end = round(segment.end_s * TARGET_FPS)
            previous_label = (
                dataset.segments[segment_index - 1].label_index
                if segment_index > 0
                else None
            )
            is_action_transition = (
                previous_label is not None and previous_label != segment.label_index
            )
            windows = []
            action_targets = []
            boundary_targets = []
            for relative_index in range(sequence_length - 1, len(dataset.features)):
                frame_index = int(dataset.frame_indices[relative_index])
                if frame_index < start or frame_index >= end:
                    continue
                windows.append(
                    dataset.features[
                        relative_index - sequence_length + 1 : relative_index + 1
                    ].T
                )
                action_targets.append(segment.label_index)
                boundary_targets.append(
                    1
                    if is_action_transition
                    and 0 <= frame_index - start < TRANSITION_FRAMES
                    else 0
                )
            if windows:
                groups.append(
                    WindowGroup(
                        dataset_id=dataset.spec.dataset_id,
                        segment_index=segment_index,
                        label_index=segment.label_index,
                        features=np.stack(windows).astype(np.float32),
                        action_labels=np.asarray(action_targets, dtype=np.int64),
                        boundary_labels=np.asarray(boundary_targets, dtype=np.int64),
                    )
                )
    return groups


def split_groups(
    groups: list[WindowGroup], held_out: str, seed: int
) -> tuple[list[WindowGroup], list[WindowGroup]]:
    if held_out != "none":
        train = [group for group in groups if group.dataset_id != held_out]
        validation = [group for group in groups if group.dataset_id == held_out]
        if not train or not validation:
            raise ValueError(f"held-out dataset not found or empty: {held_out}")
        return train, validation
    generator = random.Random(seed)
    by_label: dict[int, list[WindowGroup]] = defaultdict(list)
    for group in groups:
        by_label[group.label_index].append(group)
    train = []
    validation = []
    for label_groups in by_label.values():
        generator.shuffle(label_groups)
        count = max(1, round(len(label_groups) * 0.15)) if len(label_groups) > 1 else 0
        validation.extend(label_groups[:count])
        train.extend(label_groups[count:])
    return train, validation


def concatenate(groups: list[WindowGroup]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([group.features for group in groups]),
        np.concatenate([group.action_labels for group in groups]),
        np.concatenate([group.boundary_labels for group in groups]),
    )


def confusion_metrics(confusion: np.ndarray, labels: list[str]) -> dict:
    per_class = {}
    supported_recalls = []
    for index, label in enumerate(labels):
        support = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        true_positive = int(confusion[index, index])
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else None
        if recall is not None:
            supported_recalls.append(recall)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4) if recall is not None else None,
            "support": support,
        }
    return {
        "accuracy": round(float(np.trace(confusion)) / max(1, int(confusion.sum())), 4),
        "macro_recall_supported": round(float(np.mean(supported_recalls)), 4),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    action_confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    boundary_confusion = np.zeros((len(BOUNDARY_LABELS), len(BOUNDARY_LABELS)), dtype=np.int64)
    probabilities = []
    boundary_probabilities = []
    expected_actions = []
    expected_boundaries = []
    for features, action_labels, boundary_labels in loader:
        action_logits, boundary_logits = model(features)
        action_predictions = action_logits.argmax(dim=1)
        boundary_predictions = boundary_logits.argmax(dim=1)
        probabilities.append(action_logits.softmax(dim=1).cpu().numpy())
        boundary_probabilities.append(boundary_logits.softmax(dim=1).cpu().numpy())
        expected_actions.append(action_labels.cpu().numpy())
        expected_boundaries.append(boundary_labels.cpu().numpy())
        for expected, predicted in zip(action_labels.tolist(), action_predictions.tolist()):
            action_confusion[expected, predicted] += 1
        for expected, predicted in zip(boundary_labels.tolist(), boundary_predictions.tolist()):
            boundary_confusion[expected, predicted] += 1
    action_metrics = confusion_metrics(action_confusion, LABELS)
    boundary_metrics = confusion_metrics(boundary_confusion, BOUNDARY_LABELS)
    transition = boundary_metrics["per_class"][BOUNDARY_LABELS[1]]
    precision = transition["precision"]
    recall = transition["recall"] or 0.0
    boundary_metrics["transition_f1"] = round(
        2 * precision * recall / max(1e-8, precision + recall), 4
    )
    all_boundary_probabilities = np.concatenate(boundary_probabilities)[:, 1]
    all_expected_boundaries = np.concatenate(expected_boundaries)
    boundary_selective = []
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        transition_predictions = all_boundary_probabilities >= threshold
        transition_expected = all_expected_boundaries == 1
        true_positive = int((transition_predictions & transition_expected).sum())
        predicted_count = int(transition_predictions.sum())
        expected_count = int(transition_expected.sum())
        threshold_precision = (
            true_positive / predicted_count if predicted_count else 0.0
        )
        threshold_recall = true_positive / expected_count if expected_count else 0.0
        threshold_f1 = (
            2
            * threshold_precision
            * threshold_recall
            / max(1e-8, threshold_precision + threshold_recall)
        )
        boundary_selective.append(
            {
                "threshold": threshold,
                "precision": round(threshold_precision, 4),
                "recall": round(threshold_recall, 4),
                "f1": round(threshold_f1, 4),
                "predicted_transitions": predicted_count,
            }
        )
    boundary_metrics["selective"] = boundary_selective
    all_probabilities = np.concatenate(probabilities)
    all_expected = np.concatenate(expected_actions)
    selective = []
    predictions = all_probabilities.argmax(axis=1)
    for threshold in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        accepted = all_probabilities.max(axis=1) >= threshold
        selective.append(
            {
                "threshold": threshold,
                "coverage": round(float(accepted.mean()), 4),
                "accepted_accuracy": round(
                    float((predictions[accepted] == all_expected[accepted]).mean())
                    if accepted.any()
                    else 0.0,
                    4,
                ),
            }
        )
    action_metrics["selective"] = selective
    return {"action": action_metrics, "boundary": boundary_metrics}


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    manifest = load_benchmark_manifest(args.benchmark, root)
    if not 8 <= args.sequence_length <= 32:
        raise ValueError("--sequence-length must be between 8 and 32")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 1)))

    action_model_path = (
        args.action_model.resolve()
        if args.action_model.is_absolute()
        else (root / args.action_model).resolve()
    )
    action_hash = model_hash(action_model_path)
    action_session = ort.InferenceSession(
        str(action_model_path), providers=["CPUExecutionProvider"]
    )
    action_input = action_session.get_inputs()[0]
    if len(action_input.shape) != 3 or action_input.shape[:2] != [1, 285]:
        raise RuntimeError(
            f"Unexpected model-1 input shape: {action_input.shape}; expected [1, 285, T]"
        )
    action_sequence_length = int(action_input.shape[-1])
    if not 2 <= action_sequence_length <= 60:
        raise RuntimeError(
            f"Model-1 sequence length must be between 2 and 60, got {action_sequence_length}"
        )
    frozen_action_hash = manifest.model("model1")["sha256"]
    if action_hash != frozen_action_hash:
        print(
            "using updated model-1 candidate; its hash differs from the frozen baseline",
            flush=True,
        )
    detector_path = root / "projects/public/models/lab-yolo/detector-legacy.onnx"
    detector_config_path = (
        root / "projects/public/models/lab-yolo/detector-legacy-config.json"
    )
    specs = boundary_training_specs(root)
    frozen_dataset_ids = {dataset.dataset_id for dataset in manifest.datasets}
    selected_dataset_ids = {spec.dataset_id for spec in specs}
    overlap = frozen_dataset_ids & selected_dataset_ids
    if overlap:
        raise RuntimeError(
            f"Frozen benchmark datasets cannot be used for training: {sorted(overlap)}"
        )
    prepared = prepare_datasets(
        specs,
        action_session,
        detector_path,
        detector_config_path,
        root / "output/action-boundary-model/probability-cache",
        action_hash,
        manifest.feature_schema,
        action_sequence_length,
    )
    groups = build_groups(prepared, args.sequence_length)
    train_groups, validation_groups = split_groups(groups, args.held_out, args.seed)
    x_train, y_action_train, y_boundary_train = concatenate(train_groups)
    x_validation, y_action_validation, y_boundary_validation = concatenate(
        validation_groups
    )
    print("train", len(x_train), Counter(y_action_train.tolist()))
    print("validation", len(x_validation), Counter(y_action_validation.tolist()))

    mean = x_train.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(x_train.std(axis=(0, 2), keepdims=True), 0.03)
    model = RobustActionBoundaryNet(mean, std, args.correction_scale)
    action_counts = Counter(y_action_train.tolist())
    total = len(y_action_train)
    sample_weights = np.asarray(
        [
            (total / max(1, action_counts[int(label)]))
            ** args.class_balance_power
            * (args.transition_sample_weight if int(boundary) == 1 else 1.0)
            for label, boundary in zip(y_action_train, y_boundary_train)
        ],
        dtype=np.float64,
    )
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True
    )
    train_loader = DataLoader(
        BoundaryDataset(x_train, y_action_train, y_boundary_train, augment=True),
        batch_size=args.batch_size,
        sampler=sampler,
    )
    validation_loader = DataLoader(
        BoundaryDataset(
            x_validation, y_action_validation, y_boundary_validation, augment=False
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )
    action_loss = nn.CrossEntropyLoss(label_smoothing=0.02)
    boundary_loss = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, args.transition_class_weight])
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=2e-4
    )
    best_state = None
    best_score = -1.0
    stale_epochs = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        item_count = 0
        for features, action_labels, boundary_labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            action_logits, boundary_logits = model(features)
            loss = action_loss(action_logits, action_labels) + (
                args.boundary_loss_scale
                * boundary_loss(boundary_logits, boundary_labels)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += float(loss.detach()) * len(action_labels)
            item_count += len(action_labels)
        metrics = evaluate(model, validation_loader)
        score = (
            0.4 * metrics["action"]["macro_recall_supported"]
            + 0.2 * metrics["action"]["accuracy"]
            + 0.4 * metrics["boundary"]["transition_f1"]
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, item_count),
                "score": score,
                "metrics": metrics,
            }
        )
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch} loss={history[-1]['train_loss']:.4f} "
                f"macro={metrics['action']['macro_recall_supported']:.4f} "
                f"accuracy={metrics['action']['accuracy']:.4f} "
                f"boundary_f1={metrics['boundary']['transition_f1']:.4f}"
            )
        if score > best_score + 1e-4:
            best_score = score
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 14:
                print(f"early stopping at {epoch}")
                break
    if best_state is None:
        raise RuntimeError("training did not produce a model")
    model.load_state_dict(best_state)
    validation_metrics = evaluate(model, validation_loader)
    selected_boundary_policy = max(
        validation_metrics["boundary"]["selective"],
        key=lambda item: (item["f1"], item["precision"], item["threshold"]),
    )

    output_dir = root / "output/action-boundary-model" / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "action-boundary.pt"
    onnx_path = output_dir / "action-boundary.onnx"
    config_path = output_dir / "action-boundary-config.json"
    torch.save(model.state_dict(), state_path)
    model.eval()
    dummy = torch.zeros(1, FEATURE_SIZE, args.sequence_length, dtype=torch.float32)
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
        "version": 3,
        "status": "isolated-candidate-proof-of-concept",
        "supportedSubject": "physics",
        "supportedExperiment": "mechanics",
        "architecture": "robust-probability-temporal-v5",
        "compatibleActionModelSha256": action_hash,
        "model": "action-boundary.onnx",
        "featureSchema": FEATURE_SCHEMA,
        "actionLabels": UNIVERSAL_LABELS,
        "boundaryLabels": BOUNDARY_LABELS,
        "input": {
            "name": "input",
            "sequenceLength": args.sequence_length,
            "featureSize": FEATURE_SIZE,
            "layout": "BCT",
        },
        "outputs": {
            "action": "action_output",
            "boundary": "boundary_output",
            "activation": "softmax",
        },
        "minimumActionConfidence": 0.75,
        "modelActionWeight": 1.0,
        "minimumBoundaryConfidence": selected_boundary_policy["threshold"],
        "transitionLabel": BOUNDARY_LABELS[1],
        "minimumStepDurationMs": 800,
        "stableActionCount": 2,
    }
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "status": "isolated-candidate-proof-of-concept",
        "run_name": args.run_name,
        "held_out": args.held_out,
        "benchmark": {
            "id": manifest.benchmark_id,
            "sha256": manifest.sha256,
            "excluded_dataset_ids": sorted(frozen_dataset_ids),
        },
        "action_model_sha256": action_hash,
        "action_feature_schema": manifest.feature_schema,
        "sequence_length": args.sequence_length,
        "feature_size": FEATURE_SIZE,
        "correction_scale": args.correction_scale,
        "class_balance_power": args.class_balance_power,
        "boundary_loss_scale": args.boundary_loss_scale,
        "transition_class_weight": args.transition_class_weight,
        "transition_sample_weight": args.transition_sample_weight,
        "training_datasets": sorted({group.dataset_id for group in train_groups}),
        "validation_datasets": sorted(
            {group.dataset_id for group in validation_groups}
        ),
        "train_windows": len(x_train),
        "validation_windows": len(x_validation),
        "validation_metrics": validation_metrics,
        "selected_boundary_policy": selected_boundary_policy,
        "history": history,
        "artifacts": {
            "state": str(state_path),
            "onnx": str(onnx_path),
            "config": str(config_path),
        },
        "limitations": [
            "Model 2 still inherits model-1 classification errors.",
            "Existing labelled videos do not represent every classroom camera angle.",
            "Final accuracy must be measured on new fixed-camera recordings.",
        ],
        "boundary_target_definition": (
            "The first five 10 FPS frames of a manually annotated segment are "
            "labelled as a transition only when its action differs from the "
            "preceding annotated segment. Initial and repeated same-action "
            "segments are labelled as continuation."
        ),
    }
    (output_dir / "training-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation_metrics, ensure_ascii=False, indent=2))
    print(output_dir)


if __name__ == "__main__":
    main()
