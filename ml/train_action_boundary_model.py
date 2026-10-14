"""Train the local model-2 action smoothing and boundary candidate.

Model 1 produces one six-class probability vector for each temporal pose/hand/
object window.  This model consumes a short history of those probabilities and
jointly predicts the smoothed current action and whether a new action has just
started.  A transition closes the previous step and opens the next one.
"""

from __future__ import annotations

import argparse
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

from train_pendulum_action_model import (
    FEATURE_SIZE as ACTION_FEATURE_SIZE,
    LABELS,
    UNIVERSAL_LABELS,
    SEQUENCE_LENGTH as ACTION_SEQUENCE_LENGTH,
    TARGET_FPS,
    DatasetSpec,
    Segment,
    load_dataset_features,
)


BOUNDARY_FEATURE_SCHEMA = "action-probability-sequence-v1"
PROBABILITY_FEATURE_SIZE = len(LABELS) + 3
BOUNDARY_FEATURE_SIZE = ACTION_FEATURE_SIZE + PROBABILITY_FEATURE_SIZE
BOUNDARY_SEQUENCE_LENGTH = 8
BOUNDARY_LABELS = ["持续", "动作切换"]
TRANSITION_FRAMES = 5
SEED = 20260820


@dataclass(frozen=True)
class PreparedDataset:
    spec: DatasetSpec
    frame_features: np.ndarray
    segments: list[Segment]


@dataclass(frozen=True)
class SampleGroup:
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
            values = values + torch.randn_like(values) * 0.008
            probability_start = ACTION_FEATURE_SIZE
            probability_end = probability_start + len(LABELS)
            values[probability_start:probability_end] = values[
                probability_start:probability_end
            ].clamp(0, 1)
            if random.random() < 0.08:
                values[:, 0] = values[:, 1]
        return values, self.action_labels[index], self.boundary_labels[index]


class ActionBoundaryNet(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.register_buffer("feature_mean", torch.from_numpy(mean).float())
        self.register_buffer("feature_std", torch.from_numpy(std).float())
        self.temporal = nn.Sequential(
            nn.Conv1d(BOUNDARY_FEATURE_SIZE, 48, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Conv1d(48, 48, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        pooled_size = 48 * 3
        self.action_head = nn.Sequential(
            nn.Linear(pooled_size, 48),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(48, len(LABELS)),
        )
        self.boundary_head = nn.Sequential(
            nn.Linear(pooled_size, 32),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(32, len(BOUNDARY_LABELS)),
        )

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = (values - self.feature_mean) / self.feature_std
        encoded = self.temporal(values)
        pooled = torch.cat(
            (encoded[:, :, -1], encoded.mean(dim=2), encoded.amax(dim=2)), dim=1
        )
        return self.action_head(pooled), self.boundary_head(pooled)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--action-model",
        type=Path,
        default=Path("projects/public/models/action/action.onnx"),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--run-name", default="boundary-v1")
    return parser.parse_args()


def dataset_specs(root: Path) -> list[DatasetSpec]:
    datasets_root = root / "datasets" / "simple-pendulum"

    def standard(name: str) -> DatasetSpec:
        directory = datasets_root / name
        return DatasetSpec(
            dataset_id=name,
            dataset_dir=directory,
            media_dir=directory / "mediapipe_action_lite_hands",
            frames_dir=directory / "frames_5fps",
            segments_csv=directory / "action_segments.csv",
        )

    return [
        standard("BV14hNhzcEFi"),
        DatasetSpec(
            dataset_id="BV1Zo4y1d7qV",
            dataset_dir=datasets_root / "BV1Zo4y1d7qV",
            media_dir=datasets_root
            / "BV1Zo4y1d7qV"
            / "mediapipe_action_lite_hands",
            frames_dir=datasets_root / "BV1Zo4y1d7qV" / "operation_frames_5fps",
            segments_csv=datasets_root / "BV1Zo4y1d7qV" / "action_segments.csv",
        ),
        standard("BV1Zo4y1d7qV-late"),
        standard("BV16t4y1i7cb-train"),
        standard("BV1Lt411f71Q-measure-train"),
        standard("BV1Lt411f71Q-motion-train"),
    ]


def independent_specs(root: Path) -> list[DatasetSpec]:
    datasets_root = root / "datasets" / "simple-pendulum"
    output = []
    for name in (
        "BV16Q7wzTEHB-independent",
        "BV13HmhBxELP-independent",
        "BV1c44y117AF-independent",
    ):
        directory = datasets_root / name
        output.append(
            DatasetSpec(
                dataset_id=name,
                dataset_dir=directory,
                media_dir=directory / "mediapipe_action_lite_hands",
                frames_dir=directory / "frames_5fps",
                segments_csv=directory / "action_segments.csv",
            )
        )
    return output


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exponentials = np.exp(shifted)
    return exponentials / max(1e-8, float(exponentials.sum()))


def model1_probability_features(
    frame_features: np.ndarray, session: ort.InferenceSession
) -> np.ndarray:
    probabilities = np.full(
        (len(frame_features), len(LABELS)), 1 / len(LABELS), dtype=np.float32
    )
    input_name = session.get_inputs()[0].name
    for frame_index in range(ACTION_SEQUENCE_LENGTH - 1, len(frame_features)):
        window = frame_features[
            frame_index - ACTION_SEQUENCE_LENGTH + 1 : frame_index + 1
        ].T[None]
        logits = session.run(None, {input_name: window.astype(np.float32)})[0][0]
        probabilities[frame_index] = softmax(logits).astype(np.float32)
        if frame_index % 1000 == 0:
            print(f"model-1 probabilities {frame_index}/{len(frame_features)}")

    output = np.zeros((len(frame_features), PROBABILITY_FEATURE_SIZE), dtype=np.float32)
    output[:, : len(LABELS)] = probabilities
    output[:, len(LABELS)] = probabilities.max(axis=1)
    entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-8)), axis=1)
    output[:, len(LABELS) + 1] = entropy / math.log(len(LABELS))
    changes = np.zeros(len(frame_features), dtype=np.float32)
    changes[1:] = np.abs(probabilities[1:] - probabilities[:-1]).sum(axis=1) / 2
    output[:, len(LABELS) + 2] = changes
    return np.concatenate((frame_features, output), axis=1).astype(
        np.float32, copy=False
    )


def prepare_datasets(
    specs: list[DatasetSpec],
    action_session: ort.InferenceSession,
    detector_path: Path,
    detector_config_path: Path,
) -> list[PreparedDataset]:
    prepared = []
    for spec in specs:
        print(f"preparing {spec.dataset_id}")
        raw_features, segments = load_dataset_features(
            spec, detector_path, detector_config_path, False
        )
        prepared.append(
            PreparedDataset(
                spec=spec,
                frame_features=model1_probability_features(raw_features, action_session),
                segments=segments,
            )
        )
    return prepared


def build_groups(prepared: list[PreparedDataset]) -> list[SampleGroup]:
    groups = []
    minimum_frame = ACTION_SEQUENCE_LENGTH - 1 + BOUNDARY_SEQUENCE_LENGTH - 1
    for dataset in prepared:
        for segment_index, segment in enumerate(dataset.segments):
            start = round(segment.start_s * TARGET_FPS)
            end = min(len(dataset.frame_features), round(segment.end_s * TARGET_FPS))
            windows = []
            action_targets = []
            boundary_targets = []
            for frame_index in range(max(start, minimum_frame), end):
                window = dataset.frame_features[
                    frame_index - BOUNDARY_SEQUENCE_LENGTH + 1 : frame_index + 1
                ].T
                windows.append(window)
                action_targets.append(segment.label_index)
                boundary_targets.append(
                    1 if 0 <= frame_index - start < TRANSITION_FRAMES else 0
                )
            if not windows:
                continue
            groups.append(
                SampleGroup(
                    dataset_id=dataset.spec.dataset_id,
                    segment_index=segment_index,
                    label_index=segment.label_index,
                    features=np.stack(windows),
                    action_labels=np.asarray(action_targets, dtype=np.int64),
                    boundary_labels=np.asarray(boundary_targets, dtype=np.int64),
                )
            )
    return groups


def split_groups(
    groups: list[SampleGroup], seed: int
) -> tuple[list[SampleGroup], list[SampleGroup]]:
    generator = random.Random(seed)
    by_label: dict[int, list[SampleGroup]] = defaultdict(list)
    for group in groups:
        by_label[group.label_index].append(group)
    train_groups = []
    validation_groups = []
    for label_groups in by_label.values():
        generator.shuffle(label_groups)
        validation_count = max(1, round(len(label_groups) * 0.2)) if len(label_groups) >= 2 else 0
        validation_groups.extend(label_groups[:validation_count])
        train_groups.extend(label_groups[validation_count:])
    if not train_groups or not validation_groups:
        raise ValueError("Unable to create non-empty group-wise train/validation splits")
    return train_groups, validation_groups


def concatenate_groups(
    groups: list[SampleGroup],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([group.features for group in groups]),
        np.concatenate([group.action_labels for group in groups]),
        np.concatenate([group.boundary_labels for group in groups]),
    )


def confusion_metrics(confusion: np.ndarray, labels: list[str]) -> dict:
    total = int(confusion.sum())
    per_class = {}
    recalls = []
    for index, label in enumerate(labels):
        support = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        true_positive = int(confusion[index, index])
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        recalls.append(recall)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "support": support,
        }
    return {
        "accuracy": round(float(np.trace(confusion)) / max(1, total), 4),
        "macro_recall": round(sum(recalls) / len(recalls), 4),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    action_confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    boundary_confusion = np.zeros(
        (len(BOUNDARY_LABELS), len(BOUNDARY_LABELS)), dtype=np.int64
    )
    for features, action_labels, boundary_labels in loader:
        action_logits, boundary_logits = model(features)
        action_predictions = action_logits.argmax(dim=1)
        boundary_predictions = boundary_logits.argmax(dim=1)
        for expected, predicted in zip(
            action_labels.tolist(), action_predictions.tolist()
        ):
            action_confusion[expected, predicted] += 1
        for expected, predicted in zip(
            boundary_labels.tolist(), boundary_predictions.tolist()
        ):
            boundary_confusion[expected, predicted] += 1
    action_metrics = confusion_metrics(action_confusion, LABELS)
    boundary_metrics = confusion_metrics(boundary_confusion, BOUNDARY_LABELS)
    transition = boundary_metrics["per_class"][BOUNDARY_LABELS[1]]
    precision = transition["precision"]
    recall = transition["recall"]
    boundary_metrics["transition_f1"] = round(
        2 * precision * recall / max(1e-8, precision + recall), 4
    )
    return {"action": action_metrics, "boundary": boundary_metrics}


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 1)))

    action_model_path = (
        args.action_model.resolve()
        if args.action_model.is_absolute()
        else (root / args.action_model).resolve()
    )
    action_session = ort.InferenceSession(
        str(action_model_path), providers=["CPUExecutionProvider"]
    )
    detector_path = root / "projects/public/models/lab-yolo/detector-legacy.onnx"
    detector_config_path = (
        root / "projects/public/models/lab-yolo/detector-legacy-config.json"
    )

    prepared = prepare_datasets(
        dataset_specs(root), action_session, detector_path, detector_config_path
    )
    groups = build_groups(prepared)
    train_groups, validation_groups = split_groups(groups, args.seed)
    x_train, y_action_train, y_boundary_train = concatenate_groups(train_groups)
    x_validation, y_action_validation, y_boundary_validation = concatenate_groups(
        validation_groups
    )
    print("train windows", len(x_train), Counter(y_action_train.tolist()))
    print("validation windows", len(x_validation), Counter(y_action_validation.tolist()))
    print("boundary train", Counter(y_boundary_train.tolist()))

    mean = x_train.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(x_train.std(axis=(0, 2), keepdims=True), 0.03)
    model = ActionBoundaryNet(mean, std)
    action_counts = Counter(y_action_train.tolist())
    boundary_counts = Counter(y_boundary_train.tolist())
    sample_weights = np.asarray(
        [
            len(y_action_train) / action_counts[int(action_label)]
            * (1.7 if int(boundary_label) == 1 else 1.0)
            for action_label, boundary_label in zip(
                y_action_train, y_boundary_train
            )
        ],
        dtype=np.float64,
    )
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True
    )
    train_loader = DataLoader(
        BoundaryDataset(
            x_train, y_action_train, y_boundary_train, augment=True
        ),
        batch_size=args.batch_size,
        sampler=sampler,
    )
    validation_loader = DataLoader(
        BoundaryDataset(
            x_validation,
            y_action_validation,
            y_boundary_validation,
            augment=False,
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )
    boundary_class_weights = torch.tensor(
        [1.0, 8.0],
        dtype=torch.float32,
    )
    action_loss = nn.CrossEntropyLoss(label_smoothing=0.02)
    boundary_loss = nn.CrossEntropyLoss(weight=boundary_class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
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
            loss = action_loss(action_logits, action_labels) + 0.7 * boundary_loss(
                boundary_logits, boundary_labels
            )
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * len(action_labels)
            item_count += len(action_labels)
        metrics = evaluate(model, validation_loader)
        score = (
            metrics["action"]["macro_recall"]
            + metrics["boundary"]["transition_f1"]
        ) / 2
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
                f"action_macro={metrics['action']['macro_recall']:.4f} "
                f"boundary_f1={metrics['boundary']['transition_f1']:.4f}"
            )
        if score > best_score + 1e-4:
            best_score = score
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 18:
                print(f"early stopping at epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a boundary model")
    model.load_state_dict(best_state)
    validation_metrics = evaluate(model, validation_loader)

    independent_prepared = prepare_datasets(
        independent_specs(root), action_session, detector_path, detector_config_path
    )
    independent_results = []
    for dataset in independent_prepared:
        dataset_groups = build_groups([dataset])
        x_test, y_action_test, y_boundary_test = concatenate_groups(dataset_groups)
        test_loader = DataLoader(
            BoundaryDataset(
                x_test, y_action_test, y_boundary_test, augment=False
            ),
            batch_size=args.batch_size,
            shuffle=False,
        )
        independent_results.append(
            {
                "dataset": dataset.spec.dataset_id,
                "windows": len(x_test),
                "metrics": evaluate(model, test_loader),
            }
        )

    output_dir = root / "output/action-boundary-model" / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "action-boundary.pt"
    onnx_path = output_dir / "action-boundary.onnx"
    config_path = output_dir / "action-boundary-config.json"
    torch.save(model.state_dict(), state_path)
    dummy = torch.zeros(
        1, BOUNDARY_FEATURE_SIZE, BOUNDARY_SEQUENCE_LENGTH, dtype=torch.float32
    )
    model.eval()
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
    verification_outputs = verification.run(
        None, {verification.get_inputs()[0].name: dummy.numpy()}
    )
    if [output.shape for output in verification_outputs] != [
        (1, len(LABELS)),
        (1, len(BOUNDARY_LABELS)),
    ]:
        raise RuntimeError("Unexpected boundary ONNX output shapes")

    config = {
        "version": 1,
        "status": "proof-of-concept",
        "model": onnx_path.name,
        "featureSchema": BOUNDARY_FEATURE_SCHEMA,
        "actionLabels": UNIVERSAL_LABELS,
        "boundaryLabels": BOUNDARY_LABELS,
        "input": {
            "name": "input",
            "sequenceLength": BOUNDARY_SEQUENCE_LENGTH,
            "featureSize": BOUNDARY_FEATURE_SIZE,
            "layout": "BCT",
        },
        "outputs": {
            "action": "action_output",
            "boundary": "boundary_output",
            "activation": "softmax",
        },
        "minimumActionConfidence": 0.55,
        "minimumBoundaryConfidence": 0.55,
        "transitionLabel": BOUNDARY_LABELS[1],
        "minimumStepDurationMs": 800,
        "maximumMergeGapMs": 1800,
    }
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "status": "proof-of-concept",
        "model_1": str(action_model_path),
        "feature_schema": BOUNDARY_FEATURE_SCHEMA,
        "sequence_length": BOUNDARY_SEQUENCE_LENGTH,
        "feature_size": BOUNDARY_FEATURE_SIZE,
        "labels": LABELS,
        "boundary_labels": BOUNDARY_LABELS,
        "training_datasets": [dataset.spec.dataset_id for dataset in prepared],
        "train_windows": len(x_train),
        "validation_windows": len(x_validation),
        "validation_metrics": validation_metrics,
        "independent_results": independent_results,
        "history": history,
        "artifacts": {
            "state": str(state_path),
            "onnx": str(onnx_path),
            "config": str(config_path),
        },
        "limitations": [
            "Model 2 inherits classification errors from model 1.",
            "Public edited videos are not a substitute for final fixed-camera classroom recordings.",
            "Transition labels use a short tolerance window around manually reviewed segment starts.",
        ],
    }
    report_path = output_dir / "training-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "onnx": str(onnx_path),
                "validation": validation_metrics,
                "independent": independent_results,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
