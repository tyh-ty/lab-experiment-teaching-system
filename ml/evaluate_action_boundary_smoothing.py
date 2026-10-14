"""Evaluate deployed model 2 with browser-equivalent temporal tracking."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort

from action_benchmark_manifest import (
    BenchmarkDataset,
    file_sha256,
    load_benchmark_manifest,
    resolve_path,
    verify_file_hash,
)
from train_pendulum_action_model import (
    FEATURE_SIZE as ACTION_FEATURE_SIZE,
    FEATURE_SCHEMAS,
    LABELS,
    TARGET_FPS,
    DatasetSpec,
    Segment,
    load_dataset_features,
)


@dataclass(frozen=True)
class EvaluationDataset:
    spec: DatasetSpec
    role: str
    expected_annotation_sha256: str | None


@dataclass(frozen=True)
class BoundaryRuntimeConfig:
    sequence_length: int
    feature_size: int
    action_output_name: str
    boundary_output_name: str
    activation: str
    minimum_action_confidence: float
    model_action_weight: float
    minimum_boundary_confidence: float
    transition_label_index: int
    minimum_step_duration_ms: int
    stable_action_count: int


@dataclass(frozen=True)
class Model2Output:
    frame_indices: np.ndarray
    model1_probabilities: np.ndarray
    learned_action_probabilities: np.ndarray
    action_probabilities: np.ndarray
    boundary_probabilities: np.ndarray
    accepted: np.ndarray
    learned_transition: np.ndarray


@dataclass(frozen=True)
class StepSegment:
    action_index: int
    start_ms: int
    end_ms: int
    confidence: float
    prediction_count: int
    boundary_source: str


@dataclass
class ActiveStep:
    action_index: int
    start_ms: int
    end_ms: int
    confidence_total: float
    prediction_count: int
    boundary_source: str


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("ml/benchmarks/simple-pendulum-v1.json"),
    )
    parser.add_argument("--action-model", type=Path)
    parser.add_argument("--boundary-model", type=Path)
    parser.add_argument("--boundary-config", type=Path)
    parser.add_argument("--feature-schema", choices=FEATURE_SCHEMAS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--minimum-model1-confidence", type=float)
    parser.add_argument("--minimum-action-confidence", type=float)
    parser.add_argument("--model-action-weight", type=float)
    parser.add_argument("--minimum-boundary-confidence", type=float)
    parser.add_argument("--minimum-step-duration-ms", type=int)
    parser.add_argument("--stable-action-count", type=int)
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        metavar=("NAME", "DIRECTORY"),
        help="Custom model-2 dataset name and directory. May be repeated.",
    )
    parser.add_argument("--rebuild-object-cache", action="store_true")
    parser.add_argument(
        "--allow-hash-mismatch",
        action="store_true",
        help="Run even if a frozen annotation, model, or config hash changed.",
    )
    return parser.parse_args()


def make_dataset_spec(name: str, directory: Path) -> DatasetSpec:
    return DatasetSpec(
        dataset_id=name,
        dataset_dir=directory,
        media_dir=directory / "mediapipe_action_lite_hands",
        frames_dir=directory / "frames_5fps",
        segments_csv=directory / "action_segments.csv",
    )


def manifest_dataset(dataset: BenchmarkDataset) -> EvaluationDataset:
    return EvaluationDataset(
        spec=dataset.to_dataset_spec(),
        role=dataset.role_for("model2") or "unspecified",
        expected_annotation_sha256=dataset.annotation_sha256,
    )


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exponentials = np.exp(shifted)
    return exponentials / max(1e-8, float(exponentials.sum()))


def activate(values: np.ndarray, activation: str) -> np.ndarray:
    return softmax(values) if activation == "softmax" else values.astype(np.float32)


def infer_model_1(
    features: np.ndarray,
    session: ort.InferenceSession,
    sequence_length: int,
    progress_label: str,
) -> tuple[np.ndarray, np.ndarray]:
    frame_indices = np.arange(sequence_length - 1, len(features), dtype=np.int64)
    probabilities = np.empty((len(frame_indices), len(LABELS)), dtype=np.float32)
    input_name = session.get_inputs()[0].name
    for output_index, frame_index in enumerate(frame_indices, start=1):
        window = features[frame_index - sequence_length + 1 : frame_index + 1]
        logits = session.run(
            None,
            {input_name: window.T[None].astype(np.float32, copy=False)},
        )[0][0]
        probabilities[output_index - 1] = softmax(logits)
        if output_index % 500 == 0 or output_index == len(frame_indices):
            print(
                f"  {progress_label} model 1: {output_index}/{len(frame_indices)}",
                flush=True,
            )
    return frame_indices, probabilities


def probability_features(probabilities: np.ndarray) -> np.ndarray:
    output = np.zeros((len(probabilities), len(LABELS) + 3), dtype=np.float32)
    output[:, : len(LABELS)] = probabilities
    output[:, len(LABELS)] = probabilities.max(axis=1)
    entropy = -np.sum(
        probabilities * np.log(np.maximum(probabilities, 1e-8)), axis=1
    )
    output[:, len(LABELS) + 1] = entropy / np.log(len(LABELS))
    output[1:, len(LABELS) + 2] = (
        np.abs(probabilities[1:] - probabilities[:-1]).sum(axis=1) / 2
    )
    return output


def infer_model_2(
    model1_frame_indices: np.ndarray,
    model1_probabilities: np.ndarray,
    session: ort.InferenceSession,
    config: BoundaryRuntimeConfig,
    progress_label: str,
) -> Model2Output:
    features = probability_features(model1_probabilities)
    relative_indices = np.arange(
        config.sequence_length - 1, len(features), dtype=np.int64
    )
    frame_indices = model1_frame_indices[relative_indices]
    learned_actions = np.empty((len(relative_indices), len(LABELS)), dtype=np.float32)
    actions = np.empty_like(learned_actions)
    boundaries = np.empty((len(relative_indices), 2), dtype=np.float32)
    accepted = np.empty(len(relative_indices), dtype=np.bool_)
    learned_transition = np.empty(len(relative_indices), dtype=np.bool_)
    input_name = session.get_inputs()[0].name

    for output_index, relative_index in enumerate(relative_indices, start=1):
        window = features[
            relative_index - config.sequence_length + 1 : relative_index + 1
        ]
        raw_outputs = session.run(
            [config.action_output_name, config.boundary_output_name],
            {input_name: window.T[None].astype(np.float32, copy=False)},
        )
        learned = activate(raw_outputs[0][0], config.activation)
        boundary = activate(raw_outputs[1][0], config.activation)
        mean_model1 = model1_probabilities[
            relative_index - config.sequence_length + 1 : relative_index + 1
        ].mean(axis=0)
        action = (
            config.model_action_weight * learned
            + (1 - config.model_action_weight) * mean_model1
        )
        learned_actions[output_index - 1] = learned
        actions[output_index - 1] = action
        boundaries[output_index - 1] = boundary
        accepted[output_index - 1] = (
            float(learned.max()) >= config.minimum_action_confidence
        )
        boundary_index = int(boundary.argmax())
        learned_transition[output_index - 1] = (
            boundary_index == config.transition_label_index
            and float(boundary[boundary_index])
            >= config.minimum_boundary_confidence
        )
        if output_index % 500 == 0 or output_index == len(relative_indices):
            print(
                f"  {progress_label} model 2: {output_index}/{len(relative_indices)}",
                flush=True,
            )

    return Model2Output(
        frame_indices=frame_indices,
        model1_probabilities=model1_probabilities[relative_indices],
        learned_action_probabilities=learned_actions,
        action_probabilities=actions,
        boundary_probabilities=boundaries,
        accepted=accepted,
        learned_transition=learned_transition,
    )


def ground_truth(frame_count: int, segments: list[Segment]) -> np.ndarray:
    labels = np.full(frame_count, -1, dtype=np.int64)
    for segment in segments:
        start = max(0, round(segment.start_s * TARGET_FPS))
        end = min(frame_count, round(segment.end_s * TARGET_FPS))
        labels[start:end] = segment.label_index
    return labels


def classification_metrics(
    expected: np.ndarray,
    probabilities: np.ndarray,
    accepted: np.ndarray,
) -> dict:
    predictions = probabilities.argmax(axis=1)
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for target, prediction in zip(expected.tolist(), predictions.tolist()):
        confusion[target, prediction] += 1
    per_class = {}
    recalls = []
    for index, label in enumerate(LABELS):
        support = int(confusion[index].sum())
        predicted_count = int(confusion[:, index].sum())
        true_positive = int(confusion[index, index])
        recall = true_positive / support if support else None
        precision = true_positive / predicted_count if predicted_count else None
        if recall is not None:
            recalls.append(recall)
        per_class[label] = {
            "support": support,
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
        }
    correct = predictions == expected
    return {
        "frames": int(len(expected)),
        "accuracy": round(float(correct.mean()), 4),
        "macro_recall_supported_classes": round(
            float(np.mean(recalls)) if recalls else 0.0, 4
        ),
        "coverage": round(float(accepted.mean()), 4),
        "accepted_accuracy": round(
            float(correct[accepted].mean()) if accepted.any() else 0.0, 4
        ),
        "accepted_frames": int(accepted.sum()),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


def tracked_frame_metrics(expected: np.ndarray, predictions: np.ndarray) -> dict:
    covered = predictions >= 0
    correct = covered & (predictions == expected)
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for target, prediction in zip(expected[covered], predictions[covered]):
        confusion[int(target), int(prediction)] += 1
    per_class = {}
    recalls = []
    for index, label in enumerate(LABELS):
        support = int((expected == index).sum())
        predicted_count = int((predictions[covered] == index).sum())
        true_positive = int(((expected == index) & (predictions == index)).sum())
        recall = true_positive / support if support else None
        precision = true_positive / predicted_count if predicted_count else None
        if recall is not None:
            recalls.append(recall)
        per_class[label] = {
            "support": support,
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
        }
    return {
        "frames": int(len(expected)),
        "accuracy_with_uncovered_as_incorrect": round(float(correct.mean()), 4),
        "macro_recall_supported_classes": round(
            float(np.mean(recalls)) if recalls else 0.0, 4
        ),
        "coverage": round(float(covered.mean()), 4),
        "accepted_accuracy": round(
            float(correct[covered].mean()) if covered.any() else 0.0, 4
        ),
        "covered_frames": int(covered.sum()),
        "confusion_matrix_on_covered_frames": confusion.tolist(),
        "per_class": per_class,
    }


class ActionStepTracker:
    def __init__(self, minimum_step_duration_ms: int, stable_action_count: int):
        self.minimum_step_duration_ms = max(0, minimum_step_duration_ms)
        self.stable_action_count = max(1, stable_action_count)
        self.active: ActiveStep | None = None
        self.pending_action: int | None = None
        self.pending_count = 0
        self.pending_start_ms = 0
        self.pending_end_ms = 0
        self.pending_confidence_total = 0.0
        self.completed: list[StepSegment] = []

    def clear_pending(self) -> None:
        self.pending_action = None
        self.pending_count = 0
        self.pending_start_ms = 0
        self.pending_end_ms = 0
        self.pending_confidence_total = 0.0

    def close_active(self, end_ms: int, source: str) -> StepSegment | None:
        if self.active is None:
            return None
        segment = StepSegment(
            action_index=self.active.action_index,
            start_ms=self.active.start_ms,
            end_ms=max(self.active.start_ms, end_ms),
            confidence=self.active.confidence_total
            / max(1, self.active.prediction_count),
            prediction_count=self.active.prediction_count,
            boundary_source=source,
        )
        self.active = None
        if segment.end_ms - segment.start_ms >= self.minimum_step_duration_ms:
            self.completed.append(segment)
            return segment
        return None

    def observe(
        self,
        action_index: int,
        action_confidence: float,
        accepted: bool,
        learned_transition: bool,
        timestamp_ms: int,
    ) -> StepSegment | None:
        if not accepted:
            return None
        if self.active is None:
            self.active = ActiveStep(
                action_index=action_index,
                start_ms=timestamp_ms,
                end_ms=timestamp_ms,
                confidence_total=action_confidence,
                prediction_count=1,
                boundary_source="initial",
            )
            return None
        if action_index == self.active.action_index:
            self.active.end_ms = timestamp_ms
            self.active.confidence_total += action_confidence
            self.active.prediction_count += 1
            self.clear_pending()
            return None
        if self.pending_action == action_index:
            self.pending_count += 1
            self.pending_end_ms = timestamp_ms
            self.pending_confidence_total += action_confidence
        else:
            self.pending_action = action_index
            self.pending_count = 1
            self.pending_start_ms = timestamp_ms
            self.pending_end_ms = timestamp_ms
            self.pending_confidence_total = action_confidence
        if not learned_transition and self.pending_count < self.stable_action_count:
            return None
        source = (
            "learned-transition" if learned_transition else "stable-action-change"
        )
        closed = self.close_active(self.pending_start_ms, source)
        self.active = ActiveStep(
            action_index=action_index,
            start_ms=self.pending_start_ms,
            end_ms=self.pending_end_ms,
            confidence_total=self.pending_confidence_total,
            prediction_count=self.pending_count,
            boundary_source=source,
        )
        self.clear_pending()
        return closed

    def flush(self, end_ms: int) -> StepSegment | None:
        closed = self.close_active(end_ms, "flush")
        self.clear_pending()
        return closed

    def active_action(self) -> int | None:
        return self.active.action_index if self.active is not None else None


def serialise_segment(segment: StepSegment) -> dict:
    return {
        "action": LABELS[segment.action_index],
        "action_index": segment.action_index,
        "start_ms": segment.start_ms,
        "end_ms": segment.end_ms,
        "duration_ms": segment.end_ms - segment.start_ms,
        "confidence": round(segment.confidence, 6),
        "prediction_count": segment.prediction_count,
        "boundary_source": segment.boundary_source,
    }


def rasterise_segments(
    frame_indices: np.ndarray, segments: list[StepSegment]
) -> np.ndarray:
    timestamps = np.rint(frame_indices / TARGET_FPS * 1000).astype(np.int64)
    predictions = np.full(len(frame_indices), -1, dtype=np.int64)
    for index, segment in enumerate(segments):
        if index == len(segments) - 1:
            mask = (timestamps >= segment.start_ms) & (timestamps <= segment.end_ms)
        else:
            mask = (timestamps >= segment.start_ms) & (timestamps < segment.end_ms)
        predictions[mask] = segment.action_index
    return predictions


def evaluation_segments(
    segments: list[Segment], start_ms: int, end_ms: int
) -> list[tuple[int, int, int]]:
    output = []
    for segment in segments:
        segment_start = max(start_ms, round(segment.start_s * 1000))
        segment_end = min(end_ms, round(segment.end_s * 1000))
        if segment_end > segment_start:
            output.append((segment.label_index, segment_start, segment_end))
    return output


def harmonic_mean(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return 0.0 if precision is not None and recall is not None else None
    return 2 * precision * recall / (precision + recall)


def boundary_metrics(
    truth_segments: list[tuple[int, int, int]],
    predicted_segments: list[StepSegment],
    tolerance_ms: int,
) -> tuple[dict, list[int]]:
    truth_boundaries = [
        (current[1], current[0])
        for previous, current in zip(truth_segments, truth_segments[1:])
        if previous[0] != current[0]
    ]
    if truth_segments:
        span_start = truth_segments[0][1]
        span_end = truth_segments[-1][2]
    else:
        span_start = span_end = 0
    predicted_boundaries = [
        (segment.start_ms, segment.action_index)
        for segment in predicted_segments[1:]
        if span_start <= segment.start_ms <= span_end
    ]
    unmatched = set(range(len(predicted_boundaries)))
    errors = []
    for truth_time, truth_action in truth_boundaries:
        candidates = [
            index
            for index in unmatched
            if predicted_boundaries[index][1] == truth_action
            and abs(predicted_boundaries[index][0] - truth_time) <= tolerance_ms
        ]
        if not candidates:
            continue
        best = min(
            candidates,
            key=lambda index: abs(predicted_boundaries[index][0] - truth_time),
        )
        unmatched.remove(best)
        errors.append(abs(predicted_boundaries[best][0] - truth_time))
    precision = (
        len(errors) / len(predicted_boundaries) if predicted_boundaries else None
    )
    recall = len(errors) / len(truth_boundaries) if truth_boundaries else None
    return (
        {
            "ground_truth_boundaries": len(truth_boundaries),
            "predicted_boundaries": len(predicted_boundaries),
            "matched_boundaries": len(errors),
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(harmonic_mean(precision, recall) or 0.0, 4)
            if precision is not None and recall is not None
            else None,
            "mean_absolute_error_ms": round(float(np.mean(errors)), 1)
            if errors
            else None,
            "median_absolute_error_ms": round(float(np.median(errors)), 1)
            if errors
            else None,
            "tolerance_ms": tolerance_ms,
        },
        errors,
    )


def interval_iou(first: tuple[int, int], second: tuple[int, int]) -> float:
    intersection = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    union = max(first[1], second[1]) - min(first[0], second[0])
    return intersection / union if union > 0 else 0.0


def segment_metrics(
    truth_segments: list[tuple[int, int, int]],
    predicted_segments: list[StepSegment],
    iou_threshold: float,
) -> tuple[dict, list[float]]:
    if truth_segments:
        span_start = truth_segments[0][1]
        span_end = truth_segments[-1][2]
    else:
        span_start = span_end = 0
    predictions = [
        (
            segment.action_index,
            max(span_start, segment.start_ms),
            min(span_end, segment.end_ms),
        )
        for segment in predicted_segments
        if min(span_end, segment.end_ms) > max(span_start, segment.start_ms)
    ]
    candidates = []
    for truth_index, truth in enumerate(truth_segments):
        for prediction_index, prediction in enumerate(predictions):
            if truth[0] != prediction[0]:
                continue
            iou = interval_iou((truth[1], truth[2]), (prediction[1], prediction[2]))
            if iou >= iou_threshold:
                candidates.append((iou, truth_index, prediction_index))
    matched_truth: set[int] = set()
    matched_predictions: set[int] = set()
    matched_ious = []
    for iou, truth_index, prediction_index in sorted(candidates, reverse=True):
        if truth_index in matched_truth or prediction_index in matched_predictions:
            continue
        matched_truth.add(truth_index)
        matched_predictions.add(prediction_index)
        matched_ious.append(iou)
    precision = len(matched_ious) / len(predictions) if predictions else None
    recall = len(matched_ious) / len(truth_segments) if truth_segments else None
    return (
        {
            "ground_truth_segments": len(truth_segments),
            "predicted_segments": len(predictions),
            "matched_segments": len(matched_ious),
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(harmonic_mean(precision, recall) or 0.0, 4)
            if precision is not None and recall is not None
            else None,
            "mean_matched_iou": round(float(np.mean(matched_ious)), 4)
            if matched_ious
            else None,
            "iou_threshold": iou_threshold,
        },
        matched_ious,
    )


def aggregate_detection_metrics(
    reports: list[dict], samples: list[float | int], sample_name: str
) -> dict:
    truth_key = next(key for key in reports[0] if key.startswith("ground_truth_"))
    predicted_key = next(key for key in reports[0] if key.startswith("predicted_"))
    matched_key = next(key for key in reports[0] if key.startswith("matched_"))
    truth = sum(int(report[truth_key]) for report in reports)
    predicted = sum(int(report[predicted_key]) for report in reports)
    matched = sum(int(report[matched_key]) for report in reports)
    precision = matched / predicted if predicted else None
    recall = matched / truth if truth else None
    output = {
        truth_key: truth,
        predicted_key: predicted,
        matched_key: matched,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(harmonic_mean(precision, recall) or 0.0, 4)
        if precision is not None and recall is not None
        else None,
    }
    if samples:
        output[f"mean_{sample_name}"] = round(float(np.mean(samples)), 4)
        output[f"median_{sample_name}"] = round(float(np.median(samples)), 4)
    else:
        output[f"mean_{sample_name}"] = None
        output[f"median_{sample_name}"] = None
    return output


def load_boundary_config(path: Path) -> tuple[dict[str, Any], BoundaryRuntimeConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    action_labels = raw["actionLabels"]
    boundary_labels = raw["boundaryLabels"]
    if len(action_labels) != len(LABELS) or len(set(action_labels)) != len(action_labels):
        raise RuntimeError("Boundary config must contain six unique action slots")
    transition_label = raw["transitionLabel"]
    if transition_label not in boundary_labels:
        raise RuntimeError("Boundary transition label is not in boundaryLabels")
    return raw, BoundaryRuntimeConfig(
        sequence_length=int(raw["input"]["sequenceLength"]),
        feature_size=int(raw["input"]["featureSize"]),
        action_output_name=str(raw["outputs"]["action"]),
        boundary_output_name=str(raw["outputs"]["boundary"]),
        activation=str(raw["outputs"].get("activation", "softmax")),
        minimum_action_confidence=float(raw["minimumActionConfidence"]),
        model_action_weight=float(raw["modelActionWeight"]),
        minimum_boundary_confidence=float(raw["minimumBoundaryConfidence"]),
        transition_label_index=boundary_labels.index(transition_label),
        minimum_step_duration_ms=int(raw["minimumStepDurationMs"]),
        stable_action_count=int(raw["stableActionCount"]),
    )


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label}: expected {expected!r}, got {actual!r}")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    manifest = load_benchmark_manifest(
        args.benchmark,
        root,
        allow_hash_mismatch=args.allow_hash_mismatch,
    )
    model1_manifest = manifest.model("model1")
    model2_manifest = manifest.model("model2")
    feature_schema = args.feature_schema or manifest.feature_schema
    output_dir = (
        resolve_path(root, args.output_dir)
        if args.output_dir
        else root
        / "output"
        / "action-benchmark"
        / manifest.benchmark_id
        / "model2"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    action_model_path = resolve_path(
        root, args.action_model or model1_manifest["path"]
    )
    boundary_model_path = resolve_path(
        root, args.boundary_model or model2_manifest["path"]
    )
    boundary_config_path = resolve_path(
        root, args.boundary_config or model2_manifest["configPath"]
    )
    action_config_path = resolve_path(root, model1_manifest["configPath"])

    if args.action_model is None:
        action_hash = verify_file_hash(
            action_model_path,
            model1_manifest["sha256"],
            "model 1",
            allow_mismatch=args.allow_hash_mismatch,
        )
        verify_file_hash(
            action_config_path,
            model1_manifest["configSha256"],
            "model-1 config",
            allow_mismatch=args.allow_hash_mismatch,
        )
    else:
        action_hash = file_sha256(action_model_path)
    if args.boundary_model is None:
        boundary_hash = verify_file_hash(
            boundary_model_path,
            model2_manifest["sha256"],
            "model 2",
            allow_mismatch=args.allow_hash_mismatch,
        )
    else:
        boundary_hash = file_sha256(boundary_model_path)
    if args.boundary_config is None:
        boundary_config_hash = verify_file_hash(
            boundary_config_path,
            model2_manifest["configSha256"],
            "model-2 config",
            allow_mismatch=args.allow_hash_mismatch,
        )
    else:
        boundary_config_hash = file_sha256(boundary_config_path)

    action_config = json.loads(action_config_path.read_text(encoding="utf-8"))
    raw_boundary_config, boundary_config = load_boundary_config(boundary_config_path)
    require_equal("benchmark labels", tuple(LABELS), manifest.labels)
    require_equal("target FPS", TARGET_FPS, manifest.target_fps)
    require_equal("model-1 feature schema", action_config["featureSchema"], feature_schema)
    configured_action_sequence_length = int(action_config["input"]["sequenceLength"])
    if args.action_model is None:
        require_equal(
            "model-1 sequence length",
            configured_action_sequence_length,
            int(model1_manifest["sequenceLength"]),
        )
    require_equal(
        "model-2 compatible model-1 hash",
        raw_boundary_config.get("compatibleActionModelSha256"),
        action_hash,
    )
    if args.boundary_config is None:
        for key, actual in (
            ("sequenceLength", boundary_config.sequence_length),
            ("minimumActionConfidence", boundary_config.minimum_action_confidence),
            ("modelActionWeight", boundary_config.model_action_weight),
            (
                "minimumBoundaryConfidence",
                boundary_config.minimum_boundary_confidence,
            ),
            ("minimumStepDurationMs", boundary_config.minimum_step_duration_ms),
            ("stableActionCount", boundary_config.stable_action_count),
        ):
            require_equal(f"model-2 {key}", actual, model2_manifest[key])

    boundary_config = replace(
        boundary_config,
        minimum_action_confidence=(
            boundary_config.minimum_action_confidence
            if args.minimum_action_confidence is None
            else args.minimum_action_confidence
        ),
        model_action_weight=(
            boundary_config.model_action_weight
            if args.model_action_weight is None
            else args.model_action_weight
        ),
        minimum_boundary_confidence=(
            boundary_config.minimum_boundary_confidence
            if args.minimum_boundary_confidence is None
            else args.minimum_boundary_confidence
        ),
        minimum_step_duration_ms=(
            boundary_config.minimum_step_duration_ms
            if args.minimum_step_duration_ms is None
            else args.minimum_step_duration_ms
        ),
        stable_action_count=(
            boundary_config.stable_action_count
            if args.stable_action_count is None
            else args.stable_action_count
        ),
    )

    onnx.checker.check_model(onnx.load(str(action_model_path)))
    onnx.checker.check_model(onnx.load(str(boundary_model_path)))
    action_session = ort.InferenceSession(
        str(action_model_path), providers=["CPUExecutionProvider"]
    )
    boundary_session = ort.InferenceSession(
        str(boundary_model_path), providers=["CPUExecutionProvider"]
    )
    action_sequence_length = int(action_session.get_inputs()[0].shape[-1])
    require_equal(
        "model-1 ONNX input",
        action_session.get_inputs()[0].shape,
        [1, ACTION_FEATURE_SIZE, action_sequence_length],
    )
    require_equal(
        "model-1 ONNX sequence length",
        action_sequence_length,
        configured_action_sequence_length,
    )
    minimum_model1_confidence = float(
        action_config.get("minimumConfidence", model1_manifest["minimumConfidence"])
    )
    if args.minimum_model1_confidence is not None:
        minimum_model1_confidence = args.minimum_model1_confidence
    require_equal(
        "model-2 ONNX input",
        boundary_session.get_inputs()[0].shape,
        [1, boundary_config.feature_size, boundary_config.sequence_length],
    )
    require_equal(
        "model-2 probability feature size",
        boundary_config.feature_size,
        len(LABELS) + 3,
    )

    if args.dataset:
        datasets = [
            EvaluationDataset(
                spec=make_dataset_spec(name, resolve_path(root, directory)),
                role="custom",
                expected_annotation_sha256=None,
            )
            for name, directory in args.dataset
        ]
        selection_mode = "custom"
    else:
        datasets = [
            manifest_dataset(dataset)
            for dataset in manifest.datasets_for("model2", "independent-test")
        ]
        selection_mode = "frozen-manifest"
    if not datasets:
        raise RuntimeError("No model-2 evaluation datasets were selected")

    detector_path = (
        root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy.onnx"
    )
    detector_config_path = (
        root
        / "projects"
        / "public"
        / "models"
        / "lab-yolo"
        / "detector-legacy-config.json"
    )
    boundary_tolerance_ms = int(model2_manifest["boundaryToleranceMs"])
    segment_iou_threshold = float(model2_manifest["segmentIouThreshold"])

    combined_expected = []
    combined_model1_probabilities = []
    combined_model1_accepted = []
    combined_model2_probabilities = []
    combined_model2_accepted = []
    combined_tracker_predictions = []
    boundary_reports = []
    boundary_errors: list[int] = []
    segment_reports = []
    segment_ious: list[float] = []
    dataset_reports = []
    timeline_rows = []

    for dataset in datasets:
        spec = dataset.spec
        print(f"preparing {spec.dataset_id}", flush=True)
        annotation_sha256 = file_sha256(spec.segments_csv)
        if (
            dataset.expected_annotation_sha256
            and annotation_sha256 != dataset.expected_annotation_sha256
            and not args.allow_hash_mismatch
        ):
            raise RuntimeError(f"Annotation hash changed for {spec.dataset_id}")
        features, annotations = load_dataset_features(
            spec,
            detector_path,
            detector_config_path,
            rebuild_object_cache=args.rebuild_object_cache,
            feature_schema=feature_schema,
        )
        model1_frame_indices, model1_probabilities = infer_model_1(
            features,
            action_session,
            action_sequence_length,
            spec.dataset_id,
        )
        model2_output = infer_model_2(
            model1_frame_indices,
            model1_probabilities,
            boundary_session,
            boundary_config,
            spec.dataset_id,
        )
        expected_all = ground_truth(len(features), annotations)
        expected_at_outputs = expected_all[model2_output.frame_indices]
        labelled_mask = expected_at_outputs >= 0
        expected = expected_at_outputs[labelled_mask]
        model1_selected = model2_output.model1_probabilities[labelled_mask]
        model2_selected = model2_output.action_probabilities[labelled_mask]
        model1_accepted = (
            model1_selected.max(axis=1) >= minimum_model1_confidence
        )
        model2_accepted = model2_output.accepted[labelled_mask]

        tracker = ActionStepTracker(
            boundary_config.minimum_step_duration_ms,
            boundary_config.stable_action_count,
        )
        tracker_actions = []
        for index, frame_index in enumerate(model2_output.frame_indices):
            action_probabilities = model2_output.action_probabilities[index]
            action_index = int(action_probabilities.argmax())
            timestamp_ms = round(int(frame_index) / TARGET_FPS * 1000)
            tracker.observe(
                action_index=action_index,
                action_confidence=float(action_probabilities[action_index]),
                accepted=bool(model2_output.accepted[index]),
                learned_transition=bool(model2_output.learned_transition[index]),
                timestamp_ms=timestamp_ms,
            )
            tracker_actions.append(tracker.active_action())
            expected_index = int(expected_at_outputs[index])
            boundary_index = int(model2_output.boundary_probabilities[index].argmax())
            timeline_rows.append(
                {
                    "dataset": spec.dataset_id,
                    "frame_index": int(frame_index),
                    "timestamp_s": round(int(frame_index) / TARGET_FPS, 3),
                    "expected": LABELS[expected_index] if expected_index >= 0 else "",
                    "model1_prediction": LABELS[
                        int(model2_output.model1_probabilities[index].argmax())
                    ],
                    "model1_confidence": round(
                        float(model2_output.model1_probabilities[index].max()), 6
                    ),
                    "model2_prediction": LABELS[action_index],
                    "model2_confidence": round(
                        float(action_probabilities[action_index]), 6
                    ),
                    "model2_accepted": bool(model2_output.accepted[index]),
                    "boundary_prediction": raw_boundary_config["boundaryLabels"][
                        boundary_index
                    ],
                    "boundary_confidence": round(
                        float(model2_output.boundary_probabilities[index, boundary_index]),
                        6,
                    ),
                    "learned_transition": bool(
                        model2_output.learned_transition[index]
                    ),
                    "tracker_action": LABELS[tracker_actions[-1]]
                    if tracker_actions[-1] is not None
                    else "",
                }
            )
        final_timestamp_ms = round(
            int(model2_output.frame_indices[-1]) / TARGET_FPS * 1000
        )
        tracker.flush(final_timestamp_ms)
        predicted_segments = tracker.completed
        tracker_predictions_all = rasterise_segments(
            model2_output.frame_indices, predicted_segments
        )
        tracker_predictions = tracker_predictions_all[labelled_mask]

        evaluation_start_ms = round(
            int(model2_output.frame_indices[0]) / TARGET_FPS * 1000
        )
        truth_segments = evaluation_segments(
            annotations, evaluation_start_ms, final_timestamp_ms
        )
        dataset_boundary_metrics, errors = boundary_metrics(
            truth_segments, predicted_segments, boundary_tolerance_ms
        )
        dataset_segment_metrics, ious = segment_metrics(
            truth_segments, predicted_segments, segment_iou_threshold
        )
        boundary_reports.append(dataset_boundary_metrics)
        boundary_errors.extend(errors)
        segment_reports.append(dataset_segment_metrics)
        segment_ious.extend(ious)

        dataset_model1_metrics = classification_metrics(
            expected, model1_selected, model1_accepted
        )
        dataset_model2_metrics = classification_metrics(
            expected, model2_selected, model2_accepted
        )
        dataset_tracker_metrics = tracked_frame_metrics(
            expected, tracker_predictions
        )
        dataset_reports.append(
            {
                "dataset": spec.dataset_id,
                "role": dataset.role,
                "annotation_sha256": annotation_sha256,
                "model2_output_frames": int(len(model2_output.frame_indices)),
                "labelled_common_frames": int(len(expected)),
                "model1_on_common_frames": dataset_model1_metrics,
                "model2_on_common_frames": dataset_model2_metrics,
                "tracker_on_common_frames": dataset_tracker_metrics,
                "annotated_boundary_metrics": dataset_boundary_metrics,
                "annotated_segment_metrics": dataset_segment_metrics,
                "predicted_segments": [
                    serialise_segment(segment) for segment in predicted_segments
                ],
            }
        )
        combined_expected.append(expected)
        combined_model1_probabilities.append(model1_selected)
        combined_model1_accepted.append(model1_accepted)
        combined_model2_probabilities.append(model2_selected)
        combined_model2_accepted.append(model2_accepted)
        combined_tracker_predictions.append(tracker_predictions)

    all_expected = np.concatenate(combined_expected)
    aggregate = {
        "model1_on_model2_common_frames": classification_metrics(
            all_expected,
            np.concatenate(combined_model1_probabilities),
            np.concatenate(combined_model1_accepted),
        ),
        "model2_on_common_frames": classification_metrics(
            all_expected,
            np.concatenate(combined_model2_probabilities),
            np.concatenate(combined_model2_accepted),
        ),
        "tracker_on_common_frames": tracked_frame_metrics(
            all_expected, np.concatenate(combined_tracker_predictions)
        ),
        "annotated_boundaries": aggregate_detection_metrics(
            boundary_reports,
            boundary_errors,
            "absolute_error_ms",
        ),
        "annotated_segments": aggregate_detection_metrics(
            segment_reports,
            segment_ious,
            "matched_iou",
        ),
    }

    timeline_path = output_dir / "boundary-timeline.csv"
    with timeline_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(timeline_rows[0]))
        writer.writeheader()
        writer.writerows(timeline_rows)

    excluded_seen_datasets = [
        dataset.dataset_id
        for dataset in manifest.datasets
        if dataset.role_for("model2") == "seen-training"
    ]
    report = {
        "status": "frozen-independent-browser-equivalent-model-2-test",
        "benchmark": {
            "id": manifest.benchmark_id,
            "path": str(manifest.path),
            "sha256": manifest.sha256,
            "frozen_at": manifest.frozen_at,
            "selection_mode": selection_mode,
        },
        "runtime": {
            "feature_schema": feature_schema,
            "target_fps": TARGET_FPS,
            "model1_sequence_length": action_sequence_length,
            "model2_sequence_length": boundary_config.sequence_length,
            "minimum_model1_confidence": minimum_model1_confidence,
            "minimum_model2_action_confidence": boundary_config.minimum_action_confidence,
            "model_action_weight": boundary_config.model_action_weight,
            "minimum_boundary_confidence": boundary_config.minimum_boundary_confidence,
            "minimum_step_duration_ms": boundary_config.minimum_step_duration_ms,
            "stable_action_count": boundary_config.stable_action_count,
            "boundary_tolerance_ms": boundary_tolerance_ms,
            "segment_iou_threshold": segment_iou_threshold,
        },
        "models": {
            "model1": {
                "path": str(action_model_path),
                "sha256": action_hash,
            },
            "model2": {
                "path": str(boundary_model_path),
                "sha256": boundary_hash,
                "config_path": str(boundary_config_path),
                "config_sha256": boundary_config_hash,
            },
        },
        "excluded_seen_training_datasets": excluded_seen_datasets,
        "datasets": dataset_reports,
        "aggregate": aggregate,
        "timeline_csv": str(timeline_path),
        "limitations": [
            "Model 2 consumes model-1 probabilities and therefore inherits model-1 errors.",
            "Only manually reviewed action segments are labelled; boundary precision treats unmatched tracker changes inside the evaluation span as false positives.",
            "The learned boundary head is evaluated exactly as deployed; stable action changes may provide most or all tracker boundaries.",
            "The videos are public teaching videos rather than recordings from the final classroom camera.",
        ],
    }
    report_path = output_dir / "boundary-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "benchmark": manifest.benchmark_id,
                "datasets": len(datasets),
                "excluded_seen_training_datasets": excluded_seen_datasets,
                "aggregate": aggregate,
                "report": str(report_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
