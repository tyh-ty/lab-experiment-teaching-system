"""Train a local experiment action model used by the browser app.

The generated ONNX model consumes the exact 285-feature BCT tensor encoded by
projects/src/lib/action-model-adapter.ts.  The historical command name and
built-in pendulum datasets remain supported for backward compatibility, while
experiment-specific runs can opt out of them.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from action_benchmark_manifest import load_benchmark_manifest
from universal_action_slots import MODEL_ACTION_SLOT_COUNT


FEATURE_SIZE = 285
SEQUENCE_LENGTH = 12
TARGET_FPS = 10
OBJECT_FPS = 5
SEED = 20260815
FEATURE_SCHEMA_V1 = "pendulum-pose-hand-object-v1"
FEATURE_SCHEMA_V2 = "pendulum-person-pose-hand-object-v2"
FEATURE_SCHEMA_V3 = "pendulum-person-pose-hand-hybrid-v3"
FEATURE_SCHEMAS = (FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2, FEATURE_SCHEMA_V3)
LABEL_MODES = ("legacy", "universal")
UNIVERSAL_LABELS = [f"实验步骤{index + 1}" for index in range(MODEL_ACTION_SLOT_COUNT)]

LABELS = [
    "静止/准备",
    "测量摆长",
    "测量摆球直径",
    "释放并开始计时",
    "观察并累计计时",
    "记录数据",
]

STEP_TO_LABEL = {
    "测量摆长": "测量摆长",
    "读取摆长": "测量摆长",
    "测量摆球直径": "测量摆球直径",
    "记录并准备": "静止/准备",
    "释放摆球": "释放并开始计时",
    "测量周期": "观察并累计计时",
    "读取结果并收尾": "记录数据",
    "测量摆线长度": "测量摆长",
    "记录摆线长度": "记录数据",
    "记录摆球直径": "记录数据",
}

# Universal slots are ordinal workflow positions.  These aliases let the
# frozen pendulum annotations participate in universal training while keeping
# their class indices aligned with the browser's six generic slots.
UNIVERSAL_STEP_TO_SLOT = {
    "记录并准备": 0,
    "测量摆长": 1,
    "读取摆长": 1,
    "测量摆线长度": 1,
    "测量摆球直径": 2,
    "释放摆球": 3,
    "测量周期": 4,
    "记录摆球直径": 5,
    "记录摆线长度": 5,
    "读取结果并收尾": 5,
}

ACTION_OBJECT_LABELS = [
    "pendulum stand",
    "pendulum bob",
    "meter stick",
    "vernier caliper",
    "stopwatch",
]


def labels_for_mode(label_mode: str) -> list[str]:
    if label_mode not in LABEL_MODES:
        raise ValueError(f"Unsupported label mode {label_mode!r}")
    if label_mode == "universal":
        return list(UNIVERSAL_LABELS)
    return list(LABELS)


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    dataset_dir: Path
    media_dir: Path
    frames_dir: Path
    segments_csv: Path
    training_weight: float = 1.0


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    label_index: int
    step_label: str
    source_action: str = ""
    source_action_index: int | None = None
    source_action_count: int | None = None
    slot_action_start: int | None = None
    slot_action_end: int | None = None


class ActionWindowDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, augment: bool):
        self.features = torch.from_numpy(features.astype(np.float32, copy=False))
        self.labels = torch.from_numpy(labels.astype(np.int64, copy=False))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        values = self.features[index]
        if self.augment:
            values = values.clone()
            noise = torch.randn_like(values) * 0.004
            values = values + noise * (values != 0)
            if random.random() < 0.08:
                values[:132] = 0
            if random.random() < 0.10:
                values[132:260] = 0
            if random.random() < 0.08:
                values[260:] = 0
        return values, self.labels[index]


class UnlabelledWindowDataset(Dataset):
    def __init__(self, features: np.ndarray):
        self.features = torch.from_numpy(features.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return self.features[index]


class TemporalActionNet(nn.Module):
    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        label_count: int,
        use_motion_branch: bool = False,
        use_endpoint_summary: bool = False,
        use_position_summary: bool = False,
    ):
        super().__init__()
        self.use_motion_branch = use_motion_branch
        self.use_endpoint_summary = use_endpoint_summary
        self.use_position_summary = use_position_summary
        self.register_buffer("feature_mean", torch.from_numpy(mean).float())
        self.register_buffer("feature_std", torch.from_numpy(std).float())
        self.temporal = nn.Sequential(
            nn.Conv1d(FEATURE_SIZE, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Conv1d(96, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.motion_temporal = (
            nn.Sequential(
                nn.Conv1d(FEATURE_SIZE, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Conv1d(64, 64, kernel_size=3, padding=1),
                nn.ReLU(),
            )
            if use_motion_branch
            else None
        )
        branch_summary_size = 128
        if use_endpoint_summary:
            branch_summary_size += 64
        if use_position_summary:
            branch_summary_size += 64 * 5
        classifier_size = branch_summary_size * (2 if use_motion_branch else 1)
        self.classifier = nn.Sequential(
            nn.Linear(classifier_size, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, label_count),
        )

    def encode_features(self, values: torch.Tensor) -> torch.Tensor:
        values = (values - self.feature_mean) / self.feature_std
        encoded = self.temporal(values)
        pooled = torch.cat((encoded.mean(dim=2), encoded.amax(dim=2)), dim=1)
        if self.use_endpoint_summary:
            pooled = torch.cat((pooled, encoded[:, :, -1]), dim=1)
        if self.use_position_summary:
            position_bins = F.adaptive_avg_pool1d(encoded, 4).flatten(start_dim=1)
            position_delta = encoded[:, :, -1] - encoded[:, :, 0]
            pooled = torch.cat((pooled, position_bins, position_delta), dim=1)
        if self.motion_temporal is not None:
            motion = torch.cat(
                (
                    torch.zeros_like(values[:, :, :1]),
                    values[:, :, 1:] - values[:, :, :-1],
                ),
                dim=2,
            )
            motion_encoded = self.motion_temporal(motion)
            motion_pooled = torch.cat(
                (motion_encoded.mean(dim=2), motion_encoded.amax(dim=2)), dim=1
            )
            if self.use_endpoint_summary:
                motion_pooled = torch.cat(
                    (motion_pooled, motion_encoded[:, :, -1]), dim=1
                )
            if self.use_position_summary:
                motion_bins = F.adaptive_avg_pool1d(motion_encoded, 4).flatten(
                    start_dim=1
                )
                motion_delta = motion_encoded[:, :, -1] - motion_encoded[:, :, 0]
                motion_pooled = torch.cat(
                    (motion_pooled, motion_bins, motion_delta), dim=1
                )
            pooled = torch.cat((pooled, motion_pooled), dim=1)
        return pooled

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode_features(values))


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("ml/benchmarks/simple-pendulum-v1.json"),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training device. auto uses CUDA when it is available.",
    )
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument(
        "--feature-schema",
        choices=FEATURE_SCHEMAS,
        default=FEATURE_SCHEMA_V1,
        help=(
            "v1 keeps full-frame coordinates. v2 recentres pose, hands, and "
            "objects on the selected person's torso and rescales by body size."
        ),
    )
    parser.add_argument(
        "--label-mode",
        choices=LABEL_MODES,
        default="legacy",
        help=(
            "legacy uses the historical pendulum mapping; universal maps "
            "known pendulum actions to the shared six-stage workflow."
        ),
    )
    parser.add_argument(
        "--no-built-in-datasets",
        action="store_true",
        help=(
            "Do not include the historical built-in pendulum datasets. "
            "Use this for an experiment-specific model."
        ),
    )
    parser.add_argument(
        "--experiment-id",
        default="mechanics",
        help="Stable experiment id recorded in the model report and config.",
    )
    parser.add_argument(
        "--experiment-name",
        default="单摆周期测量",
        help="Human-readable experiment name recorded in the model report and config.",
    )
    parser.add_argument(
        "--model-name",
        help="Model name recorded in the report. Defaults to <experiment-id>-action-v1.",
    )
    parser.add_argument(
        "--minimum-confidence",
        type=float,
        default=0.65,
        help="Browser acceptance threshold written to action-config.json.",
    )
    parser.add_argument(
        "--config-output",
        type=Path,
        help="Optional action-config.json destination. Defaults to the run directory.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--hard-class-factor", type=float, default=1.0)
    parser.add_argument(
        "--sampling-balance",
        choices=("class", "source-class"),
        default="class",
        help=(
            "class preserves the historical class-balanced sampler. "
            "source-class also balances contributing video sources inside "
            "each class so long clips cannot dominate a label."
        ),
    )
    parser.add_argument(
        "--class-loss-weight",
        nargs=2,
        action="append",
        metavar=("LABEL", "WEIGHT"),
        help=(
            "Override the supervised loss weight for one action label. "
            "May be repeated; labels may be names or zero-based indices."
        ),
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.03,
        help="Cross-entropy label smoothing applied during supervised training.",
    )
    parser.add_argument(
        "--ood-loss-weight",
        type=float,
        default=0.02,
        help=(
            "Weight for uniform-confidence exposure on independently reviewed "
            "non-action windows. Zero disables OOD exposure."
        ),
    )
    parser.add_argument(
        "--ood-dataset-dir",
        type=Path,
        default=Path("datasets/simple-pendulum/BV1RbLxzpEBr-ood-train"),
    )
    parser.add_argument(
        "--extra-dataset",
        nargs=2,
        action="append",
        metavar=("NAME", "DIRECTORY"),
        help=(
            "Append a reviewed dataset containing pendulum_pose_input_10fps.mp4, "
            "frames_5fps, mediapipe_action_lite_hands, and action_segments.csv. "
            "May be repeated."
        ),
    )
    parser.add_argument(
        "--extra-dataset-weight",
        type=float,
        default=1.0,
        help=(
            "Sampling multiplier applied to supervised windows from every "
            "--extra-dataset. Values below one reduce catastrophic forgetting."
        ),
    )
    parser.add_argument(
        "--dataset-weight",
        nargs=2,
        action="append",
        metavar=("NAME", "WEIGHT"),
        help=(
            "Override the sampling weight of one --extra-dataset. May be repeated."
        ),
    )
    parser.add_argument(
        "--validation-dataset",
        action="append",
        default=[],
        help=(
            "Use every labelled window from the named dataset as source-level "
            "validation and exclude it from gradient training. May be repeated."
        ),
    )
    parser.add_argument("--ood-window-stride", type=int, default=2)
    parser.add_argument("--run-name", default="pendulum-motion-seq12-ood-v3")
    parser.add_argument(
        "--onnx-output",
        type=Path,
        help=(
            "Optional explicit ONNX destination. When omitted, the model is "
            "saved as candidate.onnx inside the run output directory; training "
            "never overwrites the deployed browser model implicitly."
        ),
    )
    parser.add_argument(
        "--initial-state",
        type=Path,
        help=(
            "Optional TemporalActionNet state_dict used to warm-start training. "
            "Its normalization buffers are retained by default."
        ),
    )
    parser.add_argument(
        "--normalization",
        choices=("initial", "training"),
        default="initial",
        help=(
            "Use normalization buffers from the initial state or recompute them "
            "from the weighted training windows."
        ),
    )
    parser.add_argument(
        "--architecture",
        choices=("pooled", "motion", "enhanced", "position-aware"),
        default="motion",
        help=(
            "enhanced also includes the latest encoded frame; position-aware "
            "also keeps four temporal bins and the window delta."
        ),
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help=(
            "Fine-tune only the final classifier while retaining the deployed "
            "temporal feature extractor. Intended for small classroom datasets."
        ),
    )
    parser.add_argument(
        "--reset-classifier",
        action="store_true",
        help="Reset classifier layers after loading an initial state.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("validation_loss", "macro_recall"),
        default="macro_recall",
    )
    parser.add_argument(
        "--use-final-epoch",
        action="store_true",
        help=(
            "Export the final requested epoch instead of the best internal "
            "validation epoch. Use only after the epoch count was selected on "
            "a separate source-level validation run."
        ),
    )
    parser.add_argument("--rebuild-object-cache", action="store_true")
    return parser.parse_args()


def clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def augment_training_batch(values: torch.Tensor) -> torch.Tensor:
    """Apply the original modality dropout in one device-side batch."""
    noise = torch.randn_like(values) * 0.004
    values = values + noise * (values != 0)
    batch_size = values.shape[0]
    for start, end, probability in ((0, 132, 0.08), (132, 260, 0.10), (260, 285, 0.08)):
        keep = (torch.rand(batch_size, 1, 1, device=values.device) >= probability).to(
            values.dtype
        )
        values[:, start:end] = values[:, start:end] * keep
    return values


def read_segments(path: Path, label_mode: str = "legacy") -> list[Segment]:
    report_labels = labels_for_mode(label_mode)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = sorted(
            list(csv.DictReader(handle)), key=lambda row: float(row["start_s"])
        )
    segments: list[Segment] = []
    for segment_index, row in enumerate(rows):
        step_label = row["step_label"].strip()
        slot_index: int | None = None
        raw_slot = row.get("slot_index", "").strip()
        if label_mode == "universal" and raw_slot:
            try:
                parsed_slot = int(raw_slot)
            except ValueError as error:
                raise ValueError(f"Invalid slot_index {raw_slot!r} in {path}") from error
            if not 0 <= parsed_slot < MODEL_ACTION_SLOT_COUNT:
                raise ValueError(f"slot_index outside 0-5 in {path}: {parsed_slot}")
            slot_index = parsed_slot
        generic_match = re.fullmatch(r"实验步骤([1-6])", step_label)
        if slot_index is not None:
            label_index = slot_index
        elif generic_match:
            label_index = int(generic_match.group(1)) - 1
        elif label_mode == "universal":
            label_index = UNIVERSAL_STEP_TO_SLOT.get(step_label, -1)
        else:
            label = STEP_TO_LABEL.get(step_label)
            label_index = LABELS.index(label) if label is not None else -1
        if label_index < 0 or label_index >= len(report_labels):
            raise ValueError(
                f"Unmapped step label {step_label!r} in {path}; "
                "use an existing label or 实验步骤1-6"
            )
        segments.append(
            Segment(
                start_s=float(row["start_s"]),
                end_s=float(row["end_s"]),
                label_index=label_index,
                step_label=step_label,
                source_action=row.get("source_action", "").strip(),
                source_action_index=(
                    int(row["source_action_index"])
                    if row.get("source_action_index", "").strip()
                    else None
                ),
                source_action_count=(
                    int(row["source_action_count"])
                    if row.get("source_action_count", "").strip()
                    else None
                ),
                slot_action_start=(
                    int(row["slot_action_start"])
                    if row.get("slot_action_start", "").strip()
                    else None
                ),
                slot_action_end=(
                    int(row["slot_action_end"])
                    if row.get("slot_action_end", "").strip()
                    else None
                ),
            )
        )
    return segments


def read_pose_features(path: Path, frame_count: int) -> np.ndarray:
    output = np.zeros((frame_count, 132), dtype=np.float32)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["frame_index"])
            landmark = int(row["landmark_id"])
            if frame >= frame_count or landmark >= 33:
                continue
            offset = landmark * 4
            output[frame, offset] = clamp(float(row["x_norm"]), 0, 1)
            output[frame, offset + 1] = clamp(float(row["y_norm"]), 0, 1)
            output[frame, offset + 2] = clamp(float(row["z_norm"]), -1, 1)
            output[frame, offset + 3] = clamp(float(row["visibility"]), 0, 1)
    return output


def is_face_false_positive_hand(
    hand: np.ndarray, pose_frame: np.ndarray
) -> bool:
    nose = pose_frame[0:4]
    left_ear = pose_frame[7 * 4 : 7 * 4 + 4]
    right_ear = pose_frame[8 * 4 : 8 * 4 + 4]
    points = (nose, left_ear, right_ear)
    if any(
        not (0 <= float(point[0]) <= 1 and 0 <= float(point[1]) <= 1)
        for point in points
    ):
        return False
    ear_span = math.hypot(
        float(left_ear[0] - right_ear[0]),
        float(left_ear[1] - right_ear[1]),
    )
    if ear_span < 0.035 or ear_span > 0.45:
        return False

    center_x = float(left_ear[0] + right_ear[0]) / 2
    left = center_x - ear_span * 0.85
    right = center_x + ear_span * 0.85
    top = min(float(point[1]) for point in points) - ear_span * 0.65
    bottom = max(float(point[1]) for point in points) + ear_span * 1.05
    hand_points = hand.reshape(21, 3)
    inside = (
        (hand_points[:, 0] >= left)
        & (hand_points[:, 0] <= right)
        & (hand_points[:, 1] >= top)
        & (hand_points[:, 1] <= bottom)
    )
    hand_width = float(hand_points[:, 0].max() - hand_points[:, 0].min())
    hand_height = float(hand_points[:, 1].max() - hand_points[:, 1].min())
    wrist_inside = bool(inside[0])
    return bool(
        inside.mean() >= 0.7
        and hand_width <= ear_span * 1.8
        and hand_height <= ear_span * 2.2
        and wrist_inside
    )


def read_hand_features(
    path: Path, frame_count: int, pose: np.ndarray | None = None
) -> np.ndarray:
    hands_by_frame: dict[int, dict[str, list[tuple[int, float, float, float]]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["frame_index"])
            if frame >= frame_count or row["detected"].strip().lower() != "true":
                continue
            side = row["hand_side"].strip()
            landmark = int(row["landmark_id"])
            hands_by_frame.setdefault(frame, {}).setdefault(side, []).append(
                (
                    landmark,
                    clamp(float(row["x_norm"]), 0, 1),
                    clamp(float(row["y_norm"]), 0, 1),
                    clamp(float(row["z_norm"]), -1, 1),
                )
            )

    output = np.zeros((frame_count, 128), dtype=np.float32)
    for frame, slots in hands_by_frame.items():
        detected_hands: list[np.ndarray] = []
        for points in slots.values():
            if len(points) < 21:
                continue
            values = np.zeros(63, dtype=np.float32)
            for landmark, x_value, y_value, z_value in points:
                if landmark >= 21:
                    continue
                offset = landmark * 3
                values[offset : offset + 3] = (x_value, y_value, z_value)
            if pose is not None and is_face_false_positive_hand(values, pose[frame]):
                continue
            detected_hands.append(values)
        detected_hands.sort(key=lambda hand: float(hand[0]))
        for hand_index, values in enumerate(detected_hands[:2]):
            start = hand_index * 63
            output[frame, start : start + 63] = values
            output[frame, 126 + hand_index] = 1
    return output


def _encoded_pose_point(features: np.ndarray, landmark_index: int) -> np.ndarray:
    offset = landmark_index * 4
    return features[offset : offset + 4]


def _pose_point_present(point: np.ndarray) -> bool:
    return bool(np.any(point != 0))


def _usable_pose_point(point: np.ndarray) -> bool:
    return bool(
        _pose_point_present(point)
        and np.isfinite(point[:2]).all()
        and 0 <= float(point[0]) <= 1
        and 0 <= float(point[1]) <= 1
        and float(point[3]) >= 0.2
    )


def _mean_pose_point(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    output = (left + right) / 2
    output[3] = min(float(left[3]), float(right[3]))
    return output


def _point_distance(left: np.ndarray, right: np.ndarray) -> float:
    return math.hypot(float(left[0] - right[0]), float(left[1] - right[1]))


def _person_reference(features: np.ndarray) -> tuple[float, float, float, float] | None:
    points = [_encoded_pose_point(features, index) for index in range(33)]
    visible = [point for point in points if _usable_pose_point(point)]
    if len(visible) < 6:
        return None

    left_shoulder, right_shoulder = points[11], points[12]
    left_hip, right_hip = points[23], points[24]
    has_shoulders = _usable_pose_point(left_shoulder) and _usable_pose_point(
        right_shoulder
    )
    has_hips = _usable_pose_point(left_hip) and _usable_pose_point(right_hip)
    shoulder_center = (
        _mean_pose_point(left_shoulder, right_shoulder) if has_shoulders else None
    )
    hip_center = _mean_pose_point(left_hip, right_hip) if has_hips else None
    left = min(float(point[0]) for point in visible)
    right = max(float(point[0]) for point in visible)
    top = min(float(point[1]) for point in visible)
    bottom = max(float(point[1]) for point in visible)
    visible_diagonal = math.hypot(right - left, bottom - top)

    if shoulder_center is not None and hip_center is not None:
        return (
            float(shoulder_center[0] + hip_center[0]) / 2,
            float(shoulder_center[1] + hip_center[1]) / 2,
            float(shoulder_center[2] + hip_center[2]) / 2,
            max(
                0.15,
                _point_distance(shoulder_center, hip_center) * 2.5,
                _point_distance(left_shoulder, right_shoulder) * 2,
                _point_distance(left_hip, right_hip) * 2,
            ),
        )

    torso_center = shoulder_center if shoulder_center is not None else hip_center
    if torso_center is not None:
        torso_width = (
            _point_distance(left_shoulder, right_shoulder)
            if shoulder_center is not None
            else _point_distance(left_hip, right_hip)
        )
        return (
            float(torso_center[0]),
            float(torso_center[1]),
            float(torso_center[2]),
            max(0.15, torso_width * 2.5, visible_diagonal),
        )

    return (
        (left + right) / 2,
        (top + bottom) / 2,
        float(np.mean([point[2] for point in visible])),
        max(0.15, visible_diagonal),
    )


def _normalize_person_coordinate(value: float, center: float, scale: float) -> float:
    return clamp(0.5 + (value - center) / (2 * scale), 0, 1)


def normalize_person_action_features(
    features: np.ndarray,
    *,
    normalize_hand_depth: bool = True,
    normalize_objects: bool = True,
) -> np.ndarray:
    if features.ndim == 1:
        source = features[None]
        squeeze = True
    elif features.ndim == 2:
        source = features
        squeeze = False
    else:
        raise ValueError(f"Expected 1D or 2D action features, got {features.shape}")

    output = source.astype(np.float32, copy=True)
    for frame_index, frame in enumerate(source):
        reference = _person_reference(frame)
        if reference is None:
            continue
        center_x, center_y, center_z, scale = reference
        for landmark_index in range(33):
            offset = landmark_index * 4
            point = frame[offset : offset + 4]
            if not _pose_point_present(point):
                continue
            output[frame_index, offset] = _normalize_person_coordinate(
                float(point[0]), center_x, scale
            )
            output[frame_index, offset + 1] = _normalize_person_coordinate(
                float(point[1]), center_y, scale
            )
            output[frame_index, offset + 2] = clamp(
                (float(point[2]) - center_z) / scale, -1, 1
            )

        for hand_index in range(2):
            if float(frame[258 + hand_index]) <= 0:
                continue
            hand_offset = 132 + hand_index * 63
            for landmark_index in range(21):
                offset = hand_offset + landmark_index * 3
                output[frame_index, offset] = _normalize_person_coordinate(
                    float(frame[offset]), center_x, scale
                )
                output[frame_index, offset + 1] = _normalize_person_coordinate(
                    float(frame[offset + 1]), center_y, scale
                )
                if normalize_hand_depth:
                    output[frame_index, offset + 2] = clamp(
                        float(frame[offset + 2]) / scale, -1, 1
                    )

        if normalize_objects:
            for object_index in range(len(ACTION_OBJECT_LABELS)):
                offset = 260 + object_index * 5
                if float(frame[offset]) <= 0:
                    continue
                output[frame_index, offset + 1] = _normalize_person_coordinate(
                    float(frame[offset + 1]), center_x, scale
                )
                output[frame_index, offset + 2] = _normalize_person_coordinate(
                    float(frame[offset + 2]), center_y, scale
                )
                output[frame_index, offset + 3] = clamp(
                    float(frame[offset + 3]) / (2 * scale), 0, 1
                )
                output[frame_index, offset + 4] = clamp(
                    float(frame[offset + 4]) / (2 * scale), 0, 1
                )

    return output[0] if squeeze else output


def apply_feature_schema(features: np.ndarray, feature_schema: str) -> np.ndarray:
    if feature_schema == FEATURE_SCHEMA_V1:
        return features
    if feature_schema == FEATURE_SCHEMA_V2:
        return normalize_person_action_features(features)
    if feature_schema == FEATURE_SCHEMA_V3:
        return normalize_person_action_features(
            features,
            normalize_hand_depth=False,
            normalize_objects=False,
        )
    raise ValueError(f"Unsupported feature schema {feature_schema!r}")


def intersection_over_union(left: np.ndarray, right: np.ndarray) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2] - left[0])) * max(
        0.0, float(left[3] - left[1])
    )
    right_area = max(0.0, float(right[2] - right[0])) * max(
        0.0, float(right[3] - right[1])
    )
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def geometry_passes(class_config: dict, box: np.ndarray) -> bool:
    width = float(box[2] - box[0])
    height = float(box[3] - box[1])
    if width <= 0 or height <= 0:
        return False
    geometry = class_config.get("geometry", {})
    area = width * height
    aspect = width / height
    elongation = max(aspect, 1 / aspect)
    return (
        geometry.get("minAreaRatio", 0) <= area <= geometry.get("maxAreaRatio", 1)
        and geometry.get("minAspectRatio", 0)
        <= aspect
        <= geometry.get("maxAspectRatio", 100)
        and geometry.get("minElongation", 1)
        <= elongation
        <= geometry.get("maxElongation", 100)
    )


def infer_object_features(
    frames_dir: Path, model_path: Path, config_path: Path, cache_path: Path
) -> np.ndarray:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    classes = config["classes"]
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    frame_paths = sorted(
        frames_dir.glob("frame_*.jpg"),
        key=lambda path: int(re.search(r"(\d+)$", path.stem).group(1)),
    )
    if not frame_paths:
        raise FileNotFoundError(f"No frame images found in {frames_dir}")
    last_index = int(re.search(r"(\d+)$", frame_paths[-1].stem).group(1))
    features = np.zeros((last_index + 1, 25), dtype=np.float32)

    for ordinal, frame_path in enumerate(frame_paths, start=1):
        frame_index = int(re.search(r"(\d+)$", frame_path.stem).group(1))
        image = cv2.imread(str(frame_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        scale = min(640 / width, 640 / height)
        resized_width = round(width * scale)
        resized_height = round(height * scale)
        pad_x = (640 - resized_width) // 2
        pad_y = (640 - resized_height) // 2
        canvas = np.full((640, 640, 3), config["input"]["padValue"], np.uint8)
        canvas[
            pad_y : pad_y + resized_height, pad_x : pad_x + resized_width
        ] = cv2.resize(image, (resized_width, resized_height))
        tensor = (
            canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None] / 255.0
        )
        output = session.run(None, {input_name: tensor})[0][0]
        candidates: list[tuple[float, int, np.ndarray]] = []
        for candidate_index in range(output.shape[1]):
            scores = output[4:, candidate_index]
            class_index = int(scores.argmax())
            score = float(scores[class_index])
            class_config = classes[class_index]
            threshold = max(
                float(config["defaultConfidenceThreshold"]),
                float(class_config.get("minimumConfidence", 0)),
            )
            if score < threshold:
                continue
            center_x, center_y, box_width, box_height = map(
                float, output[:4, candidate_index]
            )
            box = np.array(
                [
                    clamp((center_x - box_width / 2 - pad_x) / scale / width, 0, 1),
                    clamp((center_y - box_height / 2 - pad_y) / scale / height, 0, 1),
                    clamp((center_x + box_width / 2 - pad_x) / scale / width, 0, 1),
                    clamp((center_y + box_height / 2 - pad_y) / scale / height, 0, 1),
                ],
                dtype=np.float32,
            )
            if geometry_passes(class_config, box):
                candidates.append((score, class_index, box))
        candidates.sort(reverse=True, key=lambda item: item[0])
        kept: list[tuple[float, int, np.ndarray]] = []
        for candidate in candidates:
            if any(
                candidate[1] == existing[1]
                and intersection_over_union(candidate[2], existing[2])
                > config["nms"]["iouThreshold"]
                for existing in kept
            ):
                continue
            kept.append(candidate)

        for score, class_index, box in kept:
            class_name = classes[class_index]["prompt"]
            if class_name not in ACTION_OBJECT_LABELS:
                continue
            feature_index = ACTION_OBJECT_LABELS.index(class_name) * 5
            if score <= features[frame_index, feature_index]:
                continue
            box_width = float(box[2] - box[0])
            box_height = float(box[3] - box[1])
            features[frame_index, feature_index : feature_index + 5] = (
                score,
                float(box[0] + box_width / 2),
                float(box[1] + box_height / 2),
                box_width,
                box_height,
            )
        if ordinal % 100 == 0 or ordinal == len(frame_paths):
            print(f"object cache {frames_dir.name}: {ordinal}/{len(frame_paths)}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=features)
    return features


def load_dataset_features(
    spec: DatasetSpec,
    model_path: Path,
    model_config_path: Path,
    rebuild_object_cache: bool,
    feature_schema: str = FEATURE_SCHEMA_V1,
    label_mode: str = "legacy",
) -> tuple[np.ndarray, list[Segment]]:
    segments = read_segments(spec.segments_csv, label_mode=label_mode)
    frame_count = round(max(segment.end_s for segment in segments) * TARGET_FPS)
    pose = read_pose_features(spec.media_dir / "mediapipe_pose_full33.csv", frame_count)
    hands = read_hand_features(
        spec.media_dir / "skeleton_hands42.csv", frame_count, pose
    )
    cache_path = spec.dataset_dir / "action_object_features_5fps.npz"
    if cache_path.exists() and not rebuild_object_cache:
        object_features = np.load(cache_path)["features"].astype(np.float32)
    else:
        object_features = infer_object_features(
            spec.frames_dir, model_path, model_config_path, cache_path
        )

    features = np.zeros((frame_count, FEATURE_SIZE), dtype=np.float32)
    features[:, :132] = pose
    features[:, 132:260] = hands
    for frame_index in range(frame_count):
        object_index = min(
            len(object_features) - 1,
            round(frame_index * OBJECT_FPS / TARGET_FPS),
        )
        features[frame_index, 260:] = object_features[object_index]
    return apply_feature_schema(features, feature_schema), segments


def load_unlabelled_clip_features(
    dataset_dir: Path,
    model_path: Path,
    model_config_path: Path,
    rebuild_object_cache: bool,
    feature_schema: str = FEATURE_SCHEMA_V1,
) -> np.ndarray:
    video_path = dataset_dir / "pendulum_pose_input_10fps.mp4"
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(video_path)
    frame_count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if frame_count <= 0 or abs(fps - TARGET_FPS) > 0.05:
        raise ValueError(
            f"Expected a readable {TARGET_FPS} FPS OOD clip, "
            f"got frames={frame_count}, fps={fps}"
        )

    media_dir = dataset_dir / "mediapipe_action_lite_hands"
    pose = read_pose_features(media_dir / "mediapipe_pose_full33.csv", frame_count)
    hands = read_hand_features(
        media_dir / "skeleton_hands42.csv", frame_count, pose
    )
    cache_path = dataset_dir / "action_object_features_5fps.npz"
    if cache_path.exists() and not rebuild_object_cache:
        object_features = np.load(cache_path)["features"].astype(np.float32)
    else:
        object_features = infer_object_features(
            dataset_dir / "frames_5fps", model_path, model_config_path, cache_path
        )

    features = np.zeros((frame_count, FEATURE_SIZE), dtype=np.float32)
    features[:, :132] = pose
    features[:, 132:260] = hands
    for frame_index in range(frame_count):
        object_index = min(
            len(object_features) - 1,
            round(frame_index * OBJECT_FPS / TARGET_FPS),
        )
        features[frame_index, 260:] = object_features[object_index]
    return apply_feature_schema(features, feature_schema)


def build_unlabelled_windows(
    features: np.ndarray, sequence_length: int, stride: int
) -> np.ndarray:
    windows = [
        features[window_end - sequence_length + 1 : window_end + 1].T
        for window_end in range(sequence_length - 1, len(features), stride)
    ]
    if not windows:
        raise ValueError("OOD clip is shorter than the requested sequence length")
    return np.stack(windows).astype(np.float32, copy=False)


def build_windows(
    datasets: list[tuple[DatasetSpec, np.ndarray, list[Segment]]],
    sequence_length: int,
    validation_datasets: set[str] | None = None,
    report_labels: list[str] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict],
]:
    train_features: list[np.ndarray] = []
    train_labels: list[int] = []
    train_sampling_multipliers: list[float] = []
    train_source_ids: list[str] = []
    validation_features: list[np.ndarray] = []
    validation_labels: list[int] = []
    segment_stats: list[dict] = []
    labels = list(report_labels or LABELS)
    if len(labels) != MODEL_ACTION_SLOT_COUNT:
        raise ValueError(
            f"Action reports must contain exactly {MODEL_ACTION_SLOT_COUNT} labels"
        )

    source_validation = validation_datasets or set()
    for spec, features, segments in datasets:
        for segment in segments:
            start = round(segment.start_s * TARGET_FPS)
            end = min(len(features), round(segment.end_s * TARGET_FPS))
            window_ends = list(range(start + sequence_length - 1, end))
            if spec.dataset_id in source_validation:
                train_count = 0
            elif source_validation:
                train_count = len(window_ends)
            elif len(window_ends) >= 2:
                train_count = min(
                    len(window_ends) - 1,
                    max(1, round(len(window_ends) * 0.8)),
                )
            else:
                train_count = len(window_ends)
            train_ends = window_ends[:train_count]
            validation_ends = window_ends[train_count:]
            before_train = len(train_labels)
            before_validation = len(validation_labels)
            for window_end in train_ends:
                window = features[
                    window_end - sequence_length + 1 : window_end + 1
                ].T
                train_features.append(window)
                train_labels.append(segment.label_index)
                train_sampling_multipliers.append(spec.training_weight)
                train_source_ids.append(spec.dataset_id)
            for window_end in validation_ends:
                window = features[
                    window_end - sequence_length + 1 : window_end + 1
                ].T
                validation_features.append(window)
                validation_labels.append(segment.label_index)
            segment_stats.append(
                {
                    "dataset": spec.dataset_id,
                    "step": segment.step_label,
                    "label": labels[segment.label_index],
                    "train_windows": len(train_labels) - before_train,
                    "validation_windows": len(validation_labels)
                    - before_validation,
                }
            )

    return (
        np.stack(train_features),
        np.asarray(train_labels),
        np.asarray(train_sampling_multipliers, dtype=np.float64),
        np.asarray(train_source_ids, dtype=object),
        np.stack(validation_features),
        np.asarray(validation_labels),
        segment_stats,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    report_labels: list[str] | None = None,
) -> tuple[float, np.ndarray]:
    labels = list(report_labels or LABELS)
    model.eval()
    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    total_loss = 0.0
    total_items = 0
    criterion = nn.CrossEntropyLoss()
    for features, labels in loader:
        features = features.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        logits = model(features)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)
        total_loss += float(loss) * len(labels)
        total_items += len(labels)
        for expected, predicted in zip(labels.tolist(), predictions.tolist()):
            confusion[expected, predicted] += 1
    return total_loss / max(1, total_items), confusion


@torch.no_grad()
def evaluate_ood(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.8,
) -> dict:
    model.eval()
    confidences = []
    for features in loader:
        features = features.to(device, non_blocking=device.type == "cuda")
        probabilities = torch.softmax(model(features), dim=1)
        confidences.extend(probabilities.amax(dim=1).tolist())
    accepted = sum(confidence >= threshold for confidence in confidences)
    return {
        "windows": len(confidences),
        "coverage": round(accepted / max(1, len(confidences)), 4),
        "rejection_rate": round(1 - accepted / max(1, len(confidences)), 4),
        "mean_confidence": round(float(np.mean(confidences)), 4),
    }


def metrics_from_confusion(
    confusion: np.ndarray, report_labels: list[str] | None = None
) -> dict:
    return metrics_from_confusion_with_labels(confusion, report_labels or LABELS)


def metrics_from_confusion_with_labels(
    confusion: np.ndarray, report_labels: list[str]
) -> dict:
    if confusion.shape != (len(report_labels), len(report_labels)):
        raise ValueError(
            "Confusion matrix dimensions do not match the report labels: "
            f"{confusion.shape} vs {len(report_labels)}"
        )
    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    per_class = {}
    recalls = []
    for index, label in enumerate(report_labels):
        support = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        true_positive = int(confusion[index, index])
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted if predicted else 0.0
        recalls.append(recall)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "support": support,
        }
    return {
        "accuracy": round(correct / total if total else 0.0, 4),
        "macro_recall": round(sum(recalls) / len(recalls), 4),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    manifest = load_benchmark_manifest(args.benchmark, root)
    report_labels = labels_for_mode(args.label_mode)
    if not 2 <= args.sequence_length <= 60:
        raise ValueError("--sequence-length must be between 2 and 60")
    if args.hard_class_factor <= 0:
        raise ValueError("--hard-class-factor must be greater than zero")
    if not 0 <= args.label_smoothing < 1:
        raise ValueError("--label-smoothing must be in the range [0, 1)")
    class_loss_weights = {label: 1.0 for label in report_labels}
    for label_value, weight_value in args.class_loss_weight or []:
        try:
            label_index = int(label_value)
        except ValueError:
            if label_value not in class_loss_weights:
                raise ValueError(
                    f"Unknown --class-loss-weight label: {label_value!r}"
                )
            label = label_value
        else:
            if not 0 <= label_index < len(report_labels):
                raise ValueError(
                    f"--class-loss-weight index out of range: {label_index}"
                )
            label = report_labels[label_index]
        weight = float(weight_value)
        if weight <= 0:
            raise ValueError("Every --class-loss-weight value must be greater than zero")
        class_loss_weights[label] = weight
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be greater than zero")
    if args.ood_loss_weight < 0:
        raise ValueError("--ood-loss-weight cannot be negative")
    if not 0.01 <= args.minimum_confidence <= 0.99:
        raise ValueError("--minimum-confidence must be in the range [0.01, 0.99]")
    if args.ood_window_stride <= 0:
        raise ValueError("--ood-window-stride must be positive")
    if args.extra_dataset_weight <= 0:
        raise ValueError("--extra-dataset-weight must be greater than zero")
    dataset_weight_overrides = {
        name: float(weight) for name, weight in args.dataset_weight or []
    }
    if any(weight <= 0 for weight in dataset_weight_overrides.values()):
        raise ValueError("Every --dataset-weight must be greater than zero")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 1)))
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"training device: {device}")
    if device.type == "cuda":
        print(f"cuda device: {torch.cuda.get_device_name(device)}")

    datasets_root = root / "datasets" / "simple-pendulum"
    specs: list[DatasetSpec] = []
    if not args.no_built_in_datasets:
        specs = [
            DatasetSpec(
                dataset_id="BV14hNhzcEFi",
                dataset_dir=datasets_root / "BV14hNhzcEFi",
                media_dir=datasets_root
                / "BV14hNhzcEFi"
                / "mediapipe_action_lite_hands",
                frames_dir=datasets_root / "BV14hNhzcEFi" / "frames_5fps",
                segments_csv=datasets_root / "BV14hNhzcEFi" / "action_segments.csv",
            ),
            DatasetSpec(
                dataset_id="BV1Zo4y1d7qV",
                dataset_dir=datasets_root / "BV1Zo4y1d7qV",
                media_dir=datasets_root
                / "BV1Zo4y1d7qV"
                / "mediapipe_action_lite_hands",
                frames_dir=datasets_root
                / "BV1Zo4y1d7qV"
                / "operation_frames_5fps",
                segments_csv=datasets_root / "BV1Zo4y1d7qV" / "action_segments.csv",
            ),
            DatasetSpec(
                dataset_id="BV1Zo4y1d7qV-late",
                dataset_dir=datasets_root
                / "BV1Zo4y1d7qV-late",
                media_dir=datasets_root
                / "BV1Zo4y1d7qV-late"
                / "mediapipe_action_lite_hands",
                frames_dir=datasets_root / "BV1Zo4y1d7qV-late" / "frames_5fps",
                segments_csv=datasets_root
                / "BV1Zo4y1d7qV-late"
                / "action_segments.csv",
            ),
        ]
    for dataset_name, dataset_value in args.extra_dataset or []:
        dataset_dir = Path(dataset_value)
        if not dataset_dir.is_absolute():
            dataset_dir = (root / dataset_dir).resolve()
        specs.append(
            DatasetSpec(
                dataset_id=dataset_name,
                dataset_dir=dataset_dir,
                media_dir=dataset_dir / "mediapipe_action_lite_hands",
                frames_dir=dataset_dir / "frames_5fps",
                segments_csv=dataset_dir / "action_segments.csv",
                training_weight=dataset_weight_overrides.get(
                    dataset_name, args.extra_dataset_weight
                ),
            )
        )
    if not specs:
        raise ValueError(
            "No training datasets selected; add --extra-dataset or remove "
            "--no-built-in-datasets"
        )
    unknown_weight_datasets = set(dataset_weight_overrides) - {
        spec.dataset_id for spec in specs
    }
    if unknown_weight_datasets:
        raise ValueError(
            "Unknown --dataset-weight values: "
            + ", ".join(sorted(unknown_weight_datasets))
        )
    unknown_validation_datasets = set(args.validation_dataset) - {
        spec.dataset_id for spec in specs
    }
    if unknown_validation_datasets:
        raise ValueError(
            "Unknown --validation-dataset values: "
            + ", ".join(sorted(unknown_validation_datasets))
        )
    frozen_directories = {
        dataset.directory.resolve(): dataset.dataset_id for dataset in manifest.datasets
    }
    direct_overlap = [
        (spec.dataset_id, frozen_directories[spec.dataset_dir.resolve()])
        for spec in specs
        if spec.dataset_dir.resolve() in frozen_directories
    ]
    if direct_overlap:
        raise RuntimeError(
            f"Frozen benchmark datasets cannot be used for training: {direct_overlap}"
        )
    independent_sources = {
        dataset.source_id
        for dataset in manifest.datasets
        if dataset.role_for("model1") == "independent-test"
    }
    source_overlap = [
        (spec.dataset_id, source_id)
        for spec in specs
        for source_id in independent_sources
        if spec.dataset_dir.name.startswith(source_id)
    ]
    if source_overlap:
        raise RuntimeError(
            "Training data overlaps a model-1 independent benchmark source: "
            f"{source_overlap}"
        )
    acknowledged_source_overlap = [
        {
            "training_dataset": spec.dataset_id,
            "benchmark_dataset": dataset.dataset_id,
            "source_id": dataset.source_id,
        }
        for spec in specs
        for dataset in manifest.datasets
        if dataset.role_for("model1") == "seen-source-test"
        and spec.dataset_dir.name.startswith(dataset.source_id)
    ]
    model_path = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy.onnx"
    model_config_path = (
        root
        / "projects"
        / "public"
        / "models"
        / "lab-yolo"
        / "detector-legacy-config.json"
    )

    prepared = []
    for spec in specs:
        print(f"preparing {spec.dataset_id}")
        features, segments = load_dataset_features(
            spec,
            model_path,
            model_config_path,
            args.rebuild_object_cache,
            feature_schema=args.feature_schema,
            label_mode=args.label_mode,
        )
        prepared.append((spec, features, segments))

    (
        x_train,
        y_train,
        train_sampling_multipliers,
        train_source_ids,
        x_validation,
        y_validation,
        segment_stats,
    ) = build_windows(
        prepared,
        args.sequence_length,
        validation_datasets=set(args.validation_dataset),
        report_labels=report_labels,
    )
    ood_windows = None
    ood_loader = None
    ood_eval_loader = None
    ood_dataset_dir = (
        args.ood_dataset_dir.resolve()
        if args.ood_dataset_dir.is_absolute()
        else (root / args.ood_dataset_dir).resolve()
    )
    if args.ood_loss_weight > 0:
        print(f"preparing OOD exposure {ood_dataset_dir.name}")
        ood_features = load_unlabelled_clip_features(
            ood_dataset_dir,
            model_path,
            model_config_path,
            args.rebuild_object_cache,
            feature_schema=args.feature_schema,
        )
        ood_windows = build_unlabelled_windows(
            ood_features, args.sequence_length, args.ood_window_stride
        )
        ood_loader = DataLoader(
            UnlabelledWindowDataset(ood_windows),
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=device.type == "cuda",
        )
        ood_eval_loader = DataLoader(
            UnlabelledWindowDataset(ood_windows),
            batch_size=args.batch_size,
            shuffle=False,
            pin_memory=device.type == "cuda",
        )
        print("OOD exposure windows", len(ood_windows))
    train_counts = Counter(y_train.tolist())
    weighted_train_counts = {
        index: float(train_sampling_multipliers[y_train == index].sum())
        for index in range(len(report_labels))
    }
    validation_counts = Counter(y_validation.tolist())
    print("train windows", {report_labels[k]: v for k, v in train_counts.items()})
    print("validation windows", {report_labels[k]: v for k, v in validation_counts.items()})

    normalization_weights = train_sampling_multipliers[:, None, None]
    normalization_denominator = (
        float(train_sampling_multipliers.sum()) * x_train.shape[2]
    )
    mean = (
        (x_train * normalization_weights).sum(axis=(0, 2), keepdims=True)
        / normalization_denominator
    )
    variance = (
        ((x_train - mean) ** 2 * normalization_weights).sum(
            axis=(0, 2), keepdims=True
        )
        / normalization_denominator
    )
    std = np.sqrt(variance)
    std = np.maximum(std, 0.05)
    model = TemporalActionNet(
        mean,
        std,
        len(report_labels),
        use_motion_branch=args.architecture in ("motion", "enhanced", "position-aware"),
        use_endpoint_summary=args.architecture == "enhanced",
        use_position_summary=args.architecture == "position-aware",
    )
    initial_state_path = None
    if args.initial_state is not None:
        initial_state_path = (
            args.initial_state.resolve()
            if args.initial_state.is_absolute()
            else (root / args.initial_state).resolve()
        )
        loaded_state = torch.load(
            initial_state_path, map_location="cpu", weights_only=True
        )
        model_state = model.state_dict()
        compatible_state = {
            key: value
            for key, value in loaded_state.items()
            if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
        }
        model.load_state_dict(compatible_state, strict=False)
        if args.normalization == "training":
            with torch.no_grad():
                model.feature_mean.copy_(torch.from_numpy(mean).float())
                model.feature_std.copy_(torch.from_numpy(std).float())
        if args.reset_classifier:
            for module in model.classifier.modules():
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()
    if args.freeze_backbone:
        for parameter in model.temporal.parameters():
            parameter.requires_grad = False
        if model.motion_temporal is not None:
            for parameter in model.motion_temporal.parameters():
                parameter.requires_grad = False
    model.to(device)

    if args.sampling_balance == "source-class":
        source_class_counts = Counter(
            (str(source_id), int(label))
            for source_id, label in zip(train_source_ids, y_train)
        )
        source_weights = {
            str(source_id): float(train_sampling_multipliers[index])
            for index, source_id in enumerate(train_source_ids)
        }
        class_source_weight_sums = {
            label_index: sum(
                source_weights[source_id]
                for source_id, current_label in source_class_counts
                if current_label == label_index
            )
            for label_index in range(len(report_labels))
        }
        sample_weights = np.asarray(
            [
                (
                    source_weights[str(source_id)]
                    / source_class_counts[(str(source_id), int(label))]
                    / class_source_weight_sums[int(label)]
                )
                * (
                    args.hard_class_factor
                    if int(label) in (0, 4)
                    else 1.0
                )
                for source_id, label in zip(train_source_ids, y_train)
            ],
            dtype=np.float64,
        )
    else:
        source_class_counts = Counter()
        sample_weights = np.asarray(
            [
                (train_sampling_multipliers.sum() / weighted_train_counts[int(label)])
                * train_sampling_multipliers[index]
                * (
                    args.hard_class_factor
                    if int(label) in (0, 4)
                    else 1.0
                )
                for index, label in enumerate(y_train)
            ],
            dtype=np.float64,
        )
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True
    )
    train_loader = DataLoader(
        ActionWindowDataset(x_train, y_train, augment=False),
        batch_size=args.batch_size,
        sampler=sampler,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        ActionWindowDataset(x_validation, y_validation, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            [class_loss_weights[label] for label in report_labels],
            dtype=torch.float32,
            device=device,
        ),
        label_smoothing=args.label_smoothing,
    )
    initial_validation_loss, initial_confusion = evaluate(
        model, validation_loader, device, report_labels
    )
    initial_metrics = metrics_from_confusion(initial_confusion, report_labels)
    best_score = (
        -initial_validation_loss
        if args.selection_metric == "validation_loss"
        else initial_metrics["macro_recall"]
    )
    best_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    final_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    patience = args.epochs + 1 if args.use_final_epoch else 18
    stale_epochs = 0
    history = [
        {
            "epoch": 0,
            "train_loss": None,
            "ood_uniform_loss": None,
            "validation_loss": initial_validation_loss,
            "accuracy": initial_metrics["accuracy"],
            "macro_recall": initial_metrics["macro_recall"],
        }
    ]
    print(
        f"epoch=0 val={initial_validation_loss:.4f} "
        f"acc={initial_metrics['accuracy']:.4f} "
        f"macro_recall={initial_metrics['macro_recall']:.4f}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_ood_loss = 0.0
        item_count = 0
        ood_item_count = 0
        ood_iterator = iter(ood_loader) if ood_loader is not None else None
        for features, labels in train_loader:
            features = features.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            features = augment_training_batch(features)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            if ood_iterator is not None:
                try:
                    ood_features = next(ood_iterator)
                except StopIteration:
                    ood_iterator = iter(ood_loader)
                    ood_features = next(ood_iterator)
                ood_features = ood_features.to(
                    device, non_blocking=device.type == "cuda"
                )
                ood_logits = model(ood_features)
                ood_loss = -torch.log_softmax(ood_logits, dim=1).mean()
                ood_loss = ood_loss - math.log(len(report_labels))
                loss = loss + args.ood_loss_weight * ood_loss
                running_ood_loss += float(ood_loss.detach()) * len(ood_features)
                ood_item_count += len(ood_features)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * len(labels)
            item_count += len(labels)
        validation_loss, confusion = evaluate(
            model, validation_loader, device, report_labels
        )
        final_state = {
            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
        }
        metrics = metrics_from_confusion(confusion, report_labels)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, item_count),
                "ood_uniform_loss": (
                    running_ood_loss / max(1, ood_item_count)
                    if ood_iterator is not None
                    else None
                ),
                "validation_loss": validation_loss,
                "accuracy": metrics["accuracy"],
                "macro_recall": metrics["macro_recall"],
            }
        )
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch} train={history[-1]['train_loss']:.4f} "
                f"val={validation_loss:.4f} acc={metrics['accuracy']:.4f} "
                f"macro_recall={metrics['macro_recall']:.4f}"
            )
        selection_score = (
            -validation_loss
            if args.selection_metric == "validation_loss"
            else metrics["macro_recall"]
        )
        if selection_score > best_score + 1e-4:
            best_score = selection_score
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"early stopping at epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a model state")
    if args.use_final_epoch:
        best_state = final_state
    model.load_state_dict(best_state)
    validation_loss, confusion = evaluate(
        model, validation_loader, device, report_labels
    )
    metrics = metrics_from_confusion(confusion, report_labels)
    ood_metrics = (
        evaluate_ood(model, ood_eval_loader, device)
        if ood_eval_loader is not None
        else None
    )

    output_dir = root / "output" / "action-model" / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    model.cpu()
    torch.save(model.state_dict(), output_dir / "action-baseline.pt")
    if args.onnx_output is None:
        onnx_path = output_dir / "candidate.onnx"
    elif args.onnx_output.is_absolute():
        onnx_path = args.onnx_output
    else:
        onnx_path = root / args.onnx_output
    onnx_path = onnx_path.resolve()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, FEATURE_SIZE, args.sequence_length, dtype=torch.float32)
    model.eval()
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    verification_session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    verification_output = verification_session.run(
        None, {verification_session.get_inputs()[0].name: dummy.numpy()}
    )[0]
    if verification_output.shape != (1, len(report_labels)):
        raise RuntimeError(f"Unexpected ONNX output shape {verification_output.shape}")

    model_name = args.model_name or f"{args.experiment_id}-action-v1"
    if args.config_output is None:
        config_path = output_dir / "action-config.json"
    elif args.config_output.is_absolute():
        config_path = args.config_output
    else:
        config_path = root / args.config_output
    config_path = config_path.resolve()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    action_config = {
        "version": 1,
        "model": onnx_path.name,
        "status": "experiment-specialized-candidate",
        "scope": f"experiment:{args.experiment_id}",
        "experimentId": args.experiment_id,
        "experimentName": args.experiment_name,
        "labelMode": "experiment-key-step-slots",
        "featureSchema": args.feature_schema,
        "labels": report_labels,
        "input": {
            "name": "input",
            "sequenceLength": args.sequence_length,
            "featureSize": FEATURE_SIZE,
            "layout": "BCT",
        },
        "output": {
            "name": "output",
            "activation": "softmax",
        },
        "minimumConfidence": args.minimum_confidence,
        "trainingRun": args.run_name,
        "uncertainLabel": "不确定",
    }
    config_path.write_text(
        json.dumps(action_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "model": model_name,
        "status": (
            "experiment-specialized-candidate"
            if args.no_built_in_datasets
            else "proof-of-concept"
        ),
        "experiment": {
            "id": args.experiment_id,
            "name": args.experiment_name,
            "specialized": args.no_built_in_datasets,
        },
        "feature_schema": args.feature_schema,
        "label_mode": args.label_mode,
        "sequence_length": args.sequence_length,
        "feature_size": FEATURE_SIZE,
        "seed": args.seed,
        "device": str(device),
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "learning_rate": args.learning_rate,
        "initial_state": str(initial_state_path) if initial_state_path else None,
        "normalization": args.normalization,
        "sampling_balance": args.sampling_balance,
        "hard_class_factor": args.hard_class_factor,
        "class_loss_weights": class_loss_weights,
        "label_smoothing": args.label_smoothing,
        "ood_loss_weight": args.ood_loss_weight,
        "extra_dataset_weight": args.extra_dataset_weight,
        "dataset_weight_overrides": dataset_weight_overrides,
        "ood_dataset": str(ood_dataset_dir) if ood_windows is not None else None,
        "ood_training_windows": int(len(ood_windows)) if ood_windows is not None else 0,
        "ood_training_metrics": ood_metrics,
        "architecture": args.architecture,
        "freeze_backbone": args.freeze_backbone,
        "reset_classifier": args.reset_classifier,
        "selection_metric": args.selection_metric,
        "use_final_epoch": args.use_final_epoch,
        "validation_datasets": args.validation_dataset,
        "benchmark": {
            "id": manifest.benchmark_id,
            "sha256": manifest.sha256,
            "independent_source_ids": sorted(independent_sources),
            "acknowledged_seen_source_overlap": acknowledged_source_overlap,
        },
        "labels": report_labels,
        "datasets": [spec.dataset_id for spec in specs],
        "train_windows": int(len(y_train)),
        "validation_windows": int(len(y_validation)),
        "train_class_counts": {
            report_labels[index]: int(train_counts.get(index, 0))
            for index in range(len(report_labels))
        },
        "train_source_class_counts": {
            f"{source_id}::{report_labels[label_index]}": int(count)
            for (source_id, label_index), count in sorted(source_class_counts.items())
        },
        "validation_class_counts": {
            report_labels[index]: int(validation_counts.get(index, 0))
            for index in range(len(report_labels))
        },
        "validation_loss": validation_loss,
        "validation_metrics": metrics,
        "segment_stats": segment_stats,
        "action_config": str(config_path),
        "minimum_confidence": args.minimum_confidence,
        "history": history,
        "limitations": [
            (
                f"This model is specialized for {args.experiment_name} and uses "
                f"{len(specs)} reviewed clips for supervised training."
            ),
            (
                "Non-action exposure is disabled for this experiment-specific run."
                if args.ood_loss_weight <= 0
                else "Non-action exposure comes from the configured teaching clip."
            ),
            (
                "Validation uses whole held-out sources when --validation-dataset "
                "is provided; otherwise it uses held-out time blocks."
            ),
            "Metrics are engineering validation results, not a guarantee of classroom accuracy.",
        ],
        "onnx": {
            "path": str(onnx_path),
            "input_shape": [1, FEATURE_SIZE, args.sequence_length],
            "output_shape": list(verification_output.shape),
            "size_bytes": onnx_path.stat().st_size,
        },
    }
    (output_dir / "training-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"onnx": str(onnx_path), "metrics": metrics}, ensure_ascii=False))


if __name__ == "__main__":
    main()
