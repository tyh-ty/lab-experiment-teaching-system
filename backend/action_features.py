"""Runtime feature transforms copied from the trained model's feature contract.

Keep parity with ml/train_pendulum_action_model.py; do not import training code
at runtime because it loads PyTorch and dataset/training dependencies.
"""
from __future__ import annotations
import math
import numpy as np

FEATURE_SCHEMA_V1 = "pendulum-pose-hand-object-v1"
FEATURE_SCHEMA_V2 = "pendulum-person-pose-hand-object-v2"
FEATURE_SCHEMA_V3 = "pendulum-person-pose-hand-hybrid-v3"
ACTION_OBJECT_LABELS = ["pendulum stand", "pendulum bob", "meter stick", "vernier caliper", "stopwatch"]

def clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))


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
