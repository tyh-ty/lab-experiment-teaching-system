from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageOps


CLASS_NAMES = (
    "pendulum stand",
    "pendulum bob",
    "meter ruler",
    "vernier caliper",
    "stopwatch",
)

FPS_BY_SOURCE = {
    "BV14hNhzcEFi": 5.0,
    "BV1Zo4y1d7qV": 5.0,
    "BV1RbLxzpEBr": 5.0,
}

MAIN_SOURCE = "BV14hNhzcEFi"
VERTICAL_SOURCE = "BV1Zo4y1d7qV"
TEACHER_SOURCE = "BV1RbLxzpEBr"

# Audited clean-shot ranges.  These are a hard gate, not merely a hint.
MAIN_CLEAN_RANGES = (
    (0, 70, "ruler_and_bob_closeup"),
    (78, 94, "short_clean_ruler_tail"),
    (138, 213, "caliper_and_bob_closeup"),
    (310, 406, "setup_and_stopwatch"),
    (612, 664, "late_clean_apparatus"),
)

MAIN_REJECTED_RANGES = (
    (71, 77, "red_overlay"),
    (95, 137, "transition_or_overlay"),
    (214, 309, "title_or_composite_pollution"),
    (407, 611, "overlay_transition_or_repeated_closeup"),
)

TARGET_FRAME_COUNTS = {
    MAIN_SOURCE: 97,
    VERTICAL_SOURCE: 46,
    TEACHER_SOURCE: 12,
}

DIRECT_THRESHOLDS = {
    "pendulum stand": 0.14,
    "pendulum bob": 0.04,
    "meter ruler": 0.05,
    "vernier caliper": 0.014,
    "stopwatch": 0.10,
}

SUPPORTED_THRESHOLDS = {
    "pendulum stand": 0.08,
    "pendulum bob": 0.025,
    "meter ruler": 0.03,
    "vernier caliper": 0.010,
    "stopwatch": 0.015,
}

TEMPORAL_MAX_FRAME_GAP = {
    "pendulum stand": 15,
    "pendulum bob": 20,
    "meter ruler": 15,
    "vernier caliper": 20,
    "stopwatch": 15,
}

TEMPORAL_MIN_IOU = {
    "pendulum stand": 0.45,
    "pendulum bob": 0.35,
    "meter ruler": 0.45,
    "vernier caliper": 0.32,
    "stopwatch": 0.35,
}


@dataclass(frozen=True)
class Frame:
    image: Path
    source: str
    frame_index: int
    width: int
    height: int

    @property
    def sample_id(self) -> str:
        return f"{self.source}__{self.image.stem}"

    @property
    def time_s(self) -> float:
        return self.frame_index / FPS_BY_SOURCE[self.source]


@dataclass(frozen=True)
class Detection:
    detection_id: str
    frame: Frame
    class_id: int
    class_name: str
    prompt: str
    confidence: float
    xyxy: tuple[float, float, float, float]
    area_fraction: float
    aspect_ratio: float
    center_x: float
    center_y: float
    prediction_model: str = ""


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Create conservative, auditable YOLO pseudo-label candidates from "
            "the 320-frame YOLO-World/YOLOE seed runs. Outputs are NOT human truth."
        )
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="*",
        default=None,
        help=(
            "Prediction JSON files. By default world_full_seed and, when present, "
            "yoloe_full_seed are merged."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "ml" / "manual_labels_auto_candidate",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--disable-propagation",
        action="store_true",
        help="Keep only model detections; disable fixed-scene and interpolation propagation.",
    )
    return parser.parse_args()


def normalize_prompt(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def canonical_class(prompt: str) -> str | None:
    value = normalize_prompt(prompt)
    if "caliper" in value:
        return "vernier caliper"
    if "stopwatch" in value or value in {"stop watch", "timer clock"}:
        return "stopwatch"
    if any(term in value for term in ("ruler", "meter stick", "metre stick", "measuring stick")):
        return "meter ruler"
    if any(
        term in value
        for term in (
            "pendulum bob",
            "pendulum weight",
            "metal ball",
            "metal sphere",
            "silver sphere",
        )
    ):
        return "pendulum bob"
    if any(term in value for term in ("pendulum stand", "pendulum apparatus", "laboratory stand", "retort stand")):
        return "pendulum stand"
    return None


def extract_source(path: Path) -> str:
    for part in path.parts:
        if part in FPS_BY_SOURCE:
            return part
    raise ValueError(f"cannot identify video source from {path}")


def extract_frame_index(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"cannot identify frame index from {path}")
    return int(match.group(1))


def resolve_image(raw: str, project_root: Path) -> Path:
    path = Path(raw.replace("\\", os.sep).replace("/", os.sep))
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def clip_box(
    box: Sequence[float], width: int, height: int
) -> tuple[float, float, float, float] | None:
    if len(box) != 4:
        return None
    x1 = max(0.0, min(float(width), float(box[0])))
    y1 = max(0.0, min(float(height), float(box[1])))
    x2 = max(0.0, min(float(width), float(box[2])))
    y2 = max(0.0, min(float(height), float(box[3])))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return x1, y1, x2, y2


def default_prediction_paths(project_root: Path) -> list[Path]:
    paths = (
        project_root / "ml" / "output" / "world_full_seed" / "predictions.json",
        project_root / "ml" / "output" / "yoloe_full_seed" / "predictions.json",
    )
    return [path for path in paths if path.is_file()]


def load_predictions(paths: Sequence[Path]) -> tuple[list[Frame], list[Detection], list[dict[str, Any]]]:
    project_root = Path(__file__).resolve().parent.parent
    frames_by_path: dict[Path, Frame] = {}
    detections: list[Detection] = []
    unmapped: list[dict[str, Any]] = []
    for raw_prediction_path in paths:
        prediction_path = raw_prediction_path.resolve()
        model_tag = prediction_path.parent.name
        payload = json.loads(prediction_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"prediction JSON must contain a list: {prediction_path}")
        for image_number, entry in enumerate(payload):
            image_path = resolve_image(str(entry["image"]), project_root)
            frame = frames_by_path.get(image_path)
            if frame is None:
                source = extract_source(image_path)
                with Image.open(image_path) as image:
                    width, height = image.size
                frame = Frame(
                    image=image_path,
                    source=source,
                    frame_index=extract_frame_index(image_path),
                    width=width,
                    height=height,
                )
                frames_by_path[image_path] = frame
            width, height = frame.width, frame.height
            for detection_number, raw in enumerate(entry.get("detections", [])):
                prompt = str(raw.get("label", ""))
                class_name = canonical_class(prompt)
                if class_name is None:
                    unmapped.append(
                        {
                            "sample_id": frame.sample_id,
                            "prediction_model": model_tag,
                            "prompt": prompt,
                            "confidence": raw.get("confidence"),
                            "reason": "unmapped_prompt",
                        }
                    )
                    continue
                box = clip_box(raw.get("xyxy", []), width, height)
                if box is None:
                    unmapped.append(
                        {
                            "sample_id": frame.sample_id,
                            "prediction_model": model_tag,
                            "prompt": prompt,
                            "confidence": raw.get("confidence"),
                            "reason": "invalid_box",
                        }
                    )
                    continue
                x1, y1, x2, y2 = box
                box_width = x2 - x1
                box_height = y2 - y1
                detections.append(
                    Detection(
                        detection_id=(
                            f"{model_tag}_p{image_number:04d}_d{detection_number:03d}"
                        ),
                        frame=frame,
                        class_id=CLASS_NAMES.index(class_name),
                        class_name=class_name,
                        prompt=prompt,
                        confidence=float(raw.get("confidence", 0.0)),
                        xyxy=box,
                        area_fraction=(box_width * box_height) / (width * height),
                        aspect_ratio=box_width / box_height,
                        center_x=((x1 + x2) / 2.0) / width,
                        center_y=((y1 + y2) / 2.0) / height,
                        prediction_model=model_tag,
                    )
                )
    return list(frames_by_path.values()), detections, unmapped


def iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def class_aware_nms(detections: Iterable[Detection], threshold: float = 0.50) -> list[Detection]:
    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if any(
            previous.frame.sample_id == detection.frame.sample_id
            and previous.class_id == detection.class_id
            and iou(previous.xyxy, detection.xyxy) > threshold
            for previous in kept
        ):
            continue
        kept.append(detection)
    return kept


def clean_range(frame_index: int) -> tuple[bool, str]:
    for start, end, name in MAIN_CLEAN_RANGES:
        if start <= frame_index <= end:
            return True, name
    for start, end, name in MAIN_REJECTED_RANGES:
        if start <= frame_index <= end:
            return False, name
    return False, "outside_audited_clean_ranges"


def evenly_spaced(items: Sequence[Frame], count: int) -> list[Frame]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    indices = {round(position * (len(items) - 1) / (count - 1)) for position in range(count)}
    if len(indices) < count:
        indices.update(index for index in range(len(items)) if index not in indices)
    return [items[index] for index in sorted(indices)[:count]]


def select_review_pool(frames: Sequence[Frame]) -> tuple[list[Frame], dict[str, str]]:
    selected: list[Frame] = []
    exclusions: dict[str, str] = {}
    by_source: dict[str, list[Frame]] = defaultdict(list)
    for frame in frames:
        by_source[frame.source].append(frame)

    main_clean: list[Frame] = []
    for frame in sorted(by_source[MAIN_SOURCE], key=lambda item: item.frame_index):
        is_clean, reason = clean_range(frame.frame_index)
        if is_clean:
            main_clean.append(frame)
        else:
            exclusions[frame.sample_id] = reason
    selected.extend(evenly_spaced(main_clean, TARGET_FRAME_COUNTS[MAIN_SOURCE]))
    selected.extend(
        evenly_spaced(
            sorted(by_source[VERTICAL_SOURCE], key=lambda item: item.frame_index),
            TARGET_FRAME_COUNTS[VERTICAL_SOURCE],
        )
    )
    selected.extend(
        evenly_spaced(
            sorted(by_source[TEACHER_SOURCE], key=lambda item: item.frame_index),
            TARGET_FRAME_COUNTS[TEACHER_SOURCE],
        )
    )
    selected_ids = {frame.sample_id for frame in selected}
    for frame in frames:
        if frame.sample_id not in selected_ids and frame.sample_id not in exclusions:
            exclusions[frame.sample_id] = "temporal_deduplication"
    return sorted(selected, key=lambda item: (item.source, item.frame_index)), exclusions


def allowed_segment(detection: Detection) -> tuple[bool, str]:
    frame_index = detection.frame.frame_index
    class_name = detection.class_name
    source = detection.frame.source

    if source == MAIN_SOURCE:
        is_clean, clean_name = clean_range(frame_index)
        if not is_clean:
            return False, f"main_polluted_range:{clean_name}"
        allowed: dict[str, tuple[tuple[int, int], ...]] = {
            "meter ruler": ((0, 70), (78, 94)),
            "vernier caliper": ((138, 213),),
            # In 310-406 YOLOE repeatedly calls the round stopwatch a metal ball;
            # bob candidates are therefore disabled for that shot.
            "pendulum bob": ((0, 70), (78, 94), (138, 213), (612, 664)),
            "pendulum stand": ((0, 70), (310, 406), (612, 664)),
            "stopwatch": ((310, 406), (612, 664)),
        }
        if any(start <= frame_index <= end for start, end in allowed[class_name]):
            return True, clean_name
        return False, "class_not_expected_in_clean_segment"

    if source == VERTICAL_SOURCE:
        # The video is usable for later human review, but YOLO-World produced a
        # dense set of obvious apparatus/stand false positives.  Only narrow
        # ruler candidates in the ruler period may pass automatic candidacy.
        if class_name == "meter ruler" and 0 <= frame_index <= 64:
            return True, "vertical_ruler_period"
        return False, "vertical_source_requires_human_review"

    if source == TEACHER_SOURCE:
        if class_name == "pendulum stand":
            return True, "teacher_fixed_apparatus"
        return False, "teacher_source_only_fixed_stand_is_enabled"
    return False, "unknown_source"


def prompt_allowed(detection: Detection) -> tuple[bool, str]:
    prompt = normalize_prompt(detection.prompt)
    if detection.class_name == "pendulum stand":
        if "laboratory stand" in prompt:
            return False, "laboratory_stand_prompt_confuses_podium_or_person"
        return True, "pendulum_specific_stand_prompt"
    if detection.class_name == "pendulum bob":
        if any(term in prompt for term in ("metal ball", "metal sphere", "silver sphere")):
            return True, "sphere_or_ball_specific_prompt"
        if any(term in prompt for term in ("pendulum bob", "pendulum weight")) and 0.70 <= detection.aspect_ratio <= 1.35:
            return True, "pendulum_bob_prompt_with_square_geometry"
        return False, "bob_prompt_without_spherical_geometry"
    return True, "tool_specific_prompt"


def geometry_allowed(detection: Detection) -> tuple[bool, list[str]]:
    area = detection.area_fraction
    aspect = detection.aspect_ratio
    width_fraction = (detection.xyxy[2] - detection.xyxy[0]) / detection.frame.width
    height_fraction = (detection.xyxy[3] - detection.xyxy[1]) / detection.frame.height
    reasons: list[str] = []

    if detection.class_name == "pendulum stand":
        if not 0.015 <= area <= 0.45:
            reasons.append("stand_area_out_of_range")
        if not 0.08 <= aspect <= 1.20:
            reasons.append("stand_aspect_out_of_range")
        if height_fraction < 0.20:
            reasons.append("stand_too_short")
    elif detection.class_name == "pendulum bob":
        maximum_area = 0.30 if detection.frame.frame_index <= 213 else 0.08
        if not 0.0025 <= area <= maximum_area:
            reasons.append("bob_area_out_of_range")
        if not 0.70 <= aspect <= 1.35:
            reasons.append("bob_not_near_square")
    elif detection.class_name == "meter ruler":
        if not 0.004 <= area <= 0.12:
            reasons.append("ruler_area_out_of_range")
        if not 0.035 <= aspect <= 0.35:
            reasons.append("ruler_not_vertical_slender")
        if height_fraction < 0.16:
            reasons.append("ruler_too_short")
    elif detection.class_name == "vernier caliper":
        if not 0.08 <= area <= 0.40:
            reasons.append("caliper_area_out_of_range")
        if not 1.0 <= aspect <= 4.0:
            reasons.append("caliper_aspect_out_of_range")
        if width_fraction < 0.30:
            reasons.append("caliper_too_narrow")
    elif detection.class_name == "stopwatch":
        if not 0.003 <= area <= 0.65:
            reasons.append("stopwatch_area_out_of_range")
        if not 0.55 <= aspect <= 1.50:
            reasons.append("stopwatch_not_near_round")

    if detection.frame.source == VERTICAL_SOURCE:
        x1 = detection.xyxy[0] / detection.frame.width
        x2 = detection.xyxy[2] / detection.frame.width
        y2 = detection.xyxy[3] / detection.frame.height
        if x1 < 0.06 or x2 > 0.94:
            reasons.append("vertical_blurred_side_intersection")
        if y2 > 0.82:
            reasons.append("vertical_bottom_subtitle_intersection")

    return not reasons, reasons


def temporally_consistent(left: Detection, right: Detection) -> bool:
    if left.frame.source != right.frame.source or left.class_id != right.class_id:
        return False
    if abs(left.frame.frame_index - right.frame.frame_index) > TEMPORAL_MAX_FRAME_GAP[left.class_name]:
        return False
    overlap = iou(left.xyxy, right.xyxy)
    if overlap >= TEMPORAL_MIN_IOU[left.class_name]:
        return True
    center_distance = math.hypot(left.center_x - right.center_x, left.center_y - right.center_y)
    area_ratio = max(left.area_fraction, right.area_fraction) / max(
        min(left.area_fraction, right.area_fraction), 1e-9
    )
    return center_distance <= 0.055 and area_ratio <= 1.8


def direct_and_supported_candidates(
    pool_ids: set[str], detections: Sequence[Detection]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Detection]]:
    rejections: list[dict[str, Any]] = []
    eligible: list[Detection] = []
    eligibility_rules: dict[str, list[str]] = {}

    for detection in class_aware_nms(detections):
        reasons: list[str] = []
        rules: list[str] = []
        if detection.frame.sample_id not in pool_ids:
            reasons.append("frame_not_in_deduplicated_review_pool")
        allowed, segment = allowed_segment(detection)
        if allowed:
            rules.append(f"allowed_segment:{segment}")
        else:
            reasons.append(segment)
        prompt_ok, prompt_rule = prompt_allowed(detection)
        if prompt_ok:
            rules.append(prompt_rule)
        else:
            reasons.append(prompt_rule)
        geometry_ok, geometry_reasons = geometry_allowed(detection)
        if geometry_ok:
            rules.append("class_geometry_pass")
        else:
            reasons.extend(geometry_reasons)

        if reasons:
            rejections.append(rejection_row(detection, reasons))
            continue
        eligible.append(detection)
        eligibility_rules[detection.detection_id] = rules

    by_source_class: dict[tuple[str, str], list[Detection]] = defaultdict(list)
    for detection in eligible:
        by_source_class[(detection.frame.source, detection.class_name)].append(detection)

    accepted: list[dict[str, Any]] = []
    accepted_detections: list[Detection] = []
    for detection in eligible:
        neighbors = [
            other
            for other in by_source_class[(detection.frame.source, detection.class_name)]
            if other.detection_id != detection.detection_id
            and temporally_consistent(detection, other)
        ]
        cross_prompt_corroborators: list[Detection] = []
        if (
            detection.class_name == "stopwatch"
            and detection.frame.source == MAIN_SOURCE
            and 310 <= detection.frame.frame_index <= 406
        ):
            cross_prompt_corroborators = [
                other
                for other in detections
                if other.frame.sample_id == detection.frame.sample_id
                and other.class_name == "pendulum bob"
                and any(
                    term in normalize_prompt(other.prompt)
                    for term in ("metal ball", "metal sphere", "silver sphere")
                )
                and iou(detection.xyxy, other.xyxy) >= 0.45
            ]
        direct = detection.confidence >= DIRECT_THRESHOLDS[detection.class_name]
        supported = (
            detection.confidence >= SUPPORTED_THRESHOLDS[detection.class_name]
            and bool(neighbors or cross_prompt_corroborators)
        )
        # Caliper scores are only 0.01-0.02.  It is admitted only when time,
        # geometry and a neighboring box all agree; confidence alone is never enough.
        if detection.class_name == "vernier caliper":
            direct = False
        if direct or supported:
            method = "model_direct_high_confidence" if direct else "model_temporal_supported"
            rules = list(eligibility_rules[detection.detection_id])
            rules.append(
                f"confidence_{'direct' if direct else 'supported'}_threshold_pass"
            )
            if neighbors:
                rules.append(f"temporal_neighbors:{len(neighbors)}")
            if cross_prompt_corroborators:
                rules.append(
                    "cross_prompt_round_object_corroborators:"
                    f"{len(cross_prompt_corroborators)}"
                )
            accepted.append(
                candidate_row(
                    detection,
                    method=method,
                    rules=rules,
                    source_detection_ids=[detection.detection_id]
                    + [neighbor.detection_id for neighbor in neighbors]
                    + [item.detection_id for item in cross_prompt_corroborators],
                    warnings=candidate_warnings(detection),
                )
            )
            accepted_detections.append(detection)
        else:
            rejections.append(
                rejection_row(
                    detection,
                    [
                        "confidence_below_direct_threshold",
                        "no_qualifying_temporal_support"
                        if not neighbors
                        else "confidence_below_supported_threshold",
                    ],
                )
            )

    # One physical instance per class is expected in these experiment frames.
    best_by_frame_class: dict[tuple[str, str], tuple[dict[str, Any], Detection]] = {}
    for row, detection in zip(accepted, accepted_detections, strict=True):
        key = (detection.frame.sample_id, detection.class_name)
        existing = best_by_frame_class.get(key)
        if existing is None or detection.confidence > existing[1].confidence:
            if existing is not None:
                rejections.append(
                    rejection_row(existing[1], ["lower_confidence_duplicate_in_frame"])
                )
            best_by_frame_class[key] = (row, detection)
        else:
            rejections.append(rejection_row(detection, ["lower_confidence_duplicate_in_frame"]))
    rows = [value[0] for value in best_by_frame_class.values()]
    kept_detections = [value[1] for value in best_by_frame_class.values()]
    return rows, rejections, kept_detections


def candidate_warnings(detection: Detection) -> list[str]:
    warnings = ["AUTO_CANDIDATE_NOT_HUMAN_VERIFIED"]
    if detection.frame.source == VERTICAL_SOURCE:
        warnings.extend(["vertical_blurred_side_bands", "vertical_bottom_subtitles"])
    if detection.frame.source == TEACHER_SOURCE:
        warnings.append("teacher_podium_can_occlude_lower_stand")
    if detection.class_name == "vernier caliper":
        warnings.append("very_low_open_vocabulary_confidence")
    return warnings


def candidate_row(
    detection: Detection,
    method: str,
    rules: Sequence[str],
    source_detection_ids: Sequence[str],
    warnings: Sequence[str],
    original_prompts: Sequence[str] | None = None,
    original_confidences: Sequence[float] | None = None,
    original_prediction_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    return {
        "sample_id": detection.frame.sample_id,
        "source": detection.frame.source,
        "frame_index": detection.frame.frame_index,
        "time_s": round(detection.frame.time_s, 3),
        "image": str(detection.frame.image),
        "class_id": detection.class_id,
        "class_name": detection.class_name,
        "xyxy": [round(value, 3) for value in detection.xyxy],
        "area_fraction": round(detection.area_fraction, 6),
        "aspect_ratio": round(detection.aspect_ratio, 6),
        "method": method,
        "prediction_model": detection.prediction_model,
        "original_prompt": detection.prompt,
        "original_confidence": round(detection.confidence, 6),
        "original_prompts": list(original_prompts or [detection.prompt]),
        "original_confidences": [
            round(value, 6) for value in (original_confidences or [detection.confidence])
        ],
        "original_prediction_models": list(
            original_prediction_models or [detection.prediction_model]
        ),
        "source_detection_ids": list(source_detection_ids),
        "rules": list(rules),
        "warnings": list(warnings),
    }


def rejection_row(detection: Detection, reasons: Sequence[str]) -> dict[str, Any]:
    return {
        "detection_id": detection.detection_id,
        "sample_id": detection.frame.sample_id,
        "source": detection.frame.source,
        "frame_index": detection.frame.frame_index,
        "class_name": detection.class_name,
        "prompt": detection.prompt,
        "prediction_model": detection.prediction_model,
        "confidence": round(detection.confidence, 6),
        "xyxy": [round(value, 3) for value in detection.xyxy],
        "area_fraction": round(detection.area_fraction, 6),
        "aspect_ratio": round(detection.aspect_ratio, 6),
        "reasons": list(reasons),
    }


def teacher_fixed_stand_propagation(
    pool_frames: Sequence[Frame], detections: Sequence[Detection]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    anchors = [
        detection
        for detection in detections
        if detection.frame.source == TEACHER_SOURCE
        and detection.class_name == "pendulum stand"
        and "laboratory stand" not in normalize_prompt(detection.prompt)
        and 0.050 <= detection.area_fraction <= 0.120
        and 0.25 <= detection.aspect_ratio <= 0.55
        and 0.48 <= detection.center_x <= 0.72
        and 0.25 <= detection.center_y <= 0.50
        and detection.confidence >= 0.012
    ]
    if not anchors:
        return [], {"enabled": True, "status": "no_anchor_cluster"}

    # Find the densest IoU cluster, then use its median box as the fixed-scene box.
    center = max(
        anchors,
        key=lambda candidate: sum(iou(candidate.xyxy, other.xyxy) >= 0.45 for other in anchors),
    )
    cluster = [candidate for candidate in anchors if iou(center.xyxy, candidate.xyxy) >= 0.45]
    if len(cluster) < 3:
        return [], {
            "enabled": True,
            "status": "insufficient_anchor_consensus",
            "anchor_count": len(cluster),
        }
    median_box = tuple(
        statistics.median(candidate.xyxy[index] for candidate in cluster)
        for index in range(4)
    )
    prompts = sorted({candidate.prompt for candidate in cluster})
    prediction_models = sorted({candidate.prediction_model for candidate in cluster})
    confidences = [candidate.confidence for candidate in cluster]
    anchor_ids = [candidate.detection_id for candidate in cluster]
    rows: list[dict[str, Any]] = []
    for frame in pool_frames:
        if frame.source != TEACHER_SOURCE:
            continue
        x1, y1, x2, y2 = median_box
        propagated = Detection(
            detection_id=f"teacher_fixed_{frame.frame_index:04d}",
            frame=frame,
            class_id=0,
            class_name="pendulum stand",
            prompt="<propagated from fixed-scene anchor cluster>",
            confidence=statistics.median(confidences),
            xyxy=median_box,
            area_fraction=((x2 - x1) * (y2 - y1)) / (frame.width * frame.height),
            aspect_ratio=(x2 - x1) / (y2 - y1),
            center_x=((x1 + x2) / 2.0) / frame.width,
            center_y=((y1 + y2) / 2.0) / frame.height,
            prediction_model="temporal_propagation",
        )
        rows.append(
            candidate_row(
                propagated,
                method="fixed_scene_temporal_propagation",
                rules=[
                    "teacher_source_fixed_camera",
                    f"anchor_cluster_count:{len(cluster)}",
                    "anchor_iou_cluster_min:0.45",
                    "median_anchor_box",
                    "deduplicated_teacher_review_pool_only",
                ],
                source_detection_ids=anchor_ids,
                warnings=[
                    "AUTO_CANDIDATE_NOT_HUMAN_VERIFIED",
                    "teacher_podium_can_occlude_lower_stand",
                    "fixed_box_may_include_occluder",
                ],
                original_prompts=prompts,
                original_confidences=confidences,
                original_prediction_models=prediction_models,
            )
        )
    report = {
        "enabled": True,
        "status": "propagated",
        "anchor_count": len(cluster),
        "anchor_detection_ids": anchor_ids,
        "anchor_prompts": prompts,
        "anchor_prediction_models": prediction_models,
        "anchor_confidence_min": min(confidences),
        "anchor_confidence_median": statistics.median(confidences),
        "anchor_confidence_max": max(confidences),
        "median_xyxy": [round(value, 3) for value in median_box],
        "propagated_frames": len(rows),
    }
    return rows, report


def interpolate_box(left: Sequence[float], right: Sequence[float], ratio: float) -> tuple[float, ...]:
    return tuple(a + (b - a) * ratio for a, b in zip(left, right, strict=True))


def main_temporal_interpolation(
    pool_frames: Sequence[Frame],
    accepted_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    frames_by_index = {
        frame.frame_index: frame for frame in pool_frames if frame.source == MAIN_SOURCE
    }
    rows_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    occupied = {(row["sample_id"], row["class_name"]) for row in accepted_rows}
    for row in accepted_rows:
        if row["source"] == MAIN_SOURCE and row["class_name"] in {"meter ruler", "stopwatch"}:
            rows_by_class[row["class_name"]].append(row)

    propagated: list[dict[str, Any]] = []
    for class_name, anchors in rows_by_class.items():
        anchors.sort(key=lambda row: row["frame_index"])
        for left, right in zip(anchors, anchors[1:]):
            frame_gap = right["frame_index"] - left["frame_index"]
            if frame_gap <= 0 or frame_gap > 15:
                continue
            left_clean, left_segment = clean_range(left["frame_index"])
            right_clean, right_segment = clean_range(right["frame_index"])
            if not left_clean or not right_clean or left_segment != right_segment:
                continue
            overlap = iou(left["xyxy"], right["xyxy"])
            if overlap < 0.55:
                continue
            for frame_index, frame in frames_by_index.items():
                if not left["frame_index"] < frame_index < right["frame_index"]:
                    continue
                key = (frame.sample_id, class_name)
                if key in occupied:
                    continue
                ratio = (frame_index - left["frame_index"]) / frame_gap
                box = interpolate_box(left["xyxy"], right["xyxy"], ratio)
                x1, y1, x2, y2 = box
                synthetic = Detection(
                    detection_id=f"interp_{class_name.replace(' ', '_')}_{frame_index:04d}",
                    frame=frame,
                    class_id=CLASS_NAMES.index(class_name),
                    class_name=class_name,
                    prompt="<interpolated between accepted temporal anchors>",
                    confidence=min(left["original_confidence"], right["original_confidence"]),
                    xyxy=(x1, y1, x2, y2),
                    area_fraction=((x2 - x1) * (y2 - y1)) / (frame.width * frame.height),
                    aspect_ratio=(x2 - x1) / (y2 - y1),
                    center_x=((x1 + x2) / 2.0) / frame.width,
                    center_y=((y1 + y2) / 2.0) / frame.height,
                    prediction_model="temporal_interpolation",
                )
                propagated.append(
                    candidate_row(
                        synthetic,
                        method="two_anchor_box_interpolation",
                        rules=[
                            f"same_clean_shot:{left_segment}",
                            f"anchor_gap_frames:{frame_gap}",
                            f"anchor_iou:{overlap:.4f}",
                            "linear_xyxy_interpolation",
                        ],
                        source_detection_ids=(
                            list(left["source_detection_ids"])
                            + list(right["source_detection_ids"])
                        ),
                        warnings=[
                            "AUTO_CANDIDATE_NOT_HUMAN_VERIFIED",
                            "interpolated_box_requires_visual_review",
                        ],
                        original_prompts=(
                            list(left["original_prompts"]) + list(right["original_prompts"])
                        ),
                        original_confidences=(
                            list(left["original_confidences"])
                            + list(right["original_confidences"])
                        ),
                        original_prediction_models=(
                            list(left["original_prediction_models"])
                            + list(right["original_prediction_models"])
                        ),
                    )
                )
                occupied.add(key)
    return propagated


def yolo_line(row: dict[str, Any], frame: Frame) -> str:
    x1, y1, x2, y2 = row["xyxy"]
    center_x = ((x1 + x2) / 2.0) / frame.width
    center_y = ((y1 + y2) / 2.0) / frame.height
    width = (x2 - x1) / frame.width
    height = (y2 - y1) / frame.height
    return f"{row['class_id']} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return round(ordered[index], 6)


def distribution(values: Sequence[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "min": round(min(values), 6) if values else None,
        "p25": percentile(values, 0.25),
        "p50": percentile(values, 0.50),
        "p75": percentile(values, 0.75),
        "p90": percentile(values, 0.90),
        "max": round(max(values), 6) if values else None,
    }


def raw_distribution(detections: Sequence[Detection]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[Detection]] = defaultdict(list)
    for detection in detections:
        groups[
            (
                detection.prediction_model,
                detection.frame.source,
                detection.class_name,
                detection.prompt,
            )
        ].append(detection)
    result: list[dict[str, Any]] = []
    for (prediction_model, source, class_name, prompt), group in sorted(groups.items()):
        result.append(
            {
                "prediction_model": prediction_model,
                "source": source,
                "class_name": class_name,
                "prompt": prompt,
                "confidence": distribution([item.confidence for item in group]),
                "area_fraction": distribution([item.area_fraction for item in group]),
                "aspect_ratio": distribution([item.aspect_ratio for item in group]),
            }
        )
    return result


def prepare_output(path: Path, overwrite: bool) -> None:
    path = path.resolve()
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"output exists: {path}; pass --overwrite to replace it")
        if path.parent == path or len(path.parts) < 3:
            raise ValueError(f"unsafe output path: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True)


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            for key, value in list(flat.items()):
                if isinstance(value, (list, dict)):
                    flat[key] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            writer.writerow({field: flat.get(field, "") for field in fields})


def write_candidate_previews(
    output_dir: Path,
    candidates: Sequence[dict[str, Any]],
    frame_by_id: dict[str, Frame],
) -> list[str]:
    colors = {
        "pendulum stand": "#2468ff",
        "pendulum bob": "#ff3b57",
        "meter ruler": "#bf25e8",
        "vernier caliper": "#ff9f1c",
        "stopwatch": "#00a88f",
    }
    by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_frame[row["sample_id"]].append(row)
    sample_ids = sorted(
        by_frame,
        key=lambda sample_id: (
            frame_by_id[sample_id].source,
            frame_by_id[sample_id].frame_index,
        ),
    )
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    columns, rows_per_sheet = 4, 4
    cell_width, cell_height = 320, 220
    image_width, image_height = 300, 170
    per_sheet = columns * rows_per_sheet
    for sheet_number, start in enumerate(range(0, len(sample_ids), per_sheet), start=1):
        sheet = Image.new(
            "RGB",
            (columns * cell_width, rows_per_sheet * cell_height),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        for offset, sample_id in enumerate(sample_ids[start : start + per_sheet]):
            frame = frame_by_id[sample_id]
            column = offset % columns
            row_index = offset // columns
            cell_x = column * cell_width
            cell_y = row_index * cell_height
            with Image.open(frame.image) as source_image:
                source_rgb = source_image.convert("RGB")
                thumbnail = ImageOps.contain(source_rgb, (image_width, image_height))
            paste_x = cell_x + (cell_width - thumbnail.width) // 2
            paste_y = cell_y + 5 + (image_height - thumbnail.height) // 2
            sheet.paste(thumbnail, (paste_x, paste_y))
            scale = min(image_width / frame.width, image_height / frame.height)
            for candidate in by_frame[sample_id]:
                x1, y1, x2, y2 = candidate["xyxy"]
                rectangle = (
                    paste_x + x1 * scale,
                    paste_y + y1 * scale,
                    paste_x + x2 * scale,
                    paste_y + y2 * scale,
                )
                color = colors[candidate["class_name"]]
                draw.rectangle(rectangle, outline=color, width=3)
                label = (
                    f"{candidate['class_name']} "
                    f"{candidate['original_confidence']:.2f}"
                )
                draw.text((rectangle[0] + 2, max(paste_y, rectangle[1] - 12)), label, fill=color)
            draw.text(
                (cell_x + 5, cell_y + image_height + 9),
                f"{sample_id} | {len(by_frame[sample_id])} boxes",
                fill="black",
            )
        preview_path = preview_dir / f"candidate_contact_{sheet_number:02d}.jpg"
        sheet.save(preview_path, quality=90)
        paths.append(str(preview_path))
    return paths


def build(args: argparse.Namespace) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parent.parent
    prediction_paths = (
        default_prediction_paths(project_root)
        if args.predictions is None
        else [path.resolve() for path in args.predictions]
    )
    if not prediction_paths:
        raise FileNotFoundError("no prediction JSON files were found")
    output_dir = args.output_dir.resolve()
    frames, detections, unmapped = load_predictions(prediction_paths)
    pool_frames, frame_exclusions = select_review_pool(frames)
    pool_ids = {frame.sample_id for frame in pool_frames}
    frame_by_id = {frame.sample_id: frame for frame in frames}

    direct_rows, rejections, kept_detections = direct_and_supported_candidates(
        pool_ids, detections
    )

    # Teacher rows come exclusively from the fixed-camera propagation policy,
    # so remove any model-direct teacher stand rows to avoid duplicate boxes.
    direct_rows = [row for row in direct_rows if row["source"] != TEACHER_SOURCE]
    propagation_report: dict[str, Any] = {"enabled": not args.disable_propagation}
    propagated_rows: list[dict[str, Any]] = []
    if not args.disable_propagation:
        teacher_rows, teacher_report = teacher_fixed_stand_propagation(pool_frames, detections)
        propagated_rows.extend(teacher_rows)
        interpolated = main_temporal_interpolation(pool_frames, direct_rows)
        propagated_rows.extend(interpolated)
        propagation_report = {
            "enabled": True,
            "teacher_fixed_stand": teacher_report,
            "main_interpolated_boxes": len(interpolated),
            "main_interpolation_classes": ["meter ruler", "stopwatch"],
        }

    candidates = direct_rows + propagated_rows
    # Final uniqueness guard: one candidate per sample/class.
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    method_priority = {
        "model_direct_high_confidence": 4,
        "model_temporal_supported": 3,
        "fixed_scene_temporal_propagation": 2,
        "two_anchor_box_interpolation": 1,
    }
    for row in candidates:
        key = (row["sample_id"], row["class_name"])
        previous = unique.get(key)
        if previous is None or method_priority[row["method"]] > method_priority[previous["method"]]:
            unique[key] = row
    candidates = sorted(
        unique.values(), key=lambda row: (row["source"], row["frame_index"], row["class_id"])
    )

    prepare_output(output_dir, args.overwrite)
    by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_frame[row["sample_id"]].append(row)
    for sample_id, rows in by_frame.items():
        frame = frame_by_id[sample_id]
        label_path = output_dir / frame.source / f"{frame.image.stem}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(
            "\n".join(yolo_line(row, frame) for row in rows) + "\n",
            encoding="utf-8",
        )
    preview_paths = write_candidate_previews(output_dir, candidates, frame_by_id)

    review_frames: list[dict[str, Any]] = []
    for frame in sorted(frames, key=lambda item: (item.source, item.frame_index)):
        candidate_count = len(by_frame.get(frame.sample_id, []))
        if frame.sample_id in frame_exclusions:
            status = "excluded"
            reason = frame_exclusions[frame.sample_id]
        elif candidate_count:
            status = "candidate_generated"
            reason = "candidate_requires_human_review"
        else:
            status = "review_no_candidate"
            reason = "no_conservative_candidate;not_a_negative_sample"
        warnings: list[str] = []
        if frame.source == VERTICAL_SOURCE:
            warnings = ["blurred_side_bands", "bottom_subtitles", "crop_not_applied_to_preserve_coordinates"]
        if frame.source == TEACHER_SOURCE:
            warnings = ["podium_occlusion_risk"]
        review_frames.append(
            {
                "sample_id": frame.sample_id,
                "source": frame.source,
                "frame_index": frame.frame_index,
                "image": str(frame.image),
                "status": status,
                "reason": reason,
                "candidate_box_count": candidate_count,
                "warnings": warnings,
            }
        )

    (output_dir / "audit.json").write_text(
        json.dumps(
            {
                "notice": "AUTO CANDIDATES ONLY - NOT HUMAN-VERIFIED GROUND TRUTH",
                "prediction_sources": [str(path) for path in prediction_paths],
                "candidates": candidates,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    audit_fields = (
        "sample_id",
        "source",
        "frame_index",
        "time_s",
        "image",
        "class_id",
        "class_name",
        "xyxy",
        "area_fraction",
        "aspect_ratio",
        "method",
        "prediction_model",
        "original_prompt",
        "original_confidence",
        "original_prompts",
        "original_confidences",
        "original_prediction_models",
        "source_detection_ids",
        "rules",
        "warnings",
    )
    write_csv(output_dir / "audit.csv", candidates, audit_fields)
    write_csv(
        output_dir / "rejections.csv",
        rejections + unmapped,
        (
            "detection_id",
            "sample_id",
            "source",
            "frame_index",
            "class_name",
            "prompt",
            "prediction_model",
            "confidence",
            "xyxy",
            "area_fraction",
            "aspect_ratio",
            "reasons",
            "reason",
        ),
    )
    write_csv(
        output_dir / "review_frames.csv",
        review_frames,
        (
            "sample_id",
            "source",
            "frame_index",
            "image",
            "status",
            "reason",
            "candidate_box_count",
            "warnings",
        ),
    )

    candidate_class_counts = Counter(row["class_name"] for row in candidates)
    candidate_source_counts = Counter(row["source"] for row in candidates)
    candidate_method_counts = Counter(row["method"] for row in candidates)
    candidate_frames_by_source: dict[str, set[str]] = defaultdict(set)
    for row in candidates:
        candidate_frames_by_source[row["source"]].add(row["sample_id"])
    pool_counts = Counter(frame.source for frame in pool_frames)
    raw_prompt_counts = Counter(detection.prompt for detection in detections)
    raw_class_counts = Counter(detection.class_name for detection in detections)
    stats = {
        "schema_version": 1,
        "notice": "AUTO CANDIDATES ONLY - NOT HUMAN-VERIFIED GROUND TRUTH",
        "prediction_sources": [str(path) for path in prediction_paths],
        "input_frames": len(frames),
        "input_mapped_detections": len(detections),
        "input_unmapped_or_invalid": len(unmapped),
        "raw_prompt_counts": dict(sorted(raw_prompt_counts.items())),
        "raw_class_counts": {name: raw_class_counts.get(name, 0) for name in CLASS_NAMES},
        "raw_confidence_and_geometry_distribution": raw_distribution(detections),
        "deduplicated_review_pool_frames": len(pool_frames),
        "review_pool_by_source": {
            source: pool_counts.get(source, 0) for source in FPS_BY_SOURCE
        },
        "target_review_pool_by_source": TARGET_FRAME_COUNTS,
        "review_pool_shortfall_by_source": {
            source: max(0, TARGET_FRAME_COUNTS[source] - pool_counts.get(source, 0))
            for source in FPS_BY_SOURCE
        },
        "candidate_boxes": len(candidates),
        "candidate_frames": len(by_frame),
        "candidate_boxes_by_class": {
            name: candidate_class_counts.get(name, 0) for name in CLASS_NAMES
        },
        "candidate_boxes_by_source": {
            source: candidate_source_counts.get(source, 0) for source in FPS_BY_SOURCE
        },
        "candidate_frames_by_source": {
            source: len(candidate_frames_by_source[source]) for source in FPS_BY_SOURCE
        },
        "candidate_boxes_by_method": dict(sorted(candidate_method_counts.items())),
        "candidate_preview_contact_sheets": preview_paths,
        "rejected_detection_records": len(rejections),
        "frame_exclusions": dict(sorted(Counter(frame_exclusions.values()).items())),
        "propagation": propagation_report,
        "vertical_source_policy": {
            "usable_for_human_review": True,
            "automatic_candidates": "only ruler-period boxes passing strict geometry/temporal rules",
            "known_risks": ["blurred side bands", "bottom subtitles"],
            "crop_applied": False,
            "crop_reason": "labels must remain aligned with original images consumed by the existing builder",
        },
        "teacher_source_policy": {
            "usable_for_human_review": True,
            "known_risk": "podium can occlude the lower stand",
            "automatic_policy": "fixed-scene anchor cluster propagated only to 12 deduplicated frames",
        },
        "risk_assessment": {
            "pendulum stand": "medium: strong temporal consistency, but people/podium can resemble stands",
            "pendulum bob": "medium: reflective sphere is usually strong; 310-406 is disabled because stopwatch was mislabeled as metal_ball",
            "meter ruler": "low_to_medium in the clean main close-up; high for the single vertical-video candidate",
            "vernier caliper": "medium_to_high: geometry and time agree, but open-vocabulary confidence remains low",
            "stopwatch": "medium: accepted using temporal and cross-prompt round-object agreement",
            "teacher_fixed_propagation": "medium: fixed camera is stable, but the podium can occlude the lower stand",
        },
        "estimated_human_review_yield": {
            "candidate_frames_presented": len(by_frame),
            "estimated_usable_range": [65, 78],
            "basis": "conservative rule output plus representative visual spot checks; not a measured ground-truth precision",
        },
        "safety": {
            "empty_label_files_written": False,
            "unmatched_frames_treated_as_negative": False,
            "candidate_labels_claimed_as_ground_truth": False,
        },
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "CANDIDATE_ONLY.txt").write_text(
        "AUTO-GENERATED PSEUDO-LABEL CANDIDATES ONLY.\n"
        "These files are not human-verified ground truth. Review audit.csv and the images "
        "before using them for training. Frames without candidate labels are NOT negatives.\n",
        encoding="utf-8",
    )
    return stats


def main() -> None:
    try:
        stats = build(parse_args())
    except (FileNotFoundError, FileExistsError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
