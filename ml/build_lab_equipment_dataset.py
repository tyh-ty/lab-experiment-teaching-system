from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image


CLASS_NAMES = (
    "pendulum stand",
    "pendulum bob",
    "meter ruler",
    "vernier caliper",
    "stopwatch",
)

DEFAULT_THRESHOLDS = {
    "pendulum stand": 0.30,
    "pendulum bob": 0.25,
    "meter ruler": 0.30,
    "vernier caliper": 0.30,
    "stopwatch": 0.35,
}


@dataclass(frozen=True)
class WindowSpec:
    start_s: float
    end_s: float
    quota: int
    purpose: str


@dataclass(frozen=True)
class SourceSpec:
    source: str
    frame_dir: str
    split: str
    fps: float
    quota: int
    windows: tuple[WindowSpec, ...]


# The split is intentionally source-level.  Adjacent frames from one video can
# never be present in both train and val.
SOURCE_SPECS = (
    SourceSpec(
        source="BV14hNhzcEFi",
        frame_dir="frames_5fps",
        split="train",
        fps=5.0,
        quota=180,
        windows=(
            WindowSpec(0.0, 29.0, 40, "ruler / pendulum-length measurement"),
            WindowSpec(29.0, 47.0, 40, "caliper / bob-diameter measurement"),
            WindowSpec(47.0, 65.0, 30, "apparatus setup"),
            WindowSpec(65.0, 133.0, 70, "stand, bob and stopwatch operation"),
        ),
    ),
    SourceSpec(
        source="BV1RbLxzpEBr",
        frame_dir="frames_5fps",
        split="train",
        fps=5.0,
        quota=60,
        windows=(WindowSpec(0.0, 20.0, 60, "independent stand / bob lecture view"),),
    ),
    SourceSpec(
        source="BV1Zo4y1d7qV",
        frame_dir="operation_frames_5fps",
        split="val",
        fps=5.0,
        quota=80,
        windows=(
            WindowSpec(0.0, 13.0, 38, "independent ruler view"),
            WindowSpec(13.0, 27.0, 42, "independent caliper / bob view"),
        ),
    ),
)


@dataclass(frozen=True)
class FrameRecord:
    source: str
    split: str
    fps: float
    frame_index: int
    path: Path

    @property
    def time_s(self) -> float:
        return self.frame_index / self.fps

    @property
    def sample_id(self) -> str:
        return f"{self.source}__{self.path.stem}"


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]
    prompt: str
    prediction_file: str


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Build a leakage-safe YOLO dataset and review queue from the "
            "simple-pendulum frames and open-vocabulary predictions."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=project_root / "datasets" / "simple-pendulum",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "ml" / "data" / "lab_equipment_yolo",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="*",
        default=None,
        help=(
            "Prediction JSON files. If omitted, world_probe_v2 and yoloe_probe "
            "are discovered under ml/output when present."
        ),
    )
    parser.add_argument(
        "--manual-labels-dir",
        type=Path,
        help=(
            "Optional reviewed YOLO labels. Accepted layouts are "
            "SOURCE/frame_NNNN.txt or SOURCE__frame_NNNN.txt. An explicitly "
            "empty file is treated as a human-confirmed negative."
        ),
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=320,
        help="Number of frames to sample before confidence/review filtering.",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.50,
        help="Class-aware NMS IoU threshold.",
    )
    parser.add_argument(
        "--min-confidence",
        action="append",
        default=[],
        metavar="CLASS=VALUE",
        help="Override a per-class auto-accept threshold; repeat as needed.",
    )
    parser.add_argument(
        "--copy-mode",
        choices=("copy", "hardlink"),
        default="copy",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory.",
    )
    return parser.parse_args()


def normalize_prompt(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def canonical_class(prompt: str) -> str | None:
    value = normalize_prompt(prompt)
    if not value:
        return None

    # Specific tools are checked before broad apparatus terms.
    if "caliper" in value:
        return "vernier caliper"
    if "stopwatch" in value or value in {
        "stop watch",
        "timer clock",
        "dial timer",
        "digital timer",
        "laboratory timer",
        "chronometer",
    }:
        return "stopwatch"
    if any(
        term in value
        for term in (
            "ruler",
            "meter stick",
            "metre stick",
            "measuring stick",
            "meter scale",
            "metre scale",
            "measuring scale",
        )
    ):
        return "meter ruler"
    if any(
        term in value
        for term in (
            "pendulum bob",
            "pendulum ball",
            "metal pendulum sphere",
            "metal ball",
            "metal sphere",
            "silver sphere",
            "steel ball",
            "spherical bob",
        )
    ):
        return "pendulum bob"
    if any(
        term in value
        for term in (
            "pendulum stand",
            "support stand",
            "retort stand",
            "ring stand",
            "laboratory stand",
            "lab stand",
            "clamp stand",
            "experimental stand",
            "pendulum apparatus",
        )
    ):
        return "pendulum stand"
    return None


def parse_thresholds(overrides: Sequence[str]) -> dict[str, float]:
    result = dict(DEFAULT_THRESHOLDS)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"invalid threshold {item!r}; expected CLASS=VALUE")
        raw_name, raw_value = item.rsplit("=", 1)
        name = canonical_class(raw_name) or normalize_prompt(raw_name)
        if name not in result:
            raise ValueError(f"unknown class in threshold override: {raw_name!r}")
        value = float(raw_value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"threshold must be in [0, 1]: {item!r}")
        result[name] = value
    return result


def frame_index(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"cannot extract a frame index from {path.name}")
    return int(match.group(1))


def discover_frames(dataset_root: Path) -> dict[str, list[FrameRecord]]:
    result: dict[str, list[FrameRecord]] = {}
    for spec in SOURCE_SPECS:
        directory = dataset_root / spec.source / spec.frame_dir
        files = sorted(directory.glob("*.jpg"), key=frame_index)
        if not files:
            raise FileNotFoundError(f"no JPG frames found in {directory}")
        result[spec.source] = [
            FrameRecord(
                source=spec.source,
                split=spec.split,
                fps=spec.fps,
                frame_index=frame_index(path),
                path=path.resolve(),
            )
            for path in files
        ]
    return result


def proportional_quotas(base: Sequence[int], target: int) -> list[int]:
    if target < 0:
        raise ValueError("target size cannot be negative")
    total = sum(base)
    if total <= 0:
        return [0 for _ in base]
    raw = [target * value / total for value in base]
    quotas = [math.floor(value) for value in raw]
    remainder = target - sum(quotas)
    order = sorted(range(len(base)), key=lambda i: (raw[i] - quotas[i], base[i]), reverse=True)
    for index in order[:remainder]:
        quotas[index] += 1
    return quotas


def evenly_spaced(items: Sequence[FrameRecord], count: int) -> list[FrameRecord]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    selected_indices = {
        round(position * (len(items) - 1) / (count - 1)) for position in range(count)
    }
    # Rounding can theoretically collide; fill any missing slots in order.
    if len(selected_indices) < count:
        selected_indices.update(
            index for index in range(len(items)) if index not in selected_indices
        )
    return [items[index] for index in sorted(selected_indices)[:count]]


def resolve_image_path(raw_path: str, project_root: Path) -> Path:
    normalized = raw_path.replace("\\", os.sep).replace("/", os.sep)
    path = Path(normalized)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def default_prediction_files(project_root: Path) -> list[Path]:
    candidates = (
        project_root / "ml" / "output" / "world_probe_v2" / "predictions.json",
        project_root / "ml" / "output" / "yoloe_probe" / "predictions.json",
    )
    return [path for path in candidates if path.is_file()]


def load_raw_prediction_entries(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        for key in ("predictions", "images", "results"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise ValueError(f"prediction file must contain a list: {path}")
    return [entry for entry in payload if isinstance(entry, dict)]


def load_predictions(
    paths: Sequence[Path], project_root: Path
) -> tuple[dict[Path, list[Detection]], dict[str, Any], set[Path]]:
    by_image: dict[Path, list[Detection]] = defaultdict(list)
    unknown_prompts: Counter[str] = Counter()
    invalid_entries = 0
    referenced_images: set[Path] = set()
    loaded_files: list[str] = []

    for raw_path in paths:
        path = raw_path if raw_path.is_absolute() else project_root / raw_path
        path = path.resolve()
        if not path.is_file():
            continue
        loaded_files.append(str(path))
        for entry in load_raw_prediction_entries(path):
            image_value = entry.get("image") or entry.get("source") or entry.get("path")
            if not isinstance(image_value, str):
                invalid_entries += 1
                continue
            image_path = resolve_image_path(image_value, project_root)
            referenced_images.add(image_path)
            detections = entry.get("detections") or entry.get("predictions") or []
            if not isinstance(detections, list):
                invalid_entries += 1
                continue
            for raw_detection in detections:
                if not isinstance(raw_detection, dict):
                    invalid_entries += 1
                    continue
                prompt = str(
                    raw_detection.get("label")
                    or raw_detection.get("class_name")
                    or raw_detection.get("prompt")
                    or ""
                )
                class_name = canonical_class(prompt)
                if class_name is None:
                    unknown_prompts[prompt or "<empty>"] += 1
                    continue
                raw_box = raw_detection.get("xyxy") or raw_detection.get("box")
                try:
                    box = tuple(float(value) for value in raw_box)
                    confidence = float(
                        raw_detection.get("confidence", raw_detection.get("score", 0.0))
                    )
                except (TypeError, ValueError):
                    invalid_entries += 1
                    continue
                if len(box) != 4 or not all(math.isfinite(value) for value in box):
                    invalid_entries += 1
                    continue
                by_image[image_path].append(
                    Detection(
                        class_id=CLASS_NAMES.index(class_name),
                        class_name=class_name,
                        confidence=max(0.0, min(1.0, confidence)),
                        xyxy=(box[0], box[1], box[2], box[3]),
                        prompt=prompt,
                        prediction_file=str(path),
                    )
                )

    report = {
        "loaded_files": loaded_files,
        "unknown_prompts": dict(sorted(unknown_prompts.items())),
        "invalid_entries": invalid_entries,
        "referenced_images": len(referenced_images),
        "images_with_mapped_detections": len(by_image),
    }
    return dict(by_image), report, referenced_images


def select_frames(
    discovered: dict[str, list[FrameRecord]],
    target_size: int,
    pinned_images: set[Path],
) -> list[FrameRecord]:
    source_quotas = proportional_quotas([spec.quota for spec in SOURCE_SPECS], target_size)
    selected_all: list[FrameRecord] = []

    for spec, source_quota in zip(SOURCE_SPECS, source_quotas, strict=True):
        frames = discovered[spec.source]
        window_quotas = proportional_quotas(
            [window.quota for window in spec.windows], source_quota
        )
        selected: dict[Path, FrameRecord] = {}
        for window, quota in zip(spec.windows, window_quotas, strict=True):
            candidates = [
                frame
                for frame in frames
                if window.start_s <= frame.time_s < window.end_s
            ]
            for frame in evenly_spaced(candidates, quota):
                selected[frame.path] = frame

        # If a configured range contains fewer files than expected, fill from the
        # source without changing the source-level split.
        if len(selected) < source_quota:
            remaining = [frame for frame in frames if frame.path not in selected]
            for frame in evenly_spaced(remaining, source_quota - len(selected)):
                selected[frame.path] = frame

        pinned = [frame for frame in frames if frame.path in pinned_images]
        for frame in pinned:
            if frame.path in selected or source_quota == 0:
                continue
            removable = [candidate for candidate in selected.values() if candidate.path not in pinned_images]
            if not removable:
                break
            # Replace the most temporally redundant selected frame, preferably
            # from near the pinned prediction.
            victim = min(removable, key=lambda candidate: abs(candidate.frame_index - frame.frame_index))
            del selected[victim.path]
            selected[frame.path] = frame

        selected_all.extend(sorted(selected.values(), key=lambda frame: frame.frame_index))

    return selected_all


def intersection_over_union(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def class_aware_nms(detections: Iterable[Detection], iou_threshold: float) -> list[Detection]:
    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if any(
            previous.class_id == detection.class_id
            and intersection_over_union(previous.xyxy, detection.xyxy) > iou_threshold
            for previous in kept
        ):
            continue
        kept.append(detection)
    return kept


def clipped_box(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, min(float(width), box[0]))
    y1 = max(0.0, min(float(height), box[1]))
    x2 = max(0.0, min(float(width), box[2]))
    y2 = max(0.0, min(float(height), box[3]))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return x1, y1, x2, y2


def yolo_line(detection: Detection, width: int, height: int) -> str | None:
    box = clipped_box(detection.xyxy, width, height)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    center_x = ((x1 + x2) / 2.0) / width
    center_y = ((y1 + y2) / 2.0) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return (
        f"{detection.class_id} {center_x:.6f} {center_y:.6f} "
        f"{box_width:.6f} {box_height:.6f}"
    )


def find_manual_label(directory: Path | None, frame: FrameRecord) -> Path | None:
    if directory is None:
        return None
    candidates = (
        directory / frame.source / f"{frame.path.stem}.txt",
        directory / f"{frame.sample_id}.txt",
    )
    return next((path for path in candidates if path.is_file()), None)


def validate_manual_label(path: Path) -> tuple[str, Counter[str]]:
    text = path.read_text(encoding="utf-8").strip()
    class_counts: Counter[str] = Counter()
    if not text:
        return "", class_counts
    normalized_lines: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: expected five YOLO fields")
        try:
            class_id = int(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid numeric value") from error
        if class_id not in range(len(CLASS_NAMES)):
            raise ValueError(f"{path}:{line_number}: class id {class_id} is out of range")
        if not all(0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"{path}:{line_number}: normalized coordinates must be in [0, 1]")
        if values[2] <= 0.0 or values[3] <= 0.0:
            raise ValueError(f"{path}:{line_number}: box width and height must be positive")
        normalized_lines.append(f"{class_id} " + " ".join(f"{value:.6f}" for value in values))
        class_counts[CLASS_NAMES[class_id]] += 1
    return "\n".join(normalized_lines) + "\n", class_counts


def transfer_file(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def prepare_output(path: Path, overwrite: bool) -> None:
    resolved = path.resolve()
    if resolved.exists():
        if not overwrite:
            raise FileExistsError(
                f"output directory already exists: {resolved}; use --overwrite to replace it"
            )
        # Refuse obviously broad or dangerous targets before recursive removal.
        if resolved.parent == resolved or len(resolved.parts) < 3:
            raise ValueError(f"refusing to remove unsafe output path: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)


def write_data_yaml(output_dir: Path) -> None:
    lines = [
        f"path: {json.dumps(output_dir.resolve().as_posix())}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines.extend(f"  {index}: {json.dumps(name)}" for index, name in enumerate(CLASS_NAMES))
    (output_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def detection_json(detection: Detection) -> dict[str, Any]:
    return {
        "class_id": detection.class_id,
        "class_name": detection.class_name,
        "confidence": round(detection.confidence, 6),
        "xyxy": [round(value, 3) for value in detection.xyxy],
        "prompt": detection.prompt,
        "prediction_file": detection.prediction_file,
    }


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parent.parent
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    if args.target_size <= 0:
        raise ValueError("--target-size must be positive")
    if not 0.0 <= args.nms_iou <= 1.0:
        raise ValueError("--nms-iou must be in [0, 1]")

    thresholds = parse_thresholds(args.min_confidence)
    prediction_paths = (
        default_prediction_files(project_root)
        if args.predictions is None
        else list(args.predictions)
    )
    predictions, prediction_report, pinned_images = load_predictions(
        prediction_paths, project_root
    )
    discovered = discover_frames(dataset_root)
    sampled = select_frames(discovered, args.target_size, pinned_images)
    prepare_output(output_dir, args.overwrite)
    for relative_directory in (
        Path("images/train"),
        Path("images/val"),
        Path("labels/train"),
        Path("labels/val"),
        Path("review/images"),
        Path("metadata"),
    ):
        (output_dir / relative_directory).mkdir(parents=True, exist_ok=True)

    accepted_by_split: Counter[str] = Counter()
    review_by_reason: Counter[str] = Counter()
    sampled_by_source: Counter[str] = Counter()
    accepted_by_source: Counter[str] = Counter()
    instance_counts: Counter[str] = Counter()
    accepted_ids_by_split: dict[str, set[str]] = defaultdict(set)
    manifest: list[dict[str, Any]] = []

    for frame in sampled:
        sampled_by_source[frame.source] += 1
        with Image.open(frame.path) as image:
            width, height = image.size

        raw_detections = predictions.get(frame.path, [])
        nms_detections = class_aware_nms(raw_detections, args.nms_iou)
        high_confidence = [
            detection
            for detection in nms_detections
            if detection.confidence >= thresholds[detection.class_name]
        ]
        manual_path = find_manual_label(args.manual_labels_dir, frame)
        label_text = ""
        accepted = False
        acceptance = ""
        selected_detections: list[Detection] = []

        if manual_path is not None:
            label_text, manual_counts = validate_manual_label(manual_path)
            instance_counts.update(manual_counts)
            accepted = True
            acceptance = "manual_confirmed" if label_text else "manual_confirmed_negative"
        elif high_confidence:
            lines: list[str] = []
            for detection in high_confidence:
                line = yolo_line(detection, width, height)
                if line is not None:
                    lines.append(line)
                    selected_detections.append(detection)
                    instance_counts[detection.class_name] += 1
            if lines:
                label_text = "\n".join(lines) + "\n"
                accepted = True
                acceptance = "auto_high_confidence"

        if accepted:
            image_destination = output_dir / "images" / frame.split / f"{frame.sample_id}.jpg"
            label_destination = output_dir / "labels" / frame.split / f"{frame.sample_id}.txt"
            transfer_file(frame.path, image_destination, args.copy_mode)
            label_destination.parent.mkdir(parents=True, exist_ok=True)
            label_destination.write_text(label_text, encoding="utf-8")
            accepted_by_split[frame.split] += 1
            accepted_by_source[frame.source] += 1
            accepted_ids_by_split[frame.split].add(frame.sample_id)
            status = "accepted"
            reason = acceptance
            output_image = str(image_destination)
        else:
            if not raw_detections:
                reason = "no_prediction"
            elif not nms_detections:
                reason = "no_valid_mapped_prediction"
            else:
                reason = "below_class_threshold"
            review_destination = output_dir / "review" / "images" / f"{frame.sample_id}.jpg"
            transfer_file(frame.path, review_destination, args.copy_mode)
            review_by_reason[reason] += 1
            status = "review"
            output_image = str(review_destination)

        manifest.append(
            {
                "sample_id": frame.sample_id,
                "source": frame.source,
                "split": frame.split,
                "frame_index": frame.frame_index,
                "time_s": round(frame.time_s, 3),
                "source_image": str(frame.path),
                "output_image": output_image,
                "width": width,
                "height": height,
                "status": status,
                "reason": reason,
                "manual_label": str(manual_path) if manual_path else None,
                "all_mapped_proposals": [detection_json(item) for item in nms_detections],
                "accepted_proposals": [detection_json(item) for item in selected_detections],
            }
        )

    write_data_yaml(output_dir)
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_fields = (
        "sample_id",
        "source",
        "split",
        "frame_index",
        "time_s",
        "source_image",
        "output_image",
        "width",
        "height",
        "status",
        "reason",
        "proposal_classes",
        "highest_confidence",
    )
    with (output_dir / "review_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for item in manifest:
            proposals = item["all_mapped_proposals"]
            writer.writerow(
                {
                    key: item[key]
                    for key in csv_fields
                    if key not in {"proposal_classes", "highest_confidence"}
                }
                | {
                    "proposal_classes": ";".join(
                        sorted({proposal["class_name"] for proposal in proposals})
                    ),
                    "highest_confidence": max(
                        (proposal["confidence"] for proposal in proposals), default=""
                    ),
                }
            )

    leakage = accepted_ids_by_split["train"] & accepted_ids_by_split["val"]
    stats: dict[str, Any] = {
        "schema_version": 1,
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "classes": list(CLASS_NAMES),
        "thresholds": thresholds,
        "nms_iou": args.nms_iou,
        "target_size": args.target_size,
        "sampled_frames": len(sampled),
        "sampled_by_source": dict(sorted(sampled_by_source.items())),
        "source_splits": {spec.source: spec.split for spec in SOURCE_SPECS},
        "sampling_profile": [
            {
                "source": spec.source,
                "frame_dir": spec.frame_dir,
                "split": spec.split,
                "fps": spec.fps,
                "base_quota": spec.quota,
                "windows": [
                    {
                        "start_s": window.start_s,
                        "end_s": window.end_s,
                        "base_quota": window.quota,
                        "purpose": window.purpose,
                    }
                    for window in spec.windows
                ],
            }
            for spec in SOURCE_SPECS
        ],
        "accepted_images": sum(accepted_by_split.values()),
        "accepted_by_split": {
            split: accepted_by_split.get(split, 0) for split in ("train", "val")
        },
        "accepted_by_source": {
            spec.source: accepted_by_source.get(spec.source, 0) for spec in SOURCE_SPECS
        },
        "review_images": sum(review_by_reason.values()),
        "review_by_reason": dict(sorted(review_by_reason.items())),
        "instances_by_class": {
            name: instance_counts.get(name, 0) for name in CLASS_NAMES
        },
        "prediction_import": prediction_report,
        "manual_labels_dir": str(args.manual_labels_dir.resolve())
        if args.manual_labels_dir
        else None,
        "leakage_check": {
            "train_val_sample_id_overlap": sorted(leakage),
            "passed": not leakage,
        },
        "safety": {
            "missing_prediction_is_negative": False,
            "review_frames_are_in_training_set": False,
            "accepted_without_manual_or_high_confidence": False,
        },
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    try:
        stats = build_dataset(parse_args())
    except (FileNotFoundError, FileExistsError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
