from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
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

MAIN_SOURCE = "BV14hNhzcEFi"
VERTICAL_SOURCE = "BV1Zo4y1d7qV"
TEACHER_SOURCE = "BV1RbLxzpEBr"
SOURCES = (MAIN_SOURCE, VERTICAL_SOURCE, TEACHER_SOURCE)

# These validation units are time-contiguous reviewed groups, not randomly
# selected individual frames.  Together they provide all five classes and put
# vertical-video examples in validation.
VALIDATION_GROUPS = (
    {
        "name": "main_ruler_closeup",
        "source": MAIN_SOURCE,
        "frames": (48,),
        "classes": ("pendulum stand", "meter ruler"),
    },
    {
        "name": "main_caliper_bob_closeup",
        "source": MAIN_SOURCE,
        "frames": (207,),
        "classes": ("pendulum bob", "vernier caliper"),
    },
    {
        "name": "main_stopwatch_operation",
        "source": MAIN_SOURCE,
        "frames": (399,),
        "classes": ("pendulum stand", "stopwatch"),
    },
    {
        "name": "vertical_fixed_stand_shot",
        "source": VERTICAL_SOURCE,
        "frames": (47, 48, 50),
        "classes": ("pendulum stand",),
    },
    {
        "name": "vertical_ruler_long_view",
        "source": VERTICAL_SOURCE,
        "frames": (22, 24),
        "classes": ("meter ruler",),
    },
    {
        "name": "vertical_caliper_spaced_views",
        "source": VERTICAL_SOURCE,
        "frames": (70, 127),
        "classes": ("vernier caliper",),
    },
)

NEAR_DUPLICATE_GUARD_FRAMES = 5


@dataclass(frozen=True)
class Sample:
    sample_id: str
    source: str
    frame_index: int
    image: Path
    label: Path
    labels: tuple[tuple[int, float, float, float, float], ...]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Create an internally mixed deployment-candidate split from the "
            "reviewed PoC labels. Metrics are not cross-video generalization metrics."
        )
    )
    parser.add_argument(
        "--source-dataset",
        type=Path,
        default=project_root / "ml" / "data" / "lab_equipment_yolo_reviewed",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "ml" / "data" / "lab_equipment_yolo_deployment_candidate",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def prepare_output(path: Path, overwrite: bool) -> None:
    path = path.resolve()
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"output exists: {path}; pass --overwrite")
        if path.parent == path or len(path.parts) < 3:
            raise ValueError(f"unsafe output path: {path}")
        shutil.rmtree(path)
    for relative in (
        "images/train",
        "images/val",
        "labels/train",
        "labels/val",
        "previews",
        "audit",
    ):
        (path / relative).mkdir(parents=True, exist_ok=True)


def parse_sample_id(sample_id: str) -> tuple[str, int]:
    if "__" not in sample_id:
        raise ValueError(f"invalid sample id: {sample_id}")
    source, frame_stem = sample_id.split("__", 1)
    match = re.search(r"(\d+)$", frame_stem)
    if source not in SOURCES or not match:
        raise ValueError(f"invalid sample id: {sample_id}")
    return source, int(match.group(1))


def read_label(path: Path) -> tuple[tuple[int, float, float, float, float], ...]:
    labels: list[tuple[int, float, float, float, float]] = []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"reviewed source label is unexpectedly empty: {path}")
    for line_number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: expected five fields")
        class_id = int(parts[0])
        values = tuple(float(value) for value in parts[1:])
        if class_id not in range(len(CLASS_NAMES)) or not all(0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"{path}:{line_number}: invalid YOLO label")
        labels.append((class_id, values[0], values[1], values[2], values[3]))
    return tuple(labels)


def load_samples(source_dataset: Path) -> list[Sample]:
    samples: dict[str, Sample] = {}
    for old_split in ("train", "val"):
        for image_path in sorted((source_dataset / "images" / old_split).glob("*.jpg")):
            sample_id = image_path.stem
            source, frame_index = parse_sample_id(sample_id)
            label_path = source_dataset / "labels" / old_split / f"{sample_id}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"label missing for {image_path}")
            if sample_id in samples:
                raise ValueError(f"duplicate source sample: {sample_id}")
            samples[sample_id] = Sample(
                sample_id=sample_id,
                source=source,
                frame_index=frame_index,
                image=image_path.resolve(),
                label=label_path.resolve(),
                labels=read_label(label_path),
            )
    if len(samples) != 114:
        raise ValueError(f"expected 114 reviewed samples, found {len(samples)}")
    return sorted(samples.values(), key=lambda item: (item.source, item.frame_index))


def validation_lookup() -> tuple[dict[tuple[str, int], str], dict[str, list[int]]]:
    lookup: dict[tuple[str, int], str] = {}
    frames_by_source: dict[str, list[int]] = defaultdict(list)
    for group in VALIDATION_GROUPS:
        for frame_index in group["frames"]:
            key = (str(group["source"]), int(frame_index))
            if key in lookup:
                raise ValueError(f"validation frame repeated in policy: {key}")
            lookup[key] = str(group["name"])
            frames_by_source[str(group["source"])].append(int(frame_index))
    return lookup, frames_by_source


def assign_splits(samples: Sequence[Sample]) -> list[dict[str, Any]]:
    validation, validation_frames = validation_lookup()
    available = {(sample.source, sample.frame_index) for sample in samples}
    missing = sorted(set(validation) - available)
    if missing:
        raise ValueError(f"validation policy references missing reviewed frames: {missing}")

    assignments: list[dict[str, Any]] = []
    for sample in samples:
        key = (sample.source, sample.frame_index)
        if key in validation:
            split = "val"
            reason = "deterministic_validation_time_group"
            group = validation[key]
            nearest_val_gap = 0
        else:
            gaps = [
                abs(sample.frame_index - val_frame)
                for val_frame in validation_frames.get(sample.source, [])
            ]
            nearest_val_gap = min(gaps) if gaps else None
            if nearest_val_gap is not None and nearest_val_gap <= NEAR_DUPLICATE_GUARD_FRAMES:
                split = "excluded_guard"
                reason = "within_near_duplicate_guard_of_validation"
                group = ""
            else:
                split = "train"
                reason = "reviewed_sample_outside_validation_and_guard_groups"
                group = ""
        assignments.append(
            {
                "sample": sample,
                "sample_id": sample.sample_id,
                "source": sample.source,
                "frame_index": sample.frame_index,
                "split": split,
                "reason": reason,
                "validation_group": group,
                "nearest_validation_frame_gap": nearest_val_gap,
                "classes": sorted({CLASS_NAMES[label[0]] for label in sample.labels}),
                "box_count": len(sample.labels),
            }
        )
    return assignments


def copy_assignments(assignments: Sequence[dict[str, Any]], output_dir: Path) -> None:
    for assignment in assignments:
        split = assignment["split"]
        if split not in {"train", "val"}:
            continue
        sample: Sample = assignment["sample"]
        shutil.copy2(sample.image, output_dir / "images" / split / sample.image.name)
        shutil.copy2(sample.label, output_dir / "labels" / split / sample.label.name)


def write_data_yaml(output_dir: Path) -> None:
    lines = [
        f"path: {json.dumps(output_dir.resolve().as_posix())}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines.extend(f"  {index}: {json.dumps(name)}" for index, name in enumerate(CLASS_NAMES))
    (output_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            flat.pop("sample", None)
            for key, value in list(flat.items()):
                if isinstance(value, (list, tuple, dict)):
                    flat[key] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            writer.writerow({field: flat.get(field, "") for field in fields})


def count_split(assignments: Sequence[dict[str, Any]], split: str) -> dict[str, Any]:
    chosen = [assignment for assignment in assignments if assignment["split"] == split]
    class_counts: Counter[int] = Counter()
    source_counts: Counter[str] = Counter()
    box_count = 0
    for assignment in chosen:
        sample: Sample = assignment["sample"]
        source_counts[sample.source] += 1
        for label in sample.labels:
            class_counts[label[0]] += 1
            box_count += 1
    return {
        "images": len(chosen),
        "boxes": box_count,
        "images_by_source": {source: source_counts.get(source, 0) for source in SOURCES},
        "boxes_by_class": {
            CLASS_NAMES[class_id]: class_counts.get(class_id, 0)
            for class_id in range(len(CLASS_NAMES))
        },
        "missing_classes": [
            CLASS_NAMES[class_id]
            for class_id in range(len(CLASS_NAMES))
            if class_counts.get(class_id, 0) == 0
        ],
    }


def near_duplicate_audit(assignments: Sequence[dict[str, Any]]) -> dict[str, Any]:
    train_by_source: dict[str, list[int]] = defaultdict(list)
    val_by_source: dict[str, list[int]] = defaultdict(list)
    for assignment in assignments:
        if assignment["split"] == "train":
            train_by_source[assignment["source"]].append(assignment["frame_index"])
        elif assignment["split"] == "val":
            val_by_source[assignment["source"]].append(assignment["frame_index"])

    pairs: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    minimum_by_source: dict[str, int | None] = {}
    for source in SOURCES:
        source_pairs = [
            (abs(train_frame - val_frame), train_frame, val_frame)
            for train_frame in train_by_source[source]
            for val_frame in val_by_source[source]
        ]
        source_pairs.sort()
        minimum_by_source[source] = source_pairs[0][0] if source_pairs else None
        for gap, train_frame, val_frame in source_pairs:
            if gap <= NEAR_DUPLICATE_GUARD_FRAMES:
                row = {
                    "source": source,
                    "train_frame": train_frame,
                    "val_frame": val_frame,
                    "gap_frames": gap,
                }
                violations.append(row)
                pairs.append(row)
    train_ids = {
        assignment["sample_id"] for assignment in assignments if assignment["split"] == "train"
    }
    val_ids = {
        assignment["sample_id"] for assignment in assignments if assignment["split"] == "val"
    }
    return {
        "guard_frames": NEAR_DUPLICATE_GUARD_FRAMES,
        "same_sample_overlap": sorted(train_ids & val_ids),
        "minimum_train_val_frame_gap_by_source": minimum_by_source,
        "near_duplicate_violations": violations,
        "passed": not violations and not (train_ids & val_ids),
    }


def preview_contact_sheet(
    assignments: Sequence[dict[str, Any]], split: str, output_path: Path, maximum: int
) -> None:
    chosen = [assignment for assignment in assignments if assignment["split"] == split]
    if len(chosen) > maximum:
        indices = {
            round(position * (len(chosen) - 1) / (maximum - 1))
            for position in range(maximum)
        }
        chosen = [chosen[index] for index in sorted(indices)]
    colors = ("#2468ff", "#ff3b57", "#bf25e8", "#ff9f1c", "#00a88f")
    columns = 4
    cell_width, cell_height = 320, 220
    image_width, image_height = 300, 170
    rows = max(1, math.ceil(len(chosen) / columns))
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    for offset, assignment in enumerate(chosen):
        sample: Sample = assignment["sample"]
        column = offset % columns
        row = offset // columns
        cell_x = column * cell_width
        cell_y = row * cell_height
        with Image.open(sample.image) as image:
            source = image.convert("RGB")
            thumbnail = ImageOps.contain(source, (image_width, image_height))
            original_width, original_height = source.size
        paste_x = cell_x + (cell_width - thumbnail.width) // 2
        paste_y = cell_y + 5 + (image_height - thumbnail.height) // 2
        sheet.paste(thumbnail, (paste_x, paste_y))
        scale = min(image_width / original_width, image_height / original_height)
        for class_id, center_x, center_y, box_width, box_height in sample.labels:
            x1 = (center_x - box_width / 2) * original_width
            y1 = (center_y - box_height / 2) * original_height
            x2 = (center_x + box_width / 2) * original_width
            y2 = (center_y + box_height / 2) * original_height
            rectangle = (
                paste_x + x1 * scale,
                paste_y + y1 * scale,
                paste_x + x2 * scale,
                paste_y + y2 * scale,
            )
            draw.rectangle(rectangle, outline=colors[class_id], width=3)
            draw.text(
                (rectangle[0] + 2, max(paste_y, rectangle[1] - 12)),
                CLASS_NAMES[class_id],
                fill=colors[class_id],
            )
        draw.text(
            (cell_x + 5, cell_y + image_height + 9),
            f"{sample.sample_id} | {assignment['validation_group'] or split}",
            fill="black",
        )
    sheet.save(output_path, quality=90)


def build(args: argparse.Namespace) -> dict[str, Any]:
    source_dataset = args.source_dataset.resolve()
    output_dir = args.output_dir.resolve()
    samples = load_samples(source_dataset)
    assignments = assign_splits(samples)

    train_stats = count_split(assignments, "train")
    val_stats = count_split(assignments, "val")
    excluded_stats = count_split(assignments, "excluded_guard")
    if train_stats["missing_classes"] or val_stats["missing_classes"]:
        raise ValueError(
            "deployment split failed five-class coverage: "
            f"train={train_stats['missing_classes']} val={val_stats['missing_classes']}"
        )
    if train_stats["images_by_source"][VERTICAL_SOURCE] == 0 or val_stats["images_by_source"][VERTICAL_SOURCE] == 0:
        raise ValueError("both train and val must contain vertical-source samples")

    audit = near_duplicate_audit(assignments)
    if not audit["passed"]:
        raise ValueError(f"near-duplicate leakage audit failed: {audit['near_duplicate_violations']}")

    prepare_output(output_dir, args.overwrite)
    copy_assignments(assignments, output_dir)
    write_data_yaml(output_dir)
    write_csv(
        output_dir / "audit" / "split_manifest.csv",
        assignments,
        (
            "sample_id",
            "source",
            "frame_index",
            "split",
            "reason",
            "validation_group",
            "nearest_validation_frame_gap",
            "classes",
            "box_count",
        ),
    )
    (output_dir / "audit" / "near_duplicate_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        output_dir / "audit" / "validation_groups.csv",
        VALIDATION_GROUPS,
        ("name", "source", "frames", "classes"),
    )
    preview_contact_sheet(
        assignments, "val", output_dir / "previews" / "val_contact.jpg", maximum=16
    )
    preview_contact_sheet(
        assignments, "train", output_dir / "previews" / "train_sample_contact.jpg", maximum=24
    )
    preview_contact_sheet(
        assignments,
        "excluded_guard",
        output_dir / "previews" / "excluded_guard_contact.jpg",
        maximum=16,
    )

    included_images = train_stats["images"] + val_stats["images"]
    stats = {
        "schema_version": 1,
        "notice": (
            "DEPLOYMENT-CANDIDATE SPLIT ONLY. Because video sources are mixed across "
            "train/val, its metrics do not demonstrate cross-video generalization."
        ),
        "source_dataset": str(source_dataset),
        "output_dir": str(output_dir),
        "input_reviewed_images": len(samples),
        "included_images": included_images,
        "excluded_near_duplicate_guard_images": excluded_stats["images"],
        "train_fraction_of_included": round(train_stats["images"] / included_images, 6),
        "val_fraction_of_included": round(val_stats["images"] / included_images, 6),
        "train": train_stats,
        "val": val_stats,
        "excluded_guard": excluded_stats,
        "validation_groups": list(VALIDATION_GROUPS),
        "near_duplicate_audit": audit,
        "source_overlap_is_intentional": {
            "purpose": "deployment candidate selection",
            "cross_video_generalization_claimed": False,
            "vertical_source_present_in_train": train_stats["images_by_source"][VERTICAL_SOURCE] > 0,
            "vertical_source_present_in_val": val_stats["images_by_source"][VERTICAL_SOURCE] > 0,
        },
        "previews": {
            "train": str(output_dir / "previews" / "train_sample_contact.jpg"),
            "val": str(output_dir / "previews" / "val_contact.jpg"),
            "excluded_guard": str(output_dir / "previews" / "excluded_guard_contact.jpg"),
        },
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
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
