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
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image

from filter_world_pseudo_labels import (
    CLASS_NAMES,
    FPS_BY_SOURCE,
    Frame,
    iou,
    write_candidate_previews,
)


VERTICAL_SOURCE = "BV1Zo4y1d7qV"


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build a reviewed PoC label set without modifying the auto-candidate set."
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=project_root / "ml" / "manual_labels_auto_candidate",
    )
    parser.add_argument(
        "--vertical-caliper-predictions",
        type=Path,
        default=(
            project_root
            / "ml"
            / "output"
            / "yoloe_vertical_caliper_crop"
            / "predictions.json"
        ),
    )
    parser.add_argument(
        "--yoloe-full-predictions",
        type=Path,
        default=project_root / "ml" / "output" / "yoloe_full_seed" / "predictions.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "ml" / "manual_labels_reviewed_poc",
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
    path.mkdir(parents=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def frame_index(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"cannot parse frame number: {path}")
    return int(match.group(1))


def source_from_path(path: Path) -> str:
    for part in path.parts:
        if part in FPS_BY_SOURCE:
            return part
    raise ValueError(f"cannot parse source: {path}")


def resolve_image(raw: str, project_root: Path) -> Path:
    path = Path(raw.replace("\\", os.sep).replace("/", os.sep))
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def load_frames(prediction_payloads: Sequence[list[dict[str, Any]]]) -> dict[str, Frame]:
    project_root = Path(__file__).resolve().parent.parent
    result: dict[str, Frame] = {}
    for payload in prediction_payloads:
        for entry in payload:
            image_path = resolve_image(str(entry["image"]), project_root)
            source = source_from_path(image_path)
            sample_id = f"{source}__{image_path.stem}"
            if sample_id in result:
                continue
            with Image.open(image_path) as image:
                width, height = image.size
            result[sample_id] = Frame(
                image=image_path,
                source=source,
                frame_index=frame_index(image_path),
                width=width,
                height=height,
            )
    return result


def clip_box(
    raw_box: Sequence[float], frame: Frame
) -> tuple[float, float, float, float] | None:
    if len(raw_box) != 4:
        return None
    x1 = max(0.0, min(float(frame.width), float(raw_box[0])))
    y1 = max(0.0, min(float(frame.height), float(raw_box[1])))
    x2 = max(0.0, min(float(frame.width), float(raw_box[2])))
    y2 = max(0.0, min(float(frame.height), float(raw_box[3])))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return x1, y1, x2, y2


def geometry(box: Sequence[float], frame: Frame) -> dict[str, float]:
    width = box[2] - box[0]
    height = box[3] - box[1]
    return {
        "width_fraction": width / frame.width,
        "height_fraction": height / frame.height,
        "area_fraction": width * height / (frame.width * frame.height),
        "aspect_ratio": width / height,
        "center_x": (box[0] + box[2]) / (2.0 * frame.width),
        "center_y": (box[1] + box[3]) / (2.0 * frame.height),
    }


def nms(boxes: Sequence[dict[str, Any]], threshold: float = 0.50) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for item in sorted(boxes, key=lambda row: row["confidence"], reverse=True):
        if any(iou(item["xyxy"], previous["xyxy"]) > threshold for previous in kept):
            continue
        kept.append(item)
    return kept


def base_review_row(
    frame: Frame,
    class_id: int,
    box: Sequence[float],
    prompt: str,
    confidence: float,
    method: str,
    rules: Sequence[str],
    source_detection_id: str,
    warnings: Sequence[str] = (),
) -> dict[str, Any]:
    geom = geometry(box, frame)
    return {
        "sample_id": frame.sample_id,
        "source": frame.source,
        "frame_index": frame.frame_index,
        "time_s": round(frame.time_s, 3),
        "image": str(frame.image),
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "xyxy": [round(value, 3) for value in box],
        "area_fraction": round(geom["area_fraction"], 6),
        "aspect_ratio": round(geom["aspect_ratio"], 6),
        "method": method,
        "prediction_model": "yoloe_full_seed"
        if method != "vertical_caliper_crop_reviewed"
        else "yoloe_vertical_caliper_crop",
        "original_prompt": prompt,
        "original_confidence": round(confidence, 6),
        "original_prompts": [prompt],
        "original_confidences": [round(confidence, 6)],
        "original_prediction_models": [
            "yoloe_full_seed"
            if method != "vertical_caliper_crop_reviewed"
            else "yoloe_vertical_caliper_crop"
        ],
        "source_detection_ids": [source_detection_id],
        "rules": list(rules),
        "warnings": ["POC_REVIEWED_NOT_PRODUCTION_GROUND_TRUTH", *warnings],
        "review_status": "reviewed_poc",
        "review_basis": "user-confirmed visual rule plus geometry/temporal filtering",
    }


def caliper_additions(
    payload: list[dict[str, Any]], frames: dict[str, Frame]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for image_number, entry in enumerate(payload):
        image_path = Path(str(entry["image"]))
        sample_id = f"{VERTICAL_SOURCE}__{image_path.stem}"
        frame = frames[sample_id]
        if not 59 <= frame.frame_index <= 134:
            continue
        candidates: list[dict[str, Any]] = []
        for detection_number, detection in enumerate(entry.get("detections", [])):
            if "caliper" not in str(detection.get("label", "")).lower():
                continue
            confidence = float(detection.get("confidence", 0.0))
            box = clip_box(detection.get("xyxy", []), frame)
            reasons: list[str] = []
            if confidence < 0.02:
                reasons.append("confidence_below_0.02")
            if box is None:
                reasons.append("invalid_box")
            if box is not None:
                geom = geometry(box, frame)
                if not 1.5 <= geom["aspect_ratio"] <= 5.0:
                    reasons.append("caliper_aspect_out_of_range")
                if not 0.0005 <= geom["area_fraction"] <= 0.006:
                    reasons.append("caliper_area_out_of_range")
                if not 0.35 <= geom["center_x"] <= 0.75:
                    reasons.append("caliper_center_x_out_of_range")
                if not 0.45 <= geom["center_y"] <= 0.80:
                    reasons.append("caliper_center_y_out_of_range")
                if box[3] / frame.height > 0.82:
                    reasons.append("bottom_subtitle_intersection")
            detection_id = f"vertical_caliper_p{image_number:03d}_d{detection_number:02d}"
            if reasons:
                rejected.append(
                    {
                        "sample_id": sample_id,
                        "detection_id": detection_id,
                        "class_name": "vernier caliper",
                        "prompt": detection.get("label", ""),
                        "confidence": confidence,
                        "xyxy": box,
                        "reasons": reasons,
                    }
                )
                continue
            candidates.append(
                {
                    "confidence": confidence,
                    "xyxy": box,
                    "prompt": str(detection["label"]),
                    "detection_id": detection_id,
                }
            )
        kept = nms(candidates, 0.50)
        if kept:
            best = max(kept, key=lambda row: row["confidence"])
            accepted.append(
                base_review_row(
                    frame,
                    3,
                    best["xyxy"],
                    best["prompt"],
                    best["confidence"],
                    "vertical_caliper_crop_reviewed",
                    [
                        "vertical_frame_59_134",
                        "highest_confidence_after_class_nms_iou_0.50",
                        "confidence_at_least_0.02",
                        "paper_surface_caliper_visual_confirmation",
                        "caliper_geometry_and_safe_region_pass",
                    ],
                    best["detection_id"],
                    ["vertical_blurred_side_bands", "vertical_bottom_subtitles"],
                )
            )
    return accepted, rejected


def ruler_additions(
    payload: list[dict[str, Any]], frames: dict[str, Frame]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for image_number, entry in enumerate(payload):
        if VERTICAL_SOURCE not in str(entry["image"]):
            continue
        image_path = Path(str(entry["image"]))
        sample_id = f"{VERTICAL_SOURCE}__{image_path.stem}"
        frame = frames[sample_id]
        if not 0 <= frame.frame_index <= 27:
            continue
        candidates: list[dict[str, Any]] = []
        for detection_number, detection in enumerate(entry.get("detections", [])):
            prompt = str(detection.get("label", "")).lower()
            if "ruler" not in prompt and "stick" not in prompt:
                continue
            confidence = float(detection.get("confidence", 0.0))
            box = clip_box(detection.get("xyxy", []), frame)
            reasons: list[str] = []
            if confidence < 0.035:
                reasons.append("confidence_below_0.035")
            if box is None:
                reasons.append("invalid_box")
            if box is not None:
                geom = geometry(box, frame)
                if not 0.05 <= geom["aspect_ratio"] <= 0.30:
                    reasons.append("ruler_not_vertical_slender")
                if not 0.010 <= geom["area_fraction"] <= 0.060:
                    reasons.append("ruler_area_out_of_range")
                if geom["height_fraction"] < 0.25:
                    reasons.append("ruler_too_short")
                if not 0.30 <= geom["center_x"] <= 0.60:
                    reasons.append("ruler_not_in_central_region")
                if not 0.15 <= geom["center_y"] <= 0.65:
                    reasons.append("ruler_center_y_out_of_range")
            detection_id = f"vertical_ruler_p{image_number:03d}_d{detection_number:02d}"
            if reasons:
                rejected.append(
                    {
                        "sample_id": sample_id,
                        "detection_id": detection_id,
                        "class_name": "meter ruler",
                        "prompt": detection.get("label", ""),
                        "confidence": confidence,
                        "xyxy": box,
                        "reasons": reasons,
                    }
                )
                continue
            candidates.append(
                {
                    "confidence": confidence,
                    "xyxy": box,
                    "prompt": str(detection["label"]),
                    "detection_id": detection_id,
                }
            )
        kept = nms(candidates, 0.50)
        if kept:
            best = max(kept, key=lambda row: row["confidence"])
            accepted.append(
                base_review_row(
                    frame,
                    2,
                    best["xyxy"],
                    best["prompt"],
                    best["confidence"],
                    "vertical_ruler_reviewed",
                    [
                        "vertical_frame_0_27",
                        "highest_confidence_after_class_nms_iou_0.50",
                        "confidence_at_least_0.035",
                        "vertical_slender_geometry",
                        "central_safe_region",
                    ],
                    best["detection_id"],
                    ["vertical_blurred_side_bands", "vertical_bottom_subtitles"],
                )
            )
    return accepted, rejected


def stand_additions(
    payload: list[dict[str, Any]], frames: dict[str, Frame]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eligible: list[dict[str, Any]] = []
    for image_number, entry in enumerate(payload):
        if VERTICAL_SOURCE not in str(entry["image"]):
            continue
        image_path = Path(str(entry["image"]))
        sample_id = f"{VERTICAL_SOURCE}__{image_path.stem}"
        frame = frames[sample_id]
        if not 47 <= frame.frame_index <= 50:
            continue
        for detection_number, detection in enumerate(entry.get("detections", [])):
            prompt = str(detection.get("label", "")).lower()
            if not any(term in prompt for term in ("pendulum_stand", "pendulum_apparatus", "retort_stand")):
                continue
            confidence = float(detection.get("confidence", 0.0))
            box = clip_box(detection.get("xyxy", []), frame)
            if box is None or confidence < 0.30:
                continue
            geom = geometry(box, frame)
            if not (
                0.25 <= geom["aspect_ratio"] <= 0.50
                and 0.12 <= geom["area_fraction"] <= 0.22
                and 0.30 <= geom["center_x"] <= 0.55
                and 0.20 <= geom["center_y"] <= 0.50
                and geom["height_fraction"] >= 0.50
            ):
                continue
            eligible.append(
                {
                    "frame": frame,
                    "confidence": confidence,
                    "xyxy": box,
                    "prompt": str(detection["label"]),
                    "detection_id": f"vertical_stand_p{image_number:03d}_d{detection_number:02d}",
                }
            )

    supported: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for item in eligible:
        neighbors = [
            other
            for other in eligible
            if other is not item
            and abs(other["frame"].frame_index - item["frame"].frame_index) <= 4
            and iou(other["xyxy"], item["xyxy"]) >= 0.55
        ]
        if neighbors:
            item = dict(item)
            item["neighbors"] = [neighbor["detection_id"] for neighbor in neighbors]
            supported.append(item)
        else:
            rejected.append(
                {
                    "sample_id": item["frame"].sample_id,
                    "detection_id": item["detection_id"],
                    "class_name": "pendulum stand",
                    "prompt": item["prompt"],
                    "confidence": item["confidence"],
                    "xyxy": item["xyxy"],
                    "reasons": ["no_temporal_iou_support"],
                }
            )

    by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in supported:
        by_frame[item["frame"].sample_id].append(item)
    accepted: list[dict[str, Any]] = []
    for items in by_frame.values():
        # Prefer the fuller stand box once temporal consistency has established
        # that all candidates describe the same fixed vertical apparatus.
        best = max(items, key=lambda row: (row["xyxy"][2] - row["xyxy"][0], row["confidence"]))
        accepted.append(
            base_review_row(
                best["frame"],
                0,
                best["xyxy"],
                best["prompt"],
                best["confidence"],
                "vertical_stand_temporal_reviewed",
                [
                    "vertical_frame_47_50_fixed_shot",
                    "stand_geometry_and_central_region_pass",
                    "confidence_at_least_0.30",
                    "temporal_neighbor_iou_at_least_0.55",
                    f"temporal_neighbor_count:{len(best['neighbors'])}",
                    "widest_supported_box_selected_per_frame",
                ],
                best["detection_id"],
                ["vertical_blurred_side_bands", "podium_and_person_occlusion_possible"],
            )
        )
        accepted[-1]["source_detection_ids"].extend(best["neighbors"])
    return accepted, rejected


def bob_102_addition(
    payload: list[dict[str, Any]], frames: dict[str, Frame]
) -> dict[str, Any]:
    entry = next(
        entry
        for entry in payload
        if VERTICAL_SOURCE in str(entry["image"])
        and Path(str(entry["image"])).stem == "frame_0102"
    )
    frame = frames[f"{VERTICAL_SOURCE}__frame_0102"]
    candidates = [
        detection
        for detection in entry.get("detections", [])
        if any(term in str(detection.get("label", "")).lower() for term in ("metal_ball", "metal_sphere", "pendulum_bob"))
    ]
    best = max(candidates, key=lambda detection: float(detection.get("confidence", 0.0)))
    box = clip_box(best["xyxy"], frame)
    if box is None:
        raise ValueError("frame_0102 bob box is invalid")
    geom = geometry(box, frame)
    if not (0.70 <= geom["aspect_ratio"] <= 1.35 and 0.003 <= geom["area_fraction"] <= 0.020):
        raise ValueError("frame_0102 bob box failed reviewed geometry")
    return base_review_row(
        frame,
        1,
        box,
        str(best["label"]),
        float(best["confidence"]),
        "vertical_frame_102_bob_reviewed",
        [
            "explicit_frame_0102_visual_confirmation",
            "sphere_prompt",
            "near_square_bob_geometry",
        ],
        "vertical_bob_frame_0102",
        ["small_object_review_required"],
    )


def yolo_line(row: dict[str, Any], frame: Frame) -> str:
    x1, y1, x2, y2 = row["xyxy"]
    return (
        f"{row['class_id']} {((x1 + x2) / 2 / frame.width):.6f} "
        f"{((y1 + y2) / 2 / frame.height):.6f} "
        f"{((x2 - x1) / frame.width):.6f} {((y2 - y1) / frame.height):.6f}"
    )


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            for key, value in list(flat.items()):
                if isinstance(value, (list, dict)):
                    flat[key] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            writer.writerow({field: flat.get(field, "") for field in fields})


def build(args: argparse.Namespace) -> dict[str, Any]:
    candidate_dir = args.candidate_dir.resolve()
    output_dir = args.output_dir.resolve()
    caliper_payload = read_json(args.vertical_caliper_predictions.resolve())
    yoloe_payload = read_json(args.yoloe_full_predictions.resolve())
    frames = load_frames([caliper_payload, yoloe_payload])
    candidate_audit = read_json(candidate_dir / "audit.json")["candidates"]

    prepare_output(output_dir, args.overwrite)
    for source in FPS_BY_SOURCE:
        source_dir = candidate_dir / source
        if source_dir.is_dir():
            shutil.copytree(source_dir, output_dir / source)

    reviewed_rows: list[dict[str, Any]] = []
    for original in candidate_audit:
        row = dict(original)
        row["original_candidate_method"] = row["method"]
        row["method"] = "copied_from_visually_reviewed_candidate"
        row["review_status"] = "reviewed_poc"
        row["review_basis"] = "candidate contact-sheet visual review"
        row["warnings"] = [
            warning
            for warning in row.get("warnings", [])
            if warning != "AUTO_CANDIDATE_NOT_HUMAN_VERIFIED"
        ] + ["POC_REVIEWED_NOT_PRODUCTION_GROUND_TRUTH"]
        reviewed_rows.append(row)

    caliper_rows, caliper_rejections = caliper_additions(caliper_payload, frames)
    ruler_rows, ruler_rejections = ruler_additions(yoloe_payload, frames)
    stand_rows, stand_rejections = stand_additions(yoloe_payload, frames)
    proposed_additions = caliper_rows + ruler_rows + stand_rows + [
        bob_102_addition(yoloe_payload, frames)
    ]

    duplicate_skips: list[dict[str, Any]] = []
    by_frame_class: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in reviewed_rows:
        by_frame_class[(row["sample_id"], int(row["class_id"]))].append(row)
    additions_kept: list[dict[str, Any]] = []
    for row in proposed_additions:
        key = (row["sample_id"], int(row["class_id"]))
        existing = by_frame_class.get(key, [])
        if existing:
            duplicate_skips.append(
                {
                    "sample_id": row["sample_id"],
                    "class_name": row["class_name"],
                    "method": row["method"],
                    "reason": "reviewed_candidate_already_has_this_single-instance_class",
                    "maximum_iou": max(iou(row["xyxy"], item["xyxy"]) for item in existing),
                }
            )
            continue
        frame = frames[row["sample_id"]]
        label_path = output_dir / frame.source / f"{frame.image.stem}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        with label_path.open("a", encoding="utf-8") as handle:
            handle.write(yolo_line(row, frame) + "\n")
        reviewed_rows.append(row)
        additions_kept.append(row)
        by_frame_class[key].append(row)

    reviewed_rows.sort(
        key=lambda row: (row["source"], int(row["frame_index"]), int(row["class_id"]))
    )
    preview_paths = write_candidate_previews(output_dir, reviewed_rows, frames)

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
        "original_candidate_method",
        "prediction_model",
        "original_prompt",
        "original_confidence",
        "source_detection_ids",
        "rules",
        "warnings",
        "review_status",
        "review_basis",
    )
    write_csv(output_dir / "audit.csv", reviewed_rows, audit_fields)
    (output_dir / "audit.json").write_text(
        json.dumps(
            {
                "notice": "REVIEWED POC LABELS; NOT EXHAUSTIVE PRODUCTION GROUND TRUTH",
                "labels": reviewed_rows,
                "duplicate_skips": duplicate_skips,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    rejection_rows = caliper_rejections + ruler_rejections + stand_rejections
    write_csv(
        output_dir / "rejections.csv",
        rejection_rows,
        (
            "sample_id",
            "detection_id",
            "class_name",
            "prompt",
            "confidence",
            "xyxy",
            "reasons",
        ),
    )

    class_counts = Counter(row["class_name"] for row in reviewed_rows)
    source_frames: dict[str, set[str]] = defaultdict(set)
    method_counts = Counter(row["method"] for row in additions_kept)
    for row in reviewed_rows:
        source_frames[row["source"]].add(row["sample_id"])
    stats = {
        "notice": "REVIEWED POC LABELS; NOT EXHAUSTIVE PRODUCTION GROUND TRUTH",
        "candidate_boxes_copied": len(candidate_audit),
        "candidate_frames_copied": len({row["sample_id"] for row in candidate_audit}),
        "proposed_additions": len(proposed_additions),
        "additions_kept": len(additions_kept),
        "duplicate_additions_skipped": len(duplicate_skips),
        "additions_by_method": dict(sorted(method_counts.items())),
        "final_label_frames": len({row["sample_id"] for row in reviewed_rows}),
        "final_boxes": len(reviewed_rows),
        "final_frames_by_source": {
            source: len(source_frames[source]) for source in FPS_BY_SOURCE
        },
        "final_boxes_by_class": {
            name: class_counts.get(name, 0) for name in CLASS_NAMES
        },
        "missing_classes": [name for name in CLASS_NAMES if class_counts.get(name, 0) == 0],
        "preview_contact_sheets": preview_paths,
        "safety": {
            "candidate_directory_modified": False,
            "empty_label_files_written": False,
            "unlabeled_frames_are_negatives": False,
            "production_ground_truth_claimed": False,
        },
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "README.txt").write_text(
        "Reviewed proof-of-concept labels. They are not exhaustive production ground truth.\n"
        "Frames without a label file are unreviewed, not negative samples.\n",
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
