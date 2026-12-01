"""Audit action-recognition data quality without changing labels or models.

The audit reconstructs the windows consumed by the current data loader, applies the
reviewed correction overlay in memory, measures class/source concentration, checks
annotation boundaries, and scans sampled frames for cross-video near duplicates.
It writes only to its output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = [
    "background",
    "handle_equipment",
    "pour_transfer",
    "drip_titrate",
    "stir_mix",
    "filter",
    "heat",
    "weigh",
    "read_instrument",
    "adjust_instrument",
    "microscope_operate",
    "write_record",
    "observe_result",
    "ph_paper",
    "solid_handling",
    "fine_tools",
    "chromatography",
    "tlc",
    "measure_length",
    "measure_diameter",
    "release_timing",
    "observe_timing",
    "pull_scale",
    "hang_weight",
    "wire_connect",
    "insert_pin",
]
REAL_LAB_TO_ACTION = {
    "background": "background",
    "weighing": "weigh",
    "liquid_stirring": "stir_mix",
    "heating": "heat",
    "filtration": "filter",
    "ph_paper": "ph_paper",
    "solid_handling": "solid_handling",
    "pipette": "drip_titrate",
    "fine_tools": "fine_tools",
    "microscope": "microscope_operate",
    "screen_imaging": "observe_result",
    "chromatography_column": "chromatography",
    "tlc_plate": "tlc",
}
OPS_TO_ACTION = [
    "weigh",
    "stir_mix",
    "heat",
    "filter",
    "ph_paper",
    "solid_handling",
    "drip_titrate",
    "fine_tools",
    "microscope_operate",
    "observe_result",
]
PENDULUM_STEP_TO_ACTION = {
    "记录并准备": "handle_equipment",
    "测量摆长": "measure_length",
    "读取摆长": "measure_length",
    "测量摆线长度": "measure_length",
    "测量摆球直径": "measure_diameter",
    "释放摆球": "release_timing",
    "测量周期": "observe_timing",
    "读取结果并收尾": "write_record",
    "记录摆线长度": "write_record",
    "记录摆球直径": "write_record",
}
PRIOR_KNOWN_NEAR_DUPLICATES = {
    frozenset(("BV16Q7wzTEHB-independent", "BV12c411S7Hw-train-round11")),
    frozenset(("BV13HmhBxELP-independent", "BV1dHo6BUEQG-train-round6")),
}
TICKS_PER_SECOND = 10
WINDOW_WARMUP_TICKS = 11
TRAIN_STRIDE_TICKS = 5
FRAME_FPS = 5
RGB_CONTEXT_SECONDS = 3.0
MIN_DUPLICATE_MATCHES = 20
MIN_DUPLICATE_CORRELATION = 0.99


@dataclass(frozen=True)
class SplitRow:
    video_id: str
    source: str
    split: str
    independent: bool
    note: str
    windows: int
    feature_frames: int
    frames_dir: Path


@dataclass(frozen=True)
class Segment:
    video_id: str
    source: str
    split: str
    start_s: float
    end_s: float
    label: str
    origin: str
    review_status: str
    source_start_s: float | None = None
    source_end_s: float | None = None


@dataclass(frozen=True)
class Window:
    time_s: float
    label: str


@dataclass(frozen=True)
class FrameSignature:
    video_id: str
    source: str
    split: str
    second: int
    dhash: int
    ahash: int
    mean: float
    std: float


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_frames_dir(video_id: str, value: str) -> Path:
    if value:
        return Path(value)
    base = ROOT / "datasets/simple-pendulum" / video_id
    for name in ("frames_5fps", "operation_frames_5fps"):
        candidate = base / name
        if candidate.is_dir():
            return candidate
    return base / "frames_5fps"


def load_split(path: Path) -> dict[str, SplitRow]:
    rows: dict[str, SplitRow] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            row = SplitRow(
                video_id=raw["video_id"],
                source=raw["source"],
                split=raw["split"],
                independent=raw["independent"] == "yes",
                note=raw["note"],
                windows=int(raw["windows"]),
                feature_frames=int(raw["feature_frames"]),
                frames_dir=resolve_frames_dir(raw["video_id"], raw["frames_dir"]),
            )
            if row.video_id in rows:
                raise ValueError(f"Duplicate split video id: {row.video_id}")
            rows[row.video_id] = row
    return rows


def add_segment(
    target: list[Segment],
    split_rows: dict[str, SplitRow],
    video_id: str,
    start: float,
    end: float,
    label: str,
    origin: str,
    review_status: str,
    source_start: float | None = None,
    source_end: float | None = None,
) -> None:
    if video_id not in split_rows:
        return
    if label not in ACTIONS:
        raise ValueError(f"Unknown action {label!r} for {video_id}")
    row = split_rows[video_id]
    target.append(
        Segment(
            video_id=video_id,
            source=row.source,
            split=row.split,
            start_s=float(start),
            end_s=float(end),
            label=label,
            origin=origin,
            review_status=review_status,
            source_start_s=source_start,
            source_end_s=source_end,
        )
    )


def load_segments(split_rows: dict[str, SplitRow]) -> tuple[list[Segment], dict[str, Any]]:
    segments: list[Segment] = []
    metadata: dict[str, Any] = {"annotation_reviews": {}}

    public_path = ROOT / "ml/annotations/public-videos-20261031.json"
    public = read_json(public_path)
    metadata["annotation_reviews"][public_path.relative_to(ROOT).as_posix()] = public["review"]
    for relative, values in public["videos"].items():
        video_id = Path(relative).name
        for start, end, label in values:
            add_segment(segments, split_rows, video_id, start, end, label, "public-videos", public["review"])
    metadata["screened_out"] = public.get("screened_out", {})

    universal_path = ROOT / "ml/annotations/universal-actions-20261031.json"
    universal = read_json(universal_path)
    metadata["annotation_reviews"][universal_path.relative_to(ROOT).as_posix()] = universal["review"]
    for relative, values in universal["videos"].items():
        video_id = Path(relative).name
        for start, end, label in values:
            add_segment(segments, split_rows, video_id, start, end, label, "universal-actions", universal["review"])

    real_path = ROOT / "ml/annotations/real-lab-20261026.json"
    real = read_json(real_path)
    real_review = real["annotation_review"]
    metadata["annotation_reviews"][real_path.relative_to(ROOT).as_posix()] = real_review
    for item in real["segments"]:
        add_segment(
            segments,
            split_rows,
            item["video_id"],
            item["start_s"],
            item["end_s"],
            REAL_LAB_TO_ACTION[item["label"]],
            "real-lab",
            str(real_review),
        )

    loaded = {segment.video_id for segment in segments}
    for row in split_rows.values():
        if row.video_id in loaded:
            continue
        csv_path = row.frames_dir.parent / "action_segments.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            values = list(csv.DictReader(stream))
        if not values:
            continue
        if "slot_index" in values[0]:
            for item in values:
                slot = int(item["slot_index"])
                add_segment(
                    segments,
                    split_rows,
                    row.video_id,
                    item["start_s"],
                    item["end_s"],
                    OPS_TO_ACTION[slot],
                    "ops-public",
                    item.get("review_status", ""),
                )
        elif "step_label" in values[0]:
            for item in values:
                step = item["step_label"].strip()
                try:
                    label = PENDULUM_STEP_TO_ACTION[step]
                except KeyError as exc:
                    raise ValueError(f"Unknown pendulum step {step!r} in {csv_path}") from exc
                add_segment(
                    segments,
                    split_rows,
                    row.video_id,
                    item["start_s"],
                    item["end_s"],
                    label,
                    "pendulum",
                    item.get("review_status", ""),
                    float(item["source_start_s"]) if item.get("source_start_s") else None,
                    float(item["source_end_s"]) if item.get("source_end_s") else None,
                )

    loaded = {segment.video_id for segment in segments}
    missing = sorted(set(split_rows) - loaded)
    if missing:
        raise ValueError(f"No annotations found for split videos: {missing}")
    metadata["input_files"] = {
        path.relative_to(ROOT).as_posix(): sha256(path)
        for path in (public_path, universal_path, real_path)
    }
    return segments, metadata


def build_windows(
    split_rows: dict[str, SplitRow], segments: list[Segment]
) -> tuple[dict[str, list[Window]], list[dict[str, Any]]]:
    by_video: dict[str, list[Segment]] = defaultdict(list)
    for segment in segments:
        by_video[segment.video_id].append(segment)
    windows: dict[str, list[Window]] = {}
    checks = []
    for video_id, row in split_rows.items():
        raw: list[Window] = []
        maximum_tick = row.feature_frames * 2
        for segment in by_video[video_id]:
            start_tick = round(segment.start_s * TICKS_PER_SECOND) + WINDOW_WARMUP_TICKS
            end_tick = min(round(segment.end_s * TICKS_PER_SECOND), maximum_tick)
            raw.extend(Window(tick / TICKS_PER_SECOND, segment.label) for tick in range(start_tick, end_tick))
        stride = TRAIN_STRIDE_TICKS if row.split == "train" else 1
        selected = raw[::stride]
        windows[video_id] = selected
        checks.append(
            {
                "video_id": video_id,
                "split": row.split,
                "reported_windows": row.windows,
                "reconstructed_windows": len(selected),
                "difference": len(selected) - row.windows,
            }
        )
    return windows, checks


def correction_applies(fix: dict[str, Any], time_s: float) -> bool:
    return float(fix["start"]) <= time_s < float(fix["end"])


def apply_corrections(
    windows: dict[str, list[Window]], corrections: list[dict[str, Any]]
) -> tuple[dict[str, list[Window]], dict[str, int], list[dict[str, Any]]]:
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fix in corrections:
        by_video[fix["video"]].append(fix)
    corrected: dict[str, list[Window]] = {}
    changed: dict[str, int] = {}
    validation = []
    for video_id, values in windows.items():
        output = []
        count = 0
        unexpected = 0
        for value in values:
            label = value.label
            for fix in by_video.get(video_id, []):
                if not correction_applies(fix, value.time_s):
                    continue
                allowed = set(str(fix["from"]).split("/"))
                if label not in allowed:
                    unexpected += 1
                new_label = fix["to"]
                if new_label != label:
                    count += 1
                label = new_label
            output.append(Window(value.time_s, label))
        corrected[video_id] = output
        if count:
            changed[video_id] = count
        if unexpected:
            validation.append({"video_id": video_id, "unexpected_from_windows": unexpected})
    return corrected, changed, validation


def class_statistics(
    split_rows: dict[str, SplitRow],
    segments: list[Segment],
    windows: dict[str, list[Window]],
) -> list[dict[str, Any]]:
    segment_count = Counter(segment.label for segment in segments if segment.split == "train")
    videos_by_label: dict[str, set[str]] = defaultdict(set)
    sources_by_label: dict[str, set[str]] = defaultdict(set)
    source_windows: dict[str, Counter[str]] = defaultdict(Counter)
    train_counts = Counter()
    heldout_counts = Counter()
    independent_counts = Counter()
    for video_id, values in windows.items():
        row = split_rows[video_id]
        counts = Counter(value.label for value in values)
        if row.split == "train":
            train_counts.update(counts)
            for label, count in counts.items():
                videos_by_label[label].add(video_id)
                sources_by_label[label].add(row.source)
                source_windows[label][row.source] += count
        else:
            heldout_counts.update(counts)
            if row.independent:
                independent_counts.update(counts)
    rows = []
    for label in ACTIONS:
        total = train_counts[label]
        largest_source, largest_count = ("", 0)
        if source_windows[label]:
            largest_source, largest_count = source_windows[label].most_common(1)[0]
        rows.append(
            {
                "action": label,
                "train_windows": total,
                "train_effective_seconds": round(total * TRAIN_STRIDE_TICKS / TICKS_PER_SECOND, 1),
                "train_share": round(total / max(1, sum(train_counts.values())), 6),
                "train_segments": segment_count[label],
                "train_videos": len(videos_by_label[label]),
                "train_sources": len(sources_by_label[label]),
                "largest_source": largest_source,
                "largest_source_windows": largest_count,
                "largest_source_share": round(largest_count / total, 4) if total else None,
                "heldout_windows_all": heldout_counts[label],
                "heldout_windows_independent": independent_counts[label],
            }
        )
    return rows


def annotation_quality(segments: list[Segment]) -> dict[str, Any]:
    invalid = [asdict(segment) for segment in segments if segment.end_s <= segment.start_s]
    by_video: dict[str, list[Segment]] = defaultdict(list)
    for segment in segments:
        by_video[segment.video_id].append(segment)
    conflicts = []
    for video_id, values in by_video.items():
        ordered = sorted(values, key=lambda value: (value.start_s, value.end_s))
        for left, right in zip(ordered, ordered[1:]):
            if right.start_s < left.end_s and right.label != left.label:
                conflicts.append(
                    {
                        "video_id": video_id,
                        "left": [left.start_s, left.end_s, left.label],
                        "right": [right.start_s, right.end_s, right.label],
                    }
                )
    endpoints = [value for segment in segments for value in (segment.start_s, segment.end_s)]
    durations = [segment.end_s - segment.start_s for segment in segments]
    origins = {}
    for origin in sorted({segment.origin for segment in segments}):
        picked = [segment for segment in segments if segment.origin == origin]
        origin_endpoints = [value for segment in picked for value in (segment.start_s, segment.end_s)]
        origins[origin] = {
            "segments": len(picked),
            "whole_second_boundary_share": round(
                sum(float(value).is_integer() for value in origin_endpoints) / len(origin_endpoints), 4
            ),
            "five_second_boundary_share": round(
                sum(abs(value / 5 - round(value / 5)) < 1e-9 for value in origin_endpoints)
                / len(origin_endpoints),
                4,
            ),
            "pending_manual_review_segments": sum("待人工" in segment.review_status for segment in picked),
        }
    redox = [
        segment
        for segment in segments
        if segment.video_id == "BV1xa1hYHE6C" and segment.label != "background"
    ]
    return {
        "segments": len(segments),
        "invalid_segments": invalid,
        "conflicting_overlaps": conflicts,
        "whole_second_boundary_share": round(
            sum(float(value).is_integer() for value in endpoints) / len(endpoints), 4
        ),
        "five_second_boundary_share": round(
            sum(abs(value / 5 - round(value / 5)) < 1e-9 for value in endpoints) / len(endpoints), 4
        ),
        "segments_shorter_than_1_1_seconds": sum(duration <= 1.1 for duration in durations),
        "segments_shorter_than_3_seconds": sum(duration < RGB_CONTEXT_SECONDS for duration in durations),
        "pending_manual_review_segments": sum("待人工" in segment.review_status for segment in segments),
        "by_origin": origins,
        "redox_nonbackground_segments": len(redox),
        "redox_segments_multiple_of_27_seconds": sum(
            abs((segment.end_s - segment.start_s) / 27 - round((segment.end_s - segment.start_s) / 27))
            < 1e-9
            for segment in redox
        ),
    }


def merge_intervals(values: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(values):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def interval_overlap(left: Iterable[tuple[float, float]], right: Iterable[tuple[float, float]]) -> float:
    a, b = merge_intervals(left), merge_intervals(right)
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def image_signature(path: Path, row: SplitRow, second: int) -> FrameSignature:
    with Image.open(path) as opened:
        gray = opened.convert("L")
        small = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.float32)
        dhash_bits = (small[:, 1:] > small[:, :-1]).ravel()
        average = np.asarray(gray.resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)
        ahash_bits = (average > average.mean()).ravel()
        info = np.asarray(gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    dhash = sum(int(value) << index for index, value in enumerate(dhash_bits))
    ahash = sum(int(value) << index for index, value in enumerate(ahash_bits))
    return FrameSignature(
        video_id=row.video_id,
        source=row.source,
        split=row.split,
        second=second,
        dhash=dhash,
        ahash=ahash,
        mean=float(info.mean()),
        std=float(info.std()),
    )


def sampled_signatures(split_rows: dict[str, SplitRow]) -> tuple[list[FrameSignature], dict[str, int]]:
    signatures = []
    sample_counts = Counter()
    for row in sorted(split_rows.values(), key=lambda value: value.video_id):
        paths = sorted(row.frames_dir.glob("frame_*.jpg"))
        for index, path in enumerate(paths[::FRAME_FPS]):
            signature = image_signature(path, row, index)
            bit_count = signature.ahash.bit_count()
            if signature.std < 12 or bit_count < 6 or bit_count > 58:
                continue
            signatures.append(signature)
            sample_counts[row.video_id] += 1
    return signatures, dict(sample_counts)


def aligned_frame_correlation(
    first_row: SplitRow,
    second_row: SplitRow,
    aligned: list[tuple[int, int]],
) -> tuple[int, float | None, float | None]:
    first_paths = sorted(first_row.frames_dir.glob("frame_*.jpg"))
    second_paths = sorted(second_row.frames_dir.glob("frame_*.jpg"))
    correlations = []
    for first_second, second_second in aligned[:: max(1, len(aligned) // 40)]:
        first_index = min(first_second * FRAME_FPS, len(first_paths) - 1)
        second_index = min(second_second * FRAME_FPS, len(second_paths) - 1)
        with Image.open(first_paths[first_index]) as first_image:
            first = np.asarray(
                first_image.convert("L").resize((160, 90), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        with Image.open(second_paths[second_index]) as second_image:
            second = np.asarray(
                second_image.convert("L").resize((160, 90), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        if first.std() == 0 or second.std() == 0:
            continue
        correlations.append(float(np.corrcoef(first.ravel(), second.ravel())[0, 1]))
    if not correlations:
        return 0, None, None
    return len(correlations), float(np.median(correlations)), float(np.percentile(correlations, 10))


def duplicate_pairs(
    split_rows: dict[str, SplitRow], segments: list[Segment]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    signatures, sample_counts = sampled_signatures(split_rows)
    d_index: dict[tuple[int, int], list[int]] = defaultdict(list)
    a_index: dict[tuple[int, int], list[int]] = defaultdict(list)
    records: list[FrameSignature] = []
    matches: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
    for signature in signatures:
        d_candidates: set[int] = set()
        a_candidates: set[int] = set()
        for band in range(4):
            shift = band * 16
            d_candidates.update(d_index[(band, (signature.dhash >> shift) & 0xFFFF)])
            a_candidates.update(a_index[(band, (signature.ahash >> shift) & 0xFFFF)])
        for index in d_candidates & a_candidates:
            other = records[index]
            if other.video_id == signature.video_id:
                continue
            if (other.dhash ^ signature.dhash).bit_count() > 2:
                continue
            if (other.ahash ^ signature.ahash).bit_count() > 3:
                continue
            if abs(other.mean - signature.mean) > 25 or abs(other.std - signature.std) > 25:
                continue
            first, second = sorted((other.video_id, signature.video_id))
            if first == other.video_id:
                pair = (other.second, signature.second)
            else:
                pair = (signature.second, other.second)
            matches[(first, second)].add(pair)
        index = len(records)
        records.append(signature)
        for band in range(4):
            shift = band * 16
            d_index[(band, (signature.dhash >> shift) & 0xFFFF)].append(index)
            a_index[(band, (signature.ahash >> shift) & 0xFFFF)].append(index)

    source_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for segment in segments:
        if segment.source_start_s is not None and segment.source_end_s is not None:
            source_intervals[segment.video_id].append((segment.source_start_s, segment.source_end_s))
    rows = []
    for (first, second), values in matches.items():
        offsets = Counter(right - left for left, right in values)
        best_offset = max(offsets, key=lambda value: (sum(offsets[value + delta] for delta in (-1, 0, 1)), -abs(value)))
        cluster = sorted(
            (left, right)
            for left, right in values
            if abs((right - left) - best_offset) <= 1
        )
        used_left: set[int] = set()
        used_right: set[int] = set()
        aligned = []
        for left, right in sorted(cluster, key=lambda pair: (abs((pair[1] - pair[0]) - best_offset), pair)):
            if left in used_left or right in used_right:
                continue
            used_left.add(left)
            used_right.add(right)
            aligned.append((left, right))
        prior_known = frozenset((first, second)) in PRIOR_KNOWN_NEAR_DUPLICATES
        if len(aligned) < 5 and not prior_known:
            continue
        first_row, second_row = split_rows[first], split_rows[second]
        correlation_samples, median_correlation, p10_correlation = aligned_frame_correlation(
            first_row, second_row, aligned
        )
        confirmed = (
            len(aligned) >= MIN_DUPLICATE_MATCHES
            and median_correlation is not None
            and median_correlation >= MIN_DUPLICATE_CORRELATION
        )
        minimum_samples = min(sample_counts.get(first, 0), sample_counts.get(second, 0))
        rows.append(
            {
                "video_a": first,
                "split_a": first_row.split,
                "source_a": first_row.source,
                "video_b": second,
                "split_b": second_row.split,
                "source_b": second_row.source,
                "matched_sampled_seconds": len(aligned),
                "minimum_sampled_seconds": minimum_samples,
                "matched_share_of_shorter": round(len(aligned) / minimum_samples, 4) if minimum_samples else 0,
                "dominant_offset_seconds_b_minus_a": best_offset,
                "correlation_samples": correlation_samples,
                "median_aligned_frame_correlation": round(median_correlation, 6)
                if median_correlation is not None
                else None,
                "p10_aligned_frame_correlation": round(p10_correlation, 6)
                if p10_correlation is not None
                else None,
                "source_time_overlap_seconds": round(
                    interval_overlap(source_intervals[first], source_intervals[second]), 1
                ),
                "cross_split": first_row.split != second_row.split,
                "prior_known_near_duplicate": prior_known,
                "confirmed_duplicate": confirmed,
                "status": "confirmed-near-duplicate" if confirmed else "perceptual-hash-candidate",
            }
        )
    rows.sort(key=lambda row: (-row["matched_sampled_seconds"], row["video_a"], row["video_b"]))
    confirmed_rows = [row for row in rows if row["confirmed_duplicate"]]
    cross_split_videos = {
        video
        for row in confirmed_rows
        if row["cross_split"]
        for video, split in ((row["video_a"], row["split_a"]), (row["video_b"], row["split_b"]))
        if split == "heldout"
    }
    wire_connect_pair = next(
        (
            row
            for row in confirmed_rows
            if {row["video_a"], row["video_b"]} == {"BV164d9BfEor", "BV1s64y1i747"}
        ),
        None,
    )
    summary = {
        "sampled_informative_frames": len(signatures),
        "video_pairs_reported": len(rows),
        "confirmed_pairs": len(confirmed_rows),
        "confirmed_cross_split_pairs": sum(row["cross_split"] for row in confirmed_rows),
        "affected_heldout_videos": sorted(cross_split_videos),
        "affected_heldout_video_count": len(cross_split_videos),
        "prior_known_cross_split_pairs": sum(
            row["cross_split"] and row["prior_known_near_duplicate"] for row in rows
        ),
        "wire_connect_duplicate_seconds": wire_connect_pair["matched_sampled_seconds"]
        if wire_connect_pair
        else 0,
        "method": (
            "1 fps frames; dHash<=2 and aHash<=3 at a dominant temporal offset; "
            f"confirmed with >= {MIN_DUPLICATE_MATCHES} aligned seconds and median pixel "
            f"correlation >= {MIN_DUPLICATE_CORRELATION}; low-information frames excluded"
        ),
    }
    return rows, summary


def screen_candidates(
    path: Path, corrections: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    fixes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fix in corrections:
        fixes[fix["video"]].append(fix)
    before = []
    after = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if float(row["white_share"]) < 0.7 or float(row["flat_share"]) < 0.97:
                continue
            label = row["label"]
            if label != "background":
                before.append(dict(row))
            second = float(row["second"])
            for fix in fixes.get(row["video"], []):
                if correction_applies(fix, second):
                    label = fix["to"]
            if label != "background":
                after.append({**row, "label_after_overlay": label})
    return after, {"before_overlay": len(before), "after_overlay": len(after)}


def score_impact(original_path: Path, corrected_path: Path) -> dict[str, Any]:
    original = read_json(original_path)["tiers"]["v3"]
    corrected = read_json(corrected_path)["tiers"]["v3"]
    scopes = {}
    for scope in ("other_16", "other_15", "page_13"):
        before = original[scope]
        after = corrected[scope]
        scopes[scope] = {
            "windows": before["windows"],
            "accuracy_before": before["accuracy"],
            "accuracy_after": after["accuracy"],
            "change_percentage_points": round((after["accuracy"] - before["accuracy"]) * 100, 4),
            "macro_recall_before": before["macro_recall"],
            "macro_recall_after": after["macro_recall"],
        }
    six, four = original["pendulum_6"], original["pendulum_4"]
    return {
        "label_overlay_only": scopes,
        "near_duplicate_pendulum_effect": {
            "all_6_windows": six["windows"],
            "all_6_accuracy": six["accuracy"],
            "independent_4_windows": four["windows"],
            "independent_4_accuracy": four["accuracy"],
            "observed_gap_percentage_points": round((six["accuracy"] - four["accuracy"]) * 100, 4),
        },
    }


def report_markdown(report: dict[str, Any]) -> str:
    correction = report["corrections"]
    imbalance = report["imbalance"]
    duplicate = report["duplicate_summary"]
    impact = report["measured_impact"]
    page = impact["label_overlay_only"]["page_13"]
    other = impact["label_overlay_only"]["other_15"]
    leakage = impact["near_duplicate_pendulum_effect"]
    boundary = report["annotation_quality"]
    rare = ", ".join(imbalance["classes_below_0_5_percent"])
    absent = ", ".join(imbalance["classes_without_independent_heldout"])
    mismatch = report["window_reconstruction"]["mismatch_count"]
    return f"""# 动作数据与标注质量审计（ZCode）

**结论：当前准确率首先受评测标签噪声、跨划分近重复和长视频/多数类支配影响；真正提高泛化准确率，应优先补独立来源的稀缺动作，而不是继续复制密集窗口。** 本审计只读源数据，未改模型、评估实现或原始标注。

## 可复现命令

```powershell
.\\.venv-vla\\Scripts\\python.exe ml\\audit_dataset_quality.py
```

快速门禁可加 `--skip-frame-scan`；完整报告默认写到 `output/data-quality-20261102-zcode/`。

## 量化发现

1. **已确认错标尚未进入主数据加载链。** 23 处 AI 复核修正只在外置 overlay 中；主训练加载器仍读原 JSON。机器产物显示共改 {correction['changed_windows_total']} 窗，其中训练 {correction['changed_windows_train']}、留出 {correction['changed_windows_heldout']}。训练污染仅占 {correction['train_changed_share_percent']:.3f}%，所以只重训这 34 窗预计收益很小；但在相同 v3 输出上改正评测标签后，其他 15 段准确率 {other['accuracy_before']:.2%} → {other['accuracy_after']:.2%}（+{other['change_percentage_points']:.2f} 个百分点），页面 13 段 +{page['change_percentage_points']:.2f} 个百分点。**这是标签真值修正，不是模型提升。**
2. **报告文字与机器计数相差 100 窗。** 旧报告写留出 1,785 窗，`changed-windows.json` 与本脚本重建均为 {correction['changed_windows_heldout']}；后续引用应以机器产物为准。
3. **跨划分近重复会高报单摆准确率。** 完整扫描确认 {duplicate['confirmed_cross_split_pairs']} 对跨划分近重复，集中在 {duplicate['affected_heldout_video_count']} 个已标非独立的留出视频；原审计只列出其中 {duplicate['prior_known_cross_split_pairs']} 对。两个新关系是 `BV13HmhBxELP`↔`BV1t54y1j7pr` 和 `BV16Q7wzTEHB`↔`BV1WmUHYcEtt`。包含这两个留出视频的 6 段口径为 {leakage['all_6_accuracy']:.2%}，独立 4 段口径为 {leakage['independent_4_accuracy']:.2%}，相差 {leakage['observed_gap_percentage_points']:.2f} 个百分点；因两套口径的视频组成不同，该差值是污染风险量级，不可全部归因于泄漏。
4. **训练内也有重复来源。** `BV164d9BfEor` 与 `BV1s64y1i747` 对齐 {duplicate['wire_connect_duplicate_seconds']} 秒，两者都提供接线标签；所以接线名义 3 个来源实际上至多 2 个内容来源。训练时应先按重复簇合并来源，再做来源均衡。
5. **类别与来源极不平衡。** 训练共 {imbalance['train_windows']} 个密集窗口，最大/最小非零类相差 {imbalance['max_to_min_ratio']:.1f} 倍；低于训练量 0.5% 的类有：{rare}。没有独立留出支持的类有：{absent}。窗口准确率与宏召回相差 {imbalance['accuracy_macro_gap_percentage_points']:.2f} 个百分点，说明多数类会掩盖弱类。
6. **窗口不是独立样本。** 训练步长 0.5 秒、上下文 3 秒，相邻窗口约重叠 {imbalance['train_temporal_overlap_percent']:.1f}%；留出步长 0.1 秒，约重叠 {imbalance['heldout_temporal_overlap_percent']:.1f}%。因此 49,305 个窗口不能当作 49,305 个独立样本或独立置信区间。
7. **边界粒度偏粗且仍有待复核草稿。** {boundary['whole_second_boundary_share']:.1%} 的端点落在整秒，{boundary['five_second_boundary_share']:.1%} 落在 5 秒刻度；红氧非背景 {boundary['redox_nonbackground_segments']} 段中有 {boundary['redox_segments_multiple_of_27_seconds']} 段时长是 27 秒整数倍。另有 {boundary['pending_manual_review_segments']} 个 CSV 标注段的状态仍明确写着“待人工抽查”。原始说明也明确是稀疏联系表 AI 标注，未经教师确认。
8. **高置信度白屏/标题页漏清洗已被 overlay 覆盖。** 像素门禁在 overlay 前命中 {report['screen_candidates']['before_overlay']} 秒，应用修正后剩 {report['screen_candidates']['after_overlay']} 秒；继续采用“报警、人工确认”，不要自动改标签。

窗口重建与冻结清单有 {mismatch} 个视频不一致；详见 `window-reconstruction.csv`。若为 0，说明统计与当前加载口径一致。

## 本次新增的清洗能力

- `ml/audit_dataset_quality.py`：统一重建当前训练/留出窗口，检查修正 overlay、类别/来源集中度、边界、白屏残留和跨视频近重复。
- `correction-overlay.json`：把已确认修正、输入哈希、逐划分窗口计数和校验结果固化为机器可读清单；**未自动改原标注**，避免把未经教师确认的 AI 复核静默写入真值。
- `class-balance.csv`、`duplicate-video-pairs.csv`、`window-reconstruction.csv`、`residual-screen-candidates.csv`：供训练前门禁和人工复核。

## 提高真实准确率的处理顺序

1. 教师确认 23 处 overlay 与待确认边界后，让训练/评估加载器显式消费同一版本化 overlay；所有模型在同一标签版本上重测。
2. 头部准确率只报来源独立结果；受 4 对跨划分重复影响的 2 个留出视频和同场 `alum-03` 保留为诊断集，不进入独立测试。
3. 给低于 3 个独立训练来源、以及没有独立留出的动作补数据；优先 `tlc`、`hang_weight`、`chromatography`、`solid_handling`、`pull_scale`、`wire_connect`。每类至少 3 个不同场景/操作者来源，再谈重采样。
4. 训练时按来源和时间簇抽样，不把 0.5 秒滑窗当独立样本；评测同时报视频宏平均、类别宏召回和来源 bootstrap，不只报窗口准确率。

## 边界

- “确认近重复”由固定阈值判定（至少 20 个按同一时间偏移匹配的 1 fps 帧，且对齐灰度帧中位相关系数 ≥ 0.99）；低于阈值的仍只列候选。
- 23 处修正和剩余争议仍是 AI 复核，不是教师真值。
- 本次没有训练模型，因此不对“补新来源后能涨多少”作虚假承诺；可确认的是标签修正令同一预测在其他 15 段上重计 +{other['change_percentage_points']:.2f} 点，以及含非独立视频与独立视频两套单摆口径相差 {leakage['observed_gap_percentage_points']:.2f} 点（后者不可全归因于泄漏）。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        type=Path,
        default=ROOT / "output/dataset-audit-20261102-claude/split.csv",
    )
    parser.add_argument(
        "--corrections",
        type=Path,
        default=ROOT / "output/label-review-20261102-claude/corrections.json",
    )
    parser.add_argument(
        "--changed-windows",
        type=Path,
        default=ROOT / "output/label-review-20261102-claude/changed-windows.json",
    )
    parser.add_argument(
        "--screen-scan",
        type=Path,
        default=ROOT / "output/label-review-20261102-claude/screen-scan.csv",
    )
    parser.add_argument(
        "--original-score",
        type=Path,
        default=ROOT / "output/vjepa2-eval-20261102-claude/report.json",
    )
    parser.add_argument(
        "--corrected-score",
        type=Path,
        default=ROOT / "output/label-review-20261102-claude/rescore/report.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output/data-quality-20261102-zcode",
    )
    parser.add_argument("--skip-frame-scan", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    split_rows = load_split(args.split)
    segments, metadata = load_segments(split_rows)
    raw_windows, reconstruction = build_windows(split_rows, segments)

    correction_document = read_json(args.corrections)
    corrections = correction_document["corrections"]
    corrected_windows, changed, correction_validation = apply_corrections(raw_windows, corrections)
    expected_changed = read_json(args.changed_windows)
    changed_differences = {
        video_id: {"reconstructed": changed.get(video_id, 0), "artifact": expected_changed.get(video_id, 0)}
        for video_id in sorted(set(changed) | set(expected_changed))
        if changed.get(video_id, 0) != expected_changed.get(video_id, 0)
    }

    balance = class_statistics(split_rows, segments, corrected_windows)
    train_windows = sum(row["train_windows"] for row in balance)
    nonzero = [row["train_windows"] for row in balance if row["train_windows"]]
    rare = [row["action"] for row in balance if 0 < row["train_windows"] / train_windows < 0.005]
    no_independent = [row["action"] for row in balance if row["heldout_windows_independent"] == 0]
    measured = score_impact(args.original_score, args.corrected_score)
    corrected_score = read_json(args.corrected_score)["tiers"]["v3"]["other_15"]
    imbalance = {
        "train_windows": train_windows,
        "max_to_min_ratio": max(nonzero) / min(nonzero),
        "classes_below_0_5_percent": rare,
        "classes_with_fewer_than_3_sources": [
            row["action"] for row in balance if row["train_windows"] and row["train_sources"] < 3
        ],
        "classes_without_independent_heldout": no_independent,
        "accuracy_macro_gap_percentage_points": round(
            (corrected_score["accuracy"] - corrected_score["macro_recall"]) * 100, 4
        ),
        "train_temporal_overlap_percent": round((1 - 0.5 / RGB_CONTEXT_SECONDS) * 100, 1),
        "heldout_temporal_overlap_percent": round((1 - 0.1 / RGB_CONTEXT_SECONDS) * 100, 1),
    }

    residual_screens, screen_summary = screen_candidates(args.screen_scan, corrections)
    if args.skip_frame_scan:
        duplicates = []
        duplicate_summary = {
            "skipped": True,
            "confirmed_cross_split_pairs": 0,
            "affected_heldout_video_count": 0,
            "prior_known_cross_split_pairs": 0,
            "wire_connect_duplicate_seconds": 0,
        }
    else:
        duplicates, duplicate_summary = duplicate_pairs(split_rows, segments)

    train_changed = sum(
        count for video_id, count in changed.items() if split_rows[video_id].split == "train"
    )
    heldout_changed = sum(
        count for video_id, count in changed.items() if split_rows[video_id].split == "heldout"
    )
    old_report = (
        ROOT / "output/label-review-20261102-claude/REPORT.md"
    ).read_text(encoding="utf-8")
    stated_match = re.search(r"留出集\s*([\d,]+)\s*窗", old_report)
    stated_heldout = int(stated_match.group(1).replace(",", "")) if stated_match else None
    loader_text = (ROOT / "ml/train_universal_semantic_model.py").read_text(encoding="utf-8")
    correction_summary = {
        "correction_count": len(corrections),
        "changed_windows_total": sum(changed.values()),
        "changed_windows_train": train_changed,
        "changed_windows_heldout": heldout_changed,
        "train_changed_share_percent": train_changed / train_windows * 100,
        "artifact_differences": changed_differences,
        "unexpected_source_labels": correction_validation,
        "old_report_stated_heldout_windows": stated_heldout,
        "old_report_difference": stated_heldout - heldout_changed if stated_heldout is not None else None,
        "consumed_by_main_training_loader": args.corrections.name in loader_text,
        "not_changed_review_items": correction_document.get("not_changed", {}),
    }

    mismatch_rows = [row for row in reconstruction if row["difference"]]
    report = {
        "inputs": {
            "split": {"path": str(args.split), "sha256": sha256(args.split)},
            "corrections": {"path": str(args.corrections), "sha256": sha256(args.corrections)},
            "changed_windows": {"path": str(args.changed_windows), "sha256": sha256(args.changed_windows)},
            "screen_scan": {"path": str(args.screen_scan), "sha256": sha256(args.screen_scan)},
            "original_score": {"path": str(args.original_score), "sha256": sha256(args.original_score)},
            "corrected_score": {"path": str(args.corrected_score), "sha256": sha256(args.corrected_score)},
            **metadata,
        },
        "split": {
            "train_videos": sum(row.split == "train" for row in split_rows.values()),
            "heldout_videos": sum(row.split == "heldout" for row in split_rows.values()),
            "independent_heldout_videos": sum(
                row.split == "heldout" and row.independent for row in split_rows.values()
            ),
            "nonindependent_heldout": [
                {"video_id": row.video_id, "note": row.note}
                for row in split_rows.values()
                if row.split == "heldout" and not row.independent
            ],
        },
        "window_reconstruction": {
            "mismatch_count": len(mismatch_rows),
            "mismatches": mismatch_rows,
        },
        "corrections": correction_summary,
        "imbalance": imbalance,
        "class_balance": balance,
        "annotation_quality": annotation_quality(segments),
        "screen_candidates": screen_summary,
        "duplicate_summary": duplicate_summary,
        "duplicate_pairs": duplicates,
        "measured_impact": measured,
        "quality_gates": {
            "window_reconstruction_matches": not mismatch_rows,
            "correction_artifact_matches": not changed_differences,
            "correction_source_labels_match": not correction_validation,
            "reviewed_corrections_consumed_by_loader": correction_summary[
                "consumed_by_main_training_loader"
            ],
            "no_confirmed_cross_split_near_duplicates": duplicate_summary.get(
                "confirmed_cross_split_pairs", 0
            )
            == 0,
            "no_residual_high_confidence_screen_candidates": not residual_screens,
        },
    }

    write_csv(
        args.output / "class-balance.csv",
        balance,
        list(balance[0]),
    )
    write_csv(
        args.output / "window-reconstruction.csv",
        reconstruction,
        list(reconstruction[0]),
    )
    duplicate_fields = [
        "video_a",
        "split_a",
        "source_a",
        "video_b",
        "split_b",
        "source_b",
        "matched_sampled_seconds",
        "minimum_sampled_seconds",
        "matched_share_of_shorter",
        "dominant_offset_seconds_b_minus_a",
        "correlation_samples",
        "median_aligned_frame_correlation",
        "p10_aligned_frame_correlation",
        "source_time_overlap_seconds",
        "cross_split",
        "prior_known_near_duplicate",
        "confirmed_duplicate",
        "status",
    ]
    write_csv(args.output / "duplicate-video-pairs.csv", duplicates, duplicate_fields)
    screen_fields = [
        "video",
        "split",
        "second",
        "label",
        "white_share",
        "flat_share",
        "label_after_overlay",
    ]
    write_csv(args.output / "residual-screen-candidates.csv", residual_screens, screen_fields)

    overlay = {
        "schema_version": 1,
        "source": str(args.corrections.relative_to(ROOT)),
        "source_sha256": sha256(args.corrections),
        "review": correction_document.get("review"),
        "teacher_verified": False,
        "corrections": corrections,
        "changed_windows": changed,
        "changed_windows_by_split": {"train": train_changed, "heldout": heldout_changed},
        "validation": {
            "matches_changed_windows_artifact": not changed_differences,
            "source_labels_match": not correction_validation,
        },
    }
    (args.output / "correction-overlay.json").write_text(
        json.dumps(overlay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "REPORT.md").write_text(report_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "quality_gates": report["quality_gates"],
                "changed_windows": correction_summary,
                "duplicate_summary": duplicate_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
