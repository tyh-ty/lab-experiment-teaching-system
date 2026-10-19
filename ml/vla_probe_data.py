"""Source-isolated, semantic RGB clips for the frozen SmolVLA probe."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from itertools import pairwise
from pathlib import Path

LABELS = [
    "静止/准备",
    "测量摆长",
    "测量摆球直径",
    "释放并开始计时",
    "观察并累计计时",
    "记录数据",
]
ACTION_IDS = [
    "prepare",
    "measure_length",
    "measure_diameter",
    "release_timing",
    "observe_timing",
    "record",
]
ALIASES = {label: label for label in LABELS} | {
    "记录并准备": LABELS[0],
    "读取摆长": LABELS[1],
    "测量摆线长度": LABELS[1],
    "释放摆球": LABELS[3],
    "测量周期": LABELS[4],
    "读取结果并收尾": LABELS[5],
    "记录摆线长度": LABELS[5],
    "记录摆球直径": LABELS[5],
}
SOURCE_PATTERN = re.compile(r"BV[0-9A-Za-z]{10}")


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_segments(path: Path) -> list[dict]:
    segments = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            start, end = float(row["start_s"]), float(row["end_s"])
            label = ALIASES.get(row["step_label"].strip())
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end <= start
            ):
                raise ValueError(f"Invalid segment times in {path}: {start}, {end}")
            if label is None:
                raise ValueError(
                    f"Unmapped semantic label in {path}: {row['step_label']}"
                )
            segments.append(
                {"start_s": start, "end_s": end, "label_id": LABELS.index(label)}
            )
    segments.sort(key=lambda segment: segment["start_s"])
    if not segments:
        raise ValueError(f"No annotations in {path}")
    if any(
        left["end_s"] > right["start_s"] + 1e-6
        for left, right in pairwise(segments)
    ):
        raise ValueError(f"Overlapping annotations in {path}")
    return segments


def load_manifest(path: Path, root: Path) -> list[dict]:
    root = root.resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schemaVersion") != 1 or not document.get("datasets"):
        raise ValueError("Expected nonempty schemaVersion=1 dataset manifest")
    sources, identifiers, result = {}, set(), []
    for entry in document["datasets"]:
        source, split = entry["sourceId"], entry["split"]
        if split not in {"train", "validation", "test"} or not source:
            raise ValueError("Invalid source or split")
        if source in sources and sources[source] != split:
            raise ValueError(f"Video source {source} occurs in multiple splits")
        sources[source] = split
        if entry["id"] in identifiers:
            raise ValueError(f"Duplicate dataset id {entry['id']}")
        identifiers.add(entry["id"])
        directory = (root / entry["directory"]).resolve()
        if not directory.is_relative_to(root):
            raise ValueError("Dataset path must stay inside project root")
        inferred = SOURCE_PATTERN.search(directory.name)
        if inferred and inferred.group() != source:
            raise ValueError(
                f"sourceId does not match original video id: {directory.name}"
            )
        annotations = directory / "action_segments.csv"
        if digest(annotations) != entry["annotationSha256"]:
            raise ValueError(f"annotation hash changed: {annotations}")
        fps = float(entry.get("framesFps", 5))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("framesFps must be positive and finite")
        frame_directory = (
            directory / entry.get("framesDirectory", "frames_5fps")
        ).resolve()
        if not frame_directory.is_relative_to(directory):
            raise ValueError("Frame directory must stay inside its dataset")
        result.append(
            {
                **entry,
                "path": directory,
                "frames_path": frame_directory,
                "framesFps": fps,
                "segments": read_segments(annotations),
            }
        )
    if {entry["split"] for entry in result} != {"train", "validation", "test"}:
        raise ValueError("Manifest needs train, validation and test sources")
    return result


def prepare_manifest(root: Path, output: Path) -> dict:
    """Reuse frozen source roles; never derive roles from a random frame split."""
    training = json.loads(
        (root / "ml/benchmarks/simple-pendulum-model1-training-v3.json").read_text(
            encoding="utf-8"
        )
    )
    benchmark = json.loads(
        (root / "ml/benchmarks/simple-pendulum-v1.json").read_text(encoding="utf-8")
    )
    entries = []
    for item in training["builtInDatasets"] + training["extraDatasets"]:
        directory = item["directory"]
        source = SOURCE_PATTERN.search(directory)
        if not source:
            raise ValueError(f"No original video source id: {directory}")
        entries.append(
            {
                "id": Path(directory).name,
                "directory": directory,
                "sourceId": source.group(),
                "split": item.get("role", "train"),
                "annotationSha256": item["annotationSha256"],
                "framesFps": 5,
                "framesDirectory": "operation_frames_5fps"
                if Path(directory).name == "BV1Zo4y1d7qV"
                else "frames_5fps",
            }
        )
    for item in benchmark["datasets"]:
        if item["roles"].get("model1") == "independent-test":
            entries.append(
                {
                    "id": item["id"],
                    "directory": item["directory"],
                    "sourceId": item["sourceId"],
                    "split": "test",
                    "annotationSha256": item["annotationSha256"],
                    "framesFps": 5,
                }
            )
    document = {
        "schemaVersion": 1,
        "task": "simple-pendulum-semantic-actions",
        "labels": LABELS,
        "notes": "Historical public-video test, not a newly collected blind classroom test.",
        "datasets": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Validate before publishing the manifest.
    pending = output.with_suffix(".pending.json")
    pending.write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        load_manifest(pending, root)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return document


def build_samples(
    manifest: list[dict],
    *,
    frames_per_clip: int = 3,
    window_seconds: float = 1.2,
    stride_seconds: float = 2.0,
) -> list[dict]:
    if frames_per_clip < 2 or not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Need at least two frames and a positive finite window")
    if not math.isfinite(stride_seconds) or stride_seconds <= 0:
        raise ValueError("stride_seconds must be positive and finite")
    samples = []
    for entry in manifest:
        fps = entry["framesFps"]
        span = round(window_seconds * fps) - 1
        if span < frames_per_clip - 1:
            raise ValueError("Window has too few distinct frames")
        frame_index = {
            int(path.stem.split("_")[-1]): path
            for path in entry["frames_path"].glob("frame_*.jpg")
        }
        if not frame_index:
            raise FileNotFoundError(f"No frame images: {entry['path']}")
        for segment in entry["segments"]:
            # The installed baseline consumes 12 observed frames at 10 FPS.
            # Keep the comparison causal, without fabricated initial padding.
            first = max(
                math.ceil(segment["start_s"] * fps - 1e-7) + span,
                math.ceil((segment["start_s"] + 1.1) * fps - 1e-7),
            )
            last = math.ceil(segment["end_s"] * fps - 1e-7)
            for endpoint in range(first, last, max(1, round(stride_seconds * fps))):
                indices = [
                    endpoint - span + round(span * i / (frames_per_clip - 1))
                    for i in range(frames_per_clip)
                ]
                if any(index not in frame_index for index in indices):
                    raise FileNotFoundError(
                        f"Missing sampled frame in {entry['path']}: {indices}"
                    )
                samples.append(
                    {
                        "id": f"{entry['id']}:{endpoint}",
                        "dataset_id": entry["id"],
                        "source_id": entry["sourceId"],
                        "split": entry["split"],
                        "start_s": indices[0] / fps,
                        "end_s": endpoint / fps,
                        "label_id": segment["label_id"],
                        "frames": [str(frame_index[index]) for index in indices],
                    }
                )
    if not samples:
        raise ValueError("No clips fit inside annotated intervals")
    return samples


def cache_signature(frame: Path, protocol: dict) -> str:
    encoded = json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded + b"\0" + digest(frame).encode("ascii")).hexdigest()
