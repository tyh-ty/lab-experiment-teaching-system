from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import time
import urllib.request
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from laboratory_monitoring.constants import (
    POSTURE_CLASSES,
    POSTURE_FEATURE_NAMES,
    POSTURE_LANDMARK_INDICES,
)


DATASET_URL = (
    "https://zenodo.org/api/records/21360087/files/"
    "posture-monitor-and-fall-detection.zip/content"
)
DATASET_DOI = "10.5281/zenodo.21360087"
DATASET_LICENSE = "CC BY 4.0"

UPRIGHT_FILES = {
    "sit.jpg",
    "sit3.jpg",
    "sit4.jpg",
    "sitting-up3.jpg",
    "sit-hands-up.jpg",
    "sit-monk.jpg",
    "sit-openpose.jpg",
    "sit-openpose-2.jpg",
    "stand.jpg",
    "stand-1.jpg",
    "stand-2.jpg",
    "stand3.jpg",
    "stand4.jpg",
    "stand5.jpg",
    "stand6.jpg",
    "stand7.jpg",
    "stand-arms-out.jpg",
    "stand-arms-raised.jpg",
    "stand-legs-apart.jpg",
    "stand-legs-apart2.jpg",
    "stand-legs-apart3.jpg",
    "stand-legs-apart5.jpg",
    "stand-legs-apart6.jpg",
    "stand-legs-apart7.jpg",
    "stand-legs-apart8.jpg",
    "stand-legs-apart9.jpg",
    "stand-legs-bow2.jpg",
    "stand-legs-bow3.jpg",
    "stand-legs-bow4.jpg",
}

OPERATIONAL_BEND_FILES = {
    "bend.jpg",
    "bend-2.jpg",
    "bend-forward.jpg",
    "bend-proper.jpg",
    "bend-sit-lace-shoes.jpg",
    "bend-touch-toes.jpg",
    "stand-bend-forward.jpg",
    "stand-bend-slightly.jpg",
}

POSTURE_RISK_FILES = {
    "bend-backwards.jpg",
    "bend-lean-back1.jpg",
    "bend-lean-forward1.jpg",
    "sit-back.jpg",
    "sit-bend.jpg",
    "sit-feet-raised-shoulder-down.jpg",
    "sit-fold.jpg",
    "sit-lean-forward.jpg",
    "sit-monk-knee-up-shoulder-down.jpg",
    "sit-shoulder-bent-knee-up.jpg",
    "stand-bend-sideways.jpg",
    "stand-lean-back1.jpg",
    "stand-lean-back2.jpg",
    "stand-lean-back3.jpg",
    "stand-lean-backward.jpg",
    "stand-lean-backward2.jpg",
    "stand-lean-backward3.jpg",
    "stand-lean-forward.jpg",
    "stand-lean-forward1.jpg",
    "stand-lean-forward2.jpg",
    "stand-lean-forward3.jpg",
    "stand-lean-side1.jpg",
}

LABEL_FILES = {
    "upright": UPRIGHT_FILES,
    "operational-bend": OPERATIONAL_BEND_FILES,
    "posture-risk": POSTURE_RISK_FILES,
}


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build MediaPipe posture features from a CC BY posture dataset."
    )
    parser.add_argument("--dataset-url", default=DATASET_URL)
    parser.add_argument(
        "--model",
        type=Path,
        default=workspace
        / "projects"
        / "public"
        / "models"
        / "mediapipe"
        / "pose_landmarker.task",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "ml" / "data" / "lab_monitor" / "posture-ccby",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.25)
    parser.add_argument("--train-augmentations", type=int, default=7)
    parser.add_argument("--visibility-threshold", type=float, default=0.35)
    parser.add_argument("--block-size", type=int, default=1024 * 1024)
    return parser.parse_args()


class CachedHttpRangeReader(io.RawIOBase):
    def __init__(
        self,
        url: str,
        size: int,
        block_size: int = 1024 * 1024,
        max_blocks: int = 48,
    ) -> None:
        super().__init__()
        self.url = url
        self.size = size
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.position = 0
        self.blocks: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = min(position, self.size)
        return self.position

    def _fetch_block(self, index: int) -> bytes:
        cached = self.blocks.get(index)
        if cached is not None:
            self.blocks.move_to_end(index)
            return cached
        start = index * self.block_size
        end = min(self.size - 1, start + self.block_size - 1)
        request = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": "experiment-teaching-posture-builder/1.0",
            },
        )
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status != 206:
                        raise RuntimeError(
                            f"range request returned HTTP {response.status}"
                        )
                    value = response.read()
                expected = end - start + 1
                if len(value) != expected:
                    raise RuntimeError(
                        f"range request returned {len(value)} bytes, expected {expected}"
                    )
                self.blocks[index] = value
                self.blocks.move_to_end(index)
                while len(self.blocks) > self.max_blocks:
                    self.blocks.popitem(last=False)
                return value
            except Exception as error:  # pragma: no cover - network retry path
                last_error = error
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"failed to read remote ZIP block {index}") from last_error

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0:
            block_index = self.position // self.block_size
            block_offset = self.position % self.block_size
            block = self._fetch_block(block_index)
            take = min(remaining, len(block) - block_offset)
            chunks.append(block[block_offset : block_offset + take])
            self.position += take
            remaining -= take
        return b"".join(chunks)


def remote_size(url: str) -> int:
    request = urllib.request.Request(
        url,
        headers={
            "Range": "bytes=0-0",
            "User-Agent": "experiment-teaching-posture-builder/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.status != 206 or "/" not in content_range:
            raise RuntimeError("dataset server does not support HTTP Range")
        return int(content_range.rsplit("/", 1)[1])


def image_label(filename: str) -> str | None:
    for label, filenames in LABEL_FILES.items():
        if filename in filenames:
            return label
    return None


def load_cached_selected(images_dir: Path) -> list[tuple[str, str, bytes]]:
    selected: list[tuple[str, str, bytes]] = []
    for label, filenames in LABEL_FILES.items():
        for filename in sorted(filenames):
            matches = sorted(images_dir.glob(f"*__{label}__{filename}"))
            if not matches:
                return []
            selected.append((f"train/pose/{filename}", label, matches[0].read_bytes()))
    return selected


def split_sources(
    sources_by_label: dict[str, list[str]], seed: int, validation_ratio: float
) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for label_index, label in enumerate(POSTURE_CLASSES):
        sources = sorted(sources_by_label[label])
        rng = random.Random(seed + label_index * 101)
        rng.shuffle(sources)
        validation_count = max(2, round(len(sources) * validation_ratio))
        validation_count = min(validation_count, len(sources) - 1)
        for index, source in enumerate(sources):
            assignments[source] = "val" if index < validation_count else "train"
    return assignments


def valid_point(point: object, visibility_threshold: float) -> bool:
    return bool(
        point
        and math.isfinite(float(point.x))
        and math.isfinite(float(point.y))
        and -0.08 <= float(point.x) <= 1.08
        and -0.08 <= float(point.y) <= 1.08
        and float(point.visibility or 0) >= visibility_threshold
    )


def midpoint(first: object, second: object) -> tuple[float, float, float]:
    return (
        (float(first.x) + float(second.x)) / 2,
        (float(first.y) + float(second.y)) / 2,
        (float(first.z) + float(second.z)) / 2,
    )


def feature_vector(
    landmarks: list[object], visibility_threshold: float
) -> list[float] | None:
    required = [landmarks[index] for index in (11, 12, 23, 24)]
    if not all(valid_point(point, visibility_threshold) for point in required):
        return None
    left_shoulder, right_shoulder, left_hip, right_hip = required
    shoulder = midpoint(left_shoulder, right_shoulder)
    hip = midpoint(left_hip, right_hip)
    shoulder_width = math.hypot(
        float(left_shoulder.x) - float(right_shoulder.x),
        float(left_shoulder.y) - float(right_shoulder.y),
    )
    hip_width = math.hypot(
        float(left_hip.x) - float(right_hip.x),
        float(left_hip.y) - float(right_hip.y),
    )
    torso_dx = shoulder[0] - hip[0]
    torso_dy = hip[1] - shoulder[1]
    torso_length = math.hypot(torso_dx, torso_dy)
    body_width = max(shoulder_width, hip_width)
    if body_width < 0.01 or torso_length < 0.025:
        return None
    scale = max(body_width, torso_length, 0.05)

    values: list[float] = []
    for index in POSTURE_LANDMARK_INDICES:
        point = landmarks[index]
        visibility = float(point.visibility or 0)
        if valid_point(point, 0.1):
            values.extend(
                [
                    (float(point.x) - hip[0]) / scale,
                    (float(point.y) - hip[1]) / scale,
                    (float(point.z) - hip[2]) / scale,
                    visibility,
                ]
            )
        else:
            values.extend([0.0, 0.0, 0.0, 0.0])

    nose = landmarks[0]
    left_ear = landmarks[7]
    right_ear = landmarks[8]
    if valid_point(nose, visibility_threshold):
        head = (float(nose.x), float(nose.y), float(nose.z))
    elif valid_point(left_ear, visibility_threshold) and valid_point(
        right_ear, visibility_threshold
    ):
        head = midpoint(left_ear, right_ear)
    else:
        head = shoulder
    lean_angle = math.atan2(torso_dx, max(0.001, torso_dy)) * (180 / math.pi)
    torso_compression = torso_dy / max(0.025, body_width)
    head_elevation = (shoulder[1] - head[1]) / max(0.025, torso_length)
    head_offset = (head[0] - shoulder[0]) / max(0.025, torso_length)
    forward_depth = (hip[2] - shoulder[2]) / max(0.05, body_width)
    shoulder_slope = (
        float(right_shoulder.y) - float(left_shoulder.y)
    ) / max(0.02, shoulder_width)
    hip_slope = (float(right_hip.y) - float(left_hip.y)) / max(0.02, hip_width)
    values.extend(
        [
            torso_dx / scale,
            torso_dy / scale,
            lean_angle / 90,
            torso_compression,
            head_elevation,
            head_offset,
            forward_depth,
            shoulder_slope,
            hip_slope,
        ]
    )
    if len(values) != len(POSTURE_FEATURE_NAMES):
        raise RuntimeError("posture feature definition length mismatch")
    if not np.all(np.isfinite(values)):
        return None
    return values


def augment_landmarks(
    landmarks: list[object], rng: np.random.Generator, variant: int
) -> list[object]:
    result = []
    mirror = variant % 2 == 1
    angle = math.radians(float(rng.uniform(-4, 4)))
    image_scale = float(rng.uniform(0.96, 1.04))
    translate_x = float(rng.uniform(-0.015, 0.015))
    translate_y = float(rng.uniform(-0.015, 0.015))
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    for point in landmarks:
        x = float(point.x)
        y = float(point.y)
        if mirror:
            x = 1 - x
        centered_x = (x - 0.5) * image_scale
        centered_y = (y - 0.5) * image_scale
        rotated_x = centered_x * cos_angle - centered_y * sin_angle
        rotated_y = centered_x * sin_angle + centered_y * cos_angle
        result.append(
            type(
                "AugmentedLandmark",
                (),
                {
                    "x": rotated_x + 0.5 + translate_x + float(rng.normal(0, 0.0025)),
                    "y": rotated_y + 0.5 + translate_y + float(rng.normal(0, 0.0025)),
                    "z": float(point.z) * image_scale + float(rng.normal(0, 0.003)),
                    "visibility": float(point.visibility or 0),
                },
            )()
        )
    return result


def make_contact_sheet(
    rows: list[tuple[str, str, str, np.ndarray]], destination: Path
) -> None:
    thumb_width = 240
    thumb_height = 180
    columns = 4
    rows_count = math.ceil(len(rows) / columns)
    sheet = np.full(
        (rows_count * (thumb_height + 42), columns * thumb_width, 3),
        245,
        dtype=np.uint8,
    )
    colors = {
        "upright": (40, 150, 60),
        "operational-bend": (30, 150, 220),
        "posture-risk": (40, 40, 220),
    }
    for index, (source, split, label, image) in enumerate(rows):
        row = index // columns
        column = index % columns
        height, width = image.shape[:2]
        scale = min(thumb_width / width, thumb_height / height)
        resized = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        x = column * thumb_width + (thumb_width - resized.shape[1]) // 2
        y = row * (thumb_height + 42) + (thumb_height - resized.shape[0]) // 2
        sheet[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        label_y = row * (thumb_height + 42) + thumb_height + 16
        cv2.putText(
            sheet,
            f"{split} {label}",
            (column * thumb_width + 6, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            colors[label],
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            sheet,
            Path(source).name[:30],
            (column * thumb_width + 6, label_y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (50, 50, 50),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(destination), sheet)


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if not 0.1 <= args.validation_ratio <= 0.45:
        raise ValueError("--validation-ratio must be between 0.1 and 0.45")
    if args.train_augmentations < 0:
        raise ValueError("--train-augmentations must be non-negative")
    model = args.model.resolve()
    output_dir = args.output_dir.resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Pose Landmarker model not found: {model}")
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    expected_count = sum(len(values) for values in LABEL_FILES.values())
    selected = load_cached_selected(images_dir)
    input_mode = "local-cache"
    if len(selected) == expected_count:
        previous_summary = output_dir / "summary.json"
        previous = (
            json.loads(previous_summary.read_text(encoding="utf-8"))
            if previous_summary.is_file()
            else {}
        )
        size = int(previous.get("dataset", {}).get("remoteZipBytes", 0))
    else:
        input_mode = "remote-range"
        size = remote_size(args.dataset_url)
        reader = CachedHttpRangeReader(
            args.dataset_url, size=size, block_size=args.block_size
        )
        selected = []
        with zipfile.ZipFile(reader) as archive:
            for info in archive.infolist():
                if info.is_dir() or not info.filename.startswith("train/pose/"):
                    continue
                filename = Path(info.filename).name
                label = image_label(filename)
                if label is None:
                    continue
                selected.append((info.filename, label, archive.read(info)))
    if len(selected) != expected_count:
        found = {Path(source).name for source, _, _ in selected}
        expected = set().union(*LABEL_FILES.values())
        raise RuntimeError(
            f"selected {len(selected)}/{expected_count} images; missing {sorted(expected - found)}"
        )

    sources_by_label = {
        label: [source for source, current, _ in selected if current == label]
        for label in POSTURE_CLASSES
    }
    assignments = split_sources(
        sources_by_label, args.seed, args.validation_ratio
    )
    rng = np.random.default_rng(args.seed)
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
    )

    feature_rows: list[dict[str, object]] = []
    contact_rows: list[tuple[str, str, str, np.ndarray]] = []
    missed: list[str] = []
    with PoseLandmarker.create_from_options(options) as landmarker:
        for source, label, image_bytes in sorted(selected):
            image = cv2.imdecode(
                np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if image is None:
                missed.append(f"decode:{source}")
                continue
            split = assignments[source]
            image_path = images_dir / f"{split}__{label}__{Path(source).name}"
            image_path.write_bytes(image_bytes)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
            if not result.pose_landmarks:
                missed.append(f"pose:{source}")
                continue
            landmarks = list(result.pose_landmarks[0])
            base_features = feature_vector(landmarks, args.visibility_threshold)
            if base_features is None:
                missed.append(f"features:{source}")
                continue
            contact_rows.append((source, split, label, image))
            variants = 1 + (args.train_augmentations if split == "train" else 0)
            for variant in range(variants):
                current_landmarks = (
                    landmarks
                    if variant == 0
                    else augment_landmarks(landmarks, rng, variant)
                )
                features = feature_vector(
                    current_landmarks, args.visibility_threshold
                )
                if features is None:
                    continue
                feature_rows.append(
                    {
                        "source": source,
                        "split": split,
                        "label": label,
                        "variant": variant,
                        **dict(zip(POSTURE_FEATURE_NAMES, features)),
                    }
                )

    if not feature_rows:
        raise RuntimeError("no posture features were extracted")
    features_path = output_dir / "posture-features.csv"
    with features_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "source",
                "split",
                "label",
                "variant",
                *POSTURE_FEATURE_NAMES,
            ],
        )
        writer.writeheader()
        writer.writerows(feature_rows)

    contact_sheet = output_dir / "contact-sheet.jpg"
    make_contact_sheet(contact_rows, contact_sheet)
    source_counts = Counter(
        f"{assignments[source]}:{label}" for source, label, _ in selected
    )
    extracted_source_counts = Counter(
        f"{split}:{label}" for _, split, label, _ in contact_rows
    )
    row_counts = Counter(
        f"{row['split']}:{row['label']}" for row in feature_rows
    )
    source_split_sets: dict[str, set[str]] = {}
    for row in feature_rows:
        source_split_sets.setdefault(str(row["source"]), set()).add(str(row["split"]))
    leaked = sorted(
        source for source, splits in source_split_sets.items() if len(splits) > 1
    )
    if leaked:
        raise RuntimeError(f"source leakage detected: {leaked}")
    summary = {
        "schemaVersion": 1,
        "dataset": {
            "title": "Fall Detection and Posture Classification Dataset",
            "doi": DATASET_DOI,
            "license": DATASET_LICENSE,
            "url": args.dataset_url,
            "remoteZipBytes": size,
            "scope": "selected static pose images only",
            "inputMode": input_mode,
        },
        "labelPolicy": {
            "upright": sorted(UPRIGHT_FILES),
            "operational-bend": sorted(OPERATIONAL_BEND_FILES),
            "posture-risk": sorted(POSTURE_RISK_FILES),
        },
        "splitPolicy": "stratified source-image split before augmentation",
        "seed": args.seed,
        "validationRatio": args.validation_ratio,
        "trainAugmentationsPerSource": args.train_augmentations,
        "selectedSourceCounts": dict(sorted(source_counts.items())),
        "extractedSourceCounts": dict(sorted(extracted_source_counts.items())),
        "featureRowCounts": dict(sorted(row_counts.items())),
        "featureCount": len(POSTURE_FEATURE_NAMES),
        "missed": missed,
        "sourceLeakage": leaked,
        "artifacts": {
            "features": str(features_path),
            "contactSheet": str(contact_sheet),
            "images": str(images_dir),
        },
        "independentPersonEvaluation": False,
        "independentLaboratoryEvaluation": False,
        "warning": (
            "This public baseline contains one consenting subject and is not "
            "an independent laboratory-camera accuracy estimate."
        ),
    }
    summary_path = output_dir / "summary.json"
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
