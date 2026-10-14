from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from laboratory_monitoring.constants import (
    BLENDSHAPE_NAMES,
    EMOTION_CLASSES,
    SAFETY_CLASSES,
)


EMOTION_SIGNALS = {
    "calm": {"_neutral": 0.85},
    "happy": {
        "mouthSmileLeft": 0.88,
        "mouthSmileRight": 0.88,
        "cheekSquintLeft": 0.62,
        "cheekSquintRight": 0.62,
    },
    "surprised": {
        "jawOpen": 0.82,
        "eyeWideLeft": 0.72,
        "eyeWideRight": 0.72,
        "browInnerUp": 0.66,
    },
    "tense": {
        "browDownLeft": 0.72,
        "browDownRight": 0.72,
        "mouthPressLeft": 0.66,
        "mouthPressRight": 0.66,
        "eyeSquintLeft": 0.55,
        "eyeSquintRight": 0.55,
    },
    "uncomfortable": {
        "mouthFrownLeft": 0.78,
        "mouthFrownRight": 0.78,
        "browInnerUp": 0.54,
        "mouthShrugLower": 0.48,
    },
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent / "laboratory_monitoring" / "demo"
    parser = argparse.ArgumentParser(description="Create synthetic smoke-test data.")
    parser.add_argument("--output", type=Path, default=root)
    return parser.parse_args()


def write_emotion_features(output: Path) -> Path:
    rng = np.random.default_rng(42)
    destination = output / "emotion-features.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source",
        "split",
        "label",
        "timestamp_ms",
        "face_index",
        *BLENDSHAPE_NAMES,
    ]
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for class_index, label in enumerate(EMOTION_CLASSES):
            for split, count in (("train", 24), ("val", 8)):
                for sample_index in range(count):
                    values = np.clip(
                        rng.normal(0.04, 0.025, len(BLENDSHAPE_NAMES)), 0, 1
                    )
                    for name, center in EMOTION_SIGNALS[label].items():
                        values[BLENDSHAPE_NAMES.index(name)] = np.clip(
                            rng.normal(center, 0.06), 0, 1
                        )
                    row = {
                        "source": f"demo-person-{split}-{class_index}",
                        "split": split,
                        "label": label,
                        "timestamp_ms": sample_index * 250,
                        "face_index": 0,
                    }
                    row.update(
                        {
                            name: f"{float(value):.7f}"
                            for name, value in zip(BLENDSHAPE_NAMES, values)
                        }
                    )
                    writer.writerow(row)
    return destination


def write_safety_dataset(output: Path) -> Path:
    root = output / "safety"
    rng = np.random.default_rng(7)
    for split, count in (("train", 16), ("val", 6)):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image = rng.integers(18, 52, (320, 320, 3), dtype=np.uint8)
            annotations: list[str] = []
            if index % 3 != 2:
                x1, y1, x2, y2 = 28, 80, 142, 220
                cv2.rectangle(image, (x1, y1), (x2, y2), (60, 205, 100), -1)
                annotations.append("0 0.265625 0.468750 0.356250 0.437500")
            if index % 3 != 1:
                x1, y1, x2, y2 = 190, 95, 274, 240
                cv2.rectangle(image, (x1, y1), (x2, y2), (220, 130, 55), -1)
                cv2.rectangle(image, (274, 125), (298, 195), (220, 130, 55), 10)
                annotations.append("1 0.725000 0.523438 0.337500 0.453125")
            stem = f"demo_{split}_{index:03d}"
            if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), image):
                raise RuntimeError("failed to write demo image")
            (label_dir / f"{stem}.txt").write_text(
                "\n".join(annotations) + ("\n" if annotations else ""),
                encoding="utf-8",
            )
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {root.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                *[f"  {index}: {name}" for index, name in enumerate(SAFETY_CLASSES)],
                "",
            ]
        ),
        encoding="utf-8",
    )
    return data_yaml


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    emotion = write_emotion_features(output)
    safety = write_safety_dataset(output)
    print(
        json.dumps(
            {"emotionFeatures": str(emotion), "safetyData": str(safety)},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

