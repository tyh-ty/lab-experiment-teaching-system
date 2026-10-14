from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from laboratory_monitoring.constants import BLENDSHAPE_NAMES, EMOTION_METADATA_COLUMNS


FER_LABELS = {
    0: ("angry", "tense"),
    1: ("disgust", "uncomfortable"),
    2: ("fear", "tense"),
    3: ("happy", "happy"),
    4: ("sad", "uncomfortable"),
    5: ("surprise", "surprised"),
    6: ("neutral", "calm"),
}


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build five-class MediaPipe blendshape features from CC0 FER2013."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=workspace / "ml" / "cache" / "fer2013-cc0.zip",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=workspace
        / "projects"
        / "public"
        / "models"
        / "mediapipe"
        / "face_landmarker.task",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace
        / "ml"
        / "data"
        / "lab_monitor"
        / "emotion-fer2013-features.csv",
    )
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--val-per-class", type=int, default=250)
    parser.add_argument("--min-face-confidence", type=float, default=0.2)
    return parser.parse_args()


def original_quotas(per_class: int) -> dict[int, int]:
    return {
        0: per_class // 2,
        1: per_class // 3,
        2: per_class - per_class // 2,
        3: per_class,
        4: per_class - per_class // 3,
        5: per_class,
        6: per_class,
    }


def prepared_image(pixels: str) -> np.ndarray:
    values = np.fromstring(pixels, dtype=np.uint8, sep=" ")
    if values.size != 48 * 48:
        raise ValueError(f"FER2013 row contains {values.size} pixels instead of 2304")
    gray = values.reshape(48, 48)
    resized = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(resized, 64, 64, 64, 64, cv2.BORDER_REPLICATE)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)


def main() -> None:
    args = parse_args()
    archive = args.archive.resolve()
    model = args.model.resolve()
    output = args.output.resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"FER2013 archive not found: {archive}")
    if not model.is_file():
        raise FileNotFoundError(f"Face Landmarker model not found: {model}")
    if args.train_per_class <= 0 or args.val_per_class <= 0:
        raise ValueError("sample limits must be positive")

    requested = {
        "train": original_quotas(args.train_per_class),
        "val": original_quotas(args.val_per_class),
    }
    attempted: Counter[str] = Counter()
    accepted: Counter[str] = Counter()
    missed: Counter[str] = Counter()
    fieldnames = [*EMOTION_METADATA_COLUMNS, *BLENDSHAPE_NAMES]
    output.parent.mkdir(parents=True, exist_ok=True)

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=args.min_face_confidence,
        min_face_presence_confidence=args.min_face_confidence,
        output_face_blendshapes=True,
    )

    with output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        with zipfile.ZipFile(archive) as package:
            names = package.namelist()
            csv_name = next((name for name in names if name.lower().endswith(".csv")), None)
            if csv_name is None:
                raise FileNotFoundError("FER2013 CSV not found in archive")
            with io.TextIOWrapper(package.open(csv_name), encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                required = {"emotion", "pixels", "Usage"}
                if not required.issubset(reader.fieldnames or []):
                    raise ValueError("FER2013 CSV columns are invalid")
                with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
                    for row_index, row in enumerate(reader):
                        usage = row["Usage"].strip()
                        if usage == "Training":
                            split = "train"
                        elif usage == "PublicTest":
                            split = "val"
                        else:
                            continue
                        original_id = int(row["emotion"])
                        original_name, target_label = FER_LABELS[original_id]
                        quota = requested[split][original_id]
                        quota_key = f"{split}:{original_name}:attempted"
                        if attempted[quota_key] >= quota:
                            continue
                        attempted[quota_key] += 1
                        rgb = prepared_image(row["pixels"])
                        result = landmarker.detect(
                            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        )
                        if not result.face_blendshapes:
                            missed[f"{split}:{target_label}"] += 1
                            continue
                        scores = {
                            item.category_name: float(item.score)
                            for item in result.face_blendshapes[0]
                            if item.category_name
                        }
                        writer.writerow(
                            {
                                "source": f"fer2013://{usage}/{row_index}",
                                "split": split,
                                "label": target_label,
                                "timestamp_ms": 0,
                                "face_index": 0,
                                **{name: scores.get(name, 0.0) for name in BLENDSHAPE_NAMES},
                            }
                        )
                        accepted[f"{split}:{target_label}"] += 1

    summary = {
        "output": str(output),
        "source": "FER2013 from Kaggle dataset deadskull7/fer2013",
        "license": "CC0 Public Domain as declared by the Kaggle dataset",
        "mapping": {
            original_name: target
            for original_name, target in FER_LABELS.values()
        },
        "counts": dict(sorted(accepted.items())),
        "facesNotDetected": dict(sorted(missed.items())),
        "splitPolicy": "FER2013 Training -> train; PublicTest -> val; PrivateTest excluded",
        "limitations": [
            "FER2013 labels are facial-expression categories, not laboratory-context states.",
            "Angry and fear map to tense; disgust and sad map to uncomfortable.",
            "These metrics are a public-expression baseline, not independent laboratory-camera accuracy.",
        ],
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
