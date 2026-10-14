from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from laboratory_monitoring.constants import SAFETY_CLASSES


CLASS_DESCRIPTION_URL = (
    "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
)
VALIDATION_ANNOTATION_URL = (
    "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
)
VALIDATION_IMAGE_URL = (
    "https://s3.amazonaws.com/open-images-dataset/validation/{image_id}.jpg"
)
TARGET_LABELS = {
    "/m/0174n1": 0,  # Glove
    "/m/02jvh9": 1,  # Mug
    "/m/02p5f1q": 1,  # Coffee cup
}


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build a real-image Open Images seed dataset for safety detection."
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=workspace / "ml" / "cache" / "openimages",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace / "ml" / "data" / "lab_monitor" / "safety-public-seed",
    )
    parser.add_argument("--max-glove-images", type=int, default=72)
    parser.add_argument("--max-drink-images", type=int, default=120)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument(
        "--negative-data",
        type=Path,
        default=workspace / "ml" / "data" / "lab_equipment_yolo_reviewed",
        help="Existing leakage-safe lab dataset whose images become empty-label negatives.",
    )
    parser.add_argument("--max-train-negatives", type=int, default=64)
    parser.add_argument("--max-val-negatives", type=int, default=24)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def download(url: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "lab-monitor-data/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    temporary.replace(destination)


def stable_value(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 2**32


def valid_box(row: dict[str, str]) -> bool:
    return (
        row.get("LabelName") in TARGET_LABELS
        and row.get("IsGroupOf") == "0"
        and row.get("IsDepiction") == "0"
        and float(row["XMax"]) > float(row["XMin"])
        and float(row["YMax"]) > float(row["YMin"])
    )


def yolo_line(row: dict[str, str]) -> str:
    x_min = float(row["XMin"])
    x_max = float(row["XMax"])
    y_min = float(row["YMin"])
    y_max = float(row["YMax"])
    return (
        f"{TARGET_LABELS[row['LabelName']]} "
        f"{(x_min + x_max) / 2:.7f} {(y_min + y_max) / 2:.7f} "
        f"{x_max - x_min:.7f} {y_max - y_min:.7f}"
    )


def write_contact_sheet(
    output: Path, selected: list[str], metadata: dict[str, dict[str, object]]
) -> Path:
    columns = 5
    tile_width = 240
    tile_height = 205
    preview_ids = selected[: min(50, len(selected))]
    rows = (len(preview_ids) + columns - 1) // columns
    import numpy as np

    sheet = np.full((rows * tile_height, columns * tile_width, 3), 242, dtype=np.uint8)
    for index, image_id in enumerate(preview_ids):
        info = metadata[image_id]
        image = cv2.imread(str(info["destination"]))
        if image is None:
            continue
        scale = min((tile_width - 16) / image.shape[1], (tile_height - 36) / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        column = index % columns
        row_index = index // columns
        x = column * tile_width + (tile_width - resized.shape[1]) // 2
        y = row_index * tile_height + 5
        sheet[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        label = f"{info['split']} g={info['gloves']} d={info['drinks']}"
        cv2.putText(
            sheet,
            label,
            (column * tile_width + 8, row_index * tile_height + tile_height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (28, 48, 56),
            1,
            cv2.LINE_AA,
        )
    destination = output / "contact-sheet.jpg"
    if not cv2.imwrite(str(destination), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise RuntimeError(f"failed to write contact sheet: {destination}")
    return destination


def main() -> None:
    args = parse_args()
    if args.max_glove_images <= 0 or args.max_drink_images <= 0:
        raise ValueError("image limits must be positive")
    if not 0 < args.validation_ratio < 0.5:
        raise ValueError("--validation-ratio must be between 0 and 0.5")
    cache = args.cache.resolve()
    descriptions = cache / "class-descriptions-boxable.csv"
    annotations = cache / "validation-annotations-bbox.csv"
    download(CLASS_DESCRIPTION_URL, descriptions)
    download(VALIDATION_ANNOTATION_URL, annotations)

    display_names: dict[str, str] = {}
    with descriptions.open("r", encoding="utf-8", newline="") as stream:
        for label_name, display_name in csv.reader(stream):
            display_names[label_name] = display_name

    boxes_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    images_by_class: dict[int, set[str]] = defaultdict(set)
    with annotations.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not valid_box(row):
                continue
            image_id = row["ImageID"]
            class_id = TARGET_LABELS[row["LabelName"]]
            boxes_by_image[image_id].append(row)
            images_by_class[class_id].add(image_id)

    selected: set[str] = set()
    limits = {0: args.max_glove_images, 1: args.max_drink_images}
    for class_id, image_ids in images_by_class.items():
        ranked = sorted(image_ids, key=lambda value: (stable_value(f"rank:{value}"), value))
        selected.update(ranked[: limits[class_id]])
    selected_ids = sorted(selected, key=lambda value: (stable_value(f"order:{value}"), value))

    output = args.output.resolve()
    if output.exists() and args.overwrite:
        shutil.rmtree(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty; use --overwrite: {output}")
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    metadata: dict[str, dict[str, object]] = {}
    attribution_rows: list[dict[str, object]] = []
    for image_id in selected_ids:
        split = "val" if stable_value(f"split:{image_id}") < args.validation_ratio else "train"
        destination = output / "images" / split / f"{image_id}.jpg"
        download(VALIDATION_IMAGE_URL.format(image_id=image_id), destination)
        if cv2.imread(str(destination)) is None:
            destination.unlink(missing_ok=True)
            continue
        boxes = boxes_by_image[image_id]
        label_destination = output / "labels" / split / f"{image_id}.txt"
        label_destination.write_text(
            "\n".join(yolo_line(row) for row in boxes) + "\n", encoding="utf-8"
        )
        gloves = sum(TARGET_LABELS[row["LabelName"]] == 0 for row in boxes)
        drinks = sum(TARGET_LABELS[row["LabelName"]] == 1 for row in boxes)
        counts[f"{split}:images"] += 1
        counts[f"{split}:gloves"] += gloves
        counts[f"{split}:drinks"] += drinks
        metadata[image_id] = {
            "split": split,
            "gloves": gloves,
            "drinks": drinks,
            "destination": destination,
        }
        attribution_rows.append(
            {
                "image_id": image_id,
                "split": split,
                "source_url": VALIDATION_IMAGE_URL.format(image_id=image_id),
                "open_images_labels": ";".join(
                    sorted({display_names[row["LabelName"]] for row in boxes})
                ),
                "glove_boxes": gloves,
                "drink_boxes": drinks,
            }
        )

    negative_root = args.negative_data.resolve()
    for split, limit in (
        ("train", args.max_train_negatives),
        ("val", args.max_val_negatives),
    ):
        negative_source = negative_root / "images" / split
        if not negative_source.is_dir():
            continue
        negative_images = sorted(
            (
                path
                for path in negative_source.iterdir()
                if path.is_file() and path.suffix.lower() in {".jpeg", ".jpg", ".png", ".webp"}
            ),
            key=lambda path: (stable_value(f"negative:{path.name}"), path.name),
        )[:limit]
        for source in negative_images:
            stem = f"lab_negative__{source.stem}"
            destination = output / "images" / split / f"{stem}{source.suffix.lower()}"
            shutil.copy2(source, destination)
            (output / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")
            counts[f"{split}:images"] += 1
            counts[f"{split}:negativeImages"] += 1

    data_yaml = output / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {output.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                *[f"  {index}: {name}" for index, name in enumerate(SAFETY_CLASSES)],
                "",
            ]
        ),
        encoding="utf-8",
    )
    attribution = output / "open-images-attribution.csv"
    with attribution.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(attribution_rows[0]))
        writer.writeheader()
        writer.writerows(attribution_rows)
    contact_sheet = write_contact_sheet(output, selected_ids, metadata)
    summary = {
        "dataset": str(data_yaml),
        "source": "Open Images V5 validation bounding boxes and images",
        "license": {
            "annotations": "CC BY 4.0",
            "images": "See each Open Images image attribution; commonly CC BY 2.0",
            "attribution": str(attribution),
        },
        "counts": dict(sorted(counts.items())),
        "contactSheet": str(contact_sheet),
        "limitations": [
            "The glove class is generic and includes non-laboratory gloves.",
            "The drink class is seeded from Mug and Coffee cup, not generic bottles.",
            "This seed set is not a substitute for independent laboratory-camera validation.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
