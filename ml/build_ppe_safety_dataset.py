from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from laboratory_monitoring.constants import SAFETY_CLASSES


IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Combine CC0 PPE glove boxes with cup and laboratory-negative data."
    )
    parser.add_argument(
        "--ppe-zip",
        type=Path,
        default=workspace / "ml" / "cache" / "ppe-covid19.zip",
    )
    parser.add_argument(
        "--cup-data",
        type=Path,
        default=workspace
        / "ml"
        / "data"
        / "lab_monitor"
        / "safety-public-seed",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace
        / "ml"
        / "data"
        / "lab_monitor"
        / "safety-ppe-seed",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_entry_for_xml(
    archive: zipfile.ZipFile, xml_name: str, root: ET.Element
) -> str:
    folder = str(Path(xml_name).parent).replace("\\", "/")
    filename = (root.findtext("filename") or "").strip()
    candidates = []
    if filename:
        candidates.append(f"{folder}/{filename}")
    stem = str(Path(xml_name).with_suffix(""))
    candidates.extend(f"{stem}{suffix}" for suffix in IMAGE_SUFFIXES)
    names = set(archive.namelist())
    for candidate in candidates:
        if candidate in names:
            return candidate
    raise FileNotFoundError(f"image for annotation not found: {xml_name}")


def glove_labels(root: ET.Element) -> list[str]:
    size = root.find("size")
    if size is None:
        return []
    width = float(size.findtext("width") or 0)
    height = float(size.findtext("height") or 0)
    if width <= 0 or height <= 0:
        return []
    labels: list[str] = []
    for item in root.findall("object"):
        if (item.findtext("name") or "").strip().lower() != "gloves":
            continue
        box = item.find("bndbox")
        if box is None:
            continue
        x_min = max(0.0, float(box.findtext("xmin") or 0))
        y_min = max(0.0, float(box.findtext("ymin") or 0))
        x_max = min(width, float(box.findtext("xmax") or 0))
        y_max = min(height, float(box.findtext("ymax") or 0))
        if x_max <= x_min or y_max <= y_min:
            continue
        labels.append(
            "0 "
            f"{(x_min + x_max) / (2 * width):.7f} "
            f"{(y_min + y_max) / (2 * height):.7f} "
            f"{(x_max - x_min) / width:.7f} "
            f"{(y_max - y_min) / height:.7f}"
        )
    return labels


def write_sample(
    output: Path,
    split: str,
    stem: str,
    suffix: str,
    image_bytes: bytes,
    labels: list[str],
) -> Path:
    image_path = output / "images" / split / f"{stem}{suffix.lower()}"
    label_path = output / "labels" / split / f"{stem}.txt"
    image_path.write_bytes(image_bytes)
    label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
    return image_path


def write_contact_sheet(output: Path, previews: list[tuple[Path, int, str]]) -> Path:
    columns = 5
    tile_width = 240
    tile_height = 190
    rows = (min(50, len(previews)) + columns - 1) // columns
    sheet = np.full((rows * tile_height, columns * tile_width, 3), 242, dtype=np.uint8)
    for index, (path, box_count, split) in enumerate(previews[:50]):
        image = cv2.imread(str(path))
        if image is None:
            continue
        scale = min((tile_width - 16) / image.shape[1], (tile_height - 34) / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        column = index % columns
        row = index // columns
        x = column * tile_width + (tile_width - resized.shape[1]) // 2
        y = row * tile_height + 4
        sheet[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        cv2.putText(
            sheet,
            f"{split} gloves={box_count}",
            (column * tile_width + 8, row * tile_height + tile_height - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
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
    ppe_zip = args.ppe_zip.resolve()
    cup_data = args.cup_data.resolve()
    output = args.output.resolve()
    if not ppe_zip.is_file():
        raise FileNotFoundError(f"PPE archive not found: {ppe_zip}")
    if not cup_data.is_dir():
        raise FileNotFoundError(f"cup dataset not found: {cup_data}")
    if output.exists() and args.overwrite:
        shutil.rmtree(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty; use --overwrite: {output}")
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    image_hash_splits: dict[str, str] = {}
    previews: list[tuple[Path, int, str]] = []
    with zipfile.ZipFile(ppe_zip) as archive:
        xml_names = sorted(
            name
            for name in archive.namelist()
            if name.startswith("dataset/") and name.lower().endswith(".xml")
        )
        for index, xml_name in enumerate(xml_names):
            source_split = Path(xml_name).parts[1]
            split = "train" if source_split == "train" else "val"
            root = ET.fromstring(archive.read(xml_name))
            image_name = image_entry_for_xml(archive, xml_name, root)
            image_bytes = archive.read(image_name)
            image_hash = digest_bytes(image_bytes)
            prior_split = image_hash_splits.get(image_hash)
            if prior_split is not None:
                counts[f"{split}:duplicateImagesSkipped"] += 1
                continue
            image_hash_splits[image_hash] = split
            labels = glove_labels(root)
            suffix = Path(image_name).suffix or ".jpg"
            destination = write_sample(
                output,
                split,
                f"ppe_{index:04d}_{Path(image_name).stem}",
                suffix,
                image_bytes,
                labels,
            )
            counts[f"{split}:images"] += 1
            counts[f"{split}:gloveBoxes"] += len(labels)
            if not labels:
                counts[f"{split}:ppeNegativeImages"] += 1
            else:
                previews.append((destination, len(labels), split))

    for split in ("train", "val"):
        image_root = cup_data / "images" / split
        label_root = cup_data / "labels" / split
        for source in sorted(image_root.iterdir()):
            if not source.is_file() or source.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            annotation = label_root / f"{source.stem}.txt"
            rows = annotation.read_text(encoding="utf-8-sig").splitlines()
            cup_rows = [row for row in rows if row.split() and row.split()[0] == "1"]
            is_lab_negative = source.stem.startswith("lab_negative__") and not rows
            if not cup_rows and not is_lab_negative:
                continue
            image_hash = digest_file(source)
            prior_split = image_hash_splits.get(image_hash)
            if prior_split is not None:
                if prior_split != split:
                    raise ValueError(f"image leakage between train and val: {source}")
                counts[f"{split}:duplicateImagesSkipped"] += 1
                continue
            image_hash_splits[image_hash] = split
            destination = output / "images" / split / f"oi_{source.name}"
            shutil.copy2(source, destination)
            (output / "labels" / split / f"oi_{source.stem}.txt").write_text(
                "\n".join(cup_rows) + ("\n" if cup_rows else ""), encoding="utf-8"
            )
            counts[f"{split}:images"] += 1
            counts[f"{split}:cupBoxes"] += len(cup_rows)
            if is_lab_negative:
                counts[f"{split}:labNegativeImages"] += 1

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
    contact_sheet = write_contact_sheet(output, previews)
    summary = {
        "dataset": str(data_yaml),
        "sources": [
            {
                "name": "COVID-19 PPE Dataset for Object Detection",
                "reference": "ialimustufa/object-detection-for-ppe-covid19-dataset",
                "license": "CC0 Public Domain",
                "usage": "Gloves boxes and PPE images without gloves as hard negatives",
            },
            {
                "name": "Open Images safety public seed",
                "license": "See open-images-attribution.csv in the source dataset",
                "usage": "Mug/Coffee cup boxes and laboratory negatives only",
            },
        ],
        "counts": dict(sorted(counts.items())),
        "contactSheet": str(contact_sheet),
        "leakageCheck": "No identical image hash appears in both train and val.",
        "limitations": [
            "PPE gloves are closer to medical/laboratory gloves but are not an independent laboratory-camera validation set.",
            "Cup positives remain Open Images mugs and coffee cups.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
