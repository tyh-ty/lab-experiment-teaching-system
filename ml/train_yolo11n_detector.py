from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


SEED = 42
EXPORT_IMAGE_SIZE = 640
EXPORT_OPSET = 17
ARCHITECTURE = "yolo11n"
CLASS_NAMES = (
    "pendulum stand",
    "pendulum bob",
    "meter ruler",
    "vernier caliper",
    "stopwatch",
)
DETECTOR_CLASSES = (
    {"id": 0, "prompt": "pendulum stand"},
    {"id": 1, "prompt": "pendulum bob"},
    {"id": 2, "prompt": "meter stick", "aliases": ["meter ruler"]},
    {"id": 3, "prompt": "vernier caliper"},
    {"id": 4, "prompt": "stopwatch"},
)
IMAGE_SUFFIXES = {
    ".bmp",
    ".dng",
    ".heic",
    ".jpeg",
    ".jpg",
    ".mpo",
    ".pfm",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
DEFAULT_WORKERS = 0 if os.name == "nt" else min(8, os.cpu_count() or 1)


@dataclass(frozen=True)
class SplitAudit:
    images: int
    label_files: int
    labeled_images: int
    missing_label_files: int
    instances: dict[str, int]


@dataclass(frozen=True)
class DatasetAudit:
    data_yaml: str
    dataset_root: str
    classes: list[str]
    train: SplitAudit
    val: SplitAudit
    train_val_overlap_images: int = 0
    all_data: SplitAudit | None = None


@dataclass(frozen=True)
class DatasetDefinition:
    data_yaml: Path
    dataset_root: Path
    classes: list[str]
    train_images: tuple[Path, ...]
    val_images: tuple[Path, ...]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    local_weights = project_root / ".conda-yolo" / "weights" / "yolo11n.pt"
    default_model = str(local_weights) if local_weights.is_file() else "yolo11n.pt"

    parser = argparse.ArgumentParser(
        description=(
            "Train a deterministic five-class YOLO11n detector, use either "
            "held-out best-checkpoint evaluation or explicit production all-data "
            "training, export a fixed-shape FP32 ONNX model, and stage browser-ready "
            "artifacts."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="YOLO data.yaml with the five required classes.",
    )
    parser.add_argument(
        "--model",
        default=default_model,
        help=(
            "YOLO11n detect weights or YAML. Ignored when --resume is used. "
            f"Default: {default_model}"
        ),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0 or cpu.")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=(
            "Data-loader workers. Defaults to 0 on Windows for stable, "
            "reproducible process startup."
        ),
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=project_root / "ml" / "runs" / "detect",
        help="Ultralytics run project directory.",
    )
    parser.add_argument("--name", default="lab-equipment-yolo11n")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Resume from CHECKPOINT. With no value, use "
            "PROJECT/NAME/weights/last.pt."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=(
            "Deployment artifact directory. Receives best.pt (standard mode) "
            "or last.pt (production all-data mode), detector.onnx, "
            "metrics-summary.json, and detector-config.json."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Run exactly one epoch while retaining validation, ONNX export, "
            "and artifact checks. Incomplete per-class coverage is warned "
            "instead of rejected."
        ),
    )
    parser.add_argument(
        "--allow-missing-val-classes",
        action="store_true",
        help=(
            "Allow a provisional validation split to omit one or more classes. "
            "Training coverage remains mandatory and the omission is recorded as a warning."
        ),
    )
    parser.add_argument(
        "--production-all-data",
        action="store_true",
        help=(
            "Train on the unique union of the YAML train and val images, disable "
            "independent validation, run the requested epoch count, and export last.pt."
        ),
    )
    parser.add_argument(
        "--allow-train-val-overlap",
        action="store_true",
        help=(
            "Acknowledge that train and val may overlap. This explicit safety "
            "acknowledgement is mandatory with --production-all-data."
        ),
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.imgsz <= 0:
        raise ValueError("--imgsz must be positive")
    if args.batch == 0 or args.batch < -1:
        raise ValueError("--batch must be positive or -1 for Ultralytics auto-batch")
    if args.workers < 0:
        raise ValueError("--workers cannot be negative")
    if not args.name.strip():
        raise ValueError("--name cannot be empty")
    if args.smoke and args.resume is not None:
        raise ValueError("--smoke and --resume cannot be combined")
    if args.production_all_data and not args.allow_train_val_overlap:
        raise ValueError(
            "--production-all-data requires --allow-train-val-overlap to acknowledge "
            "that no independent evaluation split remains"
        )
    if args.production_all_data and args.resume is not None:
        raise ValueError("--production-all-data and --resume cannot be combined")
    if args.production_all_data and args.smoke:
        raise ValueError("--production-all-data and --smoke cannot be combined")
    if args.allow_train_val_overlap and not args.production_all_data:
        raise ValueError(
            "--allow-train-val-overlap is only valid with --production-all-data"
        )


def normalized_names(raw_names: object) -> list[str]:
    if isinstance(raw_names, list) and all(isinstance(item, str) for item in raw_names):
        return list(raw_names)
    if isinstance(raw_names, Mapping):
        indexed: list[tuple[int, str]] = []
        for raw_id, raw_name in raw_names.items():
            if not isinstance(raw_name, str):
                raise ValueError("data.yaml names values must be strings")
            try:
                class_id = int(raw_id)
            except (TypeError, ValueError) as error:
                raise ValueError("data.yaml names keys must be integer class IDs") from error
            indexed.append((class_id, raw_name))
        indexed.sort()
        if [class_id for class_id, _ in indexed] != list(range(len(indexed))):
            raise ValueError("data.yaml class IDs must be contiguous from 0")
        return [name for _, name in indexed]
    raise ValueError("data.yaml names must be a list or ID-to-name mapping")


def resolve_local_path(value: str | os.PathLike[str], base: Path) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(os.fspath(value)))
    path = Path(expanded)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def dataset_entries(raw_value: object, split: str) -> list[str]:
    if isinstance(raw_value, str):
        return [raw_value]
    if isinstance(raw_value, list) and raw_value and all(
        isinstance(item, str) for item in raw_value
    ):
        return list(raw_value)
    raise ValueError(f"data.yaml {split!r} must be a path string or non-empty list")


def read_image_list(list_path: Path, dataset_root: Path) -> list[Path]:
    images: list[Path] = []
    for line_number, raw_line in enumerate(
        list_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        value = raw_line.strip()
        if not value:
            continue
        candidate = Path(os.path.expandvars(os.path.expanduser(value)))
        if not candidate.is_absolute():
            from_list = (list_path.parent / candidate).resolve()
            from_root = (dataset_root / candidate).resolve()
            candidate = from_list if from_list.exists() else from_root
        if candidate.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(
                f"{list_path}:{line_number}: unsupported image path {candidate}"
            )
        images.append(candidate.resolve())
    return images


def collect_images(entries: Sequence[str], dataset_root: Path, split: str) -> list[Path]:
    images: list[Path] = []
    for entry in entries:
        path = resolve_local_path(entry, dataset_root)
        if path.is_dir():
            images.extend(
                item.resolve()
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
            )
        elif path.is_file() and path.suffix.lower() == ".txt":
            images.extend(read_image_list(path, dataset_root))
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path.resolve())
        else:
            raise FileNotFoundError(f"{split} dataset entry does not exist: {path}")

    unique = unique_image_paths(images)
    if not unique:
        raise ValueError(f"{split} split contains no supported images")
    return unique


def unique_image_paths(images: Sequence[Path]) -> list[Path]:
    by_identity: dict[str, Path] = {}
    for image in images:
        resolved = image.resolve()
        by_identity[os.path.normcase(str(resolved))] = resolved
    return sorted(by_identity.values(), key=lambda path: os.path.normcase(str(path)))


def load_dataset_definition(data_yaml: Path) -> DatasetDefinition:
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required; install the Ultralytics dependencies") from error

    data_yaml = data_yaml.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml does not exist: {data_yaml}")
    document = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig"))
    if not isinstance(document, Mapping):
        raise ValueError("data.yaml must contain a YAML mapping")

    names = normalized_names(document.get("names"))
    if names != list(CLASS_NAMES):
        raise ValueError(
            "data.yaml must define exactly these classes in order: "
            + ", ".join(CLASS_NAMES)
        )

    raw_root = document.get("path", ".")
    if not isinstance(raw_root, (str, os.PathLike)):
        raise ValueError("data.yaml path must be a local path")
    dataset_root = resolve_local_path(raw_root, data_yaml.parent)
    train_images = collect_images(
        dataset_entries(document.get("train"), "train"), dataset_root, "train"
    )
    val_images = collect_images(
        dataset_entries(document.get("val"), "val"), dataset_root, "val"
    )
    return DatasetDefinition(
        data_yaml=data_yaml,
        dataset_root=dataset_root,
        classes=names,
        train_images=tuple(train_images),
        val_images=tuple(val_images),
    )


def label_path_for_image(image_path: Path, dataset_root: Path) -> Path:
    parts = list(image_path.parts)
    image_indexes = [index for index, part in enumerate(parts) if part.lower() == "images"]
    if image_indexes:
        parts[image_indexes[-1]] = "labels"
        return Path(*parts).with_suffix(".txt")

    try:
        relative = image_path.relative_to(dataset_root)
    except ValueError as error:
        raise ValueError(
            f"cannot infer label path for image outside an images/ tree: {image_path}"
        ) from error
    return (dataset_root / "labels" / relative).with_suffix(".txt")


def audit_split(images: Sequence[Path], dataset_root: Path) -> SplitAudit:
    instances: Counter[str] = Counter()
    label_files = 0
    labeled_images = 0
    missing_label_files = 0

    for image_path in images:
        label_path = label_path_for_image(image_path, dataset_root)
        if not label_path.is_file():
            missing_label_files += 1
            continue
        label_files += 1
        has_instance = False
        for line_number, raw_line in enumerate(
            label_path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            value = raw_line.strip()
            if not value:
                continue
            fields = value.split()
            if len(fields) != 5:
                raise ValueError(
                    f"{label_path}:{line_number}: expected five YOLO detect fields"
                )
            try:
                class_id = int(fields[0])
                coordinates = [float(field) for field in fields[1:]]
            except ValueError as error:
                raise ValueError(
                    f"{label_path}:{line_number}: invalid numeric YOLO label"
                ) from error
            if not 0 <= class_id < len(CLASS_NAMES):
                raise ValueError(
                    f"{label_path}:{line_number}: class ID {class_id} is outside 0..4"
                )
            if not all(math.isfinite(number) for number in coordinates):
                raise ValueError(f"{label_path}:{line_number}: non-finite coordinate")
            x_center, y_center, width, height = coordinates
            if not (
                0.0 <= x_center <= 1.0
                and 0.0 <= y_center <= 1.0
                and 0.0 < width <= 1.0
                and 0.0 < height <= 1.0
            ):
                raise ValueError(
                    f"{label_path}:{line_number}: normalized box values are out of range"
                )
            instances[CLASS_NAMES[class_id]] += 1
            has_instance = True
        labeled_images += int(has_instance)

    return SplitAudit(
        images=len(images),
        label_files=label_files,
        labeled_images=labeled_images,
        missing_label_files=missing_label_files,
        instances={name: instances[name] for name in CLASS_NAMES},
    )


def audit_dataset_definition(
    definition: DatasetDefinition,
    smoke: bool,
    allow_missing_val_classes: bool,
    production_all_data: bool,
    allow_train_val_overlap: bool,
) -> DatasetAudit:
    if production_all_data and not allow_train_val_overlap:
        raise ValueError(
            "production all-data audit requires explicit train/val overlap acknowledgement"
        )
    if allow_train_val_overlap and not production_all_data:
        raise ValueError(
            "train/val overlap acknowledgement is only valid for production all-data audit"
        )

    train_identities = {
        os.path.normcase(str(path.resolve())) for path in definition.train_images
    }
    val_identities = {
        os.path.normcase(str(path.resolve())) for path in definition.val_images
    }
    overlap_images = len(train_identities & val_identities)
    if overlap_images and not allow_train_val_overlap:
        raise ValueError(
            f"train and val contain {overlap_images} overlapping image paths; "
            "fix the split or pass --allow-train-val-overlap"
        )

    train_audit = audit_split(definition.train_images, definition.dataset_root)
    val_audit = audit_split(definition.val_images, definition.dataset_root)
    all_images = unique_image_paths(
        [*definition.train_images, *definition.val_images]
    )
    all_data_audit = (
        audit_split(all_images, definition.dataset_root) if production_all_data else None
    )

    if production_all_data:
        assert all_data_audit is not None
        missing_labels = {"allData": all_data_audit.missing_label_files}
    else:
        missing_labels = {
            "train": train_audit.missing_label_files,
            "val": val_audit.missing_label_files,
        }
    if any(missing_labels.values()):
        message = (
            "some images do not have explicit label files and could be treated "
            f"as accidental negatives: {missing_labels}"
        )
        if not smoke:
            raise ValueError(message + "; finish label review or use --smoke only")
        print(f"WARNING: {message}", file=sys.stderr)

    if production_all_data:
        assert all_data_audit is not None
        if sum(all_data_audit.instances.values()) == 0:
            raise ValueError("combined all-data training set contains no labeled instances")
        missing_all_data = [
            name for name, count in all_data_audit.instances.items() if count == 0
        ]
        if missing_all_data:
            message = (
                "five-class coverage is incomplete in the combined all-data training "
                f"set; missing={missing_all_data}"
            )
            if not smoke:
                raise ValueError(message + "; finish dataset review before production training")
            print(f"WARNING: {message}", file=sys.stderr)
    else:
        if sum(train_audit.instances.values()) == 0:
            raise ValueError("train split contains no labeled object instances")
        if sum(val_audit.instances.values()) == 0:
            raise ValueError("val split contains no labeled object instances")

        missing_train = [
            name for name, count in train_audit.instances.items() if count == 0
        ]
        missing_val = [name for name, count in val_audit.instances.items() if count == 0]
        if missing_train or missing_val:
            message = (
                "five-class coverage is incomplete; "
                f"missing from train={missing_train or 'none'}, "
                f"missing from val={missing_val or 'none'}"
            )
            missing_val_is_allowed = allow_missing_val_classes and not missing_train
            if not smoke and not missing_val_is_allowed:
                raise ValueError(message + "; finish dataset review or use --smoke only")
            print(f"WARNING: {message}", file=sys.stderr)

    return DatasetAudit(
        data_yaml=str(definition.data_yaml),
        dataset_root=str(definition.dataset_root),
        classes=definition.classes,
        train=train_audit,
        val=val_audit,
        train_val_overlap_images=overlap_images,
        all_data=all_data_audit,
    )


def audit_dataset(
    data_yaml: Path,
    smoke: bool,
    allow_missing_val_classes: bool,
    production_all_data: bool = False,
    allow_train_val_overlap: bool = False,
) -> DatasetAudit:
    definition = load_dataset_definition(data_yaml)
    return audit_dataset_definition(
        definition,
        smoke=smoke,
        allow_missing_val_classes=allow_missing_val_classes,
        production_all_data=production_all_data,
        allow_train_val_overlap=allow_train_val_overlap,
    )


def configure_reproducibility() -> Any:
    os.environ["PYTHONHASHSEED"] = str(SEED)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import numpy as np
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    return torch


def resolve_resume_checkpoint(args: argparse.Namespace) -> Path | None:
    if args.resume is None:
        return None
    if args.resume == "auto":
        checkpoint = args.project.resolve() / args.name / "weights" / "last.pt"
    else:
        checkpoint = Path(args.resume).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"resume checkpoint does not exist: {checkpoint}")
    return checkpoint


def ensure_yolo11n_detect(model: Any) -> None:
    if getattr(model, "task", None) != "detect":
        raise ValueError(f"expected a detect model, got task={getattr(model, 'task', None)!r}")
    yaml_config = getattr(getattr(model, "model", None), "yaml", {})
    scale = yaml_config.get("scale") if isinstance(yaml_config, Mapping) else None
    if scale != "n":
        raise ValueError(f"expected YOLO nano scale 'n', got scale={scale!r}")


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return jsonable(value.item())
        except (TypeError, ValueError, RuntimeError):
            pass
    if hasattr(value, "tolist"):
        try:
            return jsonable(value.tolist())
        except (TypeError, ValueError, RuntimeError):
            pass
    return str(value)


def result_metrics(result: Any) -> dict[str, Any] | None:
    raw = getattr(result, "results_dict", None)
    return jsonable(raw) if isinstance(raw, Mapping) else None


def parse_csv_value(value: str) -> str | float | int | None:
    stripped = value.strip()
    if not stripped:
        return None
    try:
        number = float(stripped)
    except ValueError:
        return stripped
    return int(number) if number.is_integer() else number


def summarize_results_csv(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            {key.strip(): parse_csv_value(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]
    if not rows:
        return None
    metric_key = next(
        (key for key in rows[0] if "mAP50-95" in key and key.startswith("metrics/")),
        None,
    )
    best_row = (
        max(
            rows,
            key=lambda row: float(row.get(metric_key) or float("-inf")),
        )
        if metric_key
        else rows[-1]
    )
    return {"epochsRecorded": len(rows), "lastEpoch": rows[-1], "bestEpoch": best_row}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_artifact(source: Path, destination: Path) -> None:
    source = source.resolve()
    destination = destination.resolve()
    if source == destination:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def prepare_production_training_data(
    definition: DatasetDefinition, project_dir: Path
) -> Path:
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required; install the Ultralytics dependencies") from error

    all_images = unique_image_paths(
        [*definition.train_images, *definition.val_images]
    )
    manifest_content = "".join(f"{path.as_posix()}\n" for path in all_images)
    identity = hashlib.sha256()
    identity.update(str(definition.data_yaml).encode("utf-8"))
    identity.update(b"\0")
    identity.update(manifest_content.encode("utf-8"))
    staging_dir = project_dir / "_production-all-data" / identity.hexdigest()[:16]
    manifest_path = staging_dir / "all-images.txt"
    runtime_yaml = staging_dir / "data.yaml"

    write_text_atomic(manifest_path, manifest_content)
    runtime_document = {
        "path": definition.dataset_root.as_posix(),
        "train": manifest_path.resolve().as_posix(),
        # Ultralytics still requires a val entry and may run an internal final pass
        # even with val=False. It intentionally points at the same all-data manifest;
        # metrics from that pass are not an independent evaluation.
        "val": manifest_path.resolve().as_posix(),
        "names": {index: name for index, name in enumerate(definition.classes)},
    }
    runtime_content = (
        "# Generated by train_yolo11n_detector.py for production all-data training.\n"
        + yaml.safe_dump(
            runtime_document,
            allow_unicode=True,
            sort_keys=False,
        )
    )
    write_text_atomic(runtime_yaml, runtime_content)
    return runtime_yaml.resolve()


def validate_exported_onnx(path: Path) -> tuple[str, str, list[int]]:
    import onnx
    from onnx import TensorProto, checker

    model = onnx.load(str(path), load_external_data=False)
    checker.check_model(model)
    if len(model.graph.input) != 1 or len(model.graph.output) < 1:
        raise ValueError("exported ONNX must have one input and at least one output")
    input_info = model.graph.input[0]
    tensor_type = input_info.type.tensor_type
    if tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError("exported ONNX input is not float32")
    dimensions = [int(dimension.dim_value) for dimension in tensor_type.shape.dim]
    expected = [1, 3, EXPORT_IMAGE_SIZE, EXPORT_IMAGE_SIZE]
    if dimensions != expected:
        raise ValueError(f"exported ONNX input shape is {dimensions}, expected {expected}")
    return input_info.name, model.graph.output[0].name, dimensions


def detector_config(input_name: str, output_name: str) -> dict[str, Any]:
    return {
        "version": 1,
        "architecture": ARCHITECTURE,
        "model": "detector.onnx",
        "input": {
            "name": input_name,
            "size": EXPORT_IMAGE_SIZE,
            "layout": "NCHW",
            "dtype": "float32",
            "letterbox": True,
            "padValue": 114,
        },
        "output": {
            "name": output_name,
            "layout": "BCN",
            "boxFormat": "cxcywh",
            "coordinates": "pixels",
        },
        "defaultConfidenceThreshold": 0.25,
        "nms": {"iouThreshold": 0.45, "maxDetections": 12},
        "classes": list(DETECTOR_CLASSES),
    }


def package_versions(torch: Any) -> dict[str, Any]:
    packages = (
        "torch",
        "torchvision",
        "ultralytics",
        "opencv-python",
        "onnx",
        "onnxruntime",
        "onnxslim",
    )
    versions: dict[str, Any] = {
        package: importlib.metadata.version(package) for package in packages
    }
    versions.update(
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cudaBuild": torch.version.cuda,
            "cudaAvailable": torch.cuda.is_available(),
            "device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            ),
        }
    )
    return versions


def main() -> None:
    args = parse_args()
    validate_args(args)
    production_all_data = args.production_all_data
    data_yaml = args.data.resolve()
    project_dir = args.project.resolve()
    output_dir = args.output.resolve()
    effective_epochs = (
        args.epochs if production_all_data else (1 if args.smoke else args.epochs)
    )

    dataset_definition = load_dataset_definition(data_yaml)
    dataset_audit = audit_dataset_definition(
        dataset_definition,
        smoke=args.smoke,
        allow_missing_val_classes=args.allow_missing_val_classes,
        production_all_data=production_all_data,
        allow_train_val_overlap=args.allow_train_val_overlap,
    )
    training_data_yaml = (
        prepare_production_training_data(dataset_definition, project_dir)
        if production_all_data
        else data_yaml
    )
    resume_checkpoint = resolve_resume_checkpoint(args)
    torch = configure_reproducibility()
    if args.device.lower() not in {"cpu", "mps"} and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but torch.cuda.is_available() is false"
        )

    from ultralytics import YOLO

    model_source = str(resume_checkpoint) if resume_checkpoint else args.model
    model = YOLO(model_source)
    ensure_yolo11n_detect(model)

    train_arguments: dict[str, Any] = {
        "data": str(training_data_yaml),
        "epochs": effective_epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": str(project_dir),
        "name": args.name,
        "seed": SEED,
        "deterministic": True,
        "amp": False,
        "val": not production_all_data,
        "plots": True,
        "save": True,
        "exist_ok": resume_checkpoint is not None,
        "verbose": True,
    }
    if production_all_data:
        # Disable early stopping so the explicitly requested epoch count is honored.
        train_arguments["patience"] = 0
    if resume_checkpoint is not None:
        train_arguments["resume"] = True

    print(
        json.dumps(
            {
                "mode": (
                    "production-all-data"
                    if production_all_data
                    else ("smoke" if args.smoke else "train")
                ),
                "model": model_source,
                "seed": SEED,
                "deterministic": True,
                "sourceData": str(data_yaml),
                "trainingData": str(training_data_yaml),
                "trainArguments": train_arguments,
                "datasetAudit": asdict(dataset_audit),
                "output": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    train_result = model.train(**train_arguments)
    trainer = getattr(model, "trainer", None)
    if trainer is None:
        raise RuntimeError("Ultralytics did not expose a trainer after training")
    run_dir = Path(trainer.save_dir).resolve()
    checkpoint_policy = "last" if production_all_data else "best"
    checkpoint_source = Path(
        trainer.last if production_all_data else trainer.best
    ).resolve()
    if not checkpoint_source.is_file():
        raise FileNotFoundError(
            f"training did not produce {checkpoint_policy}.pt: {checkpoint_source}"
        )

    checkpoint_model = YOLO(str(checkpoint_source))
    ensure_yolo11n_detect(checkpoint_model)
    val_result = None
    if not production_all_data:
        val_result = checkpoint_model.val(
            data=str(data_yaml),
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(run_dir / "posttrain"),
            name="best-validation",
            exist_ok=True,
            seed=SEED,
            deterministic=True,
            plots=True,
            verbose=True,
        )

    exported = Path(
        checkpoint_model.export(
            format="onnx",
            imgsz=EXPORT_IMAGE_SIZE,
            batch=1,
            device=args.device,
            half=False,
            dynamic=False,
            simplify=True,
            opset=EXPORT_OPSET,
            nms=False,
        )
    ).resolve()
    if not exported.is_file():
        raise FileNotFoundError(f"Ultralytics did not produce the ONNX file: {exported}")
    input_name, output_name, input_shape = validate_exported_onnx(exported)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_destination = output_dir / f"{checkpoint_policy}.pt"
    onnx_destination = output_dir / "detector.onnx"
    copy_artifact(checkpoint_source, checkpoint_destination)
    copy_artifact(exported, onnx_destination)

    config_destination = output_dir / "detector-config.json"
    write_json_atomic(config_destination, detector_config(input_name, output_name))

    metrics_destination = output_dir / "metrics-summary.json"
    checkpoint_artifact_key = "lastPt" if production_all_data else "bestPt"
    summary = {
        "schemaVersion": 1,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "task": "detect",
        "architecture": ARCHITECTURE,
        "classes": list(CLASS_NAMES),
        "seed": SEED,
        "deterministic": True,
        "amp": False,
        "smoke": args.smoke,
        "allowMissingValClasses": args.allow_missing_val_classes,
        "allowTrainValOverlap": args.allow_train_val_overlap,
        "independentEvaluation": not production_all_data,
        "checkpointPolicy": checkpoint_policy,
        "allDataTraining": production_all_data,
        "requestedEpochs": args.epochs,
        "effectiveEpochs": effective_epochs,
        "data": str(data_yaml),
        "trainingData": str(training_data_yaml),
        "initialModel": model_source,
        "resumeCheckpoint": str(resume_checkpoint) if resume_checkpoint else None,
        "sourceCheckpoint": str(checkpoint_source),
        "runDirectory": str(run_dir),
        "trainArguments": train_arguments,
        "datasetAudit": asdict(dataset_audit),
        "trainMetrics": result_metrics(train_result),
        "validationMetrics": (
            None if production_all_data else result_metrics(val_result)
        ),
        "resultsCsv": summarize_results_csv(run_dir / "results.csv"),
        "export": {
            "format": "onnx",
            "floatPrecision": "fp32",
            "inputName": input_name,
            "outputName": output_name,
            "inputShape": input_shape,
            "opset": EXPORT_OPSET,
            "dynamic": False,
            "simplify": True,
            "nms": False,
        },
        "artifacts": {
            checkpoint_artifact_key: {
                "path": checkpoint_destination.name,
                "bytes": checkpoint_destination.stat().st_size,
                "sha256": sha256_file(checkpoint_destination),
            },
            "onnx": {
                "path": onnx_destination.name,
                "bytes": onnx_destination.stat().st_size,
                "sha256": sha256_file(onnx_destination),
            },
            "detectorConfig": config_destination.name,
        },
        "environment": package_versions(torch),
    }
    write_json_atomic(metrics_destination, summary)

    print(
        json.dumps(
            {
                "runDirectory": str(run_dir),
                checkpoint_artifact_key: str(checkpoint_destination),
                "onnx": str(onnx_destination),
                "metrics": str(metrics_destination),
                "detectorConfig": str(config_destination),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
