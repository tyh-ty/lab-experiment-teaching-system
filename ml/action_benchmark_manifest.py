"""Load and validate frozen action-model benchmark manifests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class BenchmarkManifestError(ValueError):
    """Raised when a frozen benchmark no longer matches the workspace."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def verify_file_hash(
    path: Path,
    expected_sha256: str,
    label: str,
    allow_mismatch: bool = False,
) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    actual = file_sha256(path)
    if actual != expected_sha256.lower() and not allow_mismatch:
        raise BenchmarkManifestError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return actual


def required_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BenchmarkManifestError(f"{label} must be an object")
    return value


def required_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BenchmarkManifestError(f"{label} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class BenchmarkDataset:
    dataset_id: str
    source_id: str
    directory: Path
    media_dir: Path
    frames_dir: Path
    segments_csv: Path
    annotation_sha256: str
    roles: dict[str, str]

    def role_for(self, model_name: str) -> str | None:
        return self.roles.get(model_name)

    def to_dataset_spec(self):
        from train_pendulum_action_model import DatasetSpec

        return DatasetSpec(
            dataset_id=self.dataset_id,
            dataset_dir=self.directory,
            media_dir=self.media_dir,
            frames_dir=self.frames_dir,
            segments_csv=self.segments_csv,
        )


@dataclass(frozen=True)
class ActionBenchmarkManifest:
    path: Path
    sha256: str
    benchmark_id: str
    frozen_at: str
    target_fps: int
    feature_schema: str
    labels: tuple[str, ...]
    models: dict[str, dict[str, Any]]
    datasets: tuple[BenchmarkDataset, ...]

    def datasets_for(self, model_name: str, role: str) -> list[BenchmarkDataset]:
        return [
            dataset
            for dataset in self.datasets
            if dataset.role_for(model_name) == role
        ]

    def model(self, model_name: str) -> dict[str, Any]:
        value = self.models.get(model_name)
        if not isinstance(value, dict):
            raise BenchmarkManifestError(
                f"models.{model_name} is missing from {self.path}"
            )
        return value


def load_benchmark_manifest(
    manifest_path: Path,
    root: Path,
    allow_hash_mismatch: bool = False,
) -> ActionBenchmarkManifest:
    path = resolve_path(root, manifest_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = required_mapping(json.loads(path.read_text(encoding="utf-8")), "manifest")
    if raw.get("schemaVersion") != 1:
        raise BenchmarkManifestError("Only benchmark schemaVersion 1 is supported")

    benchmark_id = required_string(raw.get("benchmarkId"), "benchmarkId")
    feature_schema = required_string(raw.get("featureSchema"), "featureSchema")
    frozen_at = required_string(raw.get("frozenAt"), "frozenAt")
    target_fps = raw.get("targetFps")
    if not isinstance(target_fps, int) or target_fps <= 0:
        raise BenchmarkManifestError("targetFps must be a positive integer")

    labels_value = raw.get("labels")
    if not isinstance(labels_value, list) or not labels_value:
        raise BenchmarkManifestError("labels must be a non-empty array")
    labels = tuple(required_string(value, "labels[]") for value in labels_value)
    if len(labels) != len(set(labels)):
        raise BenchmarkManifestError("labels must be unique")

    models = required_mapping(raw.get("models"), "models")
    for model_name in ("model1", "model2"):
        required_mapping(models.get(model_name), f"models.{model_name}")

    datasets_value = raw.get("datasets")
    if not isinstance(datasets_value, list) or not datasets_value:
        raise BenchmarkManifestError("datasets must be a non-empty array")
    datasets: list[BenchmarkDataset] = []
    seen_ids: set[str] = set()
    for index, value in enumerate(datasets_value):
        item = required_mapping(value, f"datasets[{index}]")
        dataset_id = required_string(item.get("id"), f"datasets[{index}].id")
        source_id = required_string(
            item.get("sourceId"), f"datasets[{index}].sourceId"
        )
        if dataset_id in seen_ids:
            raise BenchmarkManifestError(f"Duplicate dataset id: {dataset_id}")
        seen_ids.add(dataset_id)
        directory = resolve_path(
            root,
            required_string(item.get("directory"), f"datasets[{index}].directory"),
        )
        media_dir = directory / required_string(
            item.get("mediaDirectory"), f"datasets[{index}].mediaDirectory"
        )
        frames_dir = directory / required_string(
            item.get("framesDirectory"), f"datasets[{index}].framesDirectory"
        )
        segments_csv = directory / required_string(
            item.get("segmentsFile"), f"datasets[{index}].segmentsFile"
        )
        annotation_sha256 = required_string(
            item.get("annotationSha256"),
            f"datasets[{index}].annotationSha256",
        ).lower()
        roles_raw = required_mapping(item.get("roles"), f"datasets[{index}].roles")
        roles = {
            required_string(model_name, f"datasets[{index}].roles key"): required_string(
                role, f"datasets[{index}].roles.{model_name}"
            )
            for model_name, role in roles_raw.items()
        }
        if not directory.is_dir():
            raise FileNotFoundError(f"dataset not found: {directory}")
        if not media_dir.is_dir():
            raise FileNotFoundError(f"media directory not found: {media_dir}")
        if not frames_dir.is_dir():
            raise FileNotFoundError(f"frames directory not found: {frames_dir}")
        verify_file_hash(
            segments_csv,
            annotation_sha256,
            f"{dataset_id} annotations",
            allow_mismatch=allow_hash_mismatch,
        )
        datasets.append(
            BenchmarkDataset(
                dataset_id=dataset_id,
                source_id=source_id,
                directory=directory,
                media_dir=media_dir,
                frames_dir=frames_dir,
                segments_csv=segments_csv,
                annotation_sha256=annotation_sha256,
                roles=roles,
            )
        )

    return ActionBenchmarkManifest(
        path=path,
        sha256=file_sha256(path),
        benchmark_id=benchmark_id,
        frozen_at=frozen_at,
        target_fps=target_fps,
        feature_schema=feature_schema,
        labels=labels,
        models=models,
        datasets=tuple(datasets),
    )
