"""Run a reproducible model-1 training recipe from a frozen JSON manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--training-manifest",
        type=Path,
        default=Path("ml/benchmarks/simple-pendulum-model1-training-v1.json"),
    )
    parser.add_argument("--run-name", default="model1-v3-source-isolated-s20260818")
    return parser.parse_args()


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    actual = file_sha256(path)
    if actual != expected.lower():
        raise RuntimeError(
            f"{label} SHA-256 mismatch: expected {expected}, got {actual}"
        )


def dataset_arguments(root: Path, item: dict[str, Any]) -> list[str]:
    directory = resolve_path(root, item["directory"])
    require_hash(
        directory / "action_segments.csv",
        item["annotationSha256"],
        f"{item['name']} annotations",
    )
    return ["--extra-dataset", item["name"], str(directory)]


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    manifest_path = resolve_path(root, args.training_manifest)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("schemaVersion") != 1:
        raise RuntimeError("Unsupported training manifest schema")
    for item in raw["builtInDatasets"]:
        directory = resolve_path(root, item["directory"])
        require_hash(
            directory / "action_segments.csv",
            item["annotationSha256"],
            f"{item['id']} annotations",
        )
    initial_state = resolve_path(root, raw["initialState"]["path"])
    require_hash(
        initial_state,
        raw["initialState"]["sha256"],
        "model-1 initial state",
    )
    hyperparameters = raw["hyperparameters"]
    command = [
        sys.executable,
        str(root / "ml" / "train_pendulum_action_model.py"),
        "--root",
        str(root),
        "--benchmark",
        str(resolve_path(root, raw["benchmark"])),
        "--run-name",
        args.run_name,
        "--feature-schema",
        raw["featureSchema"],
        "--epochs",
        str(hyperparameters["epochs"]),
        "--batch-size",
        str(hyperparameters["batchSize"]),
        "--learning-rate",
        str(hyperparameters["learningRate"]),
        "--sequence-length",
        str(hyperparameters["sequenceLength"]),
        "--seed",
        str(hyperparameters["seed"]),
        "--hard-class-factor",
        str(hyperparameters["hardClassFactor"]),
        "--ood-loss-weight",
        str(hyperparameters["oodLossWeight"]),
        "--ood-dataset-dir",
        str(resolve_path(root, hyperparameters["oodDatasetDir"])),
        "--architecture",
        hyperparameters["architecture"],
        "--selection-metric",
        hyperparameters["selectionMetric"],
        "--initial-state",
        str(initial_state),
    ]
    if hyperparameters.get("freezeBackbone"):
        command.append("--freeze-backbone")
    for item in raw["extraDatasets"]:
        command.extend(dataset_arguments(root, item))
        if float(item.get("weight", 1.0)) != 1.0:
            command.extend(
                ["--dataset-weight", item["name"], str(item["weight"])]
            )
        if item["role"] == "validation":
            command.extend(["--validation-dataset", item["name"]])
        elif item["role"] != "train":
            raise RuntimeError(f"Unknown dataset role: {item['role']}")

    subprocess.run(command, cwd=root, check=True)
    output_dir = root / "output" / "action-model" / args.run_name
    report_path = output_dir / "training-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["training_manifest"] = {
        "id": raw["trainingId"],
        "path": str(manifest_path),
        "sha256": file_sha256(manifest_path),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "run_name": args.run_name,
                "validation_metrics": report["validation_metrics"],
                "candidate": str(output_dir / "candidate.onnx"),
                "report": str(report_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
