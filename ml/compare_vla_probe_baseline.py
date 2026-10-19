"""Compare the installed ONNX classifier with the frozen SmolVLA head on matched test clips.

Run after run_vla_probe.py extract/train, for example::

    .venv-vla/Scripts/python.exe ml/compare_vla_probe_baseline.py \
        --features output/vla-probe/features.npz \
        --predictions output/vla-probe/run/predictions.csv \
        --output output/vla-probe/run/baseline-comparison.json

The manifest is output/vla-probe/manifest.json below --root. Predictions may
contain all splits or only test; every test clip must occur exactly once.
Only existing pose/hand/object caches are read. Baseline windows end at the
same clip endpoints, using round(end_s * 10) inclusively and twelve 285-D
frames. Missing context is an error, never padded or silently skipped.
This command produces an experimental report and never deploys a model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from train_pendulum_action_model import DatasetSpec, load_dataset_features
from vla_probe_data import ACTION_IDS, LABELS, digest, load_manifest
from vla_probe_model import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_LENGTH = 12
FEATURE_SIZE = 285
TARGET_FPS = 10


def load_test_samples(path: Path) -> tuple[list[dict], dict]:
    """Verify archive labels and source isolation before selecting test clips."""
    with np.load(path, allow_pickle=False) as stored:
        features, labels = stored["x"], stored["labels"]
        metadata = json.loads(str(stored["metadata"].item()))
    samples = metadata["samples"]
    if (
        features.ndim != 3
        or not len(features)
        or features.shape[1] < 2
        or not np.isfinite(features).all()
        or len(features) != len(samples)
    ):
        raise ValueError(
            "Expected nonempty finite N,T,D features matching sample metadata"
        )
    if labels.ndim != 1 or labels.tolist() != [item["label_id"] for item in samples]:
        raise ValueError("Feature labels disagree with sample metadata")
    identifiers, sources = set(), {}
    for item in samples:
        identifier, split, source = item["id"], item["split"], item["source_id"]
        if not identifier or identifier in identifiers:
            raise ValueError(f"Duplicate or empty clip id: {identifier}")
        identifiers.add(identifier)
        if split not in {"train", "validation", "test"} or not source:
            raise ValueError(f"Invalid split or source: {identifier}")
        if source in sources and sources[source] != split:
            raise ValueError(f"Video source {source} occurs in multiple splits")
        sources[source] = split
        if item["label_id"] not in range(len(LABELS)):
            raise ValueError(f"Invalid class label: {identifier}")
        start, end = float(item["start_s"]), float(item["end_s"])
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
        ):
            raise ValueError(f"Invalid clip times: {identifier}")
    selected = [item for item in samples if item["split"] == "test"]
    if not selected:
        raise ValueError("Feature archive has no test clips")
    return selected, metadata


def match_test_predictions(samples: list[dict], path: Path) -> list[dict]:
    """Join by id and reject omissions, duplicates, relabeling or shifted clips."""
    expected = {item["id"]: item for item in samples}
    found = {}
    required = {
        "id",
        "split",
        "dataset_id",
        "start_s",
        "end_s",
        "truth_id",
        "predicted_id",
        "confidence",
    }
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Predictions CSV is missing required columns")
        for row in reader:
            if row["split"] != "test":
                continue
            identifier = row["id"]
            if identifier in found:
                raise ValueError(f"Duplicate test clip prediction: {identifier}")
            if identifier not in expected:
                raise ValueError(f"Unexpected test clip prediction: {identifier}")
            item = expected[identifier]
            if row["dataset_id"] != item["dataset_id"]:
                raise ValueError(f"Prediction dataset mismatch: {identifier}")
            for key in ("start_s", "end_s"):
                actual = float(row[key])
                if not math.isfinite(actual) or not math.isclose(
                    actual, item[key], rel_tol=0.0, abs_tol=1e-8
                ):
                    raise ValueError(f"Prediction {key} mismatch: {identifier}")
            truth, predicted = int(row["truth_id"]), int(row["predicted_id"])
            if truth != item["label_id"]:
                raise ValueError(f"Prediction truth mismatch: {identifier}")
            if predicted not in range(len(LABELS)):
                raise ValueError(f"Prediction class out of range: {identifier}")
            confidence = float(row["confidence"])
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"Invalid prediction confidence: {identifier}")
            found[identifier] = {
                **row,
                "truth_id": truth,
                "predicted_id": predicted,
                "confidence": confidence,
            }
    missing = set(expected) - set(found)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} test clip predictions: {sorted(missing)[:5]}"
        )
    return [found[item["id"]] for item in samples]


def endpoint_window(features: np.ndarray, end_s: float) -> np.ndarray:
    """Return an inclusive [1,285,12] baseline window at the exact endpoint."""
    if not math.isfinite(end_s) or end_s < 0:
        raise ValueError(f"Invalid baseline endpoint: {end_s}")
    endpoint = round(end_s * TARGET_FPS)
    if endpoint < SEQUENCE_LENGTH - 1 or endpoint >= len(features):
        raise ValueError(f"Baseline endpoint {end_s}s has no complete 12-frame context")
    if features.ndim != 2 or features.shape[1] != FEATURE_SIZE:
        raise ValueError(f"Expected baseline features [frames,{FEATURE_SIZE}]")
    window = features[endpoint - SEQUENCE_LENGTH + 1 : endpoint + 1].T[None]
    if not np.isfinite(window).all():
        raise ValueError(f"Nonfinite baseline window at endpoint {end_s}s")
    return np.ascontiguousarray(window, dtype=np.float32)


def labelled_metrics(truth: list[int], predicted: list[int]) -> dict:
    result = classification_metrics(truth, predicted, class_count=len(LABELS))
    for item, label in zip(result["per_class"], LABELS, strict=True):
        item["label"] = label
        # Class-conditional accuracy equals recall, not overall one-vs-rest accuracy.
        item["accuracy"] = item["recall"]
    return result


def baseline_specs(entries: list[dict], selected: list[dict]) -> dict[str, DatasetSpec]:
    """Validate test provenance and require caches, prohibiting detector rebuilds."""
    manifest = {entry["id"]: entry for entry in entries}
    specs = {}
    for item in selected:
        entry = manifest.get(item["dataset_id"])
        if (
            entry is None
            or entry["split"] != "test"
            or entry["sourceId"] != item["source_id"]
        ):
            raise ValueError(f"Feature clip does not match test manifest: {item['id']}")
        matching_segments = [
            segment
            for segment in entry["segments"]
            if segment["start_s"] <= item["start_s"] + 1e-8
            and item["end_s"] < segment["end_s"]
            and segment["label_id"] == item["label_id"]
        ]
        if len(matching_segments) != 1:
            raise ValueError(
                f"Clip truth or time does not match frozen annotations: {item['id']}"
            )
        if entry["id"] in specs:
            continue
        directory = entry["path"]
        media = directory / "mediapipe_action_lite_hands"
        for cache in (
            media / "mediapipe_pose_full33.csv",
            media / "skeleton_hands42.csv",
            directory / "action_object_features_5fps.npz",
        ):
            if not cache.is_file():
                raise FileNotFoundError(f"Required baseline cache is missing: {cache}")
        specs[entry["id"]] = DatasetSpec(
            entry["id"],
            directory,
            media,
            entry["frames_path"],
            directory / "action_segments.csv",
        )
    return specs


def compare_models(root: Path, features_path: Path, predictions_path: Path) -> dict:
    root = root.resolve()
    model_dir = root / "backend/models/actions/mechanics"
    config_path = model_dir / "action-config.json"
    model_path = model_dir / "action.onnx"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_sha = digest(model_path)
    if model_sha != config.get("sha256"):
        raise ValueError("Installed ONNX model hash disagrees with action-config.json")
    if config["labels"] != LABELS or config["actionIds"] != ACTION_IDS:
        raise ValueError("Installed baseline class ordering differs from probe labels")
    expected_input = {
        "sequenceLength": SEQUENCE_LENGTH,
        "featureSize": FEATURE_SIZE,
        "layout": "BCT",
    }
    if any(config["input"].get(key) != value for key, value in expected_input.items()):
        raise ValueError("Installed baseline input contract is not BCT [1,285,12]")
    if config["output"].get("activation") != "softmax":
        raise ValueError("Installed baseline requires the softmax output activation")
    samples, metadata = load_test_samples(features_path)
    matched = match_test_predictions(samples, predictions_path)
    manifest_path = root / "output/vla-probe/manifest.json"
    manifest_sha = digest(manifest_path)
    if metadata.get("manifest_sha256") not in (None, manifest_sha):
        raise ValueError("Feature archive manifest hash no longer matches")
    entries = load_manifest(manifest_path, root)
    specs = baseline_specs(entries, samples)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 2
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    by_dataset = defaultdict(list)
    for index, item in enumerate(samples):
        by_dataset[item["dataset_id"]].append((index, item))
    baseline_predictions = [None] * len(samples)
    baseline_confidences = [None] * len(samples)
    for dataset_id, clips in by_dataset.items():
        features, _ = load_dataset_features(
            specs[dataset_id],
            model_dir / "detector.onnx",
            model_dir / "detector-config.json",
            rebuild_object_cache=False,
            feature_schema=config["featureSchema"],
        )
        for index, item in clips:
            window = endpoint_window(features, float(item["end_s"]))
            logits = np.asarray(
                session.run(
                    [config["output"]["name"]], {config["input"]["name"]: window}
                )[0]
            )
            if logits.shape != (1, len(LABELS)) or not np.isfinite(logits).all():
                raise ValueError(f"Invalid ONNX logits for clip {item['id']}")
            # The installed network emits logits; config.output.activation is
            # the caller's required activation, as in the production adapter.
            scores = np.exp(
                logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
            )
            scores /= scores.sum(axis=-1, keepdims=True)
            baseline_predictions[index] = int(scores[0].argmax())
            baseline_confidences[index] = float(scores[0].max())
    truth = [item["label_id"] for item in samples]
    predicted = [item["predicted_id"] for item in matched]
    baseline_metrics = labelled_metrics(truth, baseline_predictions)
    probe_metrics = labelled_metrics(truth, predicted)
    per_dataset = {}
    for dataset_id, clips in by_dataset.items():
        indices = [index for index, _ in clips]
        per_dataset[dataset_id] = {
            "baseline": labelled_metrics(
                [truth[i] for i in indices], [baseline_predictions[i] for i in indices]
            ),
            "probe": labelled_metrics(
                [truth[i] for i in indices], [predicted[i] for i in indices]
            ),
        }
    return {
        "schema_version": 1,
        "status": "candidate-only",
        "scoring_enabled": False,
        "comparison": "same-held-out-clip-endpoints",
        "labels": LABELS,
        "test_source_count": len({item["source_id"] for item in samples}),
        "matched_test_ids": [item["id"] for item in samples],
        "baseline_metrics": baseline_metrics,
        "probe_metrics": probe_metrics,
        "probe_minus_baseline": {
            key: probe_metrics[key] - baseline_metrics[key]
            for key in (
                "accuracy",
                "macro_f1_all_classes",
                "macro_f1_supported_classes",
            )
        },
        "per_dataset": per_dataset,
        "protocol": {
            "baseline_target_fps": TARGET_FPS,
            "baseline_sequence_length": SEQUENCE_LENGTH,
            "baseline_feature_schema": config["featureSchema"],
            "baseline_layout": "BCT",
            "baseline_output_activation": "caller-applied stable softmax of logits",
            "endpoint_rule": "round(end_s * 10), inclusive; no padding or omission",
            "probe": metadata["protocol"],
            "class_accuracy_definition": "recall = correct / true class support",
        },
        "provenance": {
            "model_path": str(model_path),
            "model_sha256": model_sha,
            "config_sha256": digest(config_path),
            "features_path": str(features_path),
            "features_sha256": digest(features_path),
            "predictions_path": str(predictions_path),
            "predictions_sha256": digest(predictions_path),
            "manifest_sha256": manifest_sha,
        },
        "predictions": [
            {
                "id": item["id"],
                "dataset_id": item["dataset_id"],
                "source_id": item["source_id"],
                "start_s": item["start_s"],
                "end_s": item["end_s"],
                "truth_id": item["label_id"],
                "baseline_id": baseline_predictions[index],
                "baseline_confidence": baseline_confidences[index],
                "probe_id": predicted[index],
                "probe_confidence": matched[index]["confidence"],
            }
            for index, item in enumerate(samples)
        ],
        "limitations": [
            "Gold-interior annotated clips evaluate classification, not segmentation boundaries or step completion.",
            "Historical public-video test sources, not a newly collected blind classroom test.",
            "Same endpoints and truth, but RGB sampling differs from baseline 10-FPS skeleton/object windows.",
            "Historical full-benchmark numbers use another sample set and are not directly comparable.",
            "No confidence filtering is applied; softmax confidence is not calibrated.",
            "The SmolVLA VLM branch may be unchanged by action-expert-only robot training; gains do not prove robot-action knowledge.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--features", type=Path, default=Path("output/vla-probe/features.npz")
    )
    parser.add_argument(
        "--predictions", type=Path, default=Path("output/vla-probe/run/predictions.csv")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/vla-probe/run/baseline-comparison.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    features, predictions, output = [
        (path if path.is_absolute() else root / path).resolve()
        for path in (args.features, args.predictions, args.output)
    ]
    report = compare_models(root, features, predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".pending.json")
    pending.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    pending.replace(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "test_clips": len(report["matched_test_ids"]),
                "baseline_accuracy": report["baseline_metrics"]["accuracy"],
                "probe_accuracy": report["probe_metrics"]["accuracy"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
