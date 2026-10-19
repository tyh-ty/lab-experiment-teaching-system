"""Frozen SmolVLA classification probe: prepare -> extract -> train.

Runs are candidates only; no automatic deployment or classroom grading.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from vla_probe_backbone import FrozenSmolVLABackbone
from vla_probe_data import (
    ACTION_IDS,
    LABELS,
    build_samples,
    cache_signature,
    digest,
    load_manifest,
    prepare_manifest,
)
from vla_probe_model import classification_metrics, fit_head, probabilities, standardize

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def extract_features(
    samples: list[dict],
    backbone: FrozenSmolVLABackbone,
    cache_dir: Path,
    output: Path,
    *,
    manifest_sha: str,
    batch_size: int = 4,
    window_seconds: float = 1.2,
    stride_seconds: float = 4.0,
) -> dict:
    if not samples or batch_size < 1:
        raise ValueError("Nonempty samples and positive batch size required")
    started = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = list(
        dict.fromkeys(path for sample in samples for path in sample["frames"])
    )
    signatures = {
        frame: cache_signature(Path(frame), backbone.protocol) for frame in frames
    }
    missing = [
        frame
        for frame in frames
        if not (cache_dir / f"{signatures[frame]}.npy").is_file()
    ]
    for index in range(0, len(missing), batch_size):
        batch = missing[index : index + batch_size]
        features = backbone.encode([Path(frame) for frame in batch])
        if (
            features.ndim != 2
            or len(features) != len(batch)
            or not np.isfinite(features).all()
        ):
            raise ValueError("Encoder must return finite batch x feature_size values")
        for frame, feature in zip(batch, features, strict=True):
            path = cache_dir / f"{signatures[frame]}.npy"
            pending = path.with_suffix(".pending")
            with pending.open("wb") as handle:
                np.save(handle, feature.astype(np.float32), allow_pickle=False)
            pending.replace(path)
        if index % (batch_size * 25) == 0 or index + batch_size >= len(missing):
            print(
                f"RGB features: {min(index + batch_size, len(missing))}/{len(missing)} new frames",
                flush=True,
            )
    values = {
        frame: np.load(cache_dir / f"{signatures[frame]}.npy", allow_pickle=False)
        for frame in frames
    }
    x = np.stack(
        [np.stack([values[frame] for frame in sample["frames"]]) for sample in samples]
    )
    metadata = {
        "samples": samples,
        "protocol": backbone.protocol,
        "manifest_sha256": manifest_sha,
        "frame_content_signatures": signatures,
        "unique_frames": len(frames),
        "new_frames": len(missing),
        "elapsed_seconds": time.perf_counter() - started,
        "window_seconds": window_seconds,
        "stride_seconds": stride_seconds,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".pending.npz")
    np.savez_compressed(
        pending,
        x=x,
        labels=np.array([s["label_id"] for s in samples]),
        metadata=json.dumps(metadata, ensure_ascii=False),
    )
    load_feature_archive(pending)
    pending.replace(output)
    return metadata


def load_feature_archive(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as stored:
        x, labels = stored["x"].astype(np.float32), stored["labels"]
        metadata = json.loads(str(stored["metadata"]))
    samples = metadata["samples"]
    if (
        x.ndim != 3
        or not len(x)
        or len(x) != len(samples)
        or x.shape[1] < 2
        or not np.isfinite(x).all()
    ):
        raise ValueError("Feature archive must contain nonempty finite N,T,D features")
    if labels.tolist() != [sample["label_id"] for sample in samples]:
        raise ValueError("Feature labels disagree with sample metadata")
    sources, identifiers = {}, set()
    for sample in samples:
        source, split = sample["source_id"], sample["split"]
        if source in sources and sources[source] != split:
            raise ValueError(f"Video source {source} occurs in multiple splits")
        sources[source] = split
        if split not in {"train", "validation", "test"}:
            raise ValueError("Invalid split in feature archive")
        if sample["id"] in identifiers or sample["label_id"] not in range(len(LABELS)):
            raise ValueError("Duplicate clip id or invalid label")
        identifiers.add(sample["id"])
    return x, metadata


def train_cached(
    path: Path, output: Path, *, epochs: int = 60, seed: int = 20261019
) -> dict:
    from safetensors.torch import save_file

    torch.set_num_threads(2)
    x, metadata = load_feature_archive(path)
    samples = metadata["samples"]
    splits = {
        split: np.array([s["split"] == split for s in samples])
        for split in ("train", "validation", "test")
    }
    if any(not mask.any() for mask in splits.values()):
        raise ValueError("Train, validation and test must each contain clips")
    y = np.array([sample["label_id"] for sample in samples])
    _, mean, std = standardize(x[splits["train"]])
    normalized = (x - mean) / std
    model, training = fit_head(
        normalized[splits["train"]],
        y[splits["train"]],
        normalized[splits["validation"]],
        y[splits["validation"]],
        epochs=epochs,
        seed=seed,
    )
    predicted = probabilities(model, normalized)
    output.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(output / "head.safetensors"))
    np.savez_compressed(output / "normalization.npz", mean=mean, std=std)
    config = {
        "schemaVersion": 1,
        "labels": LABELS,
        "action_ids": ACTION_IDS,
        "feature_size": x.shape[-1],
        "frames_per_clip": x.shape[1],
        "hidden_size": 128,
        "protocol": metadata["protocol"],
        "feature_archive_sha256": digest(path),
        "head_sha256": digest(output / "head.safetensors"),
        "normalization_sha256": digest(output / "normalization.npz"),
        "status": "experimental-classifier-probe",
        "scoring_enabled": False,
        "minimum_confidence": 0.75,
        "minimum_margin": 0.15,
        "window_seconds": metadata.get("window_seconds", 1.2),
    }
    write_json(output / "head-config.json", config)
    metrics = {}
    for split, mask in splits.items():
        metrics[split] = classification_metrics(
            y[mask], predicted[mask].argmax(-1), class_count=len(LABELS)
        )
        metrics[split]["source_count"] = len(
            {s["source_id"] for s in samples if s["split"] == split}
        )
        metrics[split]["confidence_diagnostics_uncalibrated"] = []
        for threshold in (0.5, 0.65, 0.75, 0.85):
            accepted = predicted[mask].max(-1) >= threshold
            correct = predicted[mask].argmax(-1) == y[mask]
            metrics[split]["confidence_diagnostics_uncalibrated"].append(
                {
                    "threshold": threshold,
                    "coverage": float(accepted.mean()),
                    "accepted_accuracy": float(correct[accepted].mean())
                    if accepted.any()
                    else None,
                }
            )
    rows = []
    for sample, scores in zip(samples, predicted, strict=True):
        rows.append(
            {
                key: sample[key]
                for key in ("id", "split", "dataset_id", "start_s", "end_s")
            }
            | {
                "truth_id": sample["label_id"],
                "predicted_id": int(scores.argmax()),
                "confidence": float(scores.max()),
            }
        )
    with (output / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "status": "candidate-only",
        "scoring_enabled": False,
        "labels": LABELS,
        "protocol": metadata["protocol"],
        "training": training,
        "splits": metrics,
        "feature_archive_sha256": config["feature_archive_sha256"],
        "limitations": [
            "Clips lie inside annotated intervals: this does not evaluate segmentation boundaries.",
            "Historical public videos; not a new blind classroom test.",
            "No unknown-action training class; softmax confidence is not calibrated.",
            "No operator identity tracking or multi-person attribution.",
            "VLM branch features only; no robot-state or action-expert representation.",
        ],
    }
    write_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument(
        "--manifest", type=Path, default=Path("output/vla-probe/manifest.json")
    )
    extract = commands.add_parser("extract")
    extract.add_argument(
        "--manifest", type=Path, default=Path("output/vla-probe/manifest.json")
    )
    extract.add_argument(
        "--output", type=Path, default=Path("output/vla-probe/features.npz")
    )
    extract.add_argument("--stride", type=float, default=4.0)
    extract.add_argument("--window", type=float, default=1.2)
    extract.add_argument("--frames", type=int, default=3)
    extract.add_argument("--batch-size", type=int, default=4)
    extract.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    extract.add_argument("--offline", action="store_true")
    train = commands.add_parser("train")
    train.add_argument(
        "--features", type=Path, default=Path("output/vla-probe/features.npz")
    )
    train.add_argument("--output", type=Path, default=Path("output/vla-probe/run"))
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--seed", type=int, default=20261019)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "prepare":
        document = prepare_manifest(root, root / args.manifest)
        print(dict(Counter(entry["split"] for entry in document["datasets"])))
    elif args.command == "extract":
        manifest_path = root / args.manifest
        samples = build_samples(
            load_manifest(manifest_path, root),
            frames_per_clip=args.frames,
            window_seconds=args.window,
            stride_seconds=args.stride,
        )
        backbone = FrozenSmolVLABackbone(
            root / "ml/cache/huggingface", device=args.device, offline=args.offline
        )
        metadata = extract_features(
            samples,
            backbone,
            root / "ml/cache/vla-probe/frames",
            root / args.output,
            manifest_sha=digest(manifest_path),
            batch_size=args.batch_size,
            window_seconds=args.window,
            stride_seconds=args.stride,
        )
        print(
            json.dumps(
                {
                    "clips": len(samples),
                    "new_frames": metadata["new_frames"],
                    "elapsed_seconds": metadata["elapsed_seconds"],
                }
            )
        )
    else:
        report = train_cached(
            root / args.features, root / args.output, epochs=args.epochs, seed=args.seed
        )
        print(
            json.dumps(
                {
                    split: {
                        key: report["splits"][split][key]
                        for key in ("samples", "accuracy", "macro_f1_all_classes")
                    }
                    for split in ("train", "validation", "test")
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
