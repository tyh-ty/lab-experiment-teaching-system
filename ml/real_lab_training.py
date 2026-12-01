"""Reproducible, ungraded RGB candidates for the eight real laboratory videos.

This development dataset contains repeated files from the same sessions. Its
validation episodes and previously examined diagnostic file are NOT independent
tests. Unknown outcomes are metadata, never inferred training targets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "real-lab-rgb-v1:1fps:vit-small:letterbox+center:3-observed-frames"
BOUNDARY_GUARD = 1.0


def digest(path: Path) -> str:
    """Hash complete file content without loading a video into memory."""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path: Path, value: object) -> None:
    """Publish complete UTF-8 JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cache_key(video_hash: str, weights_hash: str, protocol: str = PROTOCOL) -> str:
    return hashlib.sha256(
        json.dumps([video_hash, weights_hash, protocol]).encode()
    ).hexdigest()


def load_annotations(path: Path) -> dict[str, Any]:
    """Reject ambiguous intervals and identifiers before any model is loaded."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported annotation schema")
    labels = [row["id"] for row in data["labels"]]
    videos = [row["id"] for row in data["videos"]]
    if not labels or len(labels) != len(set(labels)) or len(videos) != len(set(videos)):
        raise ValueError("Empty labels or duplicate label/video ids")
    for video in data["videos"]:
        if Path(video["filename"]).name != video["filename"] or not video.get(
            "group_id"
        ):
            raise ValueError("A video must have a filename and session group")
    previous: dict[str, float] = {}
    for index, row in enumerate(data["segments"]):
        start, end = float(row["start_s"]), float(row["end_s"])
        if row["video_id"] not in videos or row["label"] not in labels:
            raise ValueError("Unknown video or label")
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
            raise ValueError("Annotation times must be finite increasing seconds")
        if start < previous.get(row["video_id"], 0):
            raise ValueError("Annotations must be sorted and cannot overlap")
        row["id"] = f"{row['video_id']}:{index:03d}"
        previous[row["video_id"]] = end
    return data


def assign_roles(data: dict[str, Any]) -> dict[str, str]:
    """Reserve whole episodes; never randomly split frames from one episode."""
    diagnostic = set(data.get("diagnostic_videos", []))
    roles = {
        row["id"]: "diagnostic" if row["video_id"] in diagnostic else "train"
        for row in data["segments"]
    }
    for label in data["labels"]:
        eligible = [
            row
            for row in data["segments"]
            if row["label"] == label["id"]
            and roles[row["id"]] == "train"
            and row["end_s"] - row["start_s"] >= 5
        ]
        if len(eligible) >= 2:
            roles[eligible[-1]["id"]] = "validation"
    return roles


def validate_split_claim(rows: list[dict[str, str]]) -> bool:
    """An independent test requires groups unseen by both fitting and selection."""
    development = {
        row["group_id"] for row in rows if row["role"] in {"train", "validation"}
    }
    test = {row["group_id"] for row in rows if row["role"] == "test"}
    if development & test:
        raise ValueError(
            "An independent test cannot share a source group with development"
        )
    return bool(test)


def build_windows(
    features: np.ndarray, times: np.ndarray, segment: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Use three causal, contiguous 1 FPS samples inside one guarded episode."""
    if features.ndim != 2 or times.ndim != 1 or len(features) != len(times):
        raise ValueError("Expected aligned frame features and timestamps")
    if (
        not np.isfinite(times).all()
        or not np.isfinite(features).all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("Finite features and strictly increasing timestamps required")
    windows, endpoints = [], []
    for end in range(2, len(times)):
        chosen = times[end - 2 : end + 1]
        if (
            chosen[0] < segment["start_s"] + BOUNDARY_GUARD
            or chosen[-1] >= segment["end_s"] - BOUNDARY_GUARD
        ):
            continue
        if (np.diff(chosen) < 0.85).any() or (np.diff(chosen) > 1.15).any():
            continue
        windows.append(features[end - 2 : end + 1])
        endpoints.append(times[end])
    shape = (0, 3, features.shape[1])
    return (
        np.stack(windows).astype(np.float32)
        if windows
        else np.empty(shape, np.float32),
        np.asarray(endpoints),
    )


def decode_candidate_segments(
    times: np.ndarray,
    probabilities: np.ndarray,
    labels: list[dict[str, Any]],
    minimum_confidence: float = 0.65,
    minimum_margin: float = 0.15,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Reject uncertain observations; do not bridge unknown or background gaps."""
    if (
        probabilities.shape != (len(times), len(labels))
        or len(labels) < 2
        or not len(times)
    ):
        raise ValueError("Aligned nonempty probabilities and labels required")
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(1), 1, atol=1e-4)
    ):
        raise ValueError("Invalid class probabilities")
    decoded = []
    for row in probabilities:
        indices = row.argsort()
        winner = indices[-1]
        accepted = (
            row[winner] >= minimum_confidence
            and row[winner] - row[indices[-2]] >= minimum_margin
            and labels[winner].get("inference_enabled", True)
        )
        decoded.append(labels[winner]["id"] if accepted else "unknown")
    segments = []
    start = 0
    for index in range(1, len(times) + 1):
        if (
            index < len(times)
            and decoded[index] == decoded[start]
            and times[index] - times[index - 1] <= 1.15
        ):
            continue
        label = decoded[start]
        if (
            label not in {"unknown", "background"}
            and times[index - 1] - times[start] >= 1
        ):
            segments.append(
                {
                    "label": label,
                    "start_s": float(times[start]),
                    "end_s": float(times[index - 1]),
                    "score": None,
                    "requires_review": True,
                }
            )
        start = index
    return decoded, segments


def image_views(frame: np.ndarray) -> np.ndarray:
    """Keep a full portrait view as well as the legacy center crop."""
    from PIL import Image, ImageOps

    image = Image.fromarray(frame[:, :, ::-1])
    full = ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC)
    center = ImageOps.fit(image, (224, 224), method=Image.Resampling.BICUBIC)
    views = np.stack([np.asarray(full), np.asarray(center)]).astype(np.float32) / 255
    return ((views - 0.5) / 0.5).transpose(0, 3, 1, 2)


def extract_features(
    video: Path,
    model: Any,
    device: Any,
    cache_dir: Path,
    weights_hash: str,
    batch_size: int = 24,
) -> dict[str, Any]:
    """Cache frozen RGB features by complete source and protocol hashes."""
    import cv2
    import torch

    source_hash = digest(video)
    path = cache_dir / f"{cache_key(source_hash, weights_hash)}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            features, times = saved["features"], saved["times"]
            duration = float(saved["duration"])
        if (
            not len(times)
            or features.shape != (len(times), 1536)
            or not np.isfinite(features).all()
            or (np.diff(times) <= 0).any()
        ):
            raise ValueError(f"Invalid cached feature data: {path}")
        return {
            "features": features,
            "times": times,
            "duration_s": duration,
            "sha256": source_hash,
            "cache": str(path),
        }
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or fps <= 0 or count <= 0:
            raise ValueError(f"Unreadable video: {video}")
        duration = count / fps
        batches, chunks, times = [], [], []

        def flush() -> None:
            if not batches:
                return
            tensor = torch.from_numpy(np.concatenate(batches)).to(device)
            with (
                torch.inference_mode(),
                torch.autocast(device.type, enabled=device.type == "cuda"),
            ):
                encoded = model(tensor).float().cpu().numpy()
            chunks.append(encoded.reshape(len(batches), -1))
            batches.clear()

        for target in np.arange(0, duration, 1.0):
            capture.set(cv2.CAP_PROP_POS_MSEC, target * 1000)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Failed to decode {video.name} at {target:.1f}s")
            observed = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if abs(observed - target) > 0.15 or (times and observed <= times[-1]):
                raise ValueError(f"Decoder timestamp drift at {video.name}:{target}")
            times.append(observed)
            batches.append(image_views(frame))
            if len(batches) == batch_size:
                flush()
        flush()
    finally:
        capture.release()
    features = np.concatenate(chunks).astype(np.float32)
    timestamps = np.asarray(times, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, features=features, times=timestamps, duration=duration
        )
    os.replace(temporary, path)
    return {
        "features": features,
        "times": timestamps,
        "duration_s": duration,
        "sha256": source_hash,
        "cache": str(path),
    }


def assemble_dataset(
    data: dict[str, Any], records: dict[str, dict[str, Any]], roles: dict[str, str]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Build aligned arrays and an auditable record for every retained episode."""
    labels = {row["id"]: index for index, row in enumerate(data["labels"])}
    grouped: dict[str, dict[str, list]] = {
        role: {"x": [], "y": [], "rows": []}
        for role in ("train", "validation", "diagnostic")
    }
    audit = []
    for segment in data["segments"]:
        record = records[segment["video_id"]]
        if segment["end_s"] > record["duration_s"] + 0.05:
            raise ValueError(f"Annotation exceeds video: {segment['id']}")
        x, endpoints = build_windows(record["features"], record["times"], segment)
        role = roles[segment["id"]]
        audit.append({**segment, "role": role, "windows": len(x)})
        if len(x):
            grouped[role]["x"].append(x)
            grouped[role]["y"].extend([labels[segment["label"]]] * len(x))
            grouped[role]["rows"].extend(
                {
                    "video_id": segment["video_id"],
                    "segment_id": segment["id"],
                    "time_s": float(t),
                }
                for t in endpoints
            )
    result = {}
    for role, values in grouped.items():
        result[role] = {
            "x": np.concatenate(values["x"])
            if values["x"]
            else np.empty((0, 3, 1536), np.float32),
            "y": np.asarray(values["y"], dtype=np.int64),
            "rows": values["rows"],
        }
    return result, audit


def evaluate(
    model: Any,
    split: dict[str, Any],
    mean: np.ndarray,
    std: np.ndarray,
    labels: list[dict[str, Any]],
) -> dict[str, Any] | None:
    from vla_probe_model import classification_metrics, probabilities

    if not len(split["y"]):
        return None
    probs = probabilities(model, (split["x"] - mean) / std)
    result = classification_metrics(
        split["y"], probs.argmax(1), class_count=len(labels)
    )
    for row, label in zip(result["per_class"], labels, strict=True):
        row.update(label)
    return result


def label_support(
    labels: list[dict[str, Any]], train_y: np.ndarray, validation_y: np.ndarray
) -> list[dict[str, Any]]:
    """Disable unsupported outputs by sample counts, without tuning to accuracy."""
    result = []
    for index, label in enumerate(labels):
        train_count = int((train_y == index).sum())
        validation_count = int((validation_y == index).sum())
        enabled = train_count >= 5 and validation_count > 0
        result.append(
            {
                **label,
                "training_windows": train_count,
                "validation_windows": validation_count,
                "inference_enabled": enabled,
                "disabled_reason": None
                if enabled
                else "Insufficient training or no validation support",
            }
        )
    return result


def load_candidate(
    candidate: Path, backbone_hash: str
) -> tuple[Any, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load only a matching, verified safetensors/NumPy candidate package."""
    from safetensors.torch import load_file
    from vla_probe_model import TemporalHead

    config = json.loads((candidate / "head-config.json").read_text(encoding="utf-8"))
    if config["protocol"] != PROTOCOL or config.get("scoring_enabled") is not False:
        raise ValueError("Incompatible or graded candidate protocol")
    if config["backbone_sha256"] != backbone_hash:
        raise ValueError("Candidate backbone hash mismatch")
    for filename, field in (
        ("head.safetensors", "head_sha256"),
        ("normalization.npz", "normalization_sha256"),
    ):
        if digest(candidate / filename) != config[field]:
            raise ValueError(f"Candidate asset hash mismatch: {filename}")
    with np.load(candidate / "normalization.npz", allow_pickle=False) as saved:
        mean, std = saved["mean"], saved["std"]
    size = config["feature_size"]
    if (
        mean.shape != (size,)
        or std.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Invalid candidate normalization")
    labels = config["labels"]
    if len(labels) < 2 or len({row["id"] for row in labels}) != len(labels):
        raise ValueError("Invalid candidate label map")
    model = TemporalHead(size, len(labels), config["hidden_size"])
    model.load_state_dict(load_file(str(candidate / "head.safetensors")), strict=True)
    return model.eval(), mean, std, config


def make_timelines(
    model: Any,
    data: dict[str, Any],
    records: dict[str, dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    output: Path,
) -> None:
    """Predict continuous observed history without reading action annotations."""
    from vla_probe_model import probabilities

    for video in data["videos"]:
        record = records[video["id"]]
        raw, times = record["features"], record["times"]
        if len(times) < 3:
            raise ValueError("At least three observed samples are required")
        # Start after two observed samples; short videos fail rather than use future frames.
        windows = np.stack([raw[index - 2 : index + 1] for index in range(2, len(raw))])
        endpoints = times[2:]
        chunks = [
            probabilities(model, (windows[start : start + 256] - mean) / std)
            for start in range(0, len(windows), 256)
        ]
        probs = np.concatenate(chunks)
        decoded, segments = decode_candidate_segments(endpoints, probs, data["labels"])
        directory = output / "timelines" / video["id"]
        directory.mkdir(parents=True, exist_ok=True)
        write_json(
            directory / "timeline.json",
            {
                "status": "ungraded-development-candidate",
                "scoring_enabled": False,
                "source_sha256": record["sha256"],
                "source_duration_s": record["duration_s"],
                "source_role": video.get("source_role")
                or (
                    "previously-examined-diagnostic"
                    if video["id"] in data.get("diagnostic_videos", [])
                    else "development-source"
                ),
                "outcome": video.get("outcome"),
                "confidence_is_calibrated": False,
                "minimum_confidence": 0.65,
                "minimum_margin": 0.15,
                "segments": segments,
            },
        )
        with (directory / "predictions.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["time_s", "candidate", "raw_top_class", "uncalibrated_confidence"]
            )
            for time, label, row in zip(endpoints, decoded, probs, strict=True):
                writer.writerow(
                    [
                        round(float(time), 3),
                        label,
                        data["labels"][int(row.argmax())]["id"],
                        round(float(row.max()), 5),
                    ]
                )


def run(args: argparse.Namespace) -> None:
    import torch
    from lab_operation_image_probe import load_backbone
    from safetensors.torch import save_file
    from vla_probe_model import fit_head, standardize

    torch.set_num_threads(4)
    data = load_annotations(args.annotations)
    output = args.output.resolve()
    if (output / "head.safetensors").exists():
        raise FileExistsError(
            "Choose a new output directory to preserve the previous run"
        )
    output.mkdir(parents=True, exist_ok=True)
    roles = assign_roles(data)
    groups = {row["id"]: row["group_id"] for row in data["videos"]}
    independent = validate_split_claim(
        [
            {"group_id": groups[row["video_id"]], "role": roles[row["id"]]}
            for row in data["segments"]
        ]
    )
    weights_hash = digest(args.weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(args.weights, device).requires_grad_(False)
    records = {}
    for video in data["videos"]:
        print(f"Extracting {video['id']} ({device})", flush=True)
        record = extract_features(
            args.source_dir / video["filename"],
            backbone,
            device,
            args.cache,
            weights_hash,
        )
        records[video["id"]] = record
        print(
            f"  {len(record['times'])} observed RGB samples, {record['duration_s']:.1f}s",
            flush=True,
        )
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    splits, audit = assemble_dataset(data, records, roles)
    data["labels"] = label_support(
        data["labels"], splits["train"]["y"], splits["validation"]["y"]
    )
    if not len(splits["validation"]["y"]):
        raise ValueError("No separate validation episodes")
    train_x, mean, std = standardize(splits["train"]["x"])
    print(
        f"Training {len(train_x)} windows, {len(data['labels'])} labels, {args.epochs} epochs",
        flush=True,
    )
    model, fit = fit_head(
        train_x,
        splits["train"]["y"],
        (splits["validation"]["x"] - mean) / std,
        splits["validation"]["y"],
        class_count=len(data["labels"]),
        epochs=args.epochs,
        seed=args.seed,
        hidden_size=64,
    )
    save_file(model.state_dict(), str(output / "head.safetensors"))
    np.savez(output / "normalization.npz", mean=mean, std=std)
    shutil.copyfile(args.weights, output / "backbone.safetensors")
    shutil.copyfile(args.annotations, output / "annotations.json")
    report = {
        "status": "development-candidate-only",
        "scoring_enabled": False,
        "independent_test_available": independent,
        "evaluation_scope": "whole held-out episodes within the same recorded sessions; previously inspected alum-03 is diagnostic only",
        "annotation_review": data.get("annotation_review"),
        "annotation_sha256": digest(args.annotations),
        "protocol": PROTOCOL,
        "backbone_weights_sha256": weights_hash,
        "backbone_trainable_parameters": 0,
        "implementation_sha256": digest(Path(__file__)),
        "torch_version": str(torch.__version__),
        "feature_extraction_device": str(device),
        "labels": data["labels"],
        "fit": fit,
        "sources": [
            {
                **video,
                **{
                    key: value
                    for key, value in records[video["id"]].items()
                    if key not in {"features", "times"}
                },
            }
            for video in data["videos"]
        ],
        "metrics": {
            role: evaluate(model, split, mean, std, data["labels"])
            for role, split in splits.items()
        },
        "limits": [
            "No new people, experimental batches or classrooms have been held out.",
            "Annotations are AI visual review, awaiting teacher verification.",
            "Some classes occur in only one episode and have no validation support.",
            "Scene/context recognition does not prove an operation was correct or an experiment succeeded.",
            "Confidence is uncalibrated; transitions and unknown actions need separate evaluation.",
        ],
    }
    write_json(output / "annotation-audit.json", {"segments": audit})
    write_json(output / "report.json", report)
    write_json(
        output / "head-config.json",
        {
            "schema_version": 1,
            "labels": data["labels"],
            "feature_size": 1536,
            "frames_per_clip": 3,
            "hidden_size": 64,
            "protocol": PROTOCOL,
            "head_sha256": digest(output / "head.safetensors"),
            "normalization_sha256": digest(output / "normalization.npz"),
            "backbone_sha256": weights_hash,
            "backbone_file": "backbone.safetensors",
            "annotation_sha256": digest(args.annotations),
            "scoring_enabled": False,
        },
    )
    with (output / "evaluation-predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "role",
                "video_id",
                "segment_id",
                "time_s",
                "truth",
                "prediction",
                "uncalibrated_confidence",
            ]
        )
        from vla_probe_model import probabilities

        for role, split in splits.items():
            if not len(split["y"]):
                continue
            probs = probabilities(model, (split["x"] - mean) / std)
            for row, truth, prob in zip(split["rows"], split["y"], probs, strict=True):
                writer.writerow(
                    [
                        role,
                        row["video_id"],
                        row["segment_id"],
                        row["time_s"],
                        data["labels"][truth]["id"],
                        data["labels"][int(prob.argmax())]["id"],
                        float(prob.max()),
                    ]
                )
    make_timelines(model, data, records, mean, std, output)
    print(
        json.dumps(
            {
                role: {
                    key: metric[key]
                    for key in ("samples", "accuracy", "macro_f1_supported_classes")
                }
                if metric
                else None
                for role, metric in report["metrics"].items()
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=ROOT / "ml/annotations/real-lab-20261026.json",
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "output/real-lab-training-20261026/run-v1"
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "ml/cache/real-lab-rgb-v1")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261026)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
