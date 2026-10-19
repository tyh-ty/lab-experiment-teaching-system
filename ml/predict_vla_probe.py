"""Predict provisional action/step candidates from an unlabelled video; never grade."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from vla_probe_backbone import FrozenSmolVLABackbone
from vla_probe_data import ACTION_IDS, LABELS, cache_signature, digest
from vla_probe_model import TemporalHead, probabilities

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_FPS = 5
sys.path.insert(0, str(ROOT))


class HeadConfig(TypedDict):
    schemaVersion: int
    labels: list[str]
    action_ids: list[str]
    feature_size: int
    frames_per_clip: int
    hidden_size: int
    window_seconds: float
    protocol: dict[str, object]
    head_sha256: str
    normalization_sha256: str
    minimum_confidence: float
    minimum_margin: float


@dataclass
class HeadBundle:
    model: TemporalHead
    mean: np.ndarray
    std: np.ndarray
    config: HeadConfig


@dataclass
class VideoFrame:
    index: int
    time: float
    source_time: float
    path: Path


def load_head(head_dir: Path, protocol: dict[str, object] | None = None) -> HeadBundle:
    """Validate training artifacts and load only a CPU classification head."""
    config = cast(
        HeadConfig,
        json.loads((head_dir / "head-config.json").read_text(encoding="utf-8")),
    )
    if (
        config["schemaVersion"] != 1
        or config["labels"] != LABELS
        or config["action_ids"] != ACTION_IDS
    ):
        raise ValueError("Unsupported classification head schema or label mapping")
    if protocol is not None and protocol != config["protocol"]:
        raise ValueError("Backbone protocol does not exactly match the trained head")
    for filename, key in (
        ("head.safetensors", "head_sha256"),
        ("normalization.npz", "normalization_sha256"),
    ):
        if digest(head_dir / filename) != config[key]:
            raise ValueError(f"Artifact hash mismatch: {filename}")
    size = config["feature_size"]
    if (
        not isinstance(size, int)
        or size < 1
        or config["frames_per_clip"] < 2
        or config["hidden_size"] < 1
        or not math.isfinite(config["window_seconds"])
        or config["window_seconds"] <= 0
    ):
        raise ValueError("Invalid head feature or temporal dimensions")
    for key in ("minimum_confidence", "minimum_margin"):
        if not math.isfinite(config[key]) or not 0 <= config[key] <= 1:
            raise ValueError(f"Invalid {key}")
    with np.load(head_dir / "normalization.npz", allow_pickle=False) as stored:
        mean, std = stored["mean"].astype(np.float32), stored["std"].astype(np.float32)
    if (
        mean.shape != (size,)
        or std.shape != (size,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Invalid normalization statistics")
    model = TemporalHead(size, len(LABELS), config["hidden_size"])
    model.load_state_dict(
        load_file(str(head_dir / "head.safetensors"), device="cpu"), strict=True
    )
    model.eval()
    model.requires_grad_(False)
    return HeadBundle(model, mean, std, config)


def sample_video(
    video: Path, directory: Path
) -> tuple[list[VideoFrame], dict[str, object]]:
    """Sample on a 5 Hz grid using the latest decoded frame at or before each time.

    Decoder presentation timestamps, relative to the first frame, preserve
    causality for variable frame rates and files with a nonzero timestamp origin.
    No annotations, crop boundaries or expected action order are consulted.
    """
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Unable to open video: {video}")
    directory.mkdir(parents=True, exist_ok=True)
    sampled: list[VideoFrame] = []
    previous_frame, previous_time, decoded, previous_delta = None, 0.0, 0, None
    presentation_origin = None
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(source_fps) or source_fps <= 0:
        capture.release()
        raise ValueError("Video must provide a positive finite frame rate")

    def save_until(limit: float, *, inclusive: bool) -> None:
        while previous_frame is not None:
            timestamp = len(sampled) / SAMPLE_FPS
            if timestamp > limit + 1e-8 if inclusive else timestamp >= limit - 1e-8:
                break
            path = directory / f"frame_{len(sampled):06d}.jpg"
            if not cv2.imwrite(
                str(path), previous_frame, [cv2.IMWRITE_JPEG_QUALITY, 92]
            ):
                raise OSError(f"Unable to write video frame: {path}")
            sampled.append(VideoFrame(len(sampled), timestamp, previous_time, path))

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            if not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError("Video contains invalid presentation timestamps")
            if presentation_origin is None:
                presentation_origin = timestamp
            timestamp -= presentation_origin
            if decoded and timestamp <= previous_time:
                raise ValueError(
                    "Video timestamps are not increasing; cannot guarantee causal sampling"
                )
            if decoded:
                save_until(timestamp, inclusive=False)
                previous_delta = timestamp - previous_time
            previous_frame, previous_time = frame, timestamp
            save_until(timestamp, inclusive=True)
            decoded += 1
        if not decoded:
            raise ValueError("Video has no decodable frames")
        duration = previous_time + (
            previous_delta if previous_delta is not None else 1 / source_fps
        )
        save_until(duration, inclusive=False)
    finally:
        capture.release()
    return sampled, {
        "source_fps": source_fps,
        "decoded_frames": decoded,
        "duration_seconds": duration,
        "sample_fps": SAMPLE_FPS,
        "source_start_pts_seconds": presentation_origin,
        "timestamp_origin": "first-decoded-frame",
        "timestamp_policy": "latest-presentation-timestamp-at-or-before-sample",
    }


def cached_features(
    frames: list[VideoFrame],
    backbone: FrozenSmolVLABackbone,
    cache_dir: Path,
    *,
    feature_size: int,
    batch_size: int,
) -> np.ndarray:
    """Reuse content/protocol-addressed frame features from the training cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    signatures = [cache_signature(frame.path, backbone.protocol) for frame in frames]
    missing = {
        signature: frame.path
        for signature, frame in zip(signatures, frames, strict=True)
        if not (cache_dir / f"{signature}.npy").is_file()
    }
    items = list(missing.items())
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        values = backbone.encode([path for _, path in batch])
        if values.shape != (len(batch), feature_size) or not np.isfinite(values).all():
            raise ValueError("Backbone returned invalid frame features")
        for (signature, _), value in zip(batch, values, strict=True):
            with tempfile.NamedTemporaryFile(
                dir=cache_dir, suffix=".pending", delete=False
            ) as handle:
                pending = Path(handle.name)
                np.save(handle, value.astype(np.float32), allow_pickle=False)
            try:
                pending.replace(cache_dir / f"{signature}.npy")
            finally:
                pending.unlink(missing_ok=True)
    features = [
        np.load(cache_dir / f"{signature}.npy", allow_pickle=False)
        for signature in signatures
    ]
    result = np.stack(features).astype(np.float32)
    if result.shape != (len(frames), feature_size) or not np.isfinite(result).all():
        raise ValueError("Cached frame features are invalid")
    return result


def candidate_steps(
    predictions: list[dict[str, object]],
    rubric: dict[str, object],
    minimum_confidence: float,
) -> tuple[list[dict], list[dict]]:
    """Reuse action grouping and rubric assembly while explicitly disabling grades."""
    from backend.action_pipeline import assemble_steps, segment_actions

    segments = segment_actions(
        predictions,
        minimum_confidence=minimum_confidence,
        sample_period=1 / SAMPLE_FPS,
        maximum_gap=0.25,
    )
    steps = assemble_steps(segments, rubric)
    for step in steps:
        for key in list(step):
            if "score" in key.lower():
                step[key] = None
        step.update(
            status="candidate" if step["detected"] else "unconfirmed",
            requiresReview=True,
            scoring_enabled=False,
            issue="Experimental action evidence requires teacher review; no grade is inferred.",
        )
    return segments, steps


def predict_video(
    video: Path,
    head_dir: Path,
    output: Path,
    *,
    root: Path = ROOT,
    device: str = "cuda",
    offline: bool = False,
    batch_size: int = 6,
) -> dict[str, object]:
    """Run independent causal video classification and export ungraded step candidates."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not video.is_file():
        raise FileNotFoundError(video)
    torch.set_num_threads(2)
    bundle = load_head(head_dir)
    backbone = FrozenSmolVLABackbone(
        root / "ml/cache/huggingface", device=device, offline=offline
    )
    if backbone.protocol != bundle.config["protocol"]:
        raise ValueError("Backbone protocol does not exactly match the trained head")
    frames, video_info = sample_video(video, output / "frames_5fps")
    span = round(bundle.config["window_seconds"] * SAMPLE_FPS) - 1
    clip_size = bundle.config["frames_per_clip"]
    if span < clip_size - 1:
        raise ValueError("Head window has too few distinct frames")
    warmup = max(span, math.ceil(bundle.config["window_seconds"] * SAMPLE_FPS))
    if len(frames) <= warmup:
        raise ValueError("Video is too short for the trained temporal window")
    features = cached_features(
        frames,
        backbone,
        root / "ml/cache/vla-probe/frames",
        feature_size=bundle.config["feature_size"],
        batch_size=batch_size,
    )
    predictions: list[dict[str, object]] = []
    for endpoint in range(warmup, len(frames)):
        indices = [
            endpoint - span + round(span * i / (clip_size - 1))
            for i in range(clip_size)
        ]
        clip = ((features[indices] - bundle.mean) / bundle.std)[None]
        values = probabilities(bundle.model, clip)[0]
        order = values.argsort()
        label_id, confidence = int(order[-1]), float(values[order[-1]])
        margin = confidence - float(values[order[-2]])
        accepted = (
            confidence >= bundle.config["minimum_confidence"]
            and margin >= bundle.config["minimum_margin"]
        )
        predictions.append(
            {
                "time": round(frames[endpoint].time, 6),
                "actionId": ACTION_IDS[label_id],
                "label": LABELS[label_id],
                "confidence": confidence,
                "margin": margin,
                "accepted": accepted,
                "probabilities": [float(value) for value in values],
                "frame_times": [round(frames[i].source_time, 6) for i in indices],
            }
        )
    action_config = json.loads(
        (root / "backend/models/actions/mechanics/action-config.json").read_text(
            encoding="utf-8"
        )
    )
    segments, steps = candidate_steps(
        predictions, action_config["rubric"], bundle.config["minimum_confidence"]
    )
    result: dict[str, object] = {
        "schemaVersion": 1,
        "status": "provisional-uncalibrated-candidates",
        "scoring_enabled": False,
        "requiresReview": True,
        "scoringStatus": "disabled-experimental",
        "overallScore": None,
        "completenessScore": None,
        "complianceScore": None,
        "operationScore": None,
        "safetyScore": None,
        "operator_id": None,
        "video": str(video.resolve()),
        "video_sha256": digest(video),
        "video_info": video_info,
        "head_sha256": bundle.config["head_sha256"],
        "protocol": backbone.protocol,
        "minimum_confidence": bundle.config["minimum_confidence"],
        "minimum_margin": bundle.config["minimum_margin"],
        "warmup_seconds": warmup / SAMPLE_FPS,
        "predictions": predictions,
        "actionSegments": segments,
        "steps": steps,
        "limitations": [
            "Provisional, uncalibrated softmax confidence and rejection thresholds.",
            "Continuous action boundaries and step quality have not been validated.",
            "No operator identity tracking or multi-person attribution.",
            "Action candidates do not prove correct measurements or completed experimental requirements.",
            "Frozen VLM branch features only; no robot state or action expert.",
        ],
    }
    (output / "timeline.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    with (output / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(
                {
                    **prediction,
                    "probabilities": json.dumps(prediction["probabilities"]),
                    "frame_times": json.dumps(prediction["frame_times"]),
                }
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--head-dir", type=Path, default=Path("output/vla-probe/run"))
    parser.add_argument(
        "--output", type=Path, default=Path("output/vla-probe/timeline")
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    root = args.root.resolve()
    result = predict_video(
        root / args.video,
        root / args.head_dir,
        root / args.output,
        root=root,
        device=args.device,
        offline=args.offline,
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                "predictions": len(result["predictions"]),
                "action_segments": len(result["actionSegments"]),
                "scoring_enabled": False,
            }
        )
    )


if __name__ == "__main__":
    main()
