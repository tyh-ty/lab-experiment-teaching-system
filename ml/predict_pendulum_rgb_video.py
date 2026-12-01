"""Predict ungraded pendulum action candidates directly from timestamped video.

No annotation files are read. The service default is not changed. Every segment
requires review and has score=None; reference thresholds are not a quality score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
from lab_operation_image_probe import load_backbone
from real_lab_training import image_views

ROOT = Path(__file__).resolve().parents[1]
ACTION_IDS = [
    "prepare",
    "measure_length",
    "measure_diameter",
    "release_timing",
    "observe_timing",
    "record",
]
MINIMUM_CONFIDENCE = 0.75
MINIMUM_MARGIN = 0.15
BATCH_FRAMES = 32
MAX_DECODED_GAP_SECONDS = 0.25
MAX_OBSERVATION_GAP_SECONDS = 0.4


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_candidate(candidate: Path, backbone: Path) -> dict[str, Any]:
    """Verify local model files and the exact transform before loading weights."""
    config = json.loads((candidate / "config.json").read_text(encoding="utf-8"))
    if (
        config["arm"] != "rgb"
        or config["action_ids"] != ACTION_IDS
        or len(config["labels"]) != 6
    ):
        raise ValueError("Only the current six-semantic-action RGB winner is supported")
    checks = (
        (candidate / "head.onnx", config["onnx_sha256"]),
        (candidate / "head.safetensors", config["state_sha256"]),
        (backbone, config["backbone_sha256"]),
    )
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError(f"Candidate/backbone checksum mismatch: {path.name}")
    transform_hash = hashlib.sha256(inspect.getsource(image_views).encode()).hexdigest()
    if transform_hash != config.get("image_views_code_sha256"):
        raise ValueError("image_views transform does not match the candidate protocol")
    if config.get("rgb_extraction_batch_frames") != BATCH_FRAMES:
        raise ValueError("Candidate extraction batch protocol mismatch")
    return config


@dataclass
class VideoClock:
    origin_pts_s: float | None = None
    last_pts_s: float | None = None
    decoded_frames: int = 0

    @property
    def observed_duration_s(self) -> float:
        if self.origin_pts_s is None or self.last_pts_s is None:
            raise ValueError("No decoded video observations")
        return self.last_pts_s - self.origin_pts_s


def sample_observations(
    capture: Any, clock: VideoClock
) -> Iterator[tuple[np.ndarray, float, float]]:
    """Read increasing decoder PTS and sample the first observation per 0.2s grid."""
    target = 0.0
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        pts = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000
        if not math.isfinite(pts) or (
            clock.last_pts_s is not None and pts <= clock.last_pts_s
        ):
            raise ValueError(
                "Video decoder timestamps must be finite and strictly increasing"
            )
        if (
            clock.last_pts_s is not None
            and pts - clock.last_pts_s > MAX_DECODED_GAP_SECONDS + 1e-7
        ):
            raise ValueError(
                "Video timestamp gap is too large for continuous 5 FPS input"
            )
        if clock.origin_pts_s is None:
            clock.origin_pts_s = pts
        clock.last_pts_s = pts
        clock.decoded_frames += 1
        elapsed = pts - clock.origin_pts_s
        if elapsed + 1e-7 >= target:
            yield frame, elapsed, pts
            # Skip missing time-grid positions rather than oversampling after a gap.
            target = (math.floor((elapsed + 1e-7) * 5) + 1) / 5


def choose_context(
    observed_times: np.ndarray, endpoint: int
) -> tuple[np.ndarray, bool]:
    """Six real past observations at nominal offsets 3.0,2.4,...,0 seconds."""
    times = np.asarray(observed_times, dtype=np.float64)
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
        or not 0 <= endpoint < len(times)
    ):
        raise ValueError(
            "Chronological observed timestamps and a valid endpoint are required"
        )
    past = times[: endpoint + 1]
    if (np.diff(past) > MAX_OBSERVATION_GAP_SECONDS + 1e-7).any():
        raise ValueError(
            "RGB observations are too sparse for a continuous 3-second context"
        )
    targets = past[-1] - np.arange(5, -1, -1) * 0.6
    indices = np.searchsorted(past, targets + 1e-9, side="right") - 1
    startup = indices < 0
    indices[startup] = 0
    if (
        (indices < 0).any()
        or (indices > endpoint).any()
        or (times[indices] > past[-1] + 1e-9).any()
    ):
        raise ValueError("Context would contain an unobserved/future frame")
    return indices, bool(startup.any())


def prediction_row(
    probabilities: np.ndarray,
    config: dict[str, Any],
    time_s: float,
    source_pts_s: float,
    indices: np.ndarray,
    context_times: np.ndarray,
    startup: bool,
) -> dict[str, Any]:
    if probabilities.shape != (6,) or not np.isfinite(probabilities).all():
        raise ValueError("Expected six finite action probabilities")
    order = np.argsort(probabilities)
    selected = int(order[-1])
    confidence = float(probabilities[selected])
    margin = float(confidence - probabilities[order[-2]])
    accepted = confidence >= MINIMUM_CONFIDENCE and margin >= MINIMUM_MARGIN
    return {
        "time_s": float(time_s),
        "source_pts_s": float(source_pts_s),
        "raw_action_id": config["action_ids"][selected],
        "raw_label": config["labels"][selected],
        "action_id": config["action_ids"][selected] if accepted else "unknown",
        "label": config["labels"][selected] if accepted else "不确定",
        "confidence": confidence,
        "margin": margin,
        "accepted": accepted,
        "context_indices": indices.tolist(),
        "context_times_s": context_times.tolist(),
        "startup_padding": startup,
        "score": None,
        "requires_review": True,
    }


def merge_segments(
    rows: list[dict[str, Any]], duration_s: float
) -> list[dict[str, Any]]:
    """Merge equal decisions on actual observation intervals, preserving unknown."""
    if not rows or not math.isfinite(duration_s) or duration_s < rows[-1]["time_s"]:
        raise ValueError("Rows and a valid observed video end are required")
    segments = []
    for i, row in enumerate(rows):
        start = row["time_s"]
        end = rows[i + 1]["time_s"] if i + 1 < len(rows) else duration_s
        if end < start:
            raise ValueError("Nonchronological decisions")
        if end - start > MAX_OBSERVATION_GAP_SECONDS + 1e-7:
            raise ValueError("Unobserved gap cannot be filled with an action segment")
        if end == start:
            continue
        if segments and segments[-1]["actionId"] == row["action_id"]:
            segment = segments[-1]
            segment["end"] = float(end)
            segment["confidence_sum"] += row["confidence"]
            segment["observations"] += 1
            segment["evidenceEnd"] = float(row["time_s"])
        else:
            segments.append(
                {
                    "id": f"candidate-{len(segments) + 1}",
                    "actionId": row["action_id"],
                    "label": row["label"],
                    "start": float(start),
                    "end": float(end),
                    "evidenceStart": float(row["context_times_s"][0]),
                    "evidenceEnd": float(row["time_s"]),
                    "confidence_sum": row["confidence"],
                    "observations": 1,
                    "score": None,
                    "requires_review": True,
                }
            )
    for segment in segments:
        segment["confidence"] = segment.pop("confidence_sum") / segment["observations"]
    return segments


def create_session(candidate: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(candidate / "head.onnx"), options, providers=["CPUExecutionProvider"]
    )
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (
        len(inputs) != 1
        or inputs[0].name != "rgb_features"
        or inputs[0].shape != [1, 6, 1536]
    ):
        raise ValueError("Unexpected RGB candidate ONNX input contract")
    if len(outputs) != 1 or outputs[0].shape != [1, 6]:
        raise ValueError("Unexpected semantic action output shape")
    return session


def run(
    video: Path,
    candidate: Path,
    backbone_path: Path,
    output: Path,
    device_name: str = "auto",
) -> dict[str, Any]:
    config = validate_candidate(candidate, backbone_path)
    session = create_session(candidate)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError("Video cannot be decoded")
    nominal_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(nominal_fps) or nominal_fps < 5:
        capture.release()
        raise ValueError(
            "The RGB candidate requires a video recorded at least at 5 FPS"
        )
    if output.exists():
        capture.release()
        raise FileExistsError(
            "Use a new output directory to preserve previous predictions"
        )
    output.mkdir(parents=True)
    shutil.copyfile(Path(__file__), output / "predict-source.py")
    torch.set_num_threads(2)
    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_name == "auto"
        else device_name
    )
    backbone = load_backbone(backbone_path, device)
    views, pending, features, times, pts_values, rows = [], [], [], [], [], []
    clock = VideoClock()

    def flush() -> None:
        if not views:
            return
        with (
            torch.inference_mode(),
            torch.autocast(device.type, enabled=device.type == "cuda"),
        ):
            batch = torch.from_numpy(np.concatenate(views)).to(device)
            encoded = backbone(batch).float().cpu().numpy().reshape(len(views), 1536)
        if not np.isfinite(encoded).all():
            raise ValueError("Nonfinite RGB features")
        for encoded_row, (elapsed, source_pts) in zip(encoded, pending, strict=True):
            features.append(encoded_row)
            times.append(elapsed)
            pts_values.append(source_pts)
            indices, startup = choose_context(np.asarray(times), len(times) - 1)
            context = np.stack([features[index] for index in indices])[None].astype(
                np.float32
            )
            scores = session.run(None, {"rgb_features": context})[0][0]
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite action logits")
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()
            rows.append(
                prediction_row(
                    probabilities,
                    config,
                    elapsed,
                    source_pts,
                    indices,
                    np.asarray(times)[indices],
                    startup,
                )
            )
        views.clear()
        pending.clear()

    try:
        for frame, elapsed, source_pts in sample_observations(capture, clock):
            views.append(image_views(frame))
            pending.append((elapsed, source_pts))
            if len(views) == BATCH_FRAMES:
                flush()
        flush()
    finally:
        capture.release()
    if len(rows) < 2 or clock.observed_duration_s <= 0:
        raise ValueError("Need at least two timestamped RGB observations")
    segments = merge_segments(rows, clock.observed_duration_s)
    np.savez_compressed(
        output / "observed-features.npz",
        features=np.stack(features),
        times=np.asarray(times),
        source_pts_s=np.asarray(pts_values),
    )
    with (output / "predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {
                **row,
                "context_indices": json.dumps(row["context_indices"]),
                "context_times_s": json.dumps(row["context_times_s"]),
            }
            for row in rows
        )
    report = {
        "status": "ungraded-pendulum-action-candidates",
        "video": str(video.resolve()),
        "video_sha256": digest(video),
        "candidate": str(candidate.resolve()),
        "candidate_config_sha256": digest(candidate / "config.json"),
        "head_onnx_sha256": config["onnx_sha256"],
        "backbone_sha256": config["backbone_sha256"],
        "script_sha256": digest(output / "predict-source.py"),
        "model_family": config["family"],
        "arm": "rgb",
        "device": str(device),
        "nominal_video_fps": nominal_fps,
        "origin_decoder_pts_s": clock.origin_pts_s,
        "last_decoder_pts_s": clock.last_pts_s,
        "observed_duration_s": clock.observed_duration_s,
        "decoded_frames": clock.decoded_frames,
        "rgb_observations": len(rows),
        "accepted_observations": sum(row["accepted"] for row in rows),
        "minimum_confidence": MINIMUM_CONFIDENCE,
        "minimum_margin": MINIMUM_MARGIN,
        "scoring_enabled": False,
        "overall_score": None,
        "requires_review": True,
        "annotations_read": False,
        "timestamps": "real monotonic decoder PTS, normalized to first decoded frame",
        "encoding": {
            "batch_frames": BATCH_FRAMES,
            "autocast_fp16": device.type == "cuda",
            "context": "six observed frames up to current timestamp; 3s nominal past; explicit first-frame startup padding",
            "batch_buffering": "up to 32 sampled frames; batch contains independent image encodings, no temporal mixing",
            "video_mean_centering": False,
            "maximum_decoded_gap_seconds": MAX_DECODED_GAP_SECONDS,
            "maximum_observation_gap_seconds": MAX_OBSERVATION_GAP_SECONDS,
        },
        "segments": segments,
        "observations": [s for s in segments if s["actionId"] != "unknown"],
        "limitations": [
            "This is an action candidate timeline, not automatic operation-quality scoring.",
            "Video-decoded pixels differ from historical JPEG features; a smoke run is not a new accuracy measurement.",
            "Probabilities and inherited thresholds lack independent calibration validation.",
            "Observed timeline ends at the last actual decoded PTS; no final-frame duration is invented.",
        ],
    }
    (output / "observations.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--backbone",
        type=Path,
        default=ROOT / "output/real-lab-training-20261026/run-v1/backbone.safetensors",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    report = run(args.video, args.candidate, args.backbone, args.output, args.device)
    print(
        json.dumps(
            {
                "status": report["status"],
                "observations": report["rgb_observations"],
                "accepted": report["accepted_observations"],
                "segments": len(report["segments"]),
                "scoring_enabled": False,
                "output": str(args.output),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
