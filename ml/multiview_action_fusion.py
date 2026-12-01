"""Multi-camera and multi-view action recognition fusion.

Provides:
1. Intra-camera multi-view fusion (`fuse_intra_camera_views`): combines global RGB (v3),
   global DINOv2 (`dino`), and hand-crop DINOv2 (`dinohand`) streams with hybrid
   linear + geometric log-opinion pooling and missing-hand consensus veto prevention.
2. Inter-camera synchronized fusion (`align_camera_probabilities`, `compute_camera_weights`,
   `fuse_camera_streams`): aligns multiple cameras onto a shared canonical timeline using
   calibrated camera offsets (`offset_seconds`), then weights each camera at each timestamp
   by normalized inverse Shannon entropy, top-2 probability margin, hand visibility, and
   foreground action salience, followed by local temporal smoothing and confidence/margin
   gating.
3. End-to-end manifest runner (`run_multiview_fusion`) and clean OOF multi-view evaluator
   (`evaluate_clean_oof_multiview`), emitting `predictions.json` strictly compatible with
   `ml/codex_multiview_eval.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

from codex_multiview_eval import evaluate as codex_evaluate

BACKGROUND = "background"
UNKNOWN = "unknown"
EPS = 1e-8


@dataclass(frozen=True)
class FusionConfig:
    """Hyperparameters for intra-camera and inter-camera probability fusion."""

    entropy_beta: float = 2.2
    margin_beta: float = 1.8
    hand_beta: float = 0.8
    foreground_salience_beta: float = 1.6
    foreground_threshold: float = 0.42
    consensus_gamma: float = 0.35
    sharpen_temperature: float = 0.85
    smoothing_windows: int = 3
    min_confidence: float = 0.40
    min_margin: float = 0.06
    max_gap_seconds: float = 0.60
    allow_unknown: bool = True


DEFAULT_FUSION_CONFIG = FusionConfig()


@dataclass(frozen=True)
class CameraStream:
    """Single camera probability stream for a recording."""

    camera_id: str
    times: np.ndarray
    probabilities: np.ndarray
    offset_seconds: float = 0.0
    is_primary: bool = False
    hand_presence: np.ndarray | None = None


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    return clipped / np.maximum(clipped.sum(axis=-1, keepdims=True), EPS)


def _normalized_confidence_from_entropy(probs: np.ndarray) -> np.ndarray:
    """Return 1 - H(p)/log(C) in [0, 1] for probability array (..., C)."""
    p = _normalize_probs(probs)
    num_classes = p.shape[-1]
    if num_classes <= 1:
        return np.ones(p.shape[:-1], dtype=np.float64)
    entropy = -np.sum(p * np.log(p), axis=-1)
    max_entropy = np.log(float(num_classes))
    return np.clip(1.0 - entropy / max(max_entropy, EPS), 0.0, 1.0)


def _top2_margin(probs: np.ndarray) -> np.ndarray:
    """Return top1 - top2 probability margin in [0, 1] for (..., C)."""
    p = _normalize_probs(probs)
    if p.shape[-1] <= 1:
        return np.ones(p.shape[:-1], dtype=np.float64)
    sorted_p = np.sort(p, axis=-1)
    return np.clip(sorted_p[..., -1] - sorted_p[..., -2], 0.0, 1.0)


def sharpen_probabilities(probs: np.ndarray, temperature: float = 0.85) -> np.ndarray:
    """Power-scaling calibration in probability space."""
    p = _normalize_probs(probs)
    if abs(temperature - 1.0) < 1e-6:
        return p
    scaled = np.power(p, 1.0 / max(temperature, 0.05))
    return scaled / np.maximum(scaled.sum(axis=-1, keepdims=True), EPS)


def smooth_temporal_probabilities(probs: np.ndarray, window: int = 3) -> np.ndarray:
    """Apply edge-padded moving-average smoothing along time axis 0."""
    p = _normalize_probs(probs)
    if window <= 1 or len(p) <= 1:
        return p
    w = int(window)
    left = w // 2
    right = w - 1 - left
    kernel = np.ones(w, dtype=np.float64) / float(w)
    padded = np.pad(p, ((left, right), (0, 0)), mode="edge")
    smoothed = np.stack(
        [np.convolve(padded[:, c], kernel, mode="valid") for c in range(p.shape[1])],
        axis=1,
    )
    return _normalize_probs(smoothed)


def fuse_intra_camera_views(
    p_v3: np.ndarray,
    p_dino_global: np.ndarray,
    p_dino_hand: np.ndarray,
    hand_presence_ratio: np.ndarray | None = None,
    weight_dino: float = 0.58,
    temperature: float = 1.0,
    consensus_gamma: float = 0.12,
) -> np.ndarray:
    """Fuse v3 RGB, DINOv2 global, and DINOv2 hand-crop views within a single camera.

    Combines linear probability pooling with geometric (log-opinion) consensus pooling,
    and gates the hand-crop stream when `hand_presence_ratio` indicates hands are absent
    and the global views strongly agree.
    """
    v3 = _normalize_probs(p_v3)
    dg = _normalize_probs(p_dino_global)
    dh = _normalize_probs(p_dino_hand)
    if v3.shape != dg.shape or v3.shape != dh.shape:
        raise ValueError("Intra-camera view probability shapes must match")

    if hand_presence_ratio is None:
        h_ratio = np.ones(len(v3), dtype=np.float64)
    else:
        h_ratio = np.clip(np.asarray(hand_presence_ratio, dtype=np.float64), 0.0, 1.0)
        if h_ratio.shape != (len(v3),):
            raise ValueError("hand_presence_ratio must have shape (T,)")

    global_strong_agree = (v3.argmax(axis=1) == dg.argmax(axis=1)) & (
        np.minimum(v3.max(axis=1), dg.max(axis=1)) >= 0.65
    )
    suppress_hand = (h_ratio <= 0.01) & global_strong_agree & (dh.argmax(axis=1) != dg.argmax(axis=1))
    w_hand_in_dino = np.where(suppress_hand, 0.05, 0.50)[:, None]

    w_d = float(np.clip(weight_dino, 0.0, 1.0))
    w_v3 = 1.0 - w_d
    w_dg = w_d * (1.0 - w_hand_in_dino)
    w_dh = w_d * w_hand_in_dino

    linear_pool = w_v3 * v3 + w_dg * dg + w_dh * dh
    if consensus_gamma > 0.0:
        log_pool = np.exp(
            w_v3 * np.log(np.clip(v3, EPS, 1.0))
            + w_dg * np.log(np.clip(dg, EPS, 1.0))
            + w_dh * np.log(np.clip(dh, EPS, 1.0))
        )
        log_pool = _normalize_probs(log_pool)
        g = float(np.clip(consensus_gamma, 0.0, 1.0))
        blended = (1.0 - g) * linear_pool + g * log_pool
    else:
        blended = linear_pool
    return sharpen_probabilities(blended, temperature=temperature)


def align_camera_probabilities(
    cam_times: np.ndarray,
    cam_probs: np.ndarray,
    canonical_times: np.ndarray,
    offset_seconds: float = 0.0,
    max_gap_seconds: float = 0.60,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate camera probabilities onto canonical timestamps.

    A canonical timestamp `t` corresponds to local camera timestamp `t + offset_seconds`.
    Timestamps with nearest sample distance > `max_gap_seconds` are marked invalid.
    """
    c_times = np.asarray(canonical_times, dtype=np.float64)
    k_times = np.asarray(cam_times, dtype=np.float64)
    k_probs = _normalize_probs(cam_probs)

    if k_times.ndim != 1 or c_times.ndim != 1 or len(k_times) != len(k_probs):
        raise ValueError("cam_times and cam_probs must be aligned 1-D/2-D arrays")
    if len(k_times) == 0:
        return (
            np.full((len(c_times), k_probs.shape[1]), 1.0 / k_probs.shape[1]),
            np.zeros(len(c_times), dtype=bool),
        )

    order = np.argsort(k_times)
    k_times = k_times[order]
    k_probs = k_probs[order]

    query_times = c_times + float(offset_seconds)
    nearest_idx = np.searchsorted(k_times, query_times)
    left_idx = np.clip(nearest_idx - 1, 0, len(k_times) - 1)
    right_idx = np.clip(nearest_idx, 0, len(k_times) - 1)
    min_dist = np.minimum(
        np.abs(query_times - k_times[left_idx]),
        np.abs(query_times - k_times[right_idx]),
    )
    valid_mask = min_dist <= float(max_gap_seconds) + 1e-9

    aligned = np.column_stack(
        [np.interp(query_times, k_times, k_probs[:, c]) for c in range(k_probs.shape[1])]
    )
    return _normalize_probs(aligned), valid_mask


def compute_camera_weights(
    probs_stack: np.ndarray,
    valid_mask: np.ndarray,
    hand_presence: np.ndarray | None = None,
    background_index: int | None = 0,
    config: FusionConfig = DEFAULT_FUSION_CONFIG,
) -> np.ndarray:
    """Compute per-camera, per-timestamp fusion weights of shape (K, T)."""
    p = _normalize_probs(probs_stack)
    num_cams, num_steps, num_classes = p.shape
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.shape != (num_cams, num_steps):
        raise ValueError("valid_mask must have shape (K, T)")

    conf_ent = _normalized_confidence_from_entropy(p)
    margin = _top2_margin(p)

    if hand_presence is None:
        hand_score = np.zeros((num_cams, num_steps), dtype=np.float64)
    else:
        hand_score = np.clip(np.asarray(hand_presence, dtype=np.float64), 0.0, 1.0)
        if hand_score.shape != (num_cams, num_steps):
            raise ValueError("hand_presence must have shape (K, T)")

    fg_boost = np.zeros((num_cams, num_steps), dtype=np.float64)
    if background_index is not None and 0 <= background_index < num_classes and num_classes > 1:
        p_bg = p[:, :, background_index]
        fg_mask = np.ones(num_classes, dtype=bool)
        fg_mask[background_index] = False
        max_fg = p[:, :, fg_mask].max(axis=-1)
        is_fg_top = p.argmax(axis=-1) != background_index
        active_fg = is_fg_top & (max_fg >= config.foreground_threshold)
        fg_boost = np.where(active_fg, (1.0 - p_bg) * max_fg, 0.0)

    logits = (
        config.entropy_beta * conf_ent
        + config.margin_beta * margin
        + config.hand_beta * hand_score
        + config.foreground_salience_beta * fg_boost
    )
    logits = logits - logits.max(axis=0, keepdims=True)
    raw_weights = np.where(valid, np.exp(logits), 0.0)

    denom = raw_weights.sum(axis=0, keepdims=True)
    uniform = np.ones((num_cams, num_steps), dtype=np.float64) / float(max(num_cams, 1))
    return np.where(denom > EPS, raw_weights / np.maximum(denom, EPS), uniform)


def decode_predictions(
    probs: np.ndarray,
    classes: list[str],
    config: FusionConfig,
    valid_mask: np.ndarray | None = None,
) -> tuple[list[str], list[bool], np.ndarray]:
    """Decode class labels and acceptance flags from smoothed probabilities.

    Any timestamp with `valid_mask[t] == False` is unconditionally rejected as
    `("unknown", False)` so stale endpoint-clamped probabilities can never be accepted.
    """
    p = _normalize_probs(probs)
    top_idx = p.argmax(axis=1)
    top_conf = p.max(axis=1).copy()
    margin = _top2_margin(p)
    valid = (
        np.ones(len(p), dtype=bool)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=bool)
    )
    if valid.shape != (len(p),):
        raise ValueError("valid_mask in decode_predictions must have shape (T,)")

    labels: list[str] = []
    accepted: list[bool] = []
    for t_idx, (idx, conf, m, is_valid) in enumerate(
        zip(top_idx.tolist(), top_conf.tolist(), margin.tolist(), valid.tolist())
    ):
        if not is_valid:
            labels.append(UNKNOWN)
            accepted.append(False)
            top_conf[t_idx] = 0.0
            continue
        is_ok = (conf >= config.min_confidence) and (m >= config.min_margin)
        if is_ok:
            labels.append(classes[idx])
            accepted.append(True)
        elif config.allow_unknown:
            labels.append(UNKNOWN)
            accepted.append(False)
        else:
            labels.append(classes[idx])
            accepted.append(False)
    return labels, accepted, top_conf


def fuse_camera_streams(
    streams: list[CameraStream],
    classes: list[str],
    canonical_times: np.ndarray | None = None,
    config: FusionConfig = DEFAULT_FUSION_CONFIG,
) -> dict[str, Any]:
    """Fuse multiple synchronized camera streams onto a shared timeline.

    The single-view baseline is deterministically taken from the designated primary
    camera (`is_primary=True`, or `streams[0]` if none is marked), NEVER by inspecting
    ground-truth labels.
    """
    if not streams:
        raise ValueError("At least one CameraStream is required")
    if not classes or any(c == UNKNOWN for c in classes):
        raise ValueError("classes must be nonempty and exclude 'unknown'")

    primary_candidates = [s for s in streams if s.is_primary]
    primary_stream = primary_candidates[0] if primary_candidates else streams[0]

    if canonical_times is None:
        c_times = np.asarray(primary_stream.times, dtype=np.float64) - float(primary_stream.offset_seconds)
    else:
        c_times = np.asarray(canonical_times, dtype=np.float64)

    aligned_list = []
    valid_list = []
    hand_list = []
    primary_idx = streams.index(primary_stream)

    for stream in streams:
        aligned_p, valid_m = align_camera_probabilities(
            cam_times=stream.times,
            cam_probs=stream.probabilities,
            canonical_times=c_times,
            offset_seconds=stream.offset_seconds,
            max_gap_seconds=config.max_gap_seconds,
        )
        aligned_list.append(aligned_p)
        valid_list.append(valid_m)
        if stream.hand_presence is not None:
            query_t = c_times + float(stream.offset_seconds)
            s_times = np.asarray(stream.times, dtype=np.float64)
            s_hand = np.asarray(stream.hand_presence, dtype=np.float64)
            order = np.argsort(s_times)
            interp_hand = np.interp(query_t, s_times[order], s_hand[order])
            hand_list.append(np.where(valid_m, interp_hand, 0.0))
        else:
            hand_list.append(np.zeros(len(c_times), dtype=np.float64))

    probs_stack = np.stack(aligned_list, axis=0)
    valid_mask = np.stack(valid_list, axis=0)
    hand_stack = np.stack(hand_list, axis=0) if any(s.hand_presence is not None for s in streams) else None

    bg_idx = classes.index(BACKGROUND) if BACKGROUND in classes else None
    weights = compute_camera_weights(
        probs_stack=probs_stack,
        valid_mask=valid_mask,
        hand_presence=hand_stack,
        background_index=bg_idx,
        config=config,
    )

    weighted_linear = np.sum(weights[:, :, None] * probs_stack, axis=0)
    if len(streams) > 1 and config.consensus_gamma > 0.0:
        log_pool = np.exp(np.sum(weights[:, :, None] * np.log(np.clip(probs_stack, EPS, 1.0)), axis=0))
        log_pool = _normalize_probs(log_pool)
        g = float(np.clip(config.consensus_gamma, 0.0, 1.0))
        combined = _normalize_probs((1.0 - g) * weighted_linear + g * log_pool)
    else:
        combined = weighted_linear

    smoothed = smooth_temporal_probabilities(combined, window=config.smoothing_windows)
    fused_probs = sharpen_probabilities(smoothed, temperature=config.sharpen_temperature)

    primary_probs = smooth_temporal_probabilities(aligned_list[primary_idx], window=config.smoothing_windows)
    primary_valid = valid_mask[primary_idx]
    any_valid = valid_mask.any(axis=0)
    baseline_labels, baseline_accepted, baseline_conf = decode_predictions(
        primary_probs, classes, config, valid_mask=primary_valid
    )
    candidate_labels, candidate_accepted, candidate_conf = decode_predictions(
        fused_probs, classes, config, valid_mask=any_valid
    )

    return {
        "canonical_times": c_times,
        "primary_camera_id": primary_stream.camera_id,
        "camera_weights": weights,
        "valid_mask": valid_mask,
        "baseline_probabilities": primary_probs,
        "fused_probabilities": fused_probs,
        "baseline_labels": baseline_labels,
        "baseline_accepted": baseline_accepted,
        "baseline_confidence": baseline_conf,
        "candidate_labels": candidate_labels,
        "candidate_accepted": candidate_accepted,
        "candidate_confidence": candidate_conf,
    }


def _segments_from_labels(
    labels: list[str],
    accepted: list[bool],
    confidences: np.ndarray,
    times: np.ndarray,
    stride_seconds: float = 0.5,
    min_segment_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    """Convert window predictions into merged action observation intervals."""
    if len(times) == 0:
        return []
    rows: list[dict[str, Any]] = []
    start = 0
    effective = [lbl if acc and lbl not in {BACKGROUND, UNKNOWN} else None for lbl, acc in zip(labels, accepted)]
    for idx in range(1, len(effective) + 1):
        if idx < len(effective) and effective[idx] == effective[start]:
            continue
        label = effective[start]
        begin = float(max(0.0, times[start] - stride_seconds))
        end = float(times[idx - 1])
        if label is not None and (end - begin) >= min_segment_seconds - 1e-6:
            rows.append(
                {
                    "id": f"action-{len(rows) + 1}",
                    "label": label,
                    "start": round(begin, 2),
                    "end": round(end, 2),
                    "confidence": round(float(confidences[start:idx].mean()), 4),
                    "source": "multiview-action-fusion",
                }
            )
        start = idx
    return rows


def _truth_at_timestamp(segments: list[dict[str, Any]], t: float) -> tuple[str | None, str]:
    """Resolve (truth_label, event_id) from interval annotations at timestamp t."""
    for idx, seg in enumerate(segments):
        start = float(seg.get("start", seg.get("start_sec", 0.0)))
        end = float(seg.get("end", seg.get("end_sec", 0.0)))
        if start - 1e-6 <= t <= end + 1e-6:
            label = seg.get("label") or seg.get("action")
            event_id = str(seg.get("event_id") or seg.get("id") or f"ev_{idx + 1}")
            return (str(label) if label else None), event_id
    return None, "ev_unlabeled"


def _load_camera_probabilities_from_entry(
    cam_entry: dict[str, Any],
    base_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load (timestamps, probabilities, hand_presence) for one camera entry."""
    if "probabilities" in cam_entry and "timestamps" in cam_entry:
        times = np.asarray(cam_entry["timestamps"], dtype=np.float64)
        probs = np.asarray(cam_entry["probabilities"], dtype=np.float64)
        hand = (
            np.asarray(cam_entry["hand_presence"], dtype=np.float64)
            if cam_entry.get("hand_presence") is not None
            else None
        )
        return times, _normalize_probs(probs), hand

    if "npz_path" in cam_entry:
        npz_path = Path(cam_entry["npz_path"])
        if not npz_path.is_absolute():
            npz_path = base_dir / npz_path
        with np.load(npz_path, allow_pickle=False) as data:
            times = data["times"].astype(np.float64)
            hand = data["hand_present"].astype(np.float64) if "hand_present" in data else None
            if "probabilities" in data:
                probs = data["probabilities"].astype(np.float64)
            elif all(k in data for k in ("p_v3", "p_dino", "p_dinohand")):
                probs = fuse_intra_camera_views(
                    data["p_v3"], data["p_dino"], data["p_dinohand"], hand_presence_ratio=hand
                )
            else:
                raise ValueError(f"Unsupported npz format in {npz_path}")
            return times, _normalize_probs(probs), hand

    raise ValueError(f"Camera entry {cam_entry.get('camera_id')} missing probabilities or npz_path")


def run_multiview_fusion(
    manifest_path: Path | str,
    output_dir: Path | str,
    config: FusionConfig = DEFAULT_FUSION_CONFIG,
) -> dict[str, Any]:
    """Run multi-camera action fusion on a manifest and emit Codex-verifiable outputs."""
    m_path = Path(manifest_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = m_path.read_bytes()
    manifest = json.loads(raw_bytes.decode("utf-8-sig"))
    classes: list[str] = list(manifest["classes"])
    label_status: str = str(manifest.get("label_status", "AI 弱标注"))

    recordings = manifest.get("recordings", [])
    if not recordings and "videos" in manifest:
        grouped: dict[str, dict[str, Any]] = {}
        for item in manifest["videos"]:
            rec_id = str(item["recording_id"])
            rec = grouped.setdefault(
                rec_id,
                {
                    "recording_id": rec_id,
                    "source_id": str(item.get("source_id", rec_id)),
                    "experiment": str(item.get("experiment", "unknown")),
                    "view_mode": str(item.get("view_mode", "synced_multicam")),
                    "split": str(item.get("split", "test")),
                    "segments": item.get("segments", []),
                    "cameras": [],
                },
            )
            rec["cameras"].append(item)
        recordings = list(grouped.values())

    prediction_rows: list[dict[str, Any]] = []
    observations_by_recording: dict[str, Any] = {}

    for rec in recordings:
        rec_id = str(rec["recording_id"])
        source_id = str(rec.get("source_id", rec_id))
        split = str(rec.get("split", "test"))
        cam_entries = rec["cameras"]

        streams: list[CameraStream] = []
        for idx, cam in enumerate(cam_entries):
            c_times, c_probs, c_hand = _load_camera_probabilities_from_entry(cam, m_path.parent)
            streams.append(
                CameraStream(
                    camera_id=str(cam["camera_id"]),
                    times=c_times,
                    probabilities=c_probs,
                    offset_seconds=float(cam.get("offset_seconds", cam.get("offset", 0.0))),
                    is_primary=bool(cam.get("is_primary", idx == 0)),
                    hand_presence=c_hand,
                )
            )

        canonical_times = (
            np.asarray(rec["timestamps"], dtype=np.float64)
            if rec.get("timestamps") is not None
            else None
        )
        fused = fuse_camera_streams(
            streams=streams,
            classes=classes,
            canonical_times=canonical_times,
            config=config,
        )
        c_times = fused["canonical_times"]

        truth_list: list[str | None]
        event_list: list[str]
        if rec.get("truth") is not None:
            truth_list = [str(x) if x is not None else None for x in rec["truth"]]
            event_list = (
                [str(e) for e in rec["event_ids"]]
                if rec.get("event_ids") is not None
                else [f"ev_{i}" for i in range(len(c_times))]
            )
        elif rec.get("segments"):
            pairs = [_truth_at_timestamp(rec["segments"], float(t)) for t in c_times]
            truth_list = [p[0] for p in pairs]
            event_list = [p[1] for p in pairs]
        else:
            truth_list = [None] * len(c_times)
            event_list = [f"ev_{i}" for i in range(len(c_times))]

        baseline_override = rec.get("baseline_labels")
        baseline_acc_override = rec.get("baseline_accepted")

        for i, t_val in enumerate(c_times.tolist()):
            b_lbl = str(baseline_override[i]) if baseline_override is not None else fused["baseline_labels"][i]
            b_acc = (
                bool(baseline_acc_override[i])
                if baseline_acc_override is not None
                else (b_lbl != UNKNOWN and bool(fused["baseline_accepted"][i]))
            )
            c_lbl = fused["candidate_labels"][i]
            c_acc = bool(fused["candidate_accepted"][i]) and (c_lbl != UNKNOWN)

            prediction_rows.append(
                {
                    "recording_id": rec_id,
                    "source_id": source_id,
                    "event_id": event_list[i],
                    "time": round(float(t_val), 4),
                    "truth": truth_list[i],
                    "baseline": b_lbl,
                    "baseline_accepted": b_acc,
                    "candidate": c_lbl,
                    "accepted": c_acc,
                    "split": split,
                }
            )

        observations_by_recording[rec_id] = {
            "recording_id": rec_id,
            "source_id": source_id,
            "primary_camera_id": fused["primary_camera_id"],
            "camera_ids": [s.camera_id for s in streams],
            "observations": _segments_from_labels(
                labels=fused["candidate_labels"],
                accepted=fused["candidate_accepted"],
                confidences=fused["candidate_confidence"],
                times=c_times,
            ),
        }

    predictions_payload = {
        "schema": "paired-multiview-predictions-v1",
        "manifest_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "label_status": label_status,
        "fusion_config": asdict(config),
        "classes": classes,
        "rows": prediction_rows,
    }
    predictions_path = out_dir / "predictions.json"
    predictions_path.write_text(
        json.dumps(predictions_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    observations_path = out_dir / "observations.json"
    observations_path.write_text(
        json.dumps({"recordings": observations_by_recording}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    eval_summary = codex_evaluate(predictions_payload)
    eval_summary["manifest_path"] = str(m_path)
    eval_summary["manifest_sha256"] = predictions_payload["manifest_sha256"]
    eval_summary["predictions_path"] = str(predictions_path)
    eval_summary["predictions_sha256"] = hashlib.sha256(predictions_path.read_bytes()).hexdigest()

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(
        json.dumps(eval_summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return eval_summary


def evaluate_clean_oof_multiview(
    output_dir: Path | str,
    oof_npz_path: Path | None = None,
    features_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate view-adaptive intra-camera fusion + per-video temporal smoothing on clean OOF."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_path = oof_npz_path or (
        ROOT / "output/codex_accuracy_prior_20261102/fusion_clean_oof_20261103/verified_inputs/oof.npz"
    )
    feat_dir = features_dir or (ROOT / "output/dinov2-20261102/features")

    with np.load(oof_path, allow_pickle=False) as data:
        rgb = data["rgb"].astype(np.float64)
        dino = data["dino"].astype(np.float64)
        dinohand = data["dinohand"].astype(np.float64)
        fused_058 = data["fused"].astype(np.float64)
        videos = data["video"]
        truth = data["truth"].astype(int)
        times = data["time"].astype(np.float64)
        actions = [str(a) for a in data["actions"].tolist()]
        clusters = data["content_cluster"]
        primary = data["primary"].astype(bool)

    keep_indices = np.flatnonzero(primary)
    unique_videos: list[str] = []
    seen_v: set[str] = set()
    for idx in keep_indices.tolist():
        v_id = str(videos[idx])
        if v_id not in seen_v:
            seen_v.add(v_id)
            unique_videos.append(v_id)

    rows_smoothed_base: list[dict[str, Any]] = []
    rows_unsmoothed_base: list[dict[str, Any]] = []
    v3_correct = 0
    v3_smooth_correct = 0
    f058_correct = 0
    f058_smooth_correct = 0
    cand_correct = 0

    for v_id in unique_videos:
        v_mask = (videos == v_id) & primary
        v_times = times[v_mask]
        v_truth = truth[v_mask]
        v_rgb = rgb[v_mask]
        v_dino = dino[v_mask]
        v_hand = dinohand[v_mask]
        v_f058 = fused_058[v_mask]
        v_cluster = str(clusters[v_mask][0])

        npz_file = feat_dir / f"{v_id}.npz"
        if npz_file.is_file():
            with np.load(npz_file, allow_pickle=False) as f_data:
                present = f_data["present"].astype(np.float64)
            ends = np.minimum((v_times * 5.0).astype(int), max(len(present) - 1, 0))
            chosen = np.maximum(0, ends[:, None] - 3 * np.arange(5, -1, -1))
            hand_ratio = present[chosen].mean(axis=1) if len(present) else np.full(len(v_times), 0.5)
        else:
            hand_ratio = np.full(len(v_times), 0.5, dtype=np.float64)

        p_intra = fuse_intra_camera_views(
            p_v3=v_rgb,
            p_dino_global=v_dino,
            p_dino_hand=v_hand,
            hand_presence_ratio=hand_ratio,
            weight_dino=0.58,
            temperature=1.0,
            consensus_gamma=0.12,
        )
        p_cand = sharpen_probabilities(smooth_temporal_probabilities(p_intra, window=5), temperature=0.90)

        # Fair 5-window smoothed baselines (exact same 5-window moving average as candidate)
        p_f058_linear = 0.42 * _normalize_probs(v_rgb) + 0.58 * 0.5 * (
            _normalize_probs(v_dino) + _normalize_probs(v_hand)
        )
        p_f058_smooth = sharpen_probabilities(
            smooth_temporal_probabilities(p_f058_linear, window=5), temperature=0.90
        )
        p_v3_smooth = smooth_temporal_probabilities(v_rgb, window=5)

        b_unsmoothed_idx = v_f058.argmax(axis=1)
        b_smooth_idx = p_f058_smooth.argmax(axis=1)
        c_idx = p_cand.argmax(axis=1)
        v3_idx = v_rgb.argmax(axis=1)
        v3_s_idx = p_v3_smooth.argmax(axis=1)

        v3_correct += int((v3_idx == v_truth).sum())
        v3_smooth_correct += int((v3_s_idx == v_truth).sum())
        f058_correct += int((b_unsmoothed_idx == v_truth).sum())
        f058_smooth_correct += int((b_smooth_idx == v_truth).sum())
        cand_correct += int((c_idx == v_truth).sum())

        for i in range(len(v_times)):
            common = {
                "recording_id": v_id,
                "source_id": v_cluster,
                "event_id": f"seg_{actions[int(v_truth[i])]}",
                "time": round(float(v_times[i]), 4),
                "truth": actions[int(v_truth[i])],
                "baseline_accepted": True,
                "candidate": actions[int(c_idx[i])],
                "accepted": True,
                "split": "dev",
            }
            rows_smoothed_base.append({**common, "baseline": actions[int(b_smooth_idx[i])]})
            rows_unsmoothed_base.append({**common, "baseline": actions[int(b_unsmoothed_idx[i])]})

    payload_smoothed = {
        "schema": "paired-multiview-predictions-v1",
        "label_status": "clean_oof_3fold_cluster_isolated_same_5win_smoothing",
        "classes": actions,
        "rows": rows_smoothed_base,
    }
    payload_unsmoothed = {
        "schema": "paired-multiview-predictions-v1",
        "label_status": "clean_oof_3fold_cluster_isolated_vs_unsmoothed_f058",
        "classes": actions,
        "rows": rows_unsmoothed_base,
    }
    pred_path = out_dir / "clean_oof_predictions.json"
    pred_path.write_text(json.dumps(payload_smoothed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pred_unsmoothed_path = out_dir / "clean_oof_unsmoothed_baseline_predictions.json"
    pred_unsmoothed_path.write_text(
        json.dumps(payload_unsmoothed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = codex_evaluate(payload_smoothed)
    report_vs_unsmoothed = codex_evaluate(payload_unsmoothed)
    total_w = len(rows_smoothed_base)
    report["clean_oof_comparison"] = {
        "windows": total_w,
        "videos": len(unique_videos),
        "source_clusters": report["dev"]["source_groups"],
        "single_view_v3_accuracy": round(v3_correct / max(total_w, 1), 6),
        "single_view_v3_smoothed5_accuracy": round(v3_smooth_correct / max(total_w, 1), 6),
        "unsmoothed_fusion_058_accuracy": round(f058_correct / max(total_w, 1), 6),
        "smoothed5_fusion_058_accuracy": round(f058_smooth_correct / max(total_w, 1), 6),
        "multiview_gated_smoothed_accuracy": round(cand_correct / max(total_w, 1), 6),
        "pure_smoothing_gain_pp": round((f058_smooth_correct - f058_correct) * 100.0 / max(total_w, 1), 4),
        "pure_consensus_gain_vs_smoothed5_f058_pp": round(
            (cand_correct - f058_smooth_correct) * 100.0 / max(total_w, 1), 4
        ),
        "delta_vs_v3_pp": round((cand_correct - v3_correct) * 100.0 / max(total_w, 1), 4),
        "delta_vs_fusion_058_pp": round((cand_correct - f058_correct) * 100.0 / max(total_w, 1), 4),
        "vs_smoothed5_fusion_058_62_clusters": {
            "source_macro_accuracy_delta": report["dev"]["source_macro_accuracy_delta"],
            "source_bootstrap_delta_ci95": report["dev"]["source_bootstrap_delta_ci95"],
            "group_macro_baseline_accuracy": report["dev"]["group_macro_baseline_accuracy"],
            "group_macro_candidate_accuracy": report["dev"]["group_macro_candidate_accuracy"],
        },
        "vs_unsmoothed_fusion_058_62_clusters": {
            "source_macro_accuracy_delta": report_vs_unsmoothed["dev"]["source_macro_accuracy_delta"],
            "source_bootstrap_delta_ci95": report_vs_unsmoothed["dev"]["source_bootstrap_delta_ci95"],
            "group_macro_baseline_accuracy": report_vs_unsmoothed["dev"]["group_macro_baseline_accuracy"],
            "group_macro_candidate_accuracy": report_vs_unsmoothed["dev"]["group_macro_candidate_accuracy"],
        },
    }
    summary_path = out_dir / "clean_oof_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None, help="Path to multiview manifest.json")
    parser.add_argument("--clean-oof", action="store_true", help="Evaluate on clean 3-fold OOF real video dataset")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for predictions and summary")
    args = parser.parse_args()
    if args.clean_oof:
        report = evaluate_clean_oof_multiview(output_dir=args.output_dir)
        print(json.dumps(report["clean_oof_comparison"], ensure_ascii=False))
    elif args.manifest is not None:
        summary = run_multiview_fusion(manifest_path=args.manifest, output_dir=args.output_dir)
        print(json.dumps({"output_dir": str(args.output_dir), "test": summary.get("test")}, ensure_ascii=False))
    else:
        raise ValueError("Specify either --manifest or --clean-oof")


if __name__ == "__main__":
    main()
