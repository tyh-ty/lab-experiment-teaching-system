"""Lightweight OpenCV/NumPy visual quality proxies for structurally quality-sensitive steps.

Strictly scoped to the two piloted Tier-1 experiments:
  - microscope / image: focus sharpness (Laplacian variance) + valid field contrast / blackout check
  - titration / titrate & read: indicator chromatic shift (CIE Lab a*/b* delta) across the window

Zero new dependencies; samples <=10 downscaled frames per targeted step (<0.25s/video)
and degrades gracefully on unreadable videos.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from experiment_evaluation import _half_up, _with_totals

_logger = logging.getLogger(__name__)

TARGET_EXPERIMENTS = {"microscope", "titration"}


def _downscale_bgr(frame: np.ndarray, max_side: int = 320) -> np.ndarray:
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_side or longest == 0:
        return frame
    scale = max_side / float(longest)
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def sample_window_frames(
    video_path: str | Path,
    intervals: Sequence[tuple[float, float]],
    *,
    max_frames: int = 8,
    max_side: int = 320,
) -> list[np.ndarray]:
    """Uniformly sample BGR frames across one or more [start, end] second intervals."""
    path = Path(video_path)
    if not path.is_file() or not intervals or max_frames <= 0:
        return []
    merged = sorted((float(s), float(e)) for s, e in intervals if float(e) > float(s))
    if not merged:
        return []
    start_t = merged[0][0]
    end_t = max(e for _, e in merged)
    if end_t <= start_t:
        return []

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    frames: list[np.ndarray] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0.0 or total_frames <= 0:
            return []
        duration = total_frames / fps
        t0 = max(0.0, min(start_t, duration))
        t1 = max(t0, min(end_t, duration))
        timestamps = (
            [t0]
            if max_frames == 1 or t1 - t0 < 1e-3
            else [t0 + (t1 - t0) * i / (max_frames - 1) for i in range(max_frames)]
        )
        for ts in timestamps:
            frame_idx = min(total_frames - 1, max(0, int(round(ts * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                frames.append(_downscale_bgr(frame, max_side=max_side))
    finally:
        cap.release()
    return frames


def assess_microscope_image_frames(frames: Sequence[np.ndarray]) -> dict[str, Any] | None:
    """Assess microscope image sharpness and field validity from sampled BGR frames."""
    if not frames:
        return None
    metrics: list[tuple[float, float, float]] = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        luma_mean = float(gray.mean())
        luma_std = float(gray.std())
        metrics.append((lap_var, luma_mean, luma_std))

    # Focus can improve during the step; evaluate using the sharpest top-3 frames.
    ranked = sorted(metrics, key=lambda m: (m[2] >= 8.0 and 12.0 <= m[1] <= 245.0, m[0]), reverse=True)
    top = ranked[: min(3, len(ranked))]
    top_lap = float(np.mean([m[0] for m in top]))
    top_mean = float(np.mean([m[1] for m in top]))
    top_std = float(np.mean([m[2] for m in top]))

    blackout_or_flat = top_std < 8.0 or top_mean < 12.0 or top_mean > 245.0
    # Thresholds calibrated on 44 real microscope videos (320px downscale):
    # clean real videos top-3 Laplacian variance min=382.1, P10=775.7, P50=1479.0;
    # moderate/severe defocus (sigma>=4) drops to 1.3..4.3, leaving a >75x safety margin.
    severe_defocus = not blackout_or_flat and top_lap < 5.0
    if blackout_or_flat:
        score = 0.20
        summary = f"显微视野过暗/过曝或无有效对比度（对比度={top_std:.1f}，均值={top_mean:.1f}）"
    elif severe_defocus:
        score = round(0.22 + 0.12 * min(1.0, top_lap / 5.0), 3)
        summary = f"显微画面严重失焦模糊（Laplacian={top_lap:.1f}）"
    elif top_lap < 30.0:
        score = round(0.45 + 0.20 * ((top_lap - 5.0) / 25.0), 3)
        summary = f"显微画面偏模糊，清晰度一般（Laplacian={top_lap:.1f}）"
    elif top_lap < 200.0:
        score = round(0.65 + 0.20 * ((top_lap - 30.0) / 170.0), 3)
        summary = f"显微画面清晰度中等（Laplacian={top_lap:.1f}）"
    else:
        score = round(min(1.0, 0.85 + 0.15 * min(1.0, (top_lap - 200.0) / 1800.0)), 3)
        summary = f"显微画面清晰度良好（Laplacian={top_lap:.1f}）"

    return {
        "kind": "microscope_focus",
        "score": score,
        "summary": summary,
        "details": {
            "sampledFrames": len(frames),
            "topLaplacianVar": round(top_lap, 2),
            "topLumaMean": round(top_mean, 2),
            "topLumaStd": round(top_std, 2),
            "blackoutOrFlat": blackout_or_flat,
            "severeDefocus": severe_defocus,
        },
    }


def assess_titration_color_shift_frames(frames: Sequence[np.ndarray]) -> dict[str, Any] | None:
    """Assess solution chromatic shift across a titration window via CIE Lab (a*, b*) delta."""
    if len(frames) < 2:
        return None
    ab_points: list[np.ndarray] = []
    for frame in frames:
        bgr = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        y0, y1 = int(h * 0.2), max(int(h * 0.2) + 1, int(h * 0.8))
        x0, x1 = int(w * 0.2), max(int(w * 0.2) + 1, int(w * 0.8))
        roi = bgr[y0:y1, x0:x1]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Convert OpenCV [0..255] Lab a/b channels to centered scale
        a_med = float(np.median(lab[:, :, 1]) - 128.0)
        b_med = float(np.median(lab[:, :, 2]) - 128.0)
        ab_points.append(np.array([a_med, b_med], dtype=np.float32))

    half = max(1, len(ab_points) // 2)
    early_ab = np.median(np.stack(ab_points[:half], axis=0), axis=0)
    late_ab = np.median(np.stack(ab_points[half:], axis=0), axis=0)
    delta_ab = float(np.linalg.norm(late_ab - early_ab))
    step_deltas = [
        float(np.linalg.norm(ab_points[i] - ab_points[i - 1])) for i in range(1, len(ab_points))
    ]
    max_step_ab = max(step_deltas) if step_deltas else 0.0

    if delta_ab >= 8.0 or max_step_ab >= 6.0:
        score = round(min(1.0, 0.85 + 0.15 * min(1.0, max(delta_ab, max_step_ab) / 20.0)), 3)
        summary = f"检测到明显溶液色度迁移（Δab={delta_ab:.1f}，峰值步变={max_step_ab:.1f}）"
    elif delta_ab >= 3.0 or max_step_ab >= 2.5:
        score = round(0.60 + 0.24 * min(1.0, (max(delta_ab, max_step_ab) - 2.5) / 5.5), 3)
        summary = f"检测到轻微溶液色度变化（Δab={delta_ab:.1f}）"
    else:
        score = round(0.40 + 0.19 * min(1.0, delta_ab / 3.0), 3)
        summary = f"滴定区间未检测到明显色度突变（Δab={delta_ab:.1f}）"

    return {
        "kind": "titration_color_shift",
        "score": score,
        "summary": summary,
        "details": {
            "sampledFrames": len(frames),
            "deltaAb": round(delta_ab, 2),
            "maxStepAb": round(max_step_ab, 2),
        },
    }


def enrich_evaluation_with_quality_proxies(
    evaluation: dict[str, Any],
    video_path: str | Path | None,
) -> dict[str, Any]:
    """Attach lightweight CV quality proxies to targeted steps without breaking automatic scoring."""
    protocol_id = evaluation.get("protocolId")
    if protocol_id not in TARGET_EXPERIMENTS or not video_path:
        return evaluation
    path = Path(video_path)
    if not path.is_file():
        return evaluation

    steps = evaluation.get("steps")
    if not isinstance(steps, list):
        return evaluation

    modified_score = False
    try:
        if protocol_id == "microscope":
            for step in steps:
                if step.get("id") != "image" or not step.get("evidence"):
                    continue
                intervals = [(ev["start"], ev["end"]) for ev in step["evidence"]]
                frames = sample_window_frames(path, intervals, max_frames=8)
                proxy = assess_microscope_image_frames(frames)
                if proxy is None:
                    continue
                proxy["attenuated"] = False
                step["qualityProxy"] = proxy
                # Conservative adjustment: only attenuate score when frame is clearly black/flat/severe-defocus (<0.35).
                if (
                    step.get("status") == "auto_scored"
                    and isinstance(step.get("score"), (int, float))
                    and step["score"] > 0
                    and proxy["score"] < 0.35
                ):
                    adjusted = _half_up(float(step["score"]) * 0.6)
                    step["score"] = min(int(step["score"]), max(0, adjusted))
                    step["reason"] = f"{step['reason']}；画面质量代理提示有效视野不足，已保守调至 {step['score']} 分"
                    proxy["attenuated"] = True
                    modified_score = True

        elif protocol_id == "titration":
            # Prefer titrate window; fall back to read window if titrate has no evidence.
            by_id = {s.get("id"): s for s in steps if isinstance(s, dict)}
            target_step = by_id.get("titrate") if by_id.get("titrate", {}).get("evidence") else by_id.get("read")
            if target_step and target_step.get("evidence"):
                intervals = [(ev["start"], ev["end"]) for ev in target_step["evidence"]]
                frames = sample_window_frames(path, intervals, max_frames=10)
                proxy = assess_titration_color_shift_frames(frames)
                if proxy is not None:
                    proxy["attenuated"] = False
                    target_step["qualityProxy"] = proxy
    except Exception as exc:
        _logger.warning("Quality proxy evaluation failed for %s (%s): %s", protocol_id, path, exc)
        return evaluation

    return _with_totals(evaluation) if modified_score else evaluation
