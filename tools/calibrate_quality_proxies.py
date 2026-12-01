"""Calibrate and benchmark backend/quality_proxies.py on real recorded videos.

Measures:
  1. Metric distributions (Laplacian sharpness, luma mean/std, CIE Lab delta_ab / max_step_ab)
     across all local real `microscope` and `titration` videos.
  2. False-attenuation rate on normal real videos (target: 0%).
  3. Per-video wall-clock latency (P50 / P95 / max ms).
  4. Degradation & positive-control detection recall on real frames perturbed by
     blackout, overexposure, severe defocus blur, static/no-shift, and indicator pink shift.

Writes JSON + Markdown reports to `output/quality-proxy-calibration/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from quality_proxies import (  # noqa: E402
    assess_microscope_image_frames,
    assess_titration_color_shift_frames,
    sample_window_frames,
)

DEFAULT_DATASET_ROOTS = [
    "datasets/confirm-v2-fresh-20261128",
    "datasets/wave2-wetlab-20261127",
    "datasets/wave3-expand-20261127",
    "datasets/wave4-wetlab-boost-20261129",
    "datasets/wave5-force-microscope-20261130",
]


def _collect_videos(experiment: str) -> list[Path]:
    seen_stems: set[str] = set()
    videos: list[Path] = []
    for rel in DEFAULT_DATASET_ROOTS:
        raw_dir = REPO_ROOT / rel / experiment / "raw"
        if not raw_dir.is_dir():
            continue
        for mp4 in sorted(raw_dir.glob("*.mp4")):
            if mp4.stem in seen_stems:
                continue
            seen_stems.add(mp4.stem)
            videos.append(mp4)
    return videos


def _probe_duration(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return total / fps if fps > 0 and total > 0 else 0.0
    finally:
        cap.release()


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0}
    arr = np.array(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def _run_microscope_calibration(videos: list[Path]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    degradation_checks = {
        "blackout_detected": 0,
        "overexposed_detected": 0,
        "severe_defocus_attenuated": 0,
        "defocus_lower_than_clean": 0,
        "total_tested": 0,
    }

    for mp4 in videos:
        dur = _probe_duration(mp4)
        if dur <= 1.0:
            continue
        intervals = [(dur * 0.25, dur * 0.80)]
        t0 = time.perf_counter()
        frames = sample_window_frames(mp4, intervals, max_frames=8)
        proxy = assess_microscope_image_frames(frames)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not proxy:
            continue
        latencies_ms.append(elapsed_ms)
        details = proxy["details"]
        attenuated = proxy["score"] < 0.35
        records.append(
            {
                "video": str(mp4.relative_to(REPO_ROOT)).replace("\\", "/"),
                "duration_s": round(dur, 1),
                "latency_ms": round(elapsed_ms, 1),
                "score": proxy["score"],
                "attenuated": attenuated,
                **details,
            }
        )

        # Synthetic perturbation checks on real frames
        degradation_checks["total_tested"] += 1
        black_frames = [np.zeros_like(f) for f in frames]
        white_frames = [np.full_like(f, 252) for f in frames]
        blur_frames = [cv2.GaussianBlur(f, (31, 31), 15.0) for f in frames]

        p_black = assess_microscope_image_frames(black_frames)
        p_white = assess_microscope_image_frames(white_frames)
        p_blur = assess_microscope_image_frames(blur_frames)
        if p_black and p_black["score"] < 0.35:
            degradation_checks["blackout_detected"] += 1
        if p_white and p_white["score"] < 0.35:
            degradation_checks["overexposed_detected"] += 1
        if p_blur and p_blur["score"] < 0.35:
            degradation_checks["severe_defocus_attenuated"] += 1
        if p_blur and p_blur["score"] < proxy["score"]:
            degradation_checks["defocus_lower_than_clean"] += 1

    attenuated_videos = [r for r in records if r["attenuated"]]
    return {
        "video_count": len(records),
        "false_attenuation_count": len(attenuated_videos),
        "false_attenuation_rate": round(len(attenuated_videos) / max(1, len(records)), 4),
        "attenuated_videos": attenuated_videos,
        "latency_ms": _stats(latencies_ms),
        "score_dist": _stats([r["score"] for r in records]),
        "top_laplacian_var_dist": _stats([r["topLaplacianVar"] for r in records]),
        "top_luma_mean_dist": _stats([r["topLumaMean"] for r in records]),
        "top_luma_std_dist": _stats([r["topLumaStd"] for r in records]),
        "degradation_checks": degradation_checks,
        "records": records,
    }


def _apply_pink_endpoint(frame: np.ndarray, alpha: float) -> np.ndarray:
    """Blend a realistic phenolphthalein pink tint into the central solution ROI."""
    out = frame.copy().astype(np.float32)
    h, w = out.shape[:2]
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)
    # BGR pink tint (boost R and B slightly, attenuate G)
    pink = np.array([210.0, 140.0, 240.0], dtype=np.float32)
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - alpha) + pink * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _run_titration_calibration(videos: list[Path]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    control_checks = {
        "static_no_shift_low_score": 0,
        "pink_shift_detected": 0,
        "total_tested": 0,
    }

    for mp4 in videos:
        dur = _probe_duration(mp4)
        if dur <= 1.0:
            continue
        intervals = [(dur * 0.20, dur * 0.80)]
        t0 = time.perf_counter()
        frames = sample_window_frames(mp4, intervals, max_frames=10)
        proxy = assess_titration_color_shift_frames(frames)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not proxy:
            continue
        latencies_ms.append(elapsed_ms)
        details = proxy["details"]
        records.append(
            {
                "video": str(mp4.relative_to(REPO_ROOT)).replace("\\", "/"),
                "duration_s": round(dur, 1),
                "latency_ms": round(elapsed_ms, 1),
                "score": proxy["score"],
                **details,
            }
        )

        # Negative (static identical frame) and positive (injected pink endpoint) controls
        control_checks["total_tested"] += 1
        static_frames = [frames[0].copy() for _ in range(10)]
        pink_frames = [
            frames[0].copy() if i < 5 else _apply_pink_endpoint(frames[0], alpha=0.45)
            for i in range(10)
        ]
        p_static = assess_titration_color_shift_frames(static_frames)
        p_pink = assess_titration_color_shift_frames(pink_frames)
        if p_static and p_static["score"] <= 0.45:
            control_checks["static_no_shift_low_score"] += 1
        if p_pink and p_pink["score"] >= 0.85:
            control_checks["pink_shift_detected"] += 1

    tier_counts = {
        "strong_shift_ge_085": sum(1 for r in records if r["score"] >= 0.85),
        "mild_shift_060_085": sum(1 for r in records if 0.60 <= r["score"] < 0.85),
        "weak_or_none_lt_060": sum(1 for r in records if r["score"] < 0.60),
    }
    return {
        "video_count": len(records),
        "tier_counts": tier_counts,
        "latency_ms": _stats(latencies_ms),
        "score_dist": _stats([r["score"] for r in records]),
        "delta_ab_dist": _stats([r["deltaAb"] for r in records]),
        "max_step_ab_dist": _stats([r["maxStepAb"] for r in records]),
        "control_checks": control_checks,
        "records": records,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    mic = report["microscope"]
    tit = report["titration"]
    lines = [
        "# Quality Proxy Real-Video Calibration Report",
        "",
        f"- **Generated At**: `{report['generated_at']}`",
        f"- **Total Real Videos Audited**: **{mic['video_count'] + tit['video_count']}** "
        f"(`microscope`: {mic['video_count']}, `titration`: {tit['video_count']})",
        "",
        "## 1. Microscope (`microscope_focus`)",
        f"- **False Attenuation Rate (`score < 0.35` on real videos)**: "
        f"**{mic['false_attenuation_count']}/{mic['video_count']} ({mic['false_attenuation_rate'] * 100:.2f}%)**",
        f"- **Latency (ms)**: P50 `{mic['latency_ms'].get('p50')}` | P95 `{mic['latency_ms'].get('p95')}` | Max `{mic['latency_ms'].get('max')}`",
        f"- **Score Distribution**: min `{mic['score_dist'].get('min')}` | P10 `{mic['score_dist'].get('p10')}` | P50 `{mic['score_dist'].get('p50')}` | P90 `{mic['score_dist'].get('p90')}`",
        f"- **Top-3 Laplacian Variance**: min `{mic['top_laplacian_var_dist'].get('min')}` | P10 `{mic['top_laplacian_var_dist'].get('p10')}` | P50 `{mic['top_laplacian_var_dist'].get('p50')}` | P90 `{mic['top_laplacian_var_dist'].get('p90')}`",
        f"- **Top-3 Luma Std**: min `{mic['top_luma_std_dist'].get('min')}` | P10 `{mic['top_luma_std_dist'].get('p10')}` | P50 `{mic['top_luma_std_dist'].get('p50')}`",
        f"- **Degradation Recall** (on {mic['degradation_checks']['total_tested']} real videos):",
        f"  - Blackout (`score < 0.35`): `{mic['degradation_checks']['blackout_detected']}/{mic['degradation_checks']['total_tested']}`",
        f"  - Overexposed (`score < 0.35`): `{mic['degradation_checks']['overexposed_detected']}/{mic['degradation_checks']['total_tested']}`",
        f"  - Severe Defocus Attenuated (`score < 0.35`): `{mic['degradation_checks']['severe_defocus_attenuated']}/{mic['degradation_checks']['total_tested']}`",
        f"  - Severe Defocus (`score < clean`): `{mic['degradation_checks']['defocus_lower_than_clean']}/{mic['degradation_checks']['total_tested']}`",
        "",
        "## 2. Titration (`titration_color_shift`)",
        f"- **Latency (ms)**: P50 `{tit['latency_ms'].get('p50')}` | P95 `{tit['latency_ms'].get('p95')}` | Max `{tit['latency_ms'].get('max')}`",
        f"- **Score Distribution**: min `{tit['score_dist'].get('min')}` | P10 `{tit['score_dist'].get('p10')}` | P50 `{tit['score_dist'].get('p50')}` | P90 `{tit['score_dist'].get('p90')}`",
        f"- **Delta Lab (a*, b*)**: min `{tit['delta_ab_dist'].get('min')}` | P10 `{tit['delta_ab_dist'].get('p10')}` | P50 `{tit['delta_ab_dist'].get('p50')}` | P90 `{tit['delta_ab_dist'].get('p90')}`",
        f"- **Max Step Lab**: min `{tit['max_step_ab_dist'].get('min')}` | P50 `{tit['max_step_ab_dist'].get('p50')}` | P90 `{tit['max_step_ab_dist'].get('p90')}`",
        f"- **Tier Breakdown**: strong `>=0.85`: {tit['tier_counts']['strong_shift_ge_085']} | "
        f"mild `0.60..0.85`: {tit['tier_counts']['mild_shift_060_085']} | weak `<0.60`: {tit['tier_counts']['weak_or_none_lt_060']}",
        f"- **Control Checks** (on {tit['control_checks']['total_tested']} real videos):",
        f"  - Static no-shift (`score <= 0.45`): `{tit['control_checks']['static_no_shift_low_score']}/{tit['control_checks']['total_tested']}`",
        f"  - Injected pink shift (`score >= 0.85`): `{tit['control_checks']['pink_shift_detected']}/{tit['control_checks']['total_tested']}`",
        "",
    ]
    if mic["attenuated_videos"]:
        lines.append("### Microscope Videos Triggering Attenuation (`score < 0.35`)")
        for item in mic["attenuated_videos"]:
            lines.append(
                f"- `{item['video']}`: score={item['score']}, lap={item['topLaplacianVar']}, "
                f"luma_mean={item['topLumaMean']}, luma_std={item['topLumaStd']}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate quality_proxies.py on real videos.")
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "output" / "quality-proxy-calibration"),
        help="Output directory for report.json and REPORT.md",
    )
    args = parser.parse_args()

    mic_videos = _collect_videos("microscope")
    tit_videos = _collect_videos("titration")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "microscope": _run_microscope_calibration(mic_videos),
        "titration": _run_titration_calibration(tit_videos),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = _render_markdown(report)
    (out_dir / "REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
