"""Resumable end-to-end pipeline for 100-video Blender electricity sim + MS-TCN++ training & tIoU evaluation.

Stages:
1. Manifest & feature extraction:
   - Scan ``datasets/electricity-b3d-20261123/elec_b3d*`` (only complete videos with ``info.json``).
   - Atomically update ``frames.csv``.
   - Resumably extract missing ``rgb/``, ``boxes/`` (``gt_json`` or ``rtmw``), and ``dino/`` features
     under ``output/electricity-b3d-20261123/features/``.
2. Joint Public + Sim MS-TCN++ training:
   - Reuse the 6 new public electricity training videos + frozen training videos + complete sim videos.
   - Apply foreground-only weighted loss for sim videos (``--sim-weight`` / ``--sim-weights``) so
     sim samples without ``background`` never suppress the real-video ``background`` prior.
   - Fuse DINOv2 global + hand + RGB backbone features (``dino_hand_rgb``) and train MS-TCN++
     into ``output/electricity-b3d100-mstcn2-20261126/`` (resumable per seed).
3. Time-grounded evaluation (tIoU):
   - Evaluate Suite A (``BV1do4y1f7vu``) and Suite B (2 new public electricity holdout videos)
     via ``ml/temporal_viterbi_eval.py`` and save ``report.json``.

Strictly read-only with respect to ``backend/models/`` and online default configurations.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
from fractions import Fraction
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from experiment_evaluation import build_protocol
from mstcn2_model import FrameFeatureStore, MSTCN2, VALID_FEATURE_SETS
import temporal_viterbi_eval as tve

DEFAULT_SIM_DIR = ROOT / "datasets/electricity-b3d-20261123"
DEFAULT_SIM_FEATURES = ROOT / "output/electricity-b3d-20261123/features"
DEFAULT_PUBLIC_ANNOTATIONS = ROOT / "ml/annotations/electricity-public-20261123.json"
DEFAULT_PUBLIC_FEATURES = ROOT / "output/electricity-20261123/features"
DEFAULT_OUTPUT_DIR = ROOT / "output/electricity-b3d100-mstcn2-20261126"
DEPLOYED_V3_DIR = ROOT / "backend/models/universal-v3-dino058/universal-v3"
DEPLOYED_DINO_DIR = ROOT / "backend/models/universal-v3-dino058/dino-candidate"
DEPLOYED_MSTCN2_DIR = ROOT / "backend/models/mstcn2-dino-hand-rgb"
FROZEN_DINO_FEATURES = ROOT / "output/dinov2-20261102/features"

ELECTRICITY_FROZEN_ID = "BV1do4y1f7vu"
KEY_ELECTRICITY_ACTIONS = ("wire_connect", "adjust_instrument", "read_instrument")
DEFAULT_MSTCN2_CONFIG = {
    "hidden": 128,
    "layers": 6,
    "stages": 1,
    "dropout": 0.5,
}
DEFAULT_MSTCN2_BLEND = 0.5
SMOOTHING_WEIGHT = 0.15
CROP_FRAMES = 1024
VIDEOS_PER_STEP = 4
TRAIN_STEPS = 1200
SEED = 20261102
READ_INFLATION_BASELINE_SECONDS = 138.5


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON file via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_npy_atomic(path: Path, array: np.ndarray) -> None:
    """Atomically write a NumPy ``.npy`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    """Atomically write a compressed NumPy ``.npz`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def parse_sim_weights(sim_weight: float, sim_weights_raw: str | None) -> list[float]:
    """Parse ``--sim-weight`` and optional comma-separated ``--sim-weights`` into validated floats."""
    if sim_weights_raw:
        values = []
        for token in sim_weights_raw.split(","):
            token = token.strip()
            if not token:
                continue
            val = float(token)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid sim weight {token!r}: must be finite and >= 0")
            values.append(val)
        if not values:
            raise ValueError("--sim-weights produced no valid numeric weights")
        # Preserve order while deduplicating exact float values.
        return list(dict.fromkeys(values))
    if not math.isfinite(sim_weight) or sim_weight < 0.0:
        raise ValueError(f"Invalid --sim-weight {sim_weight}: must be finite and >= 0")
    return [float(sim_weight)]


def sim_weight_tag(weight: float) -> str:
    """Format a sim weight like ``0.25`` as ``w025`` for directory/variant naming."""
    return f"w{int(round(weight * 100)):03d}"


# ---------------------------------------------------------------------------
# Stage 1: Manifest scanning, frames.csv update, and resumable feature extraction
# ---------------------------------------------------------------------------


def scan_complete_sim_videos(
    sim_dir: Path,
    *,
    prefix: str = "elec_b3d",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Scan ``sim_dir`` for complete ``elec_b3d*`` videos containing ``info.json``.

    Returns ``(complete_records, skipped_incomplete_ids)``.
    A video is considered complete only when ``info.json``, ``action_segments.csv``,
    and ``frames_5fps/`` (with at least one ``frame_*.jpg``) all exist.
    """
    sim_dir = Path(sim_dir)
    if not sim_dir.is_dir():
        raise FileNotFoundError(f"Missing simulation directory: {sim_dir}")

    complete: list[dict[str, Any]] = []
    skipped: list[str] = []
    for entry in sorted(sim_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        info_path = entry / "info.json"
        segments_csv = entry / "action_segments.csv"
        frames_dir = entry / "frames_5fps"
        if not info_path.is_file() or info_path.stat().st_size == 0:
            skipped.append(entry.name)
            continue
        if not segments_csv.is_file() or not frames_dir.is_dir():
            skipped.append(entry.name)
            continue
        frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_paths:
            skipped.append(entry.name)
            continue
        complete.append(
            {
                "video_id": entry.name,
                "video_dir": entry,
                "frames_dir": frames_dir,
                "frame_paths": frame_paths,
                "info_path": info_path,
                "segments_csv": segments_csv,
                "hand_boxes_json": entry / "hand_boxes.json",
            }
        )
    return complete, skipped


def update_frames_csv(sim_dir: Path, complete_videos: Sequence[dict[str, Any]]) -> Path:
    """Atomically write ``sim_dir/frames.csv`` with ``video_id,frames_dir`` rows."""
    csv_path = Path(sim_dir) / "frames.csv"
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["video_id", "frames_dir"])
        writer.writeheader()
        for item in complete_videos:
            writer.writerow(
                {
                    "video_id": item["video_id"],
                    "frames_dir": str(Path(item["frames_dir"]).resolve()),
                }
            )
    tmp_path.replace(csv_path)
    return csv_path


def _parse_single_box(raw_box: Any) -> np.ndarray:
    """Convert one raw JSON box entry into a normalized float32 ``[4]`` array or NaNs."""
    nan_box = np.full(4, np.nan, dtype=np.float32)
    if raw_box is None:
        return nan_box
    if isinstance(raw_box, dict):
        if "box" in raw_box:
            raw_box = raw_box["box"]
        elif all(k in raw_box for k in ("x0", "y0", "x1", "y1")):
            raw_box = [raw_box["x0"], raw_box["y0"], raw_box["x1"], raw_box["y1"]]
        else:
            return nan_box
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return nan_box
    vals: list[float] = []
    for item in raw_box:
        if item is None:
            return nan_box
        try:
            fval = float(item)
        except (TypeError, ValueError):
            return nan_box
        if not math.isfinite(fval):
            return nan_box
        vals.append(fval)
    x0, y0, x1, y1 = vals
    x0 = float(np.clip(x0, 0.0, 1.0))
    y0 = float(np.clip(y0, 0.0, 1.0))
    x1 = float(np.clip(x1, 0.0, 1.0))
    y1 = float(np.clip(y1, 0.0, 1.0))
    if x1 <= x0 or y1 <= y0:
        return nan_box
    return np.asarray([x0, y0, x1, y1], dtype=np.float32)


def load_gt_hand_boxes_json(
    json_path: Path,
    *,
    expected_frames: int | None = None,
) -> np.ndarray:
    """Load Blender-exported ``hand_boxes.json`` and convert to ``[N, 4]`` float32 array.

    Supports both list-of-4-element-lists (the default Blender format, where missing frames
    are ``[NaN, NaN, NaN, NaN]`` or ``null``) and wrapper dicts ``{"boxes": [...]}``.
    """
    json_path = Path(json_path)
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing ground-truth hand_boxes.json: {json_path}")
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if isinstance(raw.get("boxes"), list):
            entries = raw["boxes"]
        elif isinstance(raw.get("frames"), list):
            entries = raw["frames"]
        else:
            raise ValueError(f"Unsupported dict schema in {json_path}: keys={sorted(raw)}")
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError(f"Unsupported JSON root type in {json_path}: {type(raw).__name__}")

    if expected_frames is not None and len(entries) != expected_frames:
        raise ValueError(
            f"Frame count mismatch in {json_path}: json has {len(entries)} entries, "
            f"expected {expected_frames}"
        )

    if not entries:
        return np.zeros((0, 4), dtype=np.float32)
    return np.stack([_parse_single_box(entry) for entry in entries], axis=0).astype(np.float32)


def stage1_extract_features(
    sim_dir: Path,
    sim_features: Path,
    *,
    hand_backend: str = "gt_json",
    prefix: str = "elec_b3d",
    device: torch.device | None = None,
    extract_rgb: bool = True,
    extract_boxes: bool = True,
    extract_dino: bool = True,
) -> dict[str, Any]:
    """Run Stage 1: scan complete sim videos, update ``frames.csv``, and extract missing features."""
    if hand_backend not in ("gt_json", "rtmw"):
        raise ValueError(f"Unsupported --hand-backend {hand_backend!r}; expected 'gt_json' or 'rtmw'")

    complete, skipped = scan_complete_sim_videos(sim_dir, prefix=prefix)
    if not complete:
        raise ValueError(f"No complete simulation videos (with info.json) found under {sim_dir}")
    frames_csv = update_frames_csv(sim_dir, complete)

    rgb_dir = sim_features / "rgb"
    boxes_dir = sim_features / "boxes"
    dino_dir = sim_features / "dino"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    boxes_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "complete_videos": len(complete),
        "skipped_incomplete_videos": skipped,
        "frames_csv": str(frames_csv),
        "hand_backend": hand_backend,
        "boxes_extracted": 0,
        "boxes_skipped": 0,
        "rgb_extracted": 0,
        "rgb_skipped": 0,
        "dino_extracted": 0,
        "dino_skipped": 0,
    }

    # 1a. Hand boxes (gt_json or rtmw)
    if extract_boxes:
        wholebody = None
        for item in complete:
            vid = item["video_id"]
            out_path = boxes_dir / f"{vid}.npy"
            if out_path.is_file():
                stats["boxes_skipped"] += 1
                continue
            if hand_backend == "gt_json":
                boxes = load_gt_hand_boxes_json(
                    item["hand_boxes_json"],
                    expected_frames=len(item["frame_paths"]),
                )
            else:
                import rtmw_hand_boxes

                if wholebody is None:
                    wholebody = rtmw_hand_boxes.get_wholebody_model()
                boxes = rtmw_hand_boxes.extract_boxes_from_paths(item["frame_paths"], model=wholebody)
            save_npy_atomic(out_path, boxes)
            stats["boxes_extracted"] += 1
            finite_count = int(np.isfinite(boxes[:, 0]).sum())
            print(f"[Stage1:boxes:{hand_backend}] {vid} frames={len(boxes)} finite={finite_count}", flush=True)
        del wholebody

    resolved_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1b. RGB backbone features
    if extract_rgb:
        missing_rgb = [item for item in complete if not (rgb_dir / f"{item['video_id']}.npy").is_file()]
        stats["rgb_skipped"] = len(complete) - len(missing_rgb)
        if missing_rgb:
            import train_universal_electricity_round as elec_round
            import train_universal_semantic_model as semantic
            from train_pendulum_action_model import DatasetSpec

            backbone = elec_round.LazyBackbone(semantic.BACKBONE, resolved_device)
            try:
                for item in missing_rgb:
                    vid = item["video_id"]
                    spec = DatasetSpec(
                        dataset_id=vid,
                        dataset_dir=item["video_dir"],
                        media_dir=item["video_dir"],
                        frames_dir=item["frames_dir"],
                        segments_csv=item["segments_csv"],
                    )
                    feats = semantic.rgb_features(spec, rgb_dir, backbone, resolved_device)
                    stats["rgb_extracted"] += 1
                    print(f"[Stage1:rgb] {vid} shape={tuple(feats.shape)}", flush=True)
            finally:
                backbone.release()

    # 1c. DINOv2 global + hand features
    if extract_dino:
        missing_dino = [item for item in complete if not (dino_dir / f"{item['video_id']}.npz").is_file()]
        stats["dino_skipped"] = len(complete) - len(missing_dino)
        if missing_dino:
            import extract_dinov2_features as dino_ext
            from extract_hand_features import fill_boxes
            from transformers import Dinov2Model

            dino_model = Dinov2Model.from_pretrained(dino_ext.WEIGHTS, local_files_only=True).eval().to(resolved_device)
            try:
                for item in missing_dino:
                    vid = item["video_id"]
                    boxes_path = boxes_dir / f"{vid}.npy"
                    if not boxes_path.is_file():
                        raise FileNotFoundError(f"Missing boxes file required for DINO extraction: {boxes_path}")
                    boxes = fill_boxes(np.load(boxes_path))
                    global_feat, hand_feat = dino_ext.encode_video(
                        item["frame_paths"], boxes, dino_model, resolved_device
                    )
                    present = np.isfinite(boxes[:, 0])
                    save_npz_atomic(
                        dino_dir / f"{vid}.npz",
                        **{"global": global_feat, "hand": hand_feat, "present": present},
                    )
                    stats["dino_extracted"] += 1
                    print(
                        f"[Stage1:dino] {vid} frames={len(global_feat)} present={float(present.mean()):.3f}",
                        flush=True,
                    )
            finally:
                del dino_model
                if resolved_device.type == "cuda":
                    torch.cuda.empty_cache()

    return stats


# ---------------------------------------------------------------------------
# Stage 2: Joint Public + Sim MS-TCN++ training with foreground-only sim loss
# ---------------------------------------------------------------------------


def sim_foreground_segmentation_loss(
    outputs: list[torch.Tensor],
    target: torch.Tensor,
    weight: torch.Tensor,
    *,
    is_sim: bool,
    sim_weight: float = 0.25,
    background_index: int = 0,
    smoothing_weight: float = SMOOTHING_WEIGHT,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """Compute MS-TCN++ multi-stage loss with foreground-only masking for simulation videos.

    For real videos (``is_sim=False``), computes standard multi-stage cross-entropy + TMSE
    smoothing over all classes (matching ``train_temporal_segmentation.segmentation_loss``).

    For simulation videos (``is_sim=True``), simulation data has no ``background`` segments:
    - Any target frame equal to ``background_index`` is ignored (``-1``).
    - Cross-entropy and TMSE smoothing are computed strictly over the foreground class slice
      (excluding ``background_index``), so the gradient with respect to the ``background`` logit
      is identically zero and real-video ``background`` priors are never suppressed.
    - The resulting loss is scaled by ``sim_weight``.
    """
    if not math.isfinite(sim_weight) or sim_weight < 0.0:
        raise ValueError(f"sim_weight must be finite and >= 0, got {sim_weight}")

    num_classes = outputs[0].shape[1]
    if not (0 <= background_index < num_classes):
        raise ValueError(f"background_index={background_index} out of range for {num_classes} classes")

    if not is_sim:
        total = outputs[0].sum() * 0.0
        for logits in outputs:
            valid = target >= 0
            if valid.any():
                total = total + nn.functional.cross_entropy(
                    logits,
                    target,
                    weight=weight,
                    ignore_index=-1,
                    label_smoothing=label_smoothing,
                )
            if logits.shape[-1] > 1:
                logp = logits.log_softmax(1)
                change = (logp[:, :, 1:] - logp[:, :, :-1].detach()).clamp(-4, 4)
                total = total + smoothing_weight * change.pow(2).mean()
        return total / max(1, len(outputs))

    if sim_weight == 0.0:
        return outputs[0].sum() * 0.0

    fg_indices = [c for c in range(num_classes) if c != background_index]
    fg_idx_tensor = torch.tensor(fg_indices, dtype=torch.long, device=target.device)
    fg_weight = weight[fg_idx_tensor]

    # Remap targets into foreground index space [0 .. num_classes-2], ignoring -1 and background_index.
    fg_target = torch.full_like(target, -1)
    valid_fg = (target >= 0) & (target != background_index)
    if valid_fg.any():
        remapped = torch.where(target > background_index, target - 1, target)
        fg_target = torch.where(valid_fg, remapped, fg_target)

    total = outputs[0].sum() * 0.0
    for logits in outputs:
        fg_logits = logits.index_select(1, fg_idx_tensor)
        if valid_fg.any():
            total = total + nn.functional.cross_entropy(
                fg_logits,
                fg_target,
                weight=fg_weight,
                ignore_index=-1,
                label_smoothing=label_smoothing,
            )
        if fg_logits.shape[-1] > 1:
            logp = fg_logits.log_softmax(1)
            change = (logp[:, :, 1:] - logp[:, :, :-1].detach()).clamp(-4, 4)
            total = total + smoothing_weight * change.pow(2).mean()
    return (total / max(1, len(outputs))) * float(sim_weight)


def register_videos_with_dino_dir(
    store: FrameFeatureStore,
    videos: Sequence[dict[str, Any]],
    dino_dir: Path,
    *,
    require_dino_path: bool = True,
) -> FrameFeatureStore:
    """Register videos from a specific DINO feature directory into a shared ``FrameFeatureStore``."""
    if not videos:
        return store
    store.dino_features_dir = Path(dino_dir)
    store.register(list(videos), require_dino_path=require_dino_path)
    return store


def _validate_stratified_real_ratio(stratified_real_ratio: float) -> float:
    ratio = float(stratified_real_ratio)
    if math.isnan(ratio) or not (0.0 <= ratio <= 1.0):
        raise ValueError(
            f"stratified_real_ratio must be in [0.0, 1.0], got {stratified_real_ratio!r}"
        )
    return ratio


def stratified_step_counts(step: int, batch_size: int, real_ratio: float) -> tuple[int, int]:
    """Return ``(n_real, n_sim)`` for ``step`` so cumulative real fraction tracks ``real_ratio``.

    Uses exact rational cumulative rounding so e.g. ``batch_size=4`` and ``real_ratio=0.65``
    (13/20) yields an exact 5-step cycle of ``3, 2, 3, 2, 3`` real samples (13 real + 7 sim
    every 5 steps) with zero floating-point drift.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    ratio = _validate_stratified_real_ratio(real_ratio)
    frac = Fraction(ratio).limit_denominator(10000)
    num, den = frac.numerator, frac.denominator
    prev_real = (step * batch_size * num + den // 2) // den
    curr_real = ((step + 1) * batch_size * num + den // 2) // den
    n_real = max(0, min(batch_size, curr_real - prev_real))
    return n_real, batch_size - n_real


def sample_training_batch(
    rng: np.random.Generator,
    *,
    active_indices: Sequence[int],
    real_active: Sequence[int],
    sim_active: Sequence[int],
    step: int,
    batch_size: int = VIDEOS_PER_STEP,
    stratified_real_ratio: float = 0.0,
) -> np.ndarray:
    """Sample ``batch_size`` video indices uniformly or via real/sim stratified sampling."""
    ratio = _validate_stratified_real_ratio(stratified_real_ratio)
    if ratio <= 0.0:
        return rng.choice(active_indices, size=batch_size, replace=True)
    if not real_active:
        return rng.choice(sim_active, size=batch_size, replace=True)
    if not sim_active:
        return rng.choice(real_active, size=batch_size, replace=True)
    n_real, n_sim = stratified_step_counts(step, batch_size, ratio)
    parts: list[np.ndarray] = []
    if n_real > 0:
        parts.append(rng.choice(real_active, size=n_real, replace=True))
    if n_sim > 0:
        parts.append(rng.choice(sim_active, size=n_sim, replace=True))
    return np.concatenate(parts)


def compute_training_stats(
    centered: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    is_sim_flags: Sequence[bool],
    *,
    feature_store: FrameFeatureStore,
    classes: int,
    sim_weight: float,
    background_index: int,
    real_only_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute feature normalization ``(mean, std)`` and class balance weights.

    When ``real_only_stats`` is True, both feature normalization and class-frequency counts
    are anchored strictly on non-simulation (real) videos so scaling simulation video counts
    never shifts feature statistics or class weights.
    """
    if real_only_stats:
        real_centered = [x for x, is_sim in zip(centered, is_sim_flags, strict=True) if not is_sim]
        if not real_centered:
            raise ValueError("real_only_stats=True requires at least one non-simulation training video")
        mean, std = feature_store.compute_normalization(real_centered)
    else:
        mean, std = feature_store.compute_normalization(list(centered))

    # Compute class balance weights using real frames at weight 1.0 and (unless real_only_stats)
    # sim foreground frames at sim_weight.
    counts = np.zeros(classes, dtype=np.float64)
    for target, is_sim in zip(targets, is_sim_flags, strict=True):
        if is_sim:
            if real_only_stats:
                continue
            valid = target[(target >= 0) & (target != background_index)]
            if len(valid):
                counts += np.bincount(valid, minlength=classes) * float(sim_weight)
        else:
            valid = target[target >= 0]
            if len(valid):
                counts += np.bincount(valid, minlength=classes)
    counts = np.clip(counts, 1.0, None)
    class_weight_np = ((counts ** -0.5) / np.mean(counts ** -0.5)).astype(np.float32)
    return mean, std, class_weight_np


def fit_mstcn2_joint(
    videos: list[dict[str, Any]],
    classes: int,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    feature_store: FrameFeatureStore,
    sim_ids: set[str],
    sim_weight: float = 0.25,
    train_steps: int = TRAIN_STEPS,
    background_index: int = 0,
    stratified_real_ratio: float = 0.0,
    real_only_stats: bool = False,
) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    """Train one MS-TCN++ member on joint real + sim videos with foreground-only sim loss."""
    import train_temporal_segmentation as seg

    _validate_stratified_real_ratio(stratified_real_ratio)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_pool = [v for v in videos if not (sim_weight == 0.0 and v["id"] in sim_ids)]
    if not train_pool:
        raise ValueError("No training videos remain after filtering zero-weight simulation videos")

    centered = [feature_store.get(video["rgb"]) for video in train_pool]
    width = centered[0].shape[1]
    targets = [seg.frame_labels(video) for video in train_pool]
    is_sim_flags = [video["id"] in sim_ids for video in train_pool]

    mean, std, class_weight_np = compute_training_stats(
        centered,
        targets,
        is_sim_flags,
        feature_store=feature_store,
        classes=classes,
        sim_weight=sim_weight,
        background_index=background_index,
        real_only_stats=real_only_stats,
    )
    inputs = [torch.from_numpy((x - mean) / std).T.to(device) for x in centered]
    class_weight = torch.from_numpy(class_weight_np).to(device)

    labelled: list[np.ndarray] = []
    for target, is_sim in zip(targets, is_sim_flags, strict=True):
        if is_sim:
            labelled.append(np.flatnonzero((target >= 0) & (target != background_index)))
        else:
            labelled.append(np.flatnonzero(target >= 0))

    active_indices = [idx for idx, pos in enumerate(labelled) if len(pos) > 0]
    if not active_indices:
        raise ValueError("No videos contain valid labelled frames for MS-TCN++ training")
    real_active = [idx for idx in active_indices if not is_sim_flags[idx]]
    sim_active = [idx for idx in active_indices if is_sim_flags[idx]]

    model = MSTCN2(width, classes, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-4, total_steps=max(1, train_steps))
    model.train()

    for step in range(train_steps):
        optimizer.zero_grad()
        chosen = sample_training_batch(
            rng,
            active_indices=active_indices,
            real_active=real_active,
            sim_active=sim_active,
            step=step,
            batch_size=VIDEOS_PER_STEP,
            stratified_real_ratio=stratified_real_ratio,
        )
        for index in chosen:
            idx = int(index)
            center = int(rng.choice(labelled[idx]))
            start = max(0, center - int(rng.integers(CROP_FRAMES)))
            x = inputs[idx][:, start:start + CROP_FRAMES][None]
            y = torch.from_numpy(targets[idx][start:start + CROP_FRAMES])[None].to(device)
            loss = sim_foreground_segmentation_loss(
                model(x),
                y,
                class_weight,
                is_sim=is_sim_flags[idx],
                sim_weight=sim_weight,
                background_index=background_index,
            )
            (loss / VIDEOS_PER_STEP).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()

    return model.eval(), mean, std


def save_mstcn2_member(
    model_dir: Path,
    index: int,
    model: nn.Module,
    mean: np.ndarray,
    std: np.ndarray,
) -> None:
    """Atomically save one MS-TCN++ member's weights and normalization stats."""
    model_dir.mkdir(parents=True, exist_ok=True)
    weights_path = model_dir / f"member-{index}.safetensors"
    tmp_weights = model_dir / f"member-{index}.tmp.safetensors"
    save_file({key: value.detach().cpu() for key, value in model.state_dict().items()}, str(tmp_weights))
    tmp_weights.replace(weights_path)
    save_npz_atomic(model_dir / f"member-{index}-normalization.npz", mean=mean, std=std)


def load_mstcn2_member(
    model_dir: Path,
    index: int,
    classes: int,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    """Load one saved MS-TCN++ member from ``model_dir``."""
    weights_path = model_dir / f"member-{index}.safetensors"
    norm_path = model_dir / f"member-{index}-normalization.npz"
    with np.load(norm_path, allow_pickle=False) as norm:
        mean = np.asarray(norm["mean"], dtype=np.float32)
        std = np.asarray(norm["std"], dtype=np.float32)
    model = MSTCN2(len(mean), classes, config)
    state = load_file(str(weights_path))
    model.load_state_dict(state)
    return model.to(device).eval(), mean, std


def _validate_existing_ensemble_config(
    model_dir: Path,
    *,
    feature_set: str,
    sim_weight: float,
    sim_video_ids: list[str],
    stratified_real_ratio: float,
    real_only_stats: bool,
) -> None:
    """Reject resuming from ``model_dir`` if existing weights belong to a different config or dataset."""
    existing_weights = sorted(model_dir.glob("member-*.safetensors"))
    config_path = model_dir / "config.json"
    if not existing_weights or not config_path.is_file():
        return

    existing = json.loads(config_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []

    def _float_matches(key: str, expected: float) -> bool:
        actual = existing.get(key)
        if actual is None or isinstance(actual, bool):
            return False
        try:
            return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9)
        except (TypeError, ValueError):
            return False

    if not _float_matches("sim_weight", sim_weight):
        mismatches.append(f"sim_weight (existing={existing.get('sim_weight')!r}, current={float(sim_weight)!r})")

    existing_sim_count = existing.get("sim_videos")
    if isinstance(existing_sim_count, bool) or existing_sim_count != len(sim_video_ids):
        mismatches.append(f"sim_videos (existing={existing_sim_count!r}, current={len(sim_video_ids)!r})")

    existing_sim_ids = existing.get("sim_video_ids")
    if not isinstance(existing_sim_ids, list) or sorted(str(v) for v in existing_sim_ids) != sim_video_ids:
        existing_summary = (
            f"{len(existing_sim_ids)} ids" if isinstance(existing_sim_ids, list) else repr(existing_sim_ids)
        )
        mismatches.append(f"sim_video_ids (existing={existing_summary}, current={len(sim_video_ids)} ids)")

    if not _float_matches("stratified_real_ratio", stratified_real_ratio):
        mismatches.append(
            f"stratified_real_ratio (existing={existing.get('stratified_real_ratio')!r}, "
            f"current={float(stratified_real_ratio)!r})"
        )

    existing_real_only = existing.get("real_only_stats")
    if not isinstance(existing_real_only, bool) or existing_real_only != bool(real_only_stats):
        mismatches.append(
            f"real_only_stats (existing={existing_real_only!r}, current={bool(real_only_stats)!r})"
        )

    existing_feature_set = existing.get("feature_set")
    if existing_feature_set != feature_set:
        mismatches.append(f"feature_set (existing={existing_feature_set!r}, current={feature_set!r})")

    if mismatches:
        raise ValueError(
            f"Refusing to resume existing weights in {model_dir} because {config_path.name} does not match "
            f"the current run ({'; '.join(mismatches)}). "
            f"Use a separate --output directory for a different training config/dataset."
        )


def train_or_resume_mstcn2_ensemble(
    train_videos: list[dict[str, Any]],
    *,
    actions: Sequence[str],
    config: dict[str, Any],
    feature_set: str,
    blend: float,
    feature_store: FrameFeatureStore,
    sim_ids: set[str],
    sim_weight: float,
    seeds: int,
    train_steps: int,
    model_dir: Path,
    device: torch.device,
    stratified_real_ratio: float = 0.0,
    real_only_stats: bool = False,
) -> list[tuple[nn.Module, np.ndarray, np.ndarray]]:
    """Train or resume an ensemble of MS-TCN++ members under ``model_dir``."""
    _validate_stratified_real_ratio(stratified_real_ratio)
    model_dir.mkdir(parents=True, exist_ok=True)
    action_list = list(actions)
    if "background" not in action_list:
        raise ValueError("actions must contain 'background'")
    background_index = action_list.index("background")
    classes = len(action_list)
    sorted_sim_ids = sorted(str(v) for v in sim_ids)
    _validate_existing_ensemble_config(
        model_dir,
        feature_set=feature_set,
        sim_weight=sim_weight,
        sim_video_ids=sorted_sim_ids,
        stratified_real_ratio=stratified_real_ratio,
        real_only_stats=real_only_stats,
    )
    config_payload = {
        "actions": action_list,
        "arch": "mstcn2",
        "feature_set": feature_set,
        "base_head": "v3_dino_oof",
        "blend": float(blend),
        "sim_weight": float(sim_weight),
        "stratified_real_ratio": float(stratified_real_ratio),
        "real_only_stats": bool(real_only_stats),
        "sim_videos": len(sorted_sim_ids),
        "sim_video_ids": sorted_sim_ids,
        "train_videos": len(train_videos),
        "train_steps": int(train_steps),
        **config,
    }
    members: list[tuple[nn.Module, np.ndarray, np.ndarray]] = []
    for index in range(seeds):
        weights_path = model_dir / f"member-{index}.safetensors"
        norm_path = model_dir / f"member-{index}-normalization.npz"
        if weights_path.is_file() and norm_path.is_file():
            print(f"[Stage2:resume] loading existing {weights_path}", flush=True)
            members.append(load_mstcn2_member(model_dir, index, classes, config, device))
            continue
        t0 = time.monotonic()
        member = fit_mstcn2_joint(
            train_videos,
            classes,
            config,
            device,
            SEED + index,
            feature_store=feature_store,
            sim_ids=sim_ids,
            sim_weight=sim_weight,
            train_steps=train_steps,
            background_index=background_index,
            stratified_real_ratio=stratified_real_ratio,
            real_only_stats=real_only_stats,
        )
        save_mstcn2_member(model_dir, index, *member)
        write_json_atomic(model_dir / "config.json", config_payload)
        members.append(member)
        print(
            f"[Stage2:train] sim_weight={sim_weight} seed={SEED + index} "
            f"member={index + 1}/{seeds} stratified_real_ratio={stratified_real_ratio} "
            f"real_only_stats={real_only_stats} elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )

    write_json_atomic(model_dir / "config.json", config_payload)
    return members


# ---------------------------------------------------------------------------
# Stage 3: Time-grounded evaluation (tIoU, Edit Score, step & duration metrics)
# ---------------------------------------------------------------------------


def compute_action_window_recalls(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    actions: Sequence[str],
    target_actions: Sequence[str] = KEY_ELECTRICITY_ACTIONS,
) -> dict[str, dict[str, Any]]:
    """Compute per-action window count and recall for key electricity actions."""
    result: dict[str, dict[str, Any]] = {}
    for action in target_actions:
        cls_idx = actions.index(action)
        mask = y_true == cls_idx
        count = int(mask.sum())
        recall = float((y_pred[mask] == cls_idx).mean()) if count > 0 else None
        result[action] = {"windows": count, "recall": recall}
    return result


def compute_step_and_duration_summary(
    video_records: Sequence[dict[str, Any]],
    pred_segs_by_video: dict[str, list[dict[str, Any]]],
    gt_segs_by_video: dict[str, list[dict[str, Any]]],
    *,
    target_actions: Sequence[str] = KEY_ELECTRICITY_ACTIONS,
) -> dict[str, Any]:
    """Aggregate per-action segment duration stats and step-level grounded recalls."""
    duration_stats: dict[str, dict[str, Any]] = {}
    for action in target_actions:
        pred_s = 0.0
        gt_s = 0.0
        per_video_pred: dict[str, float] = {}
        for vid, segs in pred_segs_by_video.items():
            vid_pred = float(sum(float(s["end"]) - float(s["start"]) for s in segs if s["label"] == action))
            pred_s += vid_pred
            per_video_pred[vid] = round(vid_pred, 2)
        for segs in gt_segs_by_video.values():
            gt_s += float(sum(float(s["end"]) - float(s["start"]) for s in segs if s["label"] == action))
        duration_stats[action] = {
            "pred_seconds": round(pred_s, 2),
            "gt_seconds": round(gt_s, 2),
            "duration_ratio": round(pred_s / gt_s, 4) if gt_s > 0 else None,
            "per_video_pred_seconds": per_video_pred,
        }

    # Aggregate step-level grounded/legacy recall by step_id across videos.
    by_step_id: dict[str, dict[str, Any]] = {}
    for rec in video_records:
        for row in rec["step_metrics"]["steps"]:
            sid = str(row.get("step_id") or row.get("step") or "unknown")
            bucket = by_step_id.setdefault(
                sid,
                {
                    "step_id": sid,
                    "step": row.get("step"),
                    "truth_count": 0,
                    "legacy_hit": 0,
                    "grounded_hit": 0,
                    "wrong_time_hits": 0,
                    "gt_seconds": 0.0,
                    "pred_seconds": 0.0,
                },
            )
            if row["truth"]:
                bucket["truth_count"] += 1
                if row["legacy_detected"]:
                    bucket["legacy_hit"] += 1
                if row["grounded_hit"]:
                    bucket["grounded_hit"] += 1
                if row["wrong_time"]:
                    bucket["wrong_time_hits"] += 1
            bucket["gt_seconds"] = round(bucket["gt_seconds"] + float(row["gt_seconds"]), 2)
            bucket["pred_seconds"] = round(bucket["pred_seconds"] + float(row["pred_seconds"]), 2)

    for bucket in by_step_id.values():
        denom = bucket["truth_count"]
        bucket["legacy_recall"] = bucket["legacy_hit"] / denom if denom > 0 else None
        bucket["grounded_recall"] = bucket["grounded_hit"] / denom if denom > 0 else None

    read_pred_s = duration_stats["read_instrument"]["pred_seconds"]
    return {
        "action_durations": duration_stats,
        "read_instrument_pred_seconds": read_pred_s,
        "read_instrument_gt_seconds": duration_stats["read_instrument"]["gt_seconds"],
        "read_instrument_vs_138_5s_delta": round(read_pred_s - READ_INFLATION_BASELINE_SECONDS, 2),
        "read_instrument_inflation_mitigated": bool(read_pred_s < READ_INFLATION_BASELINE_SECONDS),
        "per_step_grounded": by_step_id,
    }


def evaluate_suite_time_grounded(
    suite_name: str,
    videos: Sequence[dict[str, Any]],
    *,
    actions: Sequence[str],
    predict_probs: Callable[[dict[str, Any]], np.ndarray],
    postprocess_fn: Callable[[np.ndarray, np.ndarray, list[str]], tuple[list[dict[str, Any]], np.ndarray]],
    experiment: str = "electricity",
    pred_times_fn: Callable[[dict[str, Any]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate a suite of videos with ``temporal_viterbi_eval`` metrics and key-action breakdowns."""
    protocol = build_protocol(experiment)
    allowed = sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})

    records: list[dict[str, Any]] = []
    pred_segs_by_video: dict[str, list[dict[str, Any]]] = {}
    gt_segs_by_video: dict[str, list[dict[str, Any]]] = {}
    all_gt_labels: list[np.ndarray] = []
    all_pred_states: list[np.ndarray] = []

    for video in videos:
        vid = video["id"]
        gt_labels = np.asarray(video["labels"], dtype=np.int64)
        gt_times = np.asarray(video["times"], dtype=np.float64)
        gt_segs = tve.labels_to_segments(gt_labels, gt_times, actions)

        if pred_times_fn is not None:
            pred_times = np.asarray(pred_times_fn(video), dtype=np.float64)
            pred_video = {**video, "times": pred_times}
        else:
            pred_times = gt_times
            pred_video = video

        probs = predict_probs(pred_video)
        pred_segs, pred_states = postprocess_fn(probs, pred_times, allowed)
        rec = tve._evaluate_single_video_record(
            vid,
            experiment,
            protocol,
            gt_labels,
            gt_times,
            gt_segs,
            pred_segs,
            pred_states,
            pred_times,
        )
        records.append(rec)
        pred_segs_by_video[vid] = pred_segs
        gt_segs_by_video[vid] = gt_segs
        all_gt_labels.append(gt_labels)
        all_pred_states.append(tve.align_predictions_to_times(pred_states, pred_times, gt_times))

    agg = tve.aggregate_video_evaluations(records, tve.DEFAULT_THRESHOLDS)
    y_cat = np.concatenate(all_gt_labels) if all_gt_labels else np.zeros(0, dtype=np.int64)
    p_cat = np.concatenate(all_pred_states) if all_pred_states else np.zeros(0, dtype=np.int64)
    key_window_recalls = compute_action_window_recalls(y_cat, p_cat, actions, KEY_ELECTRICITY_ACTIONS)
    step_duration = compute_step_and_duration_summary(records, pred_segs_by_video, gt_segs_by_video)

    return {
        "suite": suite_name,
        "videos": [v["id"] for v in videos],
        "window_acc": agg["window_acc"],
        "window_correct": agg["window_correct"],
        "window_total": agg["window_total"],
        "f1_micro": agg["f1_micro"],
        "f1_macro": agg["f1_macro"],
        "edit_score": agg["edit_score"],
        "time_grounded_step_metrics": {
            "total_steps": agg["total_steps"],
            "legacy": agg["legacy_step"],
            "grounded": agg["grounded_step"],
        },
        "key_action_window_recalls": key_window_recalls,
        **step_duration,
        "per_video": [tve._serialize_video_record(r) for r in records],
    }


def make_served_postprocess_fn(
    actions: Sequence[str],
    pp_params: Any,
) -> Callable[[np.ndarray, np.ndarray, list[str]], tuple[list[dict[str, Any]], np.ndarray]]:
    """Wrap ``predict_universal_video`` restrict + smooth + to_observations."""
    import predict_universal_video as served

    def _run(probs: np.ndarray, times: np.ndarray, allowed: list[str]) -> tuple[list[dict[str, Any]], np.ndarray]:
        restricted = served.restrict(probs, list(actions), allowed)
        smoothed = served.smooth(restricted, smoothing_windows=pp_params.smoothing_windows)
        pred_states = smoothed.argmax(1).astype(np.int64)
        obs = served.to_observations(
            smoothed,
            times,
            list(actions),
            minimum_confidence=pp_params.minimum_confidence,
            minimum_segment_seconds=pp_params.minimum_segment_seconds,
        )
        return obs, pred_states

    return _run


def build_report_payload(
    *,
    stage1_stats: dict[str, Any] | None,
    sim_weights: list[float],
    datasets_info: dict[str, Any],
    variants: dict[str, dict[str, Any]],
    config: dict[str, Any],
    device: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Build the standardized ``report.json`` payload."""
    return {
        "schema_version": 1,
        "device": device,
        "config": config,
        "sim_weights": sim_weights,
        "stage1": stage1_stats,
        "datasets": datasets_info,
        "variants": variants,
        "elapsed_seconds": round(float(elapsed_seconds), 2),
    }


def print_summary_table(variants: dict[str, dict[str, Any]]) -> None:
    """Print a concise comparison table for Suite A and Suite B."""
    header = (
        f"{'Variant':<28} {'Suite':<8} {'WinAcc':>7} {'F1@10':>7} {'F1@25':>7} {'F1@50':>7} "
        f"{'Edit':>7} {'GrdRec':>7} {'WireR':>7} {'AdjR':>7} {'ReadR':>7} {'ReadSec':>8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, suites in variants.items():
        for suite_key in ("suite_a", "suite_b"):
            s = suites.get(suite_key)
            if not s:
                continue
            f1 = s["f1_micro"]
            kr = s["key_action_window_recalls"]
            grd = s["time_grounded_step_metrics"]["grounded"]["recall"]

            def _pct(val: float | None) -> str:
                return f"{val * 100:6.1f}%" if val is not None else "    N/A"

            print(
                f"{name:<28} {suite_key:<8} "
                f"{_pct(s['window_acc']):>7} "
                f"{_pct(f1['f1@0.10']['f1']):>7} "
                f"{_pct(f1['f1@0.25']['f1']):>7} "
                f"{_pct(f1['f1@0.50']['f1']):>7} "
                f"{_pct(s['edit_score']):>7} "
                f"{_pct(grd):>7} "
                f"{_pct(kr['wire_connect']['recall']):>7} "
                f"{_pct(kr['adjust_instrument']['recall']):>7} "
                f"{_pct(kr['read_instrument']['recall']):>7} "
                f"{s['read_instrument_pred_seconds']:7.1f}s"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    parser.add_argument("--sim-features", type=Path, default=DEFAULT_SIM_FEATURES)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_PUBLIC_ANNOTATIONS)
    parser.add_argument("--public-features", type=Path, default=DEFAULT_PUBLIC_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hand-backend", choices=("gt_json", "rtmw"), default="gt_json")
    parser.add_argument("--extract-only", action="store_true", help="Run Stage 1 only and exit.")
    parser.add_argument("--skip-extract", action="store_true", help="Skip Stage 1 feature extraction.")
    parser.add_argument("--sim-weight", type=float, default=0.25)
    parser.add_argument(
        "--sim-weights",
        type=str,
        default=None,
        help="Optional comma-separated sim weights to train & compare, e.g. 0.25,0.35",
    )
    parser.add_argument(
        "--stratified-real-ratio",
        type=float,
        default=0.0,
        help="Target real-video ratio in stratified batch sampling (0.0 = uniform, e.g. 0.65 = 13:7 per 5 steps).",
    )
    parser.add_argument(
        "--real-only-stats",
        action="store_true",
        help="Compute feature normalization and class-balance weights on real training videos only.",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--feature-set", choices=VALID_FEATURE_SETS, default="dino_hand_rgb")
    parser.add_argument("--blend", type=float, default=DEFAULT_MSTCN2_BLEND)
    parser.add_argument("--hidden", type=int, default=DEFAULT_MSTCN2_CONFIG["hidden"])
    parser.add_argument("--layers", type=int, default=DEFAULT_MSTCN2_CONFIG["layers"])
    parser.add_argument("--stages", type=int, default=DEFAULT_MSTCN2_CONFIG["stages"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_MSTCN2_CONFIG["dropout"])
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _validate_stratified_real_ratio(args.stratified_real_ratio)
    sim_weights = parse_sim_weights(args.sim_weight, args.sim_weights)
    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[START] device={device} sim_dir={args.sim_dir} hand_backend={args.hand_backend} "
        f"extract_only={args.extract_only} sim_weights={sim_weights} "
        f"stratified_real_ratio={args.stratified_real_ratio} real_only_stats={args.real_only_stats} "
        f"output={args.output}",
        flush=True,
    )

    # Stage 1: Manifest & resumable feature extraction
    stage1_stats: dict[str, Any] | None = None
    if not args.skip_extract:
        stage1_stats = stage1_extract_features(
            args.sim_dir,
            args.sim_features,
            hand_backend=args.hand_backend,
            device=device,
        )
        print(f"[Stage1:DONE] {json.dumps(stage1_stats, ensure_ascii=False)}", flush=True)
        if args.extract_only:
            args.output.mkdir(parents=True, exist_ok=True)
            write_json_atomic(args.output / "stage1_summary.json", stage1_stats)
            return

    # Lazy-import heavy training/evaluation modules only when running Stages 2 & 3.
    import postprocess_defaults
    import predict_universal_video as served
    import train_temporal_segmentation as seg
    import train_universal_electricity_round as elec_round
    import train_universal_semantic_model as semantic

    args.output.mkdir(parents=True, exist_ok=True)
    backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
    try:
        annotated_train, annotated_tests, pendulum_train, pendulum_tests = elec_round.load_frozen_dataset(
            backbone, device
        )
        new_train, new_holdout = elec_round.load_new_electricity_dataset(
            args.annotations, args.public_features, backbone, device
        )
    finally:
        backbone.release()

    # Load only complete sim videos (those with info.json) so in-progress renders are ignored.
    complete_sim, skipped_sim = scan_complete_sim_videos(args.sim_dir)
    sim_videos: list[dict[str, Any]] = []
    with elec_round.strict_rgb_cache(args.sim_features / "rgb"):
        for item in complete_sim:
            vid = item["video_id"]
            segments = elec_round._parse_sim_segments(item["segments_csv"])
            video = semantic.segment_video(
                vid, vid, item["frames_dir"], segments, None, device, semantic.TRAIN_STRIDE
            )
            video["experiment"] = "electricity"
            if len(video["labels"]):
                sim_videos.append(video)

    frozen_all = annotated_train + annotated_tests + pendulum_train + pendulum_tests
    train_all = annotated_train + pendulum_train + new_train + sim_videos
    held_all = annotated_tests + pendulum_tests + new_holdout
    elec_round.assert_source_isolation(
        frozen_all, new_train, new_holdout, train_all, held_all, sim_videos=sim_videos
    )

    feature_store = FrameFeatureStore(args.feature_set, FROZEN_DINO_FEATURES)
    register_videos_with_dino_dir(feature_store, frozen_all, FROZEN_DINO_FEATURES, require_dino_path=True)
    register_videos_with_dino_dir(
        feature_store, new_train + new_holdout, args.public_features / "dino", require_dino_path=True
    )
    register_videos_with_dino_dir(
        feature_store, sim_videos, args.sim_features / "dino", require_dino_path=True
    )

    # Load deployed v3 + DINOv2 base head (strictly read-only).
    v3_members, v3_actions = served.load_members(DEPLOYED_V3_DIR, device)
    if v3_actions != semantic.ACTIONS:
        raise ValueError("Deployed universal-v3 actions do not match semantic.ACTIONS")
    base_predictor = seg.make_v3_dino_baseline(v3_members, feature_store, device, dino_dir=DEPLOYED_DINO_DIR)

    bv_video = next(v for v in annotated_tests if v["id"] == ELECTRICITY_FROZEN_ID)
    legacy_pp = make_served_postprocess_fn(semantic.ACTIONS, postprocess_defaults.legacy_params())
    mstcn2_pp = make_served_postprocess_fn(semantic.ACTIONS, postprocess_defaults.mstcn2_calibrated_params())

    def served_pred_times(video: dict[str, Any]) -> np.ndarray:
        return served.window_times(len(video["rgb"])).astype(np.float64)

    variants: dict[str, dict[str, Any]] = {}

    # Baseline 1: Deployed v3+DINOv2 (legacy post-processing)
    variants["before_v3_dino"] = {
        "suite_a": evaluate_suite_time_grounded(
            "suite_a_bv1do4y1f7vu", [bv_video], actions=semantic.ACTIONS,
            predict_probs=base_predictor, postprocess_fn=legacy_pp,
            pred_times_fn=served_pred_times,
        ),
        "suite_b": evaluate_suite_time_grounded(
            "suite_b_new_electricity_holdout", new_holdout, actions=semantic.ACTIONS,
            predict_probs=base_predictor, postprocess_fn=legacy_pp,
            pred_times_fn=served_pred_times,
        ),
    }

    # Baseline 2: Deployed MS-TCN++ (read-only from backend/models/mstcn2-dino-hand-rgb)
    if (DEPLOYED_MSTCN2_DIR / "config.json").is_file():
        dep_cfg = json.loads((DEPLOYED_MSTCN2_DIR / "config.json").read_text(encoding="utf-8"))
        dep_blend = float(dep_cfg.get("blend", DEFAULT_MSTCN2_BLEND))
        dep_feature_set = dep_cfg.get("feature_set", "dino_hand_rgb")
        if dep_feature_set == args.feature_set:
            dep_store = feature_store
        else:
            dep_store = FrameFeatureStore(dep_feature_set, FROZEN_DINO_FEATURES)
            register_videos_with_dino_dir(dep_store, [bv_video], FROZEN_DINO_FEATURES, require_dino_path=True)
            register_videos_with_dino_dir(
                dep_store, new_holdout, args.public_features / "dino", require_dino_path=True
            )
        dep_members = [
            load_mstcn2_member(DEPLOYED_MSTCN2_DIR, idx, len(semantic.ACTIONS), dep_cfg, device)
            for idx in range(len(list(DEPLOYED_MSTCN2_DIR.glob("member-*.safetensors"))))
        ]

        def deployed_mstcn2_pred(video: dict[str, Any]) -> np.ndarray:
            frames = seg.window_frames(video["times"], len(video["rgb"]))
            seg_p = seg.segment_probabilities(dep_members, video["rgb"], device, feature_store=dep_store)[frames]
            return dep_blend * seg_p + (1.0 - dep_blend) * base_predictor(video)

        variants["before_deployed_mstcn2"] = {
            "suite_a": evaluate_suite_time_grounded(
                "suite_a_bv1do4y1f7vu", [bv_video], actions=semantic.ACTIONS,
                predict_probs=deployed_mstcn2_pred, postprocess_fn=mstcn2_pp,
                pred_times_fn=served_pred_times,
            ),
            "suite_b": evaluate_suite_time_grounded(
                "suite_b_new_electricity_holdout", new_holdout, actions=semantic.ACTIONS,
                predict_probs=deployed_mstcn2_pred, postprocess_fn=mstcn2_pp,
                pred_times_fn=served_pred_times,
            ),
        }

    # Stage 2 & 3: Train/resume MS-TCN++ for each requested sim_weight and evaluate.
    mstcn2_cfg = {
        "hidden": int(args.hidden),
        "layers": int(args.layers),
        "stages": int(args.stages),
        "dropout": float(args.dropout),
    }
    sim_ids = {v["id"] for v in sim_videos}
    for sw in sim_weights:
        tag = sim_weight_tag(sw)
        model_dir = args.output / f"model-mstcn2-{tag}"
        members = train_or_resume_mstcn2_ensemble(
            train_all,
            actions=semantic.ACTIONS,
            config=mstcn2_cfg,
            feature_set=args.feature_set,
            blend=args.blend,
            feature_store=feature_store,
            sim_ids=sim_ids,
            sim_weight=sw,
            seeds=args.seeds,
            train_steps=args.train_steps,
            model_dir=model_dir,
            device=device,
            stratified_real_ratio=args.stratified_real_ratio,
            real_only_stats=args.real_only_stats,
        )

        def make_candidate_pred(ens: list, blend_w: float) -> Callable[[dict[str, Any]], np.ndarray]:
            def _pred(video: dict[str, Any]) -> np.ndarray:
                frames = seg.window_frames(video["times"], len(video["rgb"]))
                seg_p = seg.segment_probabilities(ens, video["rgb"], device, feature_store=feature_store)[frames]
                return blend_w * seg_p + (1.0 - blend_w) * base_predictor(video)

            return _pred

        cand_pred = make_candidate_pred(members, float(args.blend))
        variants[f"after_mstcn2_{tag}"] = {
            "suite_a": evaluate_suite_time_grounded(
                "suite_a_bv1do4y1f7vu", [bv_video], actions=semantic.ACTIONS,
                predict_probs=cand_pred, postprocess_fn=mstcn2_pp,
                pred_times_fn=served_pred_times,
            ),
            "suite_b": evaluate_suite_time_grounded(
                "suite_b_new_electricity_holdout", new_holdout, actions=semantic.ACTIONS,
                predict_probs=cand_pred, postprocess_fn=mstcn2_pp,
                pred_times_fn=served_pred_times,
            ),
        }

    report = build_report_payload(
        stage1_stats=stage1_stats,
        sim_weights=sim_weights,
        datasets_info={
            "frozen_train_videos": len(annotated_train) + len(pendulum_train),
            "new_public_train_videos": [v["id"] for v in new_train],
            "new_public_holdout_videos": [v["id"] for v in new_holdout],
            "sim_complete_videos": [v["id"] for v in sim_videos],
            "sim_skipped_incomplete": skipped_sim,
            "train_total_videos": len(train_all),
        },
        variants=variants,
        config={
            **mstcn2_cfg,
            "feature_set": args.feature_set,
            "blend": float(args.blend),
            "seeds": int(args.seeds),
            "train_steps": int(args.train_steps),
            "hand_backend": args.hand_backend,
            "stratified_real_ratio": float(args.stratified_real_ratio),
            "real_only_stats": bool(args.real_only_stats),
        },
        device=str(device),
        elapsed_seconds=time.monotonic() - started,
    )
    report_path = args.output / "report.json"
    write_json_atomic(report_path, report)
    print_summary_table(variants)
    print(f"\n[DONE] wrote {report_path} elapsed={report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
