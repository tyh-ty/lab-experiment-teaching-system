"""Retrain the universal RGB + DINOv2 + hand heads with expanded public electricity videos and compare BEFORE vs AFTER across three benchmark suites.

Strictly read-only with respect to deployed weights, frozen datasets, and existing caches:
- BEFORE variants load directly from ``backend/models/universal-v3-dino058``.
- New electricity RGB / DINO features read from ``--features`` (or fall back to frozen RGB cache without writing into it).
- All newly trained weights and evaluation reports are written under ``--output``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from calibrate_hand_context_model import load_arm, sharpen
import evaluate_universal_steps as steps_mod
from lab_operation_image_probe import load_backbone
from predict_universal_video import load_members, restrict, window_times
import train_dinov2_context_model as dino_mod
import train_hand_context_model as hand
import train_temporal_segmentation as seg
import train_universal_action_model as tua
import train_universal_semantic_model as semantic

FROZEN_DINO_FEATURES = ROOT / "output/dinov2-20261102/features"
DEPLOYED_V3_DIR = ROOT / "backend/models/universal-v3-dino058/universal-v3"
DEPLOYED_DINO_DIR = ROOT / "backend/models/universal-v3-dino058/dino-candidate"

V3_BLEND_WEIGHT = 0.42
DINO_BLEND_WEIGHT = 0.58
BLEND_TEMPERATURE = 0.9
HARD_SEEN_THRESHOLD = 0.25

ELECTRICITY_FROZEN_ID = "BV1do4y1f7vu"
ELECTRICITY_KEY_ACTIONS = (
    "wire_connect",
    "adjust_instrument",
    "read_instrument",
    "write_record",
    "handle_equipment",
    "background",
)


class LazyBackbone:
    """Instantiate the RGB backbone only if an uncached video triggers feature extraction."""

    def __init__(self, weights_path: Path, device: torch.device) -> None:
        self.weights_path = weights_path
        self.device = device
        self._model = None

    def _ensure(self):
        if self._model is None:
            self._model = load_backbone(self.weights_path, self.device)
        return self._model

    def __call__(self, *args, **kwargs):
        return self._ensure()(*args, **kwargs)

    def release(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()


class DinoInputs:
    """Window feature store mapping video RGB array identity to RGB / DINOv2 / hand inputs."""

    def __init__(self) -> None:
        self.stored: dict[int, dict[str, np.ndarray]] = {}
        self._keepalive: list[np.ndarray] = []

    def add(self, video: dict, dino_dir: Path) -> None:
        npz_path = dino_dir / f"{video['id']}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing DINOv2 feature npz for {video['id']}: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as stored:
            rgb_ref = video["rgb"]
            self._keepalive.append(rgb_ref)
            self.stored[id(rgb_ref)] = {
                "global": np.asarray(stored["global"], dtype=np.float32),
                "hand": np.asarray(stored["hand"], dtype=np.float32),
                "present": np.asarray(stored["present"], dtype=bool),
            }

    def add_many(self, videos: list[dict], dino_dir: Path) -> None:
        for video in videos:
            self.add(video, dino_dir)

    def __call__(self, video: dict, arm: str) -> np.ndarray:
        if arm == "rgb":
            return semantic.window_inputs(video, semantic.ARM)
        stored = self.stored[id(video["rgb"])]
        if arm == "dino":
            if len(stored["global"]) != len(video["rgb"]):
                raise ValueError(f"DINOv2 features are not aligned with RGB features ({len(stored['global'])} vs {len(video['rgb'])})")
            return semantic.window_inputs({"rgb": stored["global"], "times": video["times"]}, semantic.ARM)
        if arm == "dinohand":
            return hand.hand_inputs(len(video["rgb"]), video["times"], stored["hand"], stored["present"])
        raise ValueError(f"Unknown arm: {arm}")

    def seen(self, video: dict) -> np.ndarray:
        return self(video, "dinohand")[:, -1]


def _domain_balanced_weights(y: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of train_universal_action_model.balanced_weights."""
    if len(y) == 0:
        return np.zeros(0, np.float64)
    _, s_idx = np.unique(sources, return_inverse=True)
    _, y_idx = np.unique(y, return_inverse=True)
    n_y = int(y_idx.max()) + 1
    pair = s_idx.astype(np.int64) * n_y + y_idx.astype(np.int64)
    _, pair_inv, pair_counts = np.unique(pair, return_inverse=True, return_counts=True)
    weights = 1.0 / np.sqrt(pair_counts[pair_inv].astype(np.float64))
    weights /= np.bincount(y_idx, weights=weights)[y_idx]
    return weights / weights.sum()


def _fast_balanced_weights(
    y: np.ndarray,
    sources: np.ndarray,
    sim_sources: set[str] | None = None,
    sim_weight: float = 1.0,
    stratified_real_ratio: float = 0.0,
) -> np.ndarray:
    """Vectorized equivalent of train_universal_action_model.balanced_weights with optional sim scaling."""
    if not math.isfinite(sim_weight) or sim_weight < 0.0:
        raise ValueError(f"sim_weight must be finite and non-negative, got {sim_weight}")
    if not math.isfinite(stratified_real_ratio) or not (0.0 <= stratified_real_ratio <= 1.0):
        raise ValueError(f"stratified_real_ratio must be finite and in [0.0, 1.0], got {stratified_real_ratio}")
    if len(y) == 0:
        return np.zeros(0, np.float64)
    if sim_sources and sim_weight <= 0.0:
        is_sim = np.isin(sources, list(sim_sources))
        is_real = ~is_sim
        if not is_real.any():
            raise ValueError("Total sample weight is zero after applying sim_weight")
        weights = np.zeros(len(y), np.float64)
        weights[is_real] = _domain_balanced_weights(y[is_real], sources[is_real])
        return weights
    if stratified_real_ratio > 0.0 and sim_sources:
        is_sim = np.isin(sources, list(sim_sources))
        is_real = ~is_sim
        if not is_real.any():
            raise ValueError("Cannot apply stratified_real_ratio without real samples")
        if not is_sim.any():
            return _domain_balanced_weights(y, sources)
        weights = np.zeros(len(y), np.float64)
        weights[is_real] = stratified_real_ratio * _domain_balanced_weights(y[is_real], sources[is_real])
        weights[is_sim] = (1.0 - stratified_real_ratio) * _domain_balanced_weights(y[is_sim], sources[is_sim])
        return weights / weights.sum()
    weights = _domain_balanced_weights(y, sources)
    if sim_sources and sim_weight != 1.0:
        is_sim = np.isin(sources, list(sim_sources))
        # Rescale both multipliers to keep products finite even for very large sim_weight.
        weights = weights * (np.where(is_sim, sim_weight, 1.0) / max(1.0, sim_weight))
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError("Total sample weight is zero after applying sim_weight")
        weights = weights / total
    return weights


@contextmanager
def fast_balanced_weights(
    sim_sources: set[str] | None = None,
    sim_weight: float = 1.0,
    stratified_real_ratio: float = 0.0,
) -> Iterator[None]:
    """Temporarily replace tua.balanced_weights with the exact vectorized implementation."""
    if not math.isfinite(sim_weight) or sim_weight < 0.0:
        raise ValueError(f"sim_weight must be finite and non-negative, got {sim_weight}")
    if not math.isfinite(stratified_real_ratio) or not (0.0 <= stratified_real_ratio <= 1.0):
        raise ValueError(f"stratified_real_ratio must be finite and in [0.0, 1.0], got {stratified_real_ratio}")
    active_sources = set(sim_sources) if sim_sources else set()
    original = tua.balanced_weights

    def weighted(y: np.ndarray, sources: np.ndarray) -> np.ndarray:
        return _fast_balanced_weights(
            y,
            sources,
            sim_sources=active_sources,
            sim_weight=sim_weight,
            stratified_real_ratio=stratified_real_ratio,
        )

    use_weighted = bool(active_sources and (sim_weight != 1.0 or stratified_real_ratio > 0.0))
    tua.balanced_weights = weighted if use_weighted else _fast_balanced_weights
    try:
        yield
    finally:
        tua.balanced_weights = original


@contextmanager
def resolve_rgb_cache(extra_rgb_dir: Path) -> Iterator[None]:
    """Read new RGB features from ``extra_rgb_dir`` first, falling back to ``semantic.CACHE`` without writing to ``semantic.CACHE``."""
    original_rgb_features = semantic.rgb_features

    def cached_or_extract(spec, cache_dir: Path, backbone, device) -> np.ndarray:
        extra_file = extra_rgb_dir / f"{spec.dataset_id}.npy"
        if extra_file.is_file():
            return np.load(extra_file)
        frozen_file = cache_dir / f"{spec.dataset_id}.npy"
        if frozen_file.is_file():
            return np.load(frozen_file)
        extra_rgb_dir.mkdir(parents=True, exist_ok=True)
        return original_rgb_features(spec, extra_rgb_dir, backbone, device)

    semantic.rgb_features = cached_or_extract
    try:
        yield
    finally:
        semantic.rgb_features = original_rgb_features


def load_frozen_dataset(backbone, device: torch.device) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Load the frozen 52+16 annotated videos and 22+6 pendulum videos without mutating semantic.HOLDOUT_NAMES."""
    orig_holdout = set(semantic.HOLDOUT_NAMES)
    try:
        annotated_train, annotated_tests = semantic.annotated_videos(backbone, device)
        pendulum_train, pendulum_tests = semantic.pendulum_videos(backbone, device)
        return annotated_train, annotated_tests, pendulum_train, pendulum_tests
    finally:
        semantic.HOLDOUT_NAMES.clear()
        semantic.HOLDOUT_NAMES.update(orig_holdout)


def load_new_electricity_dataset(
    annotations_path: Path,
    features_dir: Path,
    backbone,
    device: torch.device,
) -> tuple[list[dict], list[dict]]:
    """Load newly annotated electricity videos from ``annotations_path`` into train/holdout splits."""
    if not annotations_path.is_file():
        raise FileNotFoundError(f"Missing annotations file: {annotations_path}")
    ann = json.loads(annotations_path.read_text(encoding="utf-8"))
    root_rel = ann["root"]
    holdout_raw = set(ann.get("holdout", []))
    holdout_ids = {Path(item).name for item in holdout_raw}
    sources_map = ann.get("sources", {})

    new_train, new_holdout = [], []
    with resolve_rgb_cache(features_dir / "rgb"):
        for rel_key, segments in ann["videos"].items():
            vid = Path(rel_key).name
            is_holdout = rel_key in holdout_raw or vid in holdout_ids
            stride = 1 if is_holdout else semantic.TRAIN_STRIDE
            frames_dir = ROOT / root_rel / rel_key / "frames_5fps"
            source = sources_map.get(rel_key, sources_map.get(vid, vid))
            video = semantic.segment_video(vid, source, frames_dir, segments, backbone, device, stride)
            video["experiment"] = "electricity"
            if not len(video["labels"]):
                print(f"WARN empty labeled windows for {rel_key}; skipped", flush=True)
                continue
            (new_holdout if is_holdout else new_train).append(video)
    return new_train, new_holdout


@contextmanager
def strict_rgb_cache(rgb_dir: Path) -> Iterator[None]:
    """Read RGB features strictly from ``rgb_dir`` without touching ``semantic.CACHE`` or invoking backbone."""
    original_rgb_features = semantic.rgb_features

    def load_only(spec, cache_dir: Path, backbone, device) -> np.ndarray:
        rgb_file = rgb_dir / f"{spec.dataset_id}.npy"
        if not rgb_file.is_file():
            raise FileNotFoundError(f"Missing simulation RGB features for {spec.dataset_id}: {rgb_file}")
        return np.load(rgb_file)

    semantic.rgb_features = load_only
    try:
        yield
    finally:
        semantic.rgb_features = original_rgb_features


def _parse_sim_segments(csv_path: Path) -> list[tuple[float, float, str]]:
    """Parse ``action_segments.csv`` into ``(start_s, end_s, action_label)`` tuples validated against ``semantic.ACTIONS``."""
    valid_actions = set(semantic.ACTIONS)
    segments: list[tuple[float, float, str]] = []
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = set(reader.fieldnames or ())
        if "start_s" not in fieldnames or "end_s" not in fieldnames or (
            "action_label" not in fieldnames and "step_label" not in fieldnames
        ):
            raise ValueError(
                f"Invalid columns in {csv_path}: expected start_s, end_s and action_label/step_label, got {reader.fieldnames}"
            )
        for row_idx, row in enumerate(reader, start=2):
            start_s = float(row["start_s"])
            end_s = float(row["end_s"])
            if not math.isfinite(start_s) or not math.isfinite(end_s) or end_s < start_s:
                raise ValueError(f"Invalid segment interval [{start_s}, {end_s}] in {csv_path} row {row_idx}")
            label = (row.get("action_label") or "").strip() or (row.get("step_label") or "").strip()
            if label not in valid_actions:
                raise ValueError(f"Invalid action label {label!r} in {csv_path} row {row_idx}")
            segments.append((start_s, end_s, label))
    return segments


def load_sim_electricity_dataset(sim_dir: Path, sim_features: Path, device: torch.device) -> list[dict]:
    """Load Blender-rendered electricity simulation videos and pre-extracted RGB features."""
    if not sim_dir.is_dir():
        raise FileNotFoundError(f"Missing simulation directory: {sim_dir}")
    rgb_dir = sim_features / "rgb"
    dino_dir = sim_features / "dino"
    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"Missing simulation RGB features directory: {rgb_dir}")
    if not dino_dir.is_dir():
        raise FileNotFoundError(f"Missing simulation DINOv2 features directory: {dino_dir}")

    video_dirs = sorted(
        (
            entry
            for entry in sim_dir.iterdir()
            if entry.is_dir() and (entry / "action_segments.csv").is_file() and (entry / "frames_5fps").is_dir()
        ),
        key=lambda p: p.name,
    )
    if not video_dirs:
        raise ValueError(f"No valid simulation subdirectories (with frames_5fps/ and action_segments.csv) under {sim_dir}")

    sim_videos: list[dict] = []
    with strict_rgb_cache(rgb_dir):
        for video_dir in video_dirs:
            vid = video_dir.name
            segments = _parse_sim_segments(video_dir / "action_segments.csv")
            video = semantic.segment_video(
                vid, vid, video_dir / "frames_5fps", segments, None, device, semantic.TRAIN_STRIDE
            )
            video["experiment"] = "electricity"
            if not len(video["labels"]):
                print(f"WARN empty labeled windows for sim video {vid}; skipped", flush=True)
                continue
            sim_videos.append(video)

    if not sim_videos:
        raise ValueError(f"All simulation videos under {sim_dir} produced zero labeled windows")
    return sim_videos


def assert_source_isolation(
    frozen_all: list[dict],
    new_train: list[dict],
    new_holdout: list[dict],
    train_all: list[dict],
    held_all: list[dict],
    sim_videos: list[dict] | None = None,
) -> None:
    """Ensure new/sim videos never collide with existing IDs and held-out sources never appear in training."""
    id_overlap = {v["id"] for v in new_train + new_holdout} & {v["id"] for v in frozen_all}
    if id_overlap:
        raise ValueError(f"New electricity dataset overlaps frozen video IDs: {sorted(id_overlap)}")
    source_overlap = {v["source"] for v in train_all} & {v["source"] for v in held_all}
    if source_overlap:
        raise ValueError(f"Held-out video sources appear in training: {sorted(source_overlap)}")
    if sim_videos:
        existing_videos = frozen_all + new_train + new_holdout
        sim_id_overlap = {v["id"] for v in sim_videos} & {v["id"] for v in existing_videos}
        if sim_id_overlap:
            raise ValueError(f"Simulation dataset overlaps existing video IDs: {sorted(sim_id_overlap)}")
        sim_source_overlap = {v["source"] for v in sim_videos} & {v["source"] for v in existing_videos}
        if sim_source_overlap:
            raise ValueError(f"Simulation dataset overlaps existing video sources: {sorted(sim_source_overlap)}")
        sim_held_overlap = {v["id"] for v in sim_videos} & {v["source"] for v in held_all}
        if sim_held_overlap:
            raise ValueError(f"Simulation dataset IDs overlap held-out sources: {sorted(sim_held_overlap)}")


def save_rgb_members(directory: Path, members: list) -> None:
    """Persist trained RGB MLP members in the exact format loaded by predict_universal_video.load_members."""
    directory.mkdir(parents=True, exist_ok=True)
    for index, (model, mean, std) in enumerate(members):
        save_file({key: value.cpu() for key, value in model.state_dict().items()}, str(directory / f"member-{index}.safetensors"))
        np.savez_compressed(directory / f"member-{index}-normalization.npz", mean=mean, std=std)
    (directory / "config.json").write_text(
        json.dumps({"actions": semantic.ACTIONS, **tua.CONFIG}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def train_after_models(
    train_all: list[dict],
    inputs: DinoInputs,
    device: torch.device,
    seeds_count: int,
    output_dir: Path,
    *,
    sim_sources: set[str] | None = None,
    sim_weight: float = 1.0,
    stratified_real_ratio: float = 0.0,
    real_only_stats: bool = False,
    fixed_steps: int | None = None,
    save_model_subdir: str = "model",
) -> dict[str, list]:
    """Train 5-seed ensembles for rgb, dino, and dinohand on ``train_all`` and save to ``output_dir/<save_model_subdir>``."""
    if fixed_steps is not None:
        if isinstance(fixed_steps, bool) or not isinstance(fixed_steps, int) or fixed_steps <= 0:
            raise ValueError(f"fixed_steps must be a positive integer, got {fixed_steps!r}")
    y = np.concatenate([v["labels"] for v in train_all]).astype(np.int64, copy=False)
    sources = np.concatenate([np.full(len(v["labels"]), v["source"]) for v in train_all])
    classes = {semantic.NAME: len(semantic.ACTIONS)}
    members: dict[str, list] = {}
    stats_exclude = set(sim_sources) if (real_only_stats and sim_sources) else None

    with fast_balanced_weights(
        sim_sources=sim_sources,
        sim_weight=sim_weight,
        stratified_real_ratio=stratified_real_ratio,
    ):
        for arm in ("rgb", "dino", "dinohand"):
            t0 = time.monotonic()
            x = np.concatenate([inputs(v, arm) for v in train_all])
            groups = {semantic.NAME: {"x": x, "y": y, "sources": sources}}
            fit_kwargs: dict = {}
            if stats_exclude:
                fit_kwargs["stats_exclude_sources"] = stats_exclude
            if fixed_steps is not None:
                fit_kwargs["fixed_steps"] = fixed_steps
            arm_members = [
                tua.fit(groups, classes, device, seg.SEED + seed, **fit_kwargs)
                for seed in range(seeds_count)
            ]
            members[arm] = arm_members
            print(f"[TRAIN] arm={arm} windows={len(y)} dim={x.shape[1]} seeds={seeds_count} elapsed={time.monotonic() - t0:.1f}s", flush=True)

    rgb_out = output_dir / save_model_subdir / "universal-v3"
    dino_out = output_dir / save_model_subdir / "dino-candidate"
    dino_out.mkdir(parents=True, exist_ok=True)
    save_rgb_members(rgb_out, members["rgb"])
    dino_mod.save_members(dino_out, members, "dino+dinohand", BLEND_TEMPERATURE)
    return members


def _grid_key(video: dict) -> tuple:
    times = np.asarray(video["times"])
    return (id(video["rgb"]), times.shape, times.dtype.str, times.tobytes())


def make_before_predictors(
    v3_members: list,
    dino_models: dict[str, list],
    inputs: DinoInputs,
    device: torch.device,
) -> dict[str, Callable[[dict], np.ndarray]]:
    """Construct cached BEFORE predictors aligned with backend/models/universal-v3-dino058."""
    raw_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_raw(video: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = _grid_key(video)
        cached = raw_cache.get(key)
        if cached is None:
            p_v3 = seg.window_head_probabilities(v3_members, video, device)
            p_dino = hand.probabilities(dino_models["dino"], inputs(video, "dino"), device)
            p_dinohand = hand.probabilities(dino_models["dinohand"], inputs(video, "dinohand"), device)
            cached = (p_v3, p_dino, p_dinohand)
            raw_cache[key] = cached
        return cached

    def before_v3(video: dict) -> np.ndarray:
        return get_raw(video)[0]

    def before_dino(video: dict) -> np.ndarray:
        _, p_dino, p_dinohand = get_raw(video)
        return sharpen(0.5 * p_dino + 0.5 * p_dinohand, BLEND_TEMPERATURE)

    def before_deployed_blend(video: dict) -> np.ndarray:
        p_v3, p_dino, p_dinohand = get_raw(video)
        return sharpen(V3_BLEND_WEIGHT * p_v3 + DINO_BLEND_WEIGHT * (0.5 * p_dino + 0.5 * p_dinohand), BLEND_TEMPERATURE)

    return {
        "before_v3": before_v3,
        "before_dino": before_dino,
        "before_deployed_blend": before_deployed_blend,
    }


def make_after_predictors(
    after_members: dict[str, list],
    inputs: DinoInputs,
    device: torch.device,
) -> dict[str, Callable[[dict], np.ndarray]]:
    """Construct cached AFTER predictors from newly trained rgb/dino/dinohand ensembles."""
    raw_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_raw(video: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = _grid_key(video)
        cached = raw_cache.get(key)
        if cached is None:
            p_v3 = hand.probabilities(after_members["rgb"], inputs(video, "rgb"), device)
            p_dino = hand.probabilities(after_members["dino"], inputs(video, "dino"), device)
            hx = inputs(video, "dinohand")
            p_dinohand = hand.probabilities(after_members["dinohand"], hx, device)
            seen = hx[:, -1].copy()
            cached = (p_v3, p_dino, p_dinohand, seen)
            raw_cache[key] = cached
        return cached

    def after_v3(video: dict) -> np.ndarray:
        return get_raw(video)[0]

    def after_dino(video: dict) -> np.ndarray:
        _, p_dino, p_dinohand, _ = get_raw(video)
        return sharpen(0.5 * p_dino + 0.5 * p_dinohand, BLEND_TEMPERATURE)

    def after_deployed_blend(video: dict) -> np.ndarray:
        p_v3, p_dino, p_dinohand, _ = get_raw(video)
        return sharpen(V3_BLEND_WEIGHT * p_v3 + DINO_BLEND_WEIGHT * (0.5 * p_dino + 0.5 * p_dinohand), BLEND_TEMPERATURE)

    def after_blend_hard_seen(video: dict) -> np.ndarray:
        p_v3, p_dino, p_dinohand, seen = get_raw(video)
        p_d = np.where((seen < HARD_SEEN_THRESHOLD)[:, None], p_dino, 0.5 * p_dino + 0.5 * p_dinohand)
        return sharpen(V3_BLEND_WEIGHT * p_v3 + DINO_BLEND_WEIGHT * p_d, BLEND_TEMPERATURE)

    return {
        "after_v3": after_v3,
        "after_dino": after_dino,
        "after_deployed_blend": after_deployed_blend,
        "after_blend_hard_seen": after_blend_hard_seen,
    }


def add_balanced_accuracy(summary: dict) -> dict:
    """Augment ``evaluate_universal_steps.summarize`` output with ``balanced_accuracy``."""
    hit, miss, false, reject = summary["hit"], summary["miss"], summary["false"], summary["reject"]
    rates = []
    if hit + miss > 0:
        rates.append(hit / (hit + miss))
    if false + reject > 0:
        rates.append(reject / (false + reject))
    return {**summary, "balanced_accuracy": float(np.mean(rates)) if rates else None}


def evaluate_step_video(video: dict, pred_fn: Callable[[dict], np.ndarray], device: torch.device, experiment: str) -> dict:
    """Evaluate step scoring using ``pred_fn`` while restoring ``steps_mod.classify`` safely."""
    original_classify = steps_mod.classify

    def classify(rgb: np.ndarray, _members, _device) -> tuple[np.ndarray, np.ndarray]:
        times = window_times(len(rgb))
        return pred_fn({"rgb": rgb, "times": times}), times

    steps_mod.classify = classify
    try:
        return steps_mod.evaluate_video(video, experiment, [], device, semantic.ACTIONS)
    finally:
        steps_mod.classify = original_classify


def key_action_recalls(y: np.ndarray, p: np.ndarray, actions: tuple[str, ...] = ELECTRICITY_KEY_ACTIONS) -> dict[str, dict]:
    """Compute per-action window count and recall for key electricity actions."""
    predicted = p.argmax(1)
    result = {}
    for action in actions:
        cls_idx = semantic.ACTIONS.index(action)
        mask = y == cls_idx
        count = int(mask.sum())
        result[action] = {
            "windows": count,
            "recall": float((predicted[mask] == cls_idx).mean()) if count > 0 else None,
        }
    return result


def evaluate_suite_a(
    bv_video: dict,
    pred_fn: Callable[[dict], np.ndarray],
    device: torch.device,
) -> dict:
    """Suite A: Frozen electricity/BV1do4y1f7vu (26-class raw, electricity-restricted, key recalls, steps)."""
    allowed = seg.allowed_for("electricity")
    y = bv_video["labels"]
    p_raw = pred_fn(bv_video)
    p_restricted = restrict(p_raw, semantic.ACTIONS, allowed)
    return {
        "video": bv_video["id"],
        "raw": semantic.score(y, p_raw),
        "restricted": semantic.score(y, p_restricted),
        "key_actions_raw": key_action_recalls(y, p_raw),
        "key_actions_restricted": key_action_recalls(y, p_restricted),
        "steps": evaluate_step_video(bv_video, pred_fn, device, "electricity"),
    }


def evaluate_suite_b(
    new_holdout: list[dict],
    pred_fn: Callable[[dict], np.ndarray],
    device: torch.device,
) -> dict:
    """Suite B: Newly collected independent electricity holdout videos."""
    if not new_holdout:
        return {"videos": 0, "overall_raw": None, "overall_restricted": None, "per_video": {}, "key_actions_raw": {}, "key_actions_restricted": {}, "steps_summary": None, "step_results": []}

    allowed = seg.allowed_for("electricity")
    per_video = {}
    all_y, all_raw, all_restricted, step_results = [], [], [], []

    for video in new_holdout:
        y = video["labels"]
        p_raw = pred_fn(video)
        p_restricted = restrict(p_raw, semantic.ACTIONS, allowed)
        step_res = evaluate_step_video(video, pred_fn, device, "electricity")
        per_video[video["id"]] = {
            "source": video["source"],
            "raw": semantic.score(y, p_raw),
            "restricted": semantic.score(y, p_restricted),
            "key_actions_raw": key_action_recalls(y, p_raw),
            "steps": step_res,
        }
        all_y.append(y)
        all_raw.append(p_raw)
        all_restricted.append(p_restricted)
        step_results.append(step_res)

    y_cat = np.concatenate(all_y)
    raw_cat = np.concatenate(all_raw)
    rest_cat = np.concatenate(all_restricted)
    return {
        "videos": len(new_holdout),
        "overall_raw": semantic.score(y_cat, raw_cat),
        "overall_restricted": semantic.score(y_cat, rest_cat),
        "key_actions_raw": key_action_recalls(y_cat, raw_cat),
        "key_actions_restricted": key_action_recalls(y_cat, rest_cat),
        "per_video": per_video,
        "steps_summary": add_balanced_accuracy(steps_mod.summarize(step_results)),
        "step_results": step_results,
    }


def evaluate_suite_c(
    pred_fn: Callable[[dict], np.ndarray],
    annotated_tests: list[dict],
    pendulum_tests: list[dict],
    device: torch.device,
) -> dict:
    """Suite C: Full 22-video frozen regression guard + explicit other_14 summary."""
    original_classify = steps_mod.classify
    try:
        report = seg.evaluate_tests(pred_fn, annotated_tests, pendulum_tests, device)
    finally:
        steps_mod.classify = original_classify

    report["steps"] = add_balanced_accuracy(report["steps"])

    other_14_videos = [
        v for v in annotated_tests if v["id"] not in (semantic.SAME_SESSION, ELECTRICITY_FROZEN_ID)
    ]
    raw_y = np.concatenate([v["labels"] for v in other_14_videos])
    raw_p = np.concatenate([pred_fn(v) for v in other_14_videos])
    raw_metrics = semantic.score(raw_y, raw_p)

    mapped_14 = [v for v in other_14_videos if v["id"] in steps_mod.EXPERIMENT_BY_VIDEO]
    rest_y = np.concatenate([v["labels"] for v in mapped_14])
    rest_p = np.concatenate([
        restrict(pred_fn(v), semantic.ACTIONS, seg.allowed_for(steps_mod.EXPERIMENT_BY_VIDEO[v["id"]]))
        for v in mapped_14
    ])
    rest_metrics = semantic.score(rest_y, rest_p)

    report["other_14"] = {
        "videos": len(other_14_videos),
        "mapped_videos": len(mapped_14),
        "windows": raw_metrics["windows"],
        "correct": raw_metrics["correct"],
        "accuracy": raw_metrics["accuracy"],
        "macro_recall": raw_metrics["macro_recall"],
        "restricted_windows": rest_metrics["windows"],
        "restricted_correct": rest_metrics["correct"],
        "restricted_acc": rest_metrics["accuracy"],
        "restricted_macro_recall": rest_metrics["macro_recall"],
    }
    return report


def evaluate_variant(
    name: str,
    pred_fn: Callable[[dict], np.ndarray],
    bv_video: dict,
    new_holdout: list[dict],
    annotated_tests: list[dict],
    pendulum_tests: list[dict],
    device: torch.device,
    include_suite_b: bool,
) -> dict:
    t0 = time.monotonic()
    suite_a = evaluate_suite_a(bv_video, pred_fn, device)
    suite_c = evaluate_suite_c(pred_fn, annotated_tests, pendulum_tests, device)
    result = {
        "suite_a_bv1do4y1f7vu": suite_a,
        "suite_c_global_guard": suite_c,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    if include_suite_b:
        result["suite_b_new_holdout"] = evaluate_suite_b(new_holdout, pred_fn, device)
    print(f"[EVAL] {name} done in {result['elapsed_seconds']:.1f}s", flush=True)
    return result


def _fmt_pct(value: float | None) -> str:
    return "  n/a " if value is None else f"{value * 100:5.2f}%"


def _fmt_dec(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.3f}"


def print_comparison_tables(variants: dict[str, dict], include_suite_b: bool) -> None:
    """Print readable BEFORE vs AFTER comparison tables across Suites A, B, and C."""
    print("\n=== Suite A: Frozen electricity/BV1do4y1f7vu ===", flush=True)
    header_a = (
        f"{'Variant':22s} | {'RawAcc':>6s} {'RawMac':>6s} | {'ResAcc':>6s} {'ResMac':>6s} | "
        f"{'wire':>5s} {'adj':>5s} {'read':>5s} {'bg':>5s} | {'StepScore':>9s}"
    )
    print(header_a, flush=True)
    print("-" * len(header_a), flush=True)
    for name, res in variants.items():
        a = res["suite_a_bv1do4y1f7vu"]
        ka = a["key_actions_raw"]
        st = a["steps"]
        print(
            f"{name:22s} | {_fmt_pct(a['raw']['accuracy'])} {_fmt_pct(a['raw']['macro_recall'])} | "
            f"{_fmt_pct(a['restricted']['accuracy'])} {_fmt_pct(a['restricted']['macro_recall'])} | "
            f"{_fmt_dec(ka['wire_connect']['recall'])} {_fmt_dec(ka['adjust_instrument']['recall'])} "
            f"{_fmt_dec(ka['read_instrument']['recall'])} {_fmt_dec(ka['background']['recall'])} | "
            f"{st['auto_score']}/{st['label_score']}",
            flush=True,
        )

    if include_suite_b:
        print("\n=== Suite B: New Independent Electricity Holdout ===", flush=True)
        first = next(iter(variants.values()))["suite_b_new_holdout"]
        if first["videos"] == 0:
            print("(no new_holdout videos)", flush=True)
        else:
            header_b = (
                f"{'Variant':22s} | {'RawAcc':>6s} {'RawMac':>6s} | {'ResAcc':>6s} {'ResMac':>6s} | "
                f"{'wire':>5s} {'adj':>5s} {'read':>5s} {'writ':>5s} {'hand':>5s} {'bg':>5s} | {'Steps H/M/F/R':>13s}"
            )
            print(header_b, flush=True)
            print("-" * len(header_b), flush=True)
            for name, res in variants.items():
                b = res["suite_b_new_holdout"]
                ka = b["key_actions_raw"]
                ss = b["steps_summary"]
                hmfr = f"{ss['hit']}/{ss['miss']}/{ss['false']}/{ss['reject']}"
                print(
                    f"{name:22s} | {_fmt_pct(b['overall_raw']['accuracy'])} {_fmt_pct(b['overall_raw']['macro_recall'])} | "
                    f"{_fmt_pct(b['overall_restricted']['accuracy'])} {_fmt_pct(b['overall_restricted']['macro_recall'])} | "
                    f"{_fmt_dec(ka['wire_connect']['recall'])} {_fmt_dec(ka['adjust_instrument']['recall'])} "
                    f"{_fmt_dec(ka['read_instrument']['recall'])} {_fmt_dec(ka['write_record']['recall'])} "
                    f"{_fmt_dec(ka['handle_equipment']['recall'])} {_fmt_dec(ka['background']['recall'])} | {hmfr:>13s}",
                    flush=True,
                )

    print("\n=== Suite C: Global Zero-Regression Guard ===", flush=True)
    header_c = (
        f"{'Variant':22s} | {'Other15':>7s} {'Other14':>7s} {'O14Mac':>6s} {'O14Res':>6s} | "
        f"{'PendAcc':>7s} {'PendMac':>7s} | {'Steps H/M/F/R':>13s} {'BalAcc':>6s} {'Agree':>6s}"
    )
    print(header_c, flush=True)
    print("-" * len(header_c), flush=True)
    for name, res in variants.items():
        c = res["suite_c_global_guard"]
        o14 = c["other_14"]
        st = c["steps"]
        hmfr = f"{st['hit']}/{st['miss']}/{st['false']}/{st['reject']}"
        print(
            f"{name:22s} | {_fmt_pct(c['other']['accuracy'])}  {_fmt_pct(o14['accuracy'])}  "
            f"{_fmt_pct(o14['macro_recall'])} {_fmt_pct(o14['restricted_acc'])} | "
            f"{_fmt_pct(c['pendulum']['accuracy'])}  {_fmt_pct(c['pendulum']['macro_recall'])}  | "
            f"{hmfr:>13s} {_fmt_pct(st['balanced_accuracy'])} {_fmt_pct(st['step_agreement'])}",
            flush=True,
        )


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=ROOT / "ml/annotations/electricity-public-20261123.json")
    parser.add_argument("--features", type=Path, default=ROOT / "output/electricity-20261123/features")
    parser.add_argument("--output", type=Path, default=ROOT / "output/electricity-20261123")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate only the BEFORE baselines on the 22 frozen test videos; ignores --annotations.",
    )
    parser.add_argument(
        "--sim-dir",
        type=Path,
        default=None,
        help="Optional simulated electricity dataset dir containing frames.csv.",
    )
    parser.add_argument(
        "--sim-features",
        type=Path,
        default=None,
        help="Optional simulated features dir containing rgb/, boxes/, dino/.",
    )
    parser.add_argument(
        "--sim-weight",
        type=float,
        default=0.5,
        help="Sample weight multiplier for simulated training windows (default 0.5).",
    )
    parser.add_argument(
        "--skip-new-public-train",
        action="store_true",
        help="Exclude new_train public videos from training while still evaluating on new_holdout (Suite B).",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default=None,
        help="Optional output report filename (defaults to report.json or report-baseline-check.json).",
    )
    parser.add_argument(
        "--save-model-subdir",
        type=str,
        default="model",
        help="Subdirectory under --output where trained models are saved (default: model).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not math.isfinite(args.sim_weight) or args.sim_weight < 0.0:
        raise ValueError(f"--sim-weight must be finite and non-negative, got {args.sim_weight}")
    if not args.save_model_subdir or not args.save_model_subdir.strip():
        raise ValueError("--save-model-subdir must be a non-empty string")

    sim_features: Path | None = None
    if not args.baseline_only:
        if args.sim_dir is not None:
            if not args.sim_dir.is_dir():
                raise FileNotFoundError(f"Missing simulation directory: {args.sim_dir}")
            if args.sim_features is not None:
                sim_features = args.sim_features
            else:
                default_sim_features = args.sim_dir.parent / "features"
                if not default_sim_features.is_dir():
                    raise FileNotFoundError(
                        f"--sim-features was not specified and default features directory does not exist: {default_sim_features}"
                    )
                sim_features = default_sim_features
            if not sim_features.is_dir():
                raise FileNotFoundError(f"Missing simulation features directory: {sim_features}")
        elif args.sim_features is not None:
            raise ValueError("--sim-features requires --sim-dir")

    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[START] device={device} baseline_only={args.baseline_only} output={args.output} "
        f"sim_dir={args.sim_dir} sim_weight={args.sim_weight} "
        f"skip_new_public_train={args.skip_new_public_train} save_model_subdir={args.save_model_subdir}",
        flush=True,
    )

    backbone = LazyBackbone(semantic.BACKBONE, device)
    annotated_train, annotated_tests, pendulum_train, pendulum_tests = load_frozen_dataset(backbone, device)
    frozen_all = annotated_train + annotated_tests + pendulum_train + pendulum_tests

    new_train: list[dict] = []
    new_holdout: list[dict] = []
    if not args.baseline_only:
        new_train, new_holdout = load_new_electricity_dataset(args.annotations, args.features, backbone, device)
    backbone.release()

    sim_videos: list[dict] = []
    if not args.baseline_only and args.sim_dir is not None:
        assert sim_features is not None
        sim_videos = load_sim_electricity_dataset(args.sim_dir, sim_features, device)

    used_new_train = [] if args.skip_new_public_train else new_train

    inputs = DinoInputs()
    inputs.add_many(frozen_all, FROZEN_DINO_FEATURES)
    if used_new_train or new_holdout:
        inputs.add_many(used_new_train + new_holdout, args.features / "dino")
    if sim_videos:
        assert sim_features is not None
        inputs.add_many(sim_videos, sim_features / "dino")

    bv_video = next(v for v in annotated_tests if v["id"] == ELECTRICITY_FROZEN_ID)
    train_all = annotated_train + pendulum_train + used_new_train + sim_videos
    held_all = annotated_tests + pendulum_tests + new_holdout
    if not args.baseline_only:
        assert_source_isolation(
            frozen_all, new_train, new_holdout, train_all, held_all, sim_videos=sim_videos
        )

    v3_members, v3_actions = load_members(DEPLOYED_V3_DIR, device)
    if v3_actions != semantic.ACTIONS:
        raise ValueError("Deployed universal-v3 action list does not match semantic.ACTIONS")
    dino_models = {arm: load_arm(DEPLOYED_DINO_DIR, arm, device) for arm in ("dino", "dinohand")}
    before_predictors = make_before_predictors(v3_members, dino_models, inputs, device)

    variants: dict[str, dict] = {}
    include_suite_b = not args.baseline_only
    for name, pred_fn in before_predictors.items():
        variants[name] = evaluate_variant(
            name, pred_fn, bv_video, new_holdout, annotated_tests, pendulum_tests, device, include_suite_b
        )

    after_models_info = None
    if not args.baseline_only:
        sim_sources = {v["source"] for v in sim_videos} if sim_videos else None
        print(
            f"[DATA] frozen_train={len(annotated_train) + len(pendulum_train)} "
            f"new_train={len(used_new_train)} sim_train={len(sim_videos)} "
            f"new_holdout={len(new_holdout)} total_train={len(train_all)} "
            f"skip_new_public_train={args.skip_new_public_train} "
            f"sim_weight={args.sim_weight if sim_videos else None}",
            flush=True,
        )
        after_members = train_after_models(
            train_all,
            inputs,
            device,
            args.seeds,
            args.output,
            sim_sources=sim_sources,
            sim_weight=args.sim_weight,
            save_model_subdir=args.save_model_subdir,
        )
        after_predictors = make_after_predictors(after_members, inputs, device)
        for name, pred_fn in after_predictors.items():
            variants[name] = evaluate_variant(
                name, pred_fn, bv_video, new_holdout, annotated_tests, pendulum_tests, device, include_suite_b
            )
        after_models_info = {
            "save_model_subdir": args.save_model_subdir,
            "universal_v3_dir": str(args.output / args.save_model_subdir / "universal-v3"),
            "dino_candidate_dir": str(args.output / args.save_model_subdir / "dino-candidate"),
            "seeds": [seg.SEED + s for s in range(args.seeds)],
        }

    report = {
        "mode": "baseline_only" if args.baseline_only else "full_retrain",
        "device": str(device),
        "blend": {
            "v3_weight": V3_BLEND_WEIGHT,
            "dino_weight": DINO_BLEND_WEIGHT,
            "temperature": BLEND_TEMPERATURE,
            "hard_seen_threshold": HARD_SEEN_THRESHOLD,
        },
        "datasets": {
            "frozen_annotated_train": len(annotated_train),
            "frozen_annotated_tests": len(annotated_tests),
            "frozen_pendulum_train": len(pendulum_train),
            "frozen_pendulum_tests": len(pendulum_tests),
            "skip_new_public_train": args.skip_new_public_train,
            "new_electricity_train": [v["id"] for v in used_new_train],
            "new_electricity_holdout": [v["id"] for v in new_holdout],
            "sim_electricity_train": [v["id"] for v in sim_videos],
            "sim_weight": args.sim_weight if sim_videos else None,
            "sim_dir": str(args.sim_dir) if args.sim_dir else None,
            "train_total_videos": len(train_all),
        },
        "deployed_before": {
            "universal_v3_dir": str(DEPLOYED_V3_DIR),
            "dino_candidate_dir": str(DEPLOYED_DINO_DIR),
        },
        "after_models": after_models_info,
        "variants": variants,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }

    report_name = args.report_name or ("report-baseline-check.json" if args.baseline_only else "report.json")
    report_path = args.output / report_name
    write_json_atomic(report_path, report)
    print_comparison_tables(variants, include_suite_b)
    print(f"\n[DONE] wrote {report_path} elapsed={report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
