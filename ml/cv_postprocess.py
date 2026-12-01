"""Pure logic for choosing the probability -> step post-processing by training-source CV.

The served pipeline (ml/predict_universal_video.py) turns window probabilities into evidence
with hand-set constants: smoothing window, minimum confidence and minimum segment length. This
module adds one optional knob, a background log-bias, and selects all four on out-of-fold
training probabilities only. Nothing here edits the served script: constants are patched in
memory inside ``served_constants`` and restored afterwards.

Selection rule (declared before any held-out scoring):
  1. Feasible: OOF served-window accuracy and macro recall each >= current constants - 1 pt.
  2. Among feasible, maximise OOF step agreement (hit + correct reject) on training videos that
     map to an experiment protocol; ties by window macro recall, then by fewer changed knobs.
  3. Keep the current constants unless the winner gains at least MIN_STEP_GAIN steps.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import PurePath
from typing import Iterator

import numpy as np

import predict_universal_video as served

BACKGROUND_INDEX = 0
SERVED_STRIDE_SECONDS = served.WINDOW_STRIDE_SECONDS
MAX_WINDOW_DROP = 0.01
MIN_STEP_GAIN = 2


@dataclass(frozen=True)
class PostParams:
    smoothing_windows: int
    background_bias: float
    minimum_confidence: float
    minimum_segment_seconds: float

    def changed_from(self, other: "PostParams") -> int:
        return sum(getattr(self, f.name) != getattr(other, f.name) for f in fields(self))

    def as_dict(self) -> dict:
        return asdict(self)


CURRENT = PostParams(served.SMOOTHING_WINDOWS, 0.0, served.MINIMUM_CONFIDENCE, served.MINIMUM_SEGMENT_SECONDS)
GRID = {
    "smoothing_windows": (1, 3, 5, 7, 9, 13),
    "background_bias": (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5),
    "minimum_confidence": (0.3, 0.4, 0.5, 0.6),
    "minimum_segment_seconds": (1.0, 1.5, 2.0, 3.0),
}


def grid() -> list[PostParams]:
    return [PostParams(*values) for values in itertools.product(*GRID.values())]


def apply_background_bias(p: np.ndarray, bias: float, background_index: int = BACKGROUND_INDEX) -> np.ndarray:
    """Multiply the background probability by exp(bias) and renormalise; returns a new array."""
    if bias == 0.0 or not len(p):
        return p.copy()
    scale = np.ones(p.shape[1])
    scale[background_index] = np.exp(bias)
    scaled = p * scale
    return scaled / np.maximum(scaled.sum(1, keepdims=True), 1e-12)


def windows_for_stride(served_windows: int, stride: float) -> int:
    """Odd window count giving the same time span as ``served_windows`` at the 0.5 s serving stride."""
    if served_windows <= 1:
        return 1
    count = int(round(served_windows * SERVED_STRIDE_SECONDS / stride))
    return count if count % 2 else count + 1


def smooth_windows(p: np.ndarray, windows: int) -> np.ndarray:
    """Centered moving average with edge padding (same as served.smooth for odd windows)."""
    if windows <= 1 or not len(p):
        return p.copy()
    half = windows // 2
    padded = np.pad(p, ((half, half), (0, 0)), mode="edge")
    total = np.cumsum(np.vstack([np.zeros((1, p.shape[1])), padded]), axis=0)
    return (total[windows:] - total[:-windows]) / windows


def stride_of(times: np.ndarray) -> float:
    return float(np.median(np.diff(times))) if len(times) > 1 else SERVED_STRIDE_SECONDS


@contextmanager
def served_constants(params: PostParams) -> Iterator[None]:
    """Patch the served module constants in memory; always restored."""
    names = ("SMOOTHING_WINDOWS", "MINIMUM_CONFIDENCE", "MINIMUM_SEGMENT_SECONDS")
    saved = {name: getattr(served, name) for name in names}
    served.SMOOTHING_WINDOWS = int(params.smoothing_windows)
    served.MINIMUM_CONFIDENCE = float(params.minimum_confidence)
    served.MINIMUM_SEGMENT_SECONDS = float(params.minimum_segment_seconds)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(served, name, value)


def macro_recall(y: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean([(predicted[y == c] == c).mean() for c in np.unique(y)])) if len(y) else 0.0


def experiment_for(video_id: str, frames_dir: str, protocols: set[str]) -> str | None:
    """Experiment protocol of a training video from its dataset folder; None when ambiguous."""
    parts = PurePath(frames_dir.replace("\\", "/")).parts
    if "simple-pendulum" in parts:
        return "mechanics"
    if "public-20261031" in parts:
        folder = parts[parts.index("public-20261031") + 1]
        return folder if folder in protocols else None
    if "electrical-circuit-20260826" in parts:
        return "electricity"
    fixed = {"chrom-01": "chromatography", "bio-03": "planaria_cutting"}
    if video_id in fixed:
        return fixed[video_id]
    if video_id.startswith("alum-"):
        return "alum_preparation"
    prefix = video_id.split("-", 1)[0]
    return prefix if prefix in protocols and prefix in {"titration", "microscope", "dna"} else None


def apply_corrections(video_ids: np.ndarray, times: np.ndarray, truth: np.ndarray, corrections: list[dict],
                      actions: list[str]) -> np.ndarray:
    """Copy of truth with label-review corrections applied (same rule as rescore.py)."""
    fixed = truth.copy()
    for item in corrections:
        picked = (video_ids == item["video"]) & (times >= item["start"]) & (times < item["end"])
        fixed[picked] = actions.index(item["to"])
    return fixed


def select(trials: list[dict], baseline: PostParams, max_drop: float = MAX_WINDOW_DROP,
           min_gain: int = MIN_STEP_GAIN) -> tuple[dict, str]:
    """Apply the declared rule. Each trial: params, step_agree, window_accuracy, window_macro."""
    base = next((t for t in trials if t["params"] == baseline), None)
    if base is None:
        raise ValueError("baseline parameters are missing from the trials")
    feasible = [t for t in trials if t["window_accuracy"] >= base["window_accuracy"] - max_drop - 1e-12
                and t["window_macro"] >= base["window_macro"] - max_drop - 1e-12]
    best = max(feasible, key=lambda t: (t["step_agree"], round(t["window_macro"], 9), -t["params"].changed_from(baseline)))
    if best["step_agree"] - base["step_agree"] < min_gain:
        return base, "kept_current_gain_below_threshold"
    return best, "selected"


def selection_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
