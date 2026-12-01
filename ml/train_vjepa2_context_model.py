"""Run the DINOv2 comparison with V-JEPA 2 clip features as an additional branch.

Same folds, selection rule, held-out scoring and real-upload check as
train_dinov2_context_model.py; only the set of base heads changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import train_dinov2_context_model as dino
import train_universal_semantic_model as semantic

FEATURES = {"features": ROOT / "output/vjepa2-20261102/features",
            "real-video-features": ROOT / "output/vjepa2-20261102/real-video-features"}


def per_frame(ends: np.ndarray, features: np.ndarray, frame_count: int) -> np.ndarray:
    """Each frame uses the latest clip ending at or before it, so no future frames leak in."""
    return features[np.searchsorted(ends, np.arange(frame_count), side="right") - 1]


class Inputs(dino.Inputs):
    def add(self, video: dict, dino_dir: Path, vit_dir: Path) -> None:
        super().add(video, dino_dir, vit_dir)
        with np.load(FEATURES[dino_dir.name] / f"{video['id']}.npz") as stored:
            self.stored[id(video["rgb"])]["vjepa"] = per_frame(stored["ends"], stored["features"], len(video["rgb"]))

    def __call__(self, video: dict, arm: str) -> np.ndarray:
        if arm != "vjepa":
            return super().__call__(video, arm)
        return semantic.window_inputs({"rgb": self.stored[id(video["rgb"])]["vjepa"], "times": video["times"]}, semantic.ARM)


if __name__ == "__main__":
    dino.BASE_ARMS = ("rgb", "dino", "dinohand", "vjepa")
    dino.Inputs = Inputs
    dino.main()
