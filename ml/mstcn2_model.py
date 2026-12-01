"""MS-TCN++ (MS-TCN2) temporal segmentation model and aligned frame-feature store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

VALID_FEATURE_SETS = ("rgb", "dino_hand", "dino_hand_rgb")


class DualDilatedLayer(nn.Module):
    """Parallel dual-dilated Conv1d block (d1=dilation, d2=max_dilation//dilation)."""

    def __init__(self, channels: int, dilation: int, max_dilation: int, dropout: float = 0.3) -> None:
        super().__init__()
        d1 = max(1, int(dilation))
        d2 = max(1, int(max_dilation) // d1)
        self.conv_d1 = nn.Conv1d(channels, channels, kernel_size=3, padding=d1, dilation=d1)
        self.conv_d2 = nn.Conv1d(channels, channels, kernel_size=3, padding=d2, dilation=d2)
        self.fuse = nn.Conv1d(channels * 2, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        merged = torch.cat((self.conv_d1(x), self.conv_d2(x)), dim=1)
        return x + self.dropout(torch.relu(self.fuse(merged)))


class PredictionStage(nn.Module):
    """Initial MS-TCN++ stage with dual-dilated residual layers."""

    def __init__(self, in_dim: int, hidden: int, classes: int, layers: int, dropout: float = 0.3) -> None:
        super().__init__()
        max_dilation = 2 ** max(0, layers - 1)
        self.enter = nn.Conv1d(in_dim, hidden, kernel_size=1)
        self.layers = nn.ModuleList(
            DualDilatedLayer(hidden, dilation=2**i, max_dilation=max_dilation, dropout=dropout)
            for i in range(layers)
        )
        self.leave = nn.Conv1d(hidden, classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enter(x)
        for layer in self.layers:
            x = layer(x)
        return self.leave(x)


class RefinementStage(nn.Module):
    """Single-branch dilated residual refinement stage (shared across stages 2..S)."""

    def __init__(self, classes: int, hidden: int, layers: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.enter = nn.Conv1d(classes, hidden, kernel_size=1)
        self.dilated = nn.ModuleList(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=2**i, dilation=2**i)
            for i in range(layers)
        )
        self.mix = nn.ModuleList(nn.Conv1d(hidden, hidden, kernel_size=1) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.leave = nn.Conv1d(hidden, classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enter(x)
        for dilated, mix in zip(self.dilated, self.mix, strict=True):
            x = x + self.dropout(mix(torch.relu(dilated(x))))
        return self.leave(x)


class MSTCN2(nn.Module):
    """MS-TCN++: Dual-dilated prediction stage + weight-shared refinement stages."""

    def __init__(self, in_dim: int, classes: int, config: dict) -> None:
        super().__init__()
        self.stages = int(config["stages"])
        layer_dropout = float(config.get("layer_dropout", 0.3))
        self.input_dropout = nn.Dropout(config["dropout"])
        self.first = PredictionStage(in_dim, config["hidden"], classes, config["layers"], dropout=layer_dropout)
        self.refine = (
            RefinementStage(classes, config["hidden"], config["layers"], dropout=layer_dropout)
            if self.stages > 1
            else None
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = [self.first(self.input_dropout(x))]
        if self.refine is not None:
            for _ in range(self.stages - 1):
                outputs.append(self.refine(outputs[-1].softmax(1)))
        return outputs


class FrameFeatureStore:
    """Aligns per-video RGB and DINOv2 (global + hand + present) frame features by id(video['rgb'])."""

    def __init__(self, feature_set: str = "rgb", dino_features_dir: Path | str | None = None) -> None:
        if feature_set not in VALID_FEATURE_SETS:
            raise ValueError(f"Unsupported feature_set={feature_set!r}; expected one of {VALID_FEATURE_SETS}")
        self.feature_set = feature_set
        self.dino_features_dir = Path(dino_features_dir) if dino_features_dir is not None else None
        self._by_rgb_id: dict[int, np.ndarray] = {}
        self._dino_npz_by_rgb_id: dict[int, Path] = {}
        self._rgb_refs: list[np.ndarray] = []
        self.present_index: int | None = None
        self.feature_dim: int | None = None

    def register(self, videos: list[dict], *, require_dino_path: bool = False) -> FrameFeatureStore:
        for video in videos:
            rgb_obj = video["rgb"]
            rgb = np.asarray(rgb_obj, dtype=np.float32)
            key = id(rgb_obj)
            need_dino = self.feature_set != "rgb" or require_dino_path
            npz_path: Path | None = None
            if need_dino:
                if self.dino_features_dir is None:
                    raise ValueError("dino_features_dir is required for DINO feature sets or DINO baseline")
                npz_path = self.dino_features_dir / f"{video['id']}.npz"
                if not npz_path.is_file():
                    raise FileNotFoundError(f"Missing DINO feature file for {video['id']}: {npz_path}")
                self._dino_npz_by_rgb_id[key] = npz_path

            if self.feature_set == "rgb":
                feat = (rgb - rgb.mean(0, keepdims=True)).astype(np.float32)
            else:
                assert npz_path is not None
                with np.load(npz_path, allow_pickle=False) as data:
                    global_feat = np.asarray(data["global"], dtype=np.float32)
                    hand_feat = np.asarray(data["hand"], dtype=np.float32)
                    present = np.asarray(data["present"], dtype=bool)
                if not (len(global_feat) == len(hand_feat) == len(present) == len(rgb)):
                    raise ValueError(
                        f"Frame count mismatch for {video['id']}: rgb={len(rgb)}, "
                        f"global={len(global_feat)}, hand={len(hand_feat)}, present={len(present)}"
                    )
                g_centered = global_feat - global_feat.mean(0, keepdims=True)
                h_centered = np.zeros_like(hand_feat, dtype=np.float32)
                if present.any():
                    h_centered[present] = hand_feat[present] - hand_feat[present].mean(0, keepdims=True)
                present_col = present.astype(np.float32)[:, None]
                if self.feature_set == "dino_hand":
                    feat = np.concatenate((g_centered, h_centered, present_col), axis=1)
                else:
                    rgb_centered = rgb - rgb.mean(0, keepdims=True)
                    feat = np.concatenate((g_centered, h_centered, rgb_centered, present_col), axis=1)
                self.present_index = feat.shape[1] - 1

            self.feature_dim = feat.shape[1]
            self._by_rgb_id[key] = feat
            self._rgb_refs.append(rgb_obj)
        return self

    def get(self, rgb: np.ndarray) -> np.ndarray:
        key = id(rgb)
        if key in self._by_rgb_id:
            return self._by_rgb_id[key]
        if self.feature_set == "rgb":
            arr = np.asarray(rgb, dtype=np.float32)
            return (arr - arr.mean(0, keepdims=True)).astype(np.float32)
        raise KeyError("RGB array is not registered in FrameFeatureStore")

    def get_dino_raw(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = id(rgb)
        if key not in self._dino_npz_by_rgb_id:
            raise KeyError("DINO feature path is not registered for this RGB array")
        with np.load(self._dino_npz_by_rgb_id[key], allow_pickle=False) as data:
            return (
                np.asarray(data["global"], dtype=np.float32),
                np.asarray(data["hand"], dtype=np.float32),
                np.asarray(data["present"], dtype=bool),
            )

    def compute_normalization(self, features: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        pooled = np.concatenate(features, axis=0)
        mean = pooled.mean(0).astype(np.float32)
        std = (pooled.std(0) + 1e-6).astype(np.float32)
        if self.present_index is not None:
            mean[self.present_index] = 0.0
            std[self.present_index] = 1.0
        return mean, std
