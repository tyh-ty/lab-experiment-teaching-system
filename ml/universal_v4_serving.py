"""Serving module for Unified Universal v4 (5-seed Protocol FiLM + Residual Dilated TCN)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V4_DIR = ROOT / "backend/models/universal-v4"
EXPECTED_FEATURE_DIM = 11521
DEFAULT_TEMPERATURE = 0.9


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(self.norm(h)))
        return x + h


class UniversalV4Net(nn.Module):
    """Unified 19-experiment model over multi-scale window features (RGB 4608 + DINO 4608 + Hand 2305)."""

    def __init__(self, num_classes: int, dilations: tuple[int, ...] = (1, 2, 4)) -> None:
        super().__init__()
        self.rgb_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(4608, 128), nn.LayerNorm(128), nn.GELU())
        self.dino_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(4608, 128), nn.LayerNorm(128), nn.GELU())
        self.hand_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(2304, 128), nn.LayerNorm(128), nn.GELU())
        self.trunk = nn.Sequential(
            nn.Linear(128 * 3 + 1, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.film = nn.Sequential(nn.Linear(num_classes, 64), nn.GELU(), nn.Linear(64, 384))
        self.base_head = nn.Linear(192, num_classes)
        self.tcn = nn.Sequential(*[ResidualDilatedBlock(192, dilation=int(d), dropout=0.25) for d in dilations])
        self.delta_head = nn.Linear(192, num_classes)

    def forward(self, x: torch.Tensor, allowed_mask: torch.Tensor) -> torch.Tensor:
        r = x[..., :4608]
        g = x[..., 4608:9216]
        h = x[..., 9216:11520]
        p = x[..., 11520:11521]

        er = self.rgb_proj(r)
        eg = self.dino_proj(g)
        eh = self.hand_proj(h) * p
        feat = self.trunk(torch.cat((er, eg, eh, p), dim=-1))

        gamma, beta = self.film(allowed_mask).unsqueeze(1).chunk(2, dim=-1)
        feat_mod = (1.0 + gamma) * feat + beta
        return self.base_head(feat_mod) + self.delta_head(self.tcn(feat_mod))


def load_universal_v4(
    model_dir: Path, device: torch.device
) -> tuple[list[UniversalV4Net], list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    actions = list(cfg["actions"])
    with np.load(model_dir / "norm.npz", allow_pickle=False) as norm:
        mean = norm["mean"].astype(np.float32)
        std = norm["std"].astype(np.float32)
    if mean.shape != (EXPECTED_FEATURE_DIM,) or std.shape != (EXPECTED_FEATURE_DIM,):
        raise ValueError(f"Universal v4 norm dim mismatch: {mean.shape} / {std.shape}")
    dilations = tuple(int(d) for d in cfg.get("dilations", (1, 2, 4)))
    models: list[UniversalV4Net] = []
    for idx in range(5):
        ckpt = model_dir / f"member-{idx}.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing Universal v4 member: {ckpt}")
        mdl = UniversalV4Net(len(actions), dilations=dilations).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        mdl.load_state_dict(state)
        mdl.eval()
        models.append(mdl)
    return models, actions, mean, std, cfg


@torch.inference_mode()
def predict_universal_v4(
    rgb: np.ndarray,
    dino_global: np.ndarray,
    dino_hand: np.ndarray,
    hand_present: np.ndarray,
    times: np.ndarray,
    allowed_labels: list[str],
    model_dir: Path,
    device: torch.device,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
) -> tuple[np.ndarray, list[str]]:
    import predict_universal_video as served
    import train_hand_context_model as hand
    import train_universal_semantic_model as semantic

    models, actions, mean, std, _ = load_universal_v4(model_dir, device)
    x_rgb = served.window_inputs(rgb, times).astype(np.float32)
    x_dino = semantic.window_inputs({"rgb": dino_global, "times": times}, semantic.ARM).astype(np.float32)
    x_hand = hand.hand_inputs(len(rgb), times, dino_hand, hand_present).astype(np.float32)
    win_f = np.concatenate((x_rgb, x_dino, x_hand), axis=1)
    win_f = ((win_f - mean) / std).astype(np.float32)

    cls_to_idx = {c: i for i, c in enumerate(actions)}
    mask = np.zeros(len(actions), dtype=np.float32)
    if "background" in cls_to_idx:
        mask[cls_to_idx["background"]] = 1.0
    for lbl in allowed_labels:
        if lbl in cls_to_idx:
            mask[cls_to_idx[lbl]] = 1.0

    xt = torch.from_numpy(win_f[None, ...]).to(device)
    mt = torch.from_numpy(mask[None, ...]).to(device)
    probs_sum = None
    for mdl in models:
        logits = mdl(xt, mt)[0]
        masked_logits = logits.masked_fill(mt[0].unsqueeze(0) <= 0.5, -1e4)
        pr = F.softmax(masked_logits / float(temperature), dim=-1).cpu().numpy()
        probs_sum = pr if probs_sum is None else probs_sum + pr
    return (probs_sum / float(len(models))).astype(np.float32), actions
