"""Serving module for Unified Universal v5 (5-seed 4-branch RGB+DINO+Hand+0.5Hz V-JEPA 2 + Protocol FiLM + 5-layer TCN)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V5_DIR = ROOT / "backend/models/universal-v5"
EXPECTED_FEATURE_DIM = 13570
DEFAULT_TEMPERATURE = 0.9
VJEPA_CLIP_STEP = 10  # 0.5 Hz at 5 FPS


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


class UniversalV5Net(nn.Module):
    """4-branch unified model: RGB(4608) + DINO(4608) + Hand(2304)*hand_seen + V-JEPA2(2048)*has_vjepa."""

    def __init__(self, num_classes: int, dilations: tuple[int, ...] = (1, 2, 4, 8, 16)) -> None:
        super().__init__()
        self.rgb_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(4608, 128), nn.LayerNorm(128), nn.GELU())
        self.dino_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(4608, 128), nn.LayerNorm(128), nn.GELU())
        self.hand_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(2304, 128), nn.LayerNorm(128), nn.GELU())
        self.vjepa_proj = nn.Sequential(nn.Dropout(0.30), nn.Linear(2048, 128), nn.LayerNorm(128), nn.GELU())
        self.trunk = nn.Sequential(
            nn.Linear(128 * 4 + 2, 192),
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
        vj = x[..., 11521:13569]
        hv = x[..., 13569:13570]

        er = self.rgb_proj(r)
        eg = self.dino_proj(g)
        eh = self.hand_proj(h) * p
        evj = self.vjepa_proj(vj) * hv
        feat = self.trunk(torch.cat((er, eg, eh, evj, p, hv), dim=-1))

        gamma, beta = self.film(allowed_mask).unsqueeze(1).chunk(2, dim=-1)
        feat_mod = (1.0 + gamma) * feat + beta
        return self.base_head(feat_mod) + self.delta_head(self.tcn(feat_mod))


def resize_center_crop_256_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    scale = 256.0 / min(h, w)
    resized = cv2.resize(frame_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    top, left = (resized.shape[0] - 256) // 2, (resized.shape[1] - 256) // 2
    return resized[top : top + 256, left : left + 256, ::-1].copy()


@torch.inference_mode()
def extract_vjepa2_sparse_from_rgb_frames(
    frames_rgb: list[np.ndarray], device: torch.device, *, step: int = VJEPA_CLIP_STEP
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sparse 0.5 Hz chronological V-JEPA 2 features from pre-cropped 256x256 uint8 RGB frames."""
    import extract_vjepa2_features as vj
    from transformers import VJEPA2ForVideoClassification

    if not frames_rgb:
        return np.zeros((0,), dtype=np.int32), np.zeros((0, 2048), dtype=np.float32)
    arr = np.stack(frames_rgb, axis=0)
    ends = vj.clip_ends(len(arr), step=step)

    model = VJEPA2ForVideoClassification.from_pretrained(vj.WEIGHTS, local_files_only=True).eval().to(device)
    chunks = []
    try:
        for start in range(0, len(ends), vj.BATCH):
            batch_ends = ends[start : start + vj.BATCH]
            clips = np.stack([arr[vj.clip_indices(int(end))] for end in batch_ends])
            clips = clips.transpose(0, 1, 4, 2, 3).astype(np.float32) / 255.0
            tensor = torch.from_numpy((clips - vj.MEAN) / vj.STD).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                tokens = model.vjepa2(pixel_values_videos=tensor, skip_predictor=True).last_hidden_state
                pooled = model.pooler(tokens)
            chunks.append(torch.cat([tokens.mean(1), pooled], dim=1).float().cpu().numpy())
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return ends.astype(np.int32), np.concatenate(chunks, axis=0).astype(np.float32)


@torch.inference_mode()
def extract_vjepa2_sparse_from_video(video: Path, device: torch.device, *, step: int = VJEPA_CLIP_STEP) -> tuple[np.ndarray, np.ndarray]:
    """Extract sparse 0.5 Hz chronological V-JEPA 2 features directly from video (~9.4s per 100s on RTX 5060)."""
    import predict_universal_video as served

    frames_rgb = [resize_center_crop_256_rgb(f) for f in served.iter_timestamped_rgb_frames(video)]
    return extract_vjepa2_sparse_from_rgb_frames(frames_rgb, device, step=step)


def align_vjepa2_to_times(ends: np.ndarray, feats: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, float]:
    if len(ends) == 0 or len(feats) == 0:
        return np.zeros((len(times), 2048), dtype=np.float32), 0.0
    clip_times = ends.astype(np.float32) / 5.0
    idx = np.clip(np.searchsorted(clip_times, times, side="right") - 1, 0, len(feats) - 1)
    return feats[idx].astype(np.float32), 1.0


def load_universal_v5(
    model_dir: Path, device: torch.device
) -> tuple[list[UniversalV5Net], list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    actions = list(cfg["actions"])
    dilations = tuple(int(d) for d in cfg.get("dilations", (1, 2, 4, 8, 16)))
    with np.load(model_dir / "norm.npz", allow_pickle=False) as norm:
        mean = norm["mean"].astype(np.float32)
        std = norm["std"].astype(np.float32)
    if mean.shape != (EXPECTED_FEATURE_DIM,) or std.shape != (EXPECTED_FEATURE_DIM,):
        raise ValueError(f"Universal v5 norm dim mismatch: {mean.shape} / {std.shape}")
    models: list[UniversalV5Net] = []
    for idx in range(5):
        ckpt = model_dir / f"member-{idx}.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing Universal v5 member: {ckpt}")
        mdl = UniversalV5Net(len(actions), dilations=dilations).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        mdl.load_state_dict(state)
        mdl.eval()
        models.append(mdl)
    return models, actions, mean, std, cfg


@torch.inference_mode()
def predict_universal_v5(
    rgb: np.ndarray,
    dino_global: np.ndarray,
    dino_hand: np.ndarray,
    hand_present: np.ndarray,
    vjepa_ends: np.ndarray | None,
    vjepa_feats: np.ndarray | None,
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

    models, actions, mean, std, _ = load_universal_v5(model_dir, device)
    x_rgb = served.window_inputs(rgb, times).astype(np.float32)
    x_dino = semantic.window_inputs({"rgb": dino_global, "times": times}, semantic.ARM).astype(np.float32)
    x_hand = hand.hand_inputs(len(rgb), times, dino_hand, hand_present).astype(np.float32)
    if vjepa_ends is not None and vjepa_feats is not None and len(vjepa_feats) > 0:
        x_vj, has_vj = align_vjepa2_to_times(vjepa_ends, vjepa_feats, times)
    else:
        x_vj, has_vj = np.zeros((len(times), 2048), dtype=np.float32), 0.0
    has_col = np.full((len(times), 1), has_vj, dtype=np.float32)
    win_f = np.concatenate((x_rgb, x_dino, x_hand, x_vj, has_col), axis=1)
    win_f = ((win_f - mean) / std).astype(np.float32)
    if has_vj <= 0.5:
        win_f[:, 11521:13569] = 0.0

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
