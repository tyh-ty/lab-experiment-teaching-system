"""Pure-PyTorch ST-GCN++ skeleton danger behavior trainer and ONNX exporter.

Input tensor : float32[B, 2, T=12, 17, 3]  (batch, max_persons=2, frames=12, COCO-17, (x, y, score))
Output tensor: float32[B, 5]              (logits: normal, fight, push, fall, run)

Exports:
- backend/emotion_danger/danger/behavior/stgcnpp-behavior.onnx  (opset 17, no Einsum)
- backend/emotion_danger/danger/behavior/stgcnpp-behavior.json  (metadata + sha256 + metrics)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "backend" / "emotion_danger" / "danger" / "behavior"
BEHAVIOR_JSON = DEFAULT_OUT_DIR / "behavior-model.json"

WINDOW_LENGTH = 12
MAX_PERSONS = 2
NUM_JOINTS = 17
IN_CHANNELS = 3

BEHAVIOR_CLASSES: list[dict[str, str]] = [
    {
        "kind": "normal",
        "label": "正常实验行为",
        "summary": "连续画面中的人员运动未形成危险行为候选。",
        "safetyDisposition": "safe",
    },
    {
        "kind": "fight",
        "label": "疑似打架或冲突",
        "summary": "多人近距离快速运动和上肢剧烈变化接近冲突行为样本。",
        "safetyDisposition": "risk",
    },
    {
        "kind": "push",
        "label": "疑似推搡",
        "summary": "多人距离快速缩短并伴随明显身体位移。",
        "safetyDisposition": "risk",
    },
    {
        "kind": "fall",
        "label": "疑似摔倒",
        "summary": "人员躯干角度和垂直位移在连续画面中出现明显变化。",
        "safetyDisposition": "risk",
    },
    {
        "kind": "run",
        "label": "疑似快速奔跑",
        "summary": "人员整体位移速度持续高于普通实验操作。",
        "safetyDisposition": "review",
    },
]
CLASS_NAMES = [c["kind"] for c in BEHAVIOR_CLASSES]

# MediaPipe Pose 33 -> COCO-17 body joint indices
MP33_TO_COCO17: tuple[int, ...] = (
    0, 2, 5, 7, 8,
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28,
)

# COCO-17 left/right symmetric joint swap pairs for horizontal mirroring
COCO17_FLIP_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
)

# COCO-17 inward edges (child -> parent toward torso/hips center)
COCO17_INWARD_EDGES: tuple[tuple[int, int], ...] = (
    (15, 13), (13, 11), (16, 14), (14, 12),
    (11, 5), (12, 6), (5, 6), (11, 12),
    (9, 7), (7, 5), (10, 8), (8, 6),
    (1, 0), (2, 0), (3, 1), (4, 2), (0, 5), (0, 6),
)


def build_coco17_adjacency() -> torch.Tensor:
    """Build 3-partition spatial adjacency A[3, 17, 17]: self, inward, outward."""
    num_nodes = NUM_JOINTS
    self_link = np.eye(num_nodes, dtype=np.float32)

    inward = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    outward = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for src, dst in COCO17_INWARD_EDGES:
        inward[src, dst] = 1.0
        outward[dst, src] = 1.0

    def normalize(mat: np.ndarray) -> np.ndarray:
        deg = mat.sum(axis=0, keepdims=True)
        deg = np.where(deg > 0, deg, 1.0)
        return (mat / deg).astype(np.float32)

    adj = np.stack([self_link, normalize(inward), normalize(outward)], axis=0)
    return torch.from_numpy(adj)


class SpatialGraphConv(nn.Module):
    """ST-GCN++ spatial graph convolution using matmul (no Einsum for clean ONNX export)."""

    def __init__(self, in_channels: int, out_channels: int, adj: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("A", adj.clone())  # [3, 17, 17]
        self.PA = nn.Parameter(torch.zeros_like(adj))  # learnable residual graph [3, 17, 17]
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            for _ in range(3)
        ])
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C_in, T, V]
        a_eff = self.A + self.PA
        out = self.convs[0](torch.matmul(x, a_eff[0]))
        out = out + self.convs[1](torch.matmul(x, a_eff[1]))
        out = out + self.convs[2](torch.matmul(x, a_eff[2]))
        return self.bn(out)


class MultiScaleTCN(nn.Module):
    """4-branch Multi-Scale Temporal Convolution (MSTCN) used in ST-GCN++."""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        branch_c = channels // 4
        rem = channels - branch_c * 3
        self.branch1 = nn.Sequential(
            nn.Conv2d(channels, branch_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_c, branch_c, kernel_size=(3, 1), padding=(1, 0), dilation=(1, 1), bias=False),
            nn.BatchNorm2d(branch_c),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(channels, branch_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_c, branch_c, kernel_size=(3, 1), padding=(2, 0), dilation=(2, 1), bias=False),
            nn.BatchNorm2d(branch_c),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(channels, branch_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_c),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(channels, rem, kernel_size=1, bias=False),
            nn.BatchNorm2d(rem),
        )
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([
            self.branch1(x),
            self.branch2(x),
            self.branch3(x),
            self.branch4(x),
        ], dim=1)
        return self.drop(out)


class STGCNPPBlock(nn.Module):
    """One ST-GCN++ residual block: SpatialGraphConv -> ReLU -> MSTCN + residual -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int, adj: torch.Tensor, dropout: float = 0.05) -> None:
        super().__init__()
        self.gcn = SpatialGraphConv(in_channels, out_channels, adj)
        self.tcn = MultiScaleTCN(out_channels, dropout=dropout)
        if in_channels == out_channels:
            self.residual: nn.Module = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        h = self.relu(self.gcn(x))
        h = self.tcn(h)
        return self.relu(h + res)


class STGCNPPBehaviorNet(nn.Module):
    """4-block ST-GCN++ (3->32->64->64->128) for [B, 2, 12, 17, 3] -> [B, 5]."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.15) -> None:
        super().__init__()
        adj = build_coco17_adjacency()
        self.data_bn = nn.BatchNorm1d(IN_CHANNELS * NUM_JOINTS)
        self.blocks = nn.Sequential(
            STGCNPPBlock(3, 32, adj, dropout=0.05),
            STGCNPPBlock(32, 64, adj, dropout=0.05),
            STGCNPPBlock(64, 64, adj, dropout=0.05),
            STGCNPPBlock(64, 128, adj, dropout=0.05),
        )
        self.head_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, M=2, T=12, V=17, C=3]
        b, m, t, v, c = x.shape
        h = x.permute(0, 1, 4, 3, 2).contiguous().reshape(b * m, c * v, t)
        h = self.data_bn(h)
        h = h.reshape(b * m, c, v, t).permute(0, 1, 3, 2).contiguous()  # [B*M, C, T, V]
        h = self.blocks(h)  # [B*M, 128, T, V]
        h = h.mean(dim=(2, 3))  # [B*M, 128]
        h = h.reshape(b, m, 128).mean(dim=1)  # [B, 128]
        return self.fc(self.head_drop(h))


# ============================================================
# Kinematic COCO-17 synthetic skeleton generator
# ============================================================
# Canonical upright standing COCO-17 offsets (dx, dy) in normalized body units
# Image coordinate convention: x right [0..1], y down [0..1]
BASE_COCO17 = np.array([
    [0.00, -0.44],   # 0: nose
    [-0.04, -0.47],  # 1: left_eye
    [0.04, -0.47],   # 2: right_eye
    [-0.08, -0.44],  # 3: left_ear
    [0.08, -0.44],   # 4: right_ear
    [-0.14, -0.26],  # 5: left_shoulder
    [0.14, -0.26],   # 6: right_shoulder
    [-0.20, -0.06],  # 7: left_elbow
    [0.20, -0.06],   # 8: right_elbow
    [-0.22, 0.10],   # 9: left_wrist
    [0.22, 0.10],    # 10: right_wrist
    [-0.10, 0.08],   # 11: left_hip
    [0.10, 0.08],    # 12: right_hip
    [-0.11, 0.32],   # 13: left_knee
    [0.11, 0.32],    # 14: right_knee
    [-0.12, 0.56],   # 15: left_ankle
    [0.12, 0.56],    # 16: right_ankle
], dtype=np.float32)


def _rotate_points(pts: np.ndarray, angle_rad: float, pivot: np.ndarray) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rel = pts - pivot
    rot = np.empty_like(rel)
    rot[:, 0] = rel[:, 0] * c - rel[:, 1] * s
    rot[:, 1] = rel[:, 0] * s + rel[:, 1] * c
    return rot + pivot


def _make_person_frame(
    cx: float,
    cy: float,
    scale: float,
    torso_angle: float = 0.0,
    l_wrist_delta: tuple[float, float] = (0.0, 0.0),
    r_wrist_delta: tuple[float, float] = (0.0, 0.0),
    stride_phase: float = 0.0,
    stride_amp: float = 0.0,
    conf_base: float = 0.90,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    pts = BASE_COCO17.copy()
    # Apply arm movement (elbows follow wrists halfway)
    pts[9, 0] += l_wrist_delta[0]
    pts[9, 1] += l_wrist_delta[1]
    pts[7, 0] += 0.5 * l_wrist_delta[0]
    pts[7, 1] += 0.5 * l_wrist_delta[1]
    pts[10, 0] += r_wrist_delta[0]
    pts[10, 1] += r_wrist_delta[1]
    pts[8, 0] += 0.5 * r_wrist_delta[0]
    pts[8, 1] += 0.5 * r_wrist_delta[1]

    # Apply leg stride cycle for running/walking
    if stride_amp > 0.0:
        s1 = math.sin(stride_phase)
        c1 = math.cos(stride_phase)
        pts[13, 0] += 0.22 * stride_amp * s1
        pts[13, 1] -= 0.10 * stride_amp * max(0.0, c1)
        pts[15, 0] += 0.38 * stride_amp * s1
        pts[15, 1] -= 0.14 * stride_amp * max(0.0, c1)

        pts[14, 0] -= 0.22 * stride_amp * s1
        pts[14, 1] -= 0.10 * stride_amp * max(0.0, -c1)
        pts[16, 0] -= 0.38 * stride_amp * s1
        pts[16, 1] -= 0.14 * stride_amp * max(0.0, -c1)

    if abs(torso_angle) > 1e-4:
        pivot = np.array([0.0, 0.08], dtype=np.float32)  # hip pivot
        pts = _rotate_points(pts, torso_angle, pivot)

    xy = pts * scale + np.array([cx, cy], dtype=np.float32)
    scores = np.full((NUM_JOINTS, 1), conf_base, dtype=np.float32)
    if rng is not None:
        scores = np.clip(scores + rng.normal(0.0, 0.05, size=scores.shape).astype(np.float32), 0.25, 0.99)
    return np.concatenate([xy, scores], axis=-1)


def _augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply scale, translation, horizontal mirror, Gaussian jitter, and joint occlusion."""
    out = seq.copy()  # [2, T, 17, 3]
    present_mask = out[..., 2] > 0.05

    # Horizontal mirror (50%)
    if rng.random() < 0.5:
        out[..., 0] = np.where(present_mask, 1.0 - out[..., 0], 0.0)
        for l_idx, r_idx in COCO17_FLIP_PAIRS:
            tmp = out[:, :, l_idx, :].copy()
            out[:, :, l_idx, :] = out[:, :, r_idx, :]
            out[:, :, r_idx, :] = tmp

    # Global scale + translation jitter
    s = float(rng.uniform(0.85, 1.15))
    tx = float(rng.uniform(-0.08, 0.08))
    ty = float(rng.uniform(-0.06, 0.06))
    out[..., 0] = np.where(present_mask, (out[..., 0] - 0.5) * s + 0.5 + tx, 0.0)
    out[..., 1] = np.where(present_mask, (out[..., 1] - 0.5) * s + 0.5 + ty, 0.0)

    # Coordinate Gaussian noise
    noise = rng.normal(0.0, 0.008, size=out[..., :2].shape).astype(np.float32)
    out[..., :2] = np.where(present_mask[..., None], out[..., :2] + noise, 0.0)

    # Random joint occlusion (up to 15% of joints dropped)
    if rng.random() < 0.55:
        drop = rng.random(size=present_mask.shape) < float(rng.uniform(0.03, 0.15))
        out[drop] = 0.0

    out[..., :2] = np.clip(out[..., :2], -0.2, 1.2)
    out[..., 2] = np.clip(out[..., 2], 0.0, 1.0)
    return out


def generate_synthetic_sample(cls_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Generate one [2, 12, 17, 3] kinematic skeleton sequence for the given behavior class."""
    seq = np.zeros((MAX_PERSONS, WINDOW_LENGTH, NUM_JOINTS, IN_CHANNELS), dtype=np.float32)
    scale = float(rng.uniform(0.28, 0.44))
    cy_base = float(rng.uniform(0.45, 0.60))

    if cls_idx == 0:  # normal: 1 or 2 persons operating calmly at lab bench
        two_people = rng.random() < 0.40
        cx0 = float(rng.uniform(0.32, 0.68)) if not two_people else float(rng.uniform(0.24, 0.36))
        cx1 = float(rng.uniform(0.64, 0.78))
        lean0 = float(rng.uniform(-0.18, 0.18))
        lean1 = float(rng.uniform(-0.15, 0.15))
        drift0 = float(rng.uniform(-0.004, 0.004))
        drift1 = float(rng.uniform(-0.004, 0.004))
        for t in range(WINDOW_LENGTH):
            phase = t * 0.45 + float(rng.uniform(-0.1, 0.1))
            lw = (0.04 * math.sin(phase), -0.06 + 0.03 * math.cos(phase))
            rw = (-0.04 * math.cos(phase), -0.06 + 0.03 * math.sin(phase))
            seq[0, t] = _make_person_frame(
                cx0 + drift0 * t, cy_base + 0.005 * math.sin(phase), scale,
                torso_angle=lean0 + 0.04 * math.sin(phase * 0.5),
                l_wrist_delta=lw, r_wrist_delta=rw, rng=rng,
            )
            if two_people:
                seq[1, t] = _make_person_frame(
                    cx1 + drift1 * t, cy_base + 0.004 * math.cos(phase), scale * float(rng.uniform(0.92, 1.08)),
                    torso_angle=lean1 + 0.03 * math.cos(phase * 0.5),
                    l_wrist_delta=(0.03 * math.cos(phase), -0.05),
                    r_wrist_delta=(-0.03 * math.sin(phase), -0.05),
                    rng=rng,
                )

    elif cls_idx == 1:  # fight: 2 persons close together, rapid violent opposing arm strikes
        mid_x = float(rng.uniform(0.40, 0.60))
        gap = float(rng.uniform(0.11, 0.21))
        freq = float(rng.uniform(1.6, 2.5))
        for t in range(WINDOW_LENGTH):
            sway = 0.025 * math.sin(t * freq)
            punch_a = 0.42 * abs(math.sin(t * freq))
            punch_b = 0.42 * abs(math.cos(t * freq))
            # Person 0 strikes right (+x) toward Person 1
            seq[0, t] = _make_person_frame(
                mid_x - gap * 0.5 + sway, cy_base + 0.015 * math.sin(t * 1.4), scale,
                torso_angle=0.18 + 0.16 * math.sin(t * freq),
                l_wrist_delta=(0.25 + 0.25 * math.cos(t * freq), -0.22 + 0.12 * math.sin(t * freq)),
                r_wrist_delta=(0.20 + punch_a, -0.26 - 0.10 * math.sin(t * freq)),
                stride_phase=t * 0.8, stride_amp=0.35, rng=rng,
            )
            # Person 1 strikes left (-x) toward Person 0
            seq[1, t] = _make_person_frame(
                mid_x + gap * 0.5 - sway, cy_base + 0.015 * math.cos(t * 1.4), scale * float(rng.uniform(0.94, 1.06)),
                torso_angle=-0.18 - 0.16 * math.cos(t * freq),
                l_wrist_delta=(-0.20 - punch_b, -0.26 + 0.10 * math.cos(t * freq)),
                r_wrist_delta=(-0.25 - 0.25 * math.sin(t * freq), -0.22 - 0.12 * math.cos(t * freq)),
                stride_phase=t * 0.8 + 1.5, stride_amp=0.35, rng=rng,
            )

    elif cls_idx == 2:  # push: Person 0 rapidly approaches & shoves; Person 1 recoils sharply
        start_a = float(rng.uniform(0.22, 0.34))
        start_b = float(rng.uniform(0.50, 0.62))
        contact_t = int(rng.integers(4, 7))
        shove_dist = float(rng.uniform(0.16, 0.26))
        for t in range(WINDOW_LENGTH):
            if t <= contact_t:
                alpha = t / max(contact_t, 1)
                cx_a = start_a + (start_b - 0.13 - start_a) * alpha
                cx_b = start_b
                arm_ext = 0.10 + 0.42 * alpha
                recoil_angle = 0.0
                lean_a = 0.22 * alpha
            else:
                beta = (t - contact_t) / max(WINDOW_LENGTH - 1 - contact_t, 1)
                cx_a = start_b - 0.13 + 0.03 * beta
                cx_b = start_b + shove_dist * beta
                arm_ext = 0.52 * (1.0 - 0.25 * beta)
                recoil_angle = 0.36 * math.sin(beta * math.pi * 0.7)
                lean_a = 0.22 * (1.0 - 0.4 * beta)
            seq[0, t] = _make_person_frame(
                cx_a, cy_base, scale,
                torso_angle=lean_a,
                l_wrist_delta=(arm_ext, -0.20),
                r_wrist_delta=(arm_ext, -0.20),
                stride_phase=t * 0.6, stride_amp=0.3, rng=rng,
            )
            seq[1, t] = _make_person_frame(
                cx_b, cy_base + 0.02 * (1.0 if t > contact_t else 0.0), scale * float(rng.uniform(0.94, 1.06)),
                torso_angle=recoil_angle,
                l_wrist_delta=(-0.15 if t > contact_t else 0.0, -0.18 if t > contact_t else -0.04),
                r_wrist_delta=(0.15 if t > contact_t else 0.0, -0.18 if t > contact_t else -0.04),
                rng=rng,
            )

    elif cls_idx == 3:  # fall: torso tilts to ~70-95 deg & center of mass drops sharply downward
        cx = float(rng.uniform(0.32, 0.68))
        fall_dir = 1.0 if rng.random() < 0.5 else -1.0
        fall_start = int(rng.integers(2, 5))
        drop_amp = float(rng.uniform(0.18, 0.30))
        target_angle = fall_dir * float(rng.uniform(1.15, 1.58))  # ~66..90 degrees
        bystander = rng.random() < 0.25
        cx_b = float(rng.uniform(0.15, 0.28)) if cx > 0.5 else float(rng.uniform(0.72, 0.85))
        for t in range(WINDOW_LENGTH):
            if t < fall_start:
                prog = 0.0
            else:
                prog = min(1.0, (t - fall_start + 1) / float(rng.uniform(4.5, 6.5)))
                prog = prog * prog  # accelerating gravity drop
            angle = target_angle * prog
            cy = cy_base + drop_amp * prog
            cx_t = cx + fall_dir * 0.08 * prog
            seq[0, t] = _make_person_frame(
                cx_t, cy, scale,
                torso_angle=angle,
                l_wrist_delta=(-0.18 * prog, -0.18 * prog),
                r_wrist_delta=(0.18 * prog, -0.18 * prog),
                rng=rng,
            )
            if bystander:
                seq[1, t] = _make_person_frame(cx_b, cy_base, scale * 0.95, rng=rng)

    else:  # cls_idx == 4: run: rapid sustained horizontal translation + rhythmic running stride
        direction = 1.0 if rng.random() < 0.5 else -1.0
        speed = float(rng.uniform(0.042, 0.072))  # ~0.46..0.79 normalized width over 12 frames
        start_x = float(rng.uniform(0.08, 0.24)) if direction > 0 else float(rng.uniform(0.76, 0.92))
        freq = float(rng.uniform(1.2, 1.7))
        second_runner = rng.random() < 0.20
        for t in range(WINDOW_LENGTH):
            phase = t * freq
            bob = -0.022 * abs(math.sin(phase))
            arm_swing = 0.26 * math.sin(phase)
            seq[0, t] = _make_person_frame(
                start_x + direction * speed * t, cy_base + bob, scale,
                torso_angle=direction * 0.22,
                l_wrist_delta=(arm_swing, -0.14),
                r_wrist_delta=(-arm_swing, -0.14),
                stride_phase=phase, stride_amp=1.0, rng=rng,
            )
            if second_runner:
                seq[1, t] = _make_person_frame(
                    start_x - direction * 0.14 + direction * speed * t, cy_base + bob, scale * 0.92,
                    torso_angle=direction * 0.20,
                    l_wrist_delta=(-arm_swing, -0.12),
                    r_wrist_delta=(arm_swing, -0.12),
                    stride_phase=phase + 1.1, stride_amp=0.9, rng=rng,
                )

    return _augment_sequence(seq, rng)


def load_real_normal_windows(
    root: Path,
    max_windows: int = 300,
    max_files: int = 12,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mine real 'normal' COCO-17 12-frame windows from existing mediapipe_pose_full33.csv files."""
    if max_windows <= 0:
        return np.zeros((0, MAX_PERSONS, WINDOW_LENGTH, NUM_JOINTS, IN_CHANNELS), dtype=np.float32)

    csv_paths = sorted((root / "datasets").glob("**/mediapipe_pose_full33.csv"))
    if not csv_paths:
        return np.zeros((0, MAX_PERSONS, WINDOW_LENGTH, NUM_JOINTS, IN_CHANNELS), dtype=np.float32)

    if rng is not None and len(csv_paths) > max_files:
        chosen = rng.choice(len(csv_paths), size=max_files, replace=False)
        csv_paths = [csv_paths[i] for i in sorted(chosen.tolist())]
    else:
        csv_paths = csv_paths[:max_files]

    mp_set = set(MP33_TO_COCO17)
    mp_to_coco = {mp_idx: coco_idx for coco_idx, mp_idx in enumerate(MP33_TO_COCO17)}
    windows: list[np.ndarray] = []
    per_file_cap = max(10, max_windows // max(len(csv_paths), 1))

    for csv_path in csv_paths:
        frames: dict[int, np.ndarray] = {}
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    lm_id = int(row["landmark_id"])
                    if lm_id not in mp_set:
                        continue
                    f_idx = int(row["frame_index"])
                    if f_idx > 1200:
                        break
                    arr = frames.get(f_idx)
                    if arr is None:
                        arr = np.zeros((NUM_JOINTS, IN_CHANNELS), dtype=np.float32)
                        frames[f_idx] = arr
                    vis = float(row.get("visibility", 0.0))
                    if vis > 0.15:
                        coco_idx = mp_to_coco[lm_id]
                        arr[coco_idx, 0] = float(row["x_norm"])
                        arr[coco_idx, 1] = float(row["y_norm"])
                        arr[coco_idx, 2] = vis
        except Exception:
            continue

        valid_indices = [k for k in sorted(frames) if float(frames[k][:, 2].mean()) >= 0.35]
        if len(valid_indices) < WINDOW_LENGTH:
            continue
        stride = max(1, (len(valid_indices) - WINDOW_LENGTH) // per_file_cap)
        added = 0
        for start in range(0, len(valid_indices) - WINDOW_LENGTH + 1, stride):
            seq = np.zeros((MAX_PERSONS, WINDOW_LENGTH, NUM_JOINTS, IN_CHANNELS), dtype=np.float32)
            for t in range(WINDOW_LENGTH):
                seq[0, t] = frames[valid_indices[start + t]]
            windows.append(seq)
            added += 1
            if added >= per_file_cap or len(windows) >= max_windows:
                break
        if len(windows) >= max_windows:
            break

    if not windows:
        return np.zeros((0, MAX_PERSONS, WINDOW_LENGTH, NUM_JOINTS, IN_CHANNELS), dtype=np.float32)
    return np.stack(windows, axis=0)


def build_dataset(
    samples_per_class: int,
    seed: int,
    real_normal_max: int,
    dataset_npz: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build train/val splits of [N, 2, 12, 17, 3] and labels [N]."""
    rng = np.random.default_rng(seed)

    if dataset_npz is not None:
        with np.load(dataset_npz, allow_pickle=False) as data:
            x_all = data["X"].astype(np.float32)
            y_all = data["y"].astype(np.int64)
            if "split" in data:
                split = data["split"]
                tr_mask = split == "train"
                va_mask = ~tr_mask
                return x_all[tr_mask], y_all[tr_mask], x_all[va_mask], y_all[va_mask], 0
        perm = rng.permutation(len(y_all))
        n_val = max(1, int(round(0.2 * len(y_all))))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
        return x_all[tr_idx], y_all[tr_idx], x_all[va_idx], y_all[va_idx], 0

    xs: list[np.ndarray] = []
    ys: list[int] = []
    for cls_idx in range(len(CLASS_NAMES)):
        for _ in range(samples_per_class):
            xs.append(generate_synthetic_sample(cls_idx, rng))
            ys.append(cls_idx)

    real_normals = load_real_normal_windows(ROOT, max_windows=real_normal_max, rng=rng)
    for win in real_normals:
        xs.append(win)
        ys.append(0)

    x_all = np.stack(xs, axis=0).astype(np.float32)
    y_all = np.asarray(ys, dtype=np.int64)

    # Stratified 80/20 split
    tr_indices: list[int] = []
    va_indices: list[int] = []
    for cls_idx in range(len(CLASS_NAMES)):
        idx = np.flatnonzero(y_all == cls_idx)
        rng.shuffle(idx)
        n_val = max(1, int(round(0.2 * len(idx))))
        va_indices.extend(idx[:n_val].tolist())
        tr_indices.extend(idx[n_val:].tolist())

    rng.shuffle(tr_indices)
    rng.shuffle(va_indices)
    return (
        x_all[tr_indices],
        y_all[tr_indices],
        x_all[va_indices],
        y_all[va_indices],
        len(real_normals),
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = float((y_true == y_pred).mean())
    per_class: dict[str, dict[str, float | int]] = {}
    recalls: list[float] = []
    f1s: list[float] = []
    for idx, name in enumerate(CLASS_NAMES):
        tp = int(((y_true == idx) & (y_pred == idx)).sum())
        fp = int(((y_true != idx) & (y_pred == idx)).sum())
        fn = int(((y_true == idx) & (y_pred != idx)).sum())
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        per_class[name] = {
            "support": int(tp + fn),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        recalls.append(rec)
        f1s.append(f1)
    return {
        "accuracy": round(acc, 4),
        "macroRecall": round(float(np.mean(recalls)), 4),
        "macroF1": round(float(np.mean(f1s)), 4),
        "perClass": per_class,
    }


def export_and_verify_onnx(
    model: STGCNPPBehaviorNet,
    onnx_path: Path,
    sample_batch: np.ndarray,
) -> dict[str, float | str | list[int]]:
    model_cpu = model.cpu().eval()
    dummy = torch.from_numpy(sample_batch[:1].astype(np.float32))
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["skeleton"],
        output_names=["logits"],
        dynamic_axes={"skeleton": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    ops = sorted({node.op_type for node in onnx_model.graph.node})
    if "Einsum" in ops:
        raise RuntimeError("Exported ONNX graph unexpectedly contains Einsum operator")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # Numerical parity check on batch
    test_np = sample_batch[: min(16, len(sample_batch))].astype(np.float32)
    with torch.inference_mode():
        pt_out = model_cpu(torch.from_numpy(test_np)).numpy()
    ort_out = sess.run(None, {input_name: test_np})[0]
    max_abs_err = float(np.max(np.abs(pt_out - ort_out)))

    # Single-window CPU latency benchmark
    single = test_np[:1]
    for _ in range(10):
        sess.run(None, {input_name: single})
    runs = 100
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {input_name: single})
    latency_ms = (time.perf_counter() - t0) * 1000.0 / runs

    sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    return {
        "sha256": sha256,
        "opset": 17,
        "maxAbsErrorPtVsOrt": round(max_abs_err, 8),
        "cpuSingleWindowLatencyMs": round(latency_ms, 3),
        "onnxFileSizeBytes": onnx_path.stat().st_size,
        "inputShape": [1, MAX_PERSONS, WINDOW_LENGTH, NUM_JOINTS, IN_CHANNELS],
        "outputShape": [1, len(CLASS_NAMES)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-class", type=int, default=500)
    parser.add_argument("--real-normal-max", type=int, default=250)
    parser.add_argument("--dataset", type=Path, default=None, help="Optional external .npz dataset with X, y")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, y_tr, x_va, y_va, n_real = build_dataset(
        samples_per_class=args.samples_per_class,
        seed=args.seed,
        real_normal_max=args.real_normal_max,
        dataset_npz=args.dataset,
    )
    print(
        f"[ST-GCN++] device={device} train={len(y_tr)} val={len(y_va)} "
        f"(real_normal_windows={n_real})",
        flush=True,
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_x_t = torch.from_numpy(x_va).to(device)

    model = STGCNPPBehaviorNet(num_classes=len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_state = None
    best_macro_recall = -1.0
    best_metrics: dict = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            val_preds = model(val_x_t).argmax(dim=1).cpu().numpy()
        metrics = evaluate_predictions(y_va, val_preds)
        if metrics["macroRecall"] >= best_macro_recall:
            best_macro_recall = metrics["macroRecall"]
            best_metrics = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 5, 10, 15, 20, args.epochs):
            print(
                f"  epoch {epoch:02d}/{args.epochs} loss={total_loss / len(y_tr):.4f} "
                f"val_acc={metrics['accuracy']:.4f} macro_recall={metrics['macroRecall']:.4f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    onnx_path = args.out_dir / "stgcnpp-behavior.onnx"
    json_path = args.out_dir / "stgcnpp-behavior.json"
    verify_info = export_and_verify_onnx(model, onnx_path, x_va)

    if verify_info["maxAbsErrorPtVsOrt"] >= 1e-4:
        raise RuntimeError(f"ONNX parity error too high: {verify_info['maxAbsErrorPtVsOrt']}")
    if verify_info["cpuSingleWindowLatencyMs"] >= 15.0:
        raise RuntimeError(f"ONNX CPU latency >= 15ms: {verify_info['cpuSingleWindowLatencyMs']}ms")
    if best_metrics["macroRecall"] < 0.90:
        raise RuntimeError(f"Validation macroRecall < 0.90: {best_metrics['macroRecall']}")

    elapsed_s = round(time.perf_counter() - t_start, 2)
    meta = {
        "schemaVersion": 1,
        "modelType": "stgcnpp-skeleton-behavior-onnx",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "onnxFile": onnx_path.name,
        "sha256": verify_info["sha256"],
        "windowLength": WINDOW_LENGTH,
        "maxPersons": MAX_PERSONS,
        "numJoints": NUM_JOINTS,
        "inChannels": IN_CHANNELS,
        "inputName": "skeleton",
        "outputName": "logits",
        "inputShape": verify_info["inputShape"],
        "outputShape": verify_info["outputShape"],
        "mp33ToCoco17": list(MP33_TO_COCO17),
        "classes": BEHAVIOR_CLASSES,
        "training": {
            "device": str(device),
            "epochs": args.epochs,
            "trainSamples": int(len(y_tr)),
            "valSamples": int(len(y_va)),
            "realNormalWindows": int(n_real),
            "elapsedSeconds": elapsed_s,
            "seed": args.seed,
        },
        "metrics": best_metrics,
        "verification": verify_info,
    }
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[ST-GCN++] DONE in {elapsed_s}s | macroRecall={best_metrics['macroRecall']:.4f} "
        f"| acc={best_metrics['accuracy']:.4f} | maxErr={verify_info['maxAbsErrorPtVsOrt']:.2e} "
        f"| cpuLatency={verify_info['cpuSingleWindowLatencyMs']:.2f}ms | onnx={onnx_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
