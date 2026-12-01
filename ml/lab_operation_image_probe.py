"""Frozen ImageNet ViT-S/16 features + small head for basic lab operations.

Hand-held, gloved close-ups hide the body skeleton, so this probe classifies
each moment from what is visible in the frame instead. Training uses only the
training videos; the held-out video is scored once after the head is chosen.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn

LABELS = [
    "称量", "加液溶解搅拌", "加热", "抽滤", "pH试纸检测", "晶体转移收集",
    "滴管取样滴加", "镊子解剖针操作", "显微镜调焦观察", "查看屏幕成像",
]
FRAMES_FPS = 5
MEAN = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
STD = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, dim * 3)
        self.attn.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(dim, dim * 4)
        self.mlp.fc2 = nn.Linear(dim * 4, dim)
        self.heads = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.attn.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attended = nn.functional.scaled_dot_product_attention(q, k, v)
        x = x + self.attn.proj(attended.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp.fc2(nn.functional.gelu(self.mlp.fc1(self.norm2(x))))


class VitSmall(nn.Module):
    """timm vit_small_patch16_224 layout, so its checkpoint loads strictly."""

    def __init__(self) -> None:
        super().__init__()
        dim = 384
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, dim))
        self.blocks = nn.ModuleList(Block(dim, 6) for _ in range(12))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed.proj(images).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return torch.cat([x[:, 0], x[:, 1:].mean(dim=1)], dim=1)


def load_backbone(weights: Path, device: torch.device) -> VitSmall:
    state = {k: v for k, v in load_file(str(weights)).items() if not k.startswith("head.")}
    model = VitSmall()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def frame_tensor(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((224, 224), Image.BICUBIC)
    return torch.from_numpy(np.asarray(image, np.float32) / 255).permute(2, 0, 1)


@torch.no_grad()
def video_features(frames_dir: Path, backbone: VitSmall, device: torch.device, cache: Path) -> np.ndarray:
    if cache.is_file():
        return np.load(cache)
    paths = sorted(frames_dir.glob("frame_*.jpg"))
    chunks = []
    for start in range(0, len(paths), 64):
        batch = torch.stack([frame_tensor(p) for p in paths[start : start + 64]])
        batch = ((batch - MEAN) / STD).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            chunks.append(backbone(batch).float().cpu().numpy())
    features = np.concatenate(chunks).astype(np.float32)
    np.save(cache, features)
    return features


def labelled_indices(segments_csv: Path, frame_count: int) -> list[tuple[int, int]]:
    rows = []
    with segments_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            start = round(float(row["start_s"]) * FRAMES_FPS)
            end = min(frame_count, round(float(row["end_s"]) * FRAMES_FPS))
            rows.extend((index, int(row["slot_index"])) for index in range(start, end))
    return rows


def temporal_context(features: np.ndarray, radius: int) -> np.ndarray:
    """Mean of the past `radius` frames concatenated to the current frame (causal)."""
    cumulative = np.cumsum(np.vstack([np.zeros((1, features.shape[1]), np.float32), features]), axis=0)
    starts = np.maximum(0, np.arange(len(features)) - radius)
    past_mean = (cumulative[np.arange(len(features)) + 1] - cumulative[starts]) / (
        np.arange(len(features)) + 1 - starts
    )[:, None]
    return np.hstack([features, past_mean]).astype(np.float32)


def metrics(truth: np.ndarray, predicted: np.ndarray) -> dict:
    confusion = np.zeros((len(LABELS), len(LABELS)), int)
    for t, p in zip(truth, predicted):
        confusion[t, p] += 1
    per_class = {}
    for index, label in enumerate(LABELS):
        support = int(confusion[index].sum())
        per_class[label] = {
            "support": support,
            "recall": round(float(confusion[index, index] / support), 4) if support else None,
            "precision": round(float(confusion[index, index] / max(1, confusion[:, index].sum())), 4),
        }
    supported = [v["recall"] for v in per_class.values() if v["recall"] is not None]
    return {
        "samples": int(len(truth)),
        "accuracy": round(float((truth == predicted).mean()), 4),
        "macro_recall_supported_classes": round(float(np.mean(supported)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def train_head(x: np.ndarray, y: np.ndarray, epochs: int, seed: int) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
    inputs = torch.from_numpy((x - mean) / std)
    targets = torch.from_numpy(y).long()
    counts = np.bincount(y, minlength=len(LABELS)).astype(np.float32)
    weights = torch.from_numpy(np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(LABELS), 0))
    head = nn.Sequential(nn.Dropout(0.3), nn.Linear(x.shape[1], 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, len(LABELS)))
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.05)
    loss_fn = nn.CrossEntropyLoss(weight=weights.float(), label_smoothing=0.1)
    for _ in range(epochs):
        head.train()
        for batch in torch.randperm(len(inputs)).split(256):
            optimizer.zero_grad()
            loss_fn(head(inputs[batch]), targets[batch]).backward()
            optimizer.step()
    return head.eval(), mean, std


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--train", nargs="+", default=["alum/alum-01", "alum/alum-02", "alum/alum-04"])
    parser.add_argument("--test", nargs="+", default=["alum/alum-03"])
    parser.add_argument("--radius", type=int, default=10, help="Causal context in 5 FPS frames.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--output", type=Path, default=root / "output/action-model/lab-operation-image-probe")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(args.weights, device)
    args.output.mkdir(parents=True, exist_ok=True)

    def collect(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for name in names:
            directory = root / "datasets" / name
            raw = video_features(directory / "frames_5fps", backbone, device, directory / "vit_small_features_5fps.npy")
            features = temporal_context(raw, args.radius)
            pairs = labelled_indices(directory / "action_segments.csv", len(features))
            xs.append(features[[i for i, _ in pairs]])
            ys.append(np.array([label for _, label in pairs]))
        return np.vstack(xs), np.concatenate(ys)

    train_x, train_y = collect(args.train)
    test_x, test_y = collect(args.test)
    head, mean, std = train_head(train_x, train_y, args.epochs, args.seed)
    with torch.no_grad():
        train_pred = head(torch.from_numpy((train_x - mean) / std)).argmax(1).numpy()
        test_pred = head(torch.from_numpy((test_x - mean) / std)).argmax(1).numpy()
    report = {
        "status": "demo-candidate-only",
        "backbone": "timm/vit_small_patch16_224.augreg_in21k_ft_in1k (frozen)",
        "train_videos": args.train,
        "test_videos": args.test,
        "radius_frames": args.radius,
        "train": metrics(train_y, train_pred),
        "test": metrics(test_y, test_pred),
        "limitation": "Each experiment is one group and one session; held-out videos are not independent classrooms.",
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"head": head.state_dict(), "mean": mean, "std": std, "labels": LABELS, "radius": args.radius},
               args.output / "head.pt")
    print(json.dumps({k: report[k]["accuracy"] for k in ("train", "test")} | {
        "test_macro_recall": report["test"]["macro_recall_supported_classes"],
        "test_recall": {k: v["recall"] for k, v in report["test"]["per_class"].items()},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
