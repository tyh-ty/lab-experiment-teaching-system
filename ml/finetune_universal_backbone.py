"""Fine-tune the last ViT blocks for the shared actions, with an adoption gate.

Adoption is decided only on training sources held out here. The test videos are
scored once, by train_universal_semantic_model.main, and only if the gate passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import train_universal_semantic_model as semantic
from lab_operation_image_probe import load_backbone
from real_lab_training import image_views
from train_universal_action_model import balanced_weights, fit

UNFROZEN_BLOCKS = 2
STEPS = 1500
BATCH_FRAMES = 20
LEARNING_RATE = 2e-5
VALIDATION_EVERY = 6  # Every sixth source becomes gate validation.
MIN_MACRO_RECALL_GAIN = 0.01
OUTPUT = ROOT / "output/universal-finetune-20261101"
SEED = 20261101


def split_sources(videos: list[dict]) -> tuple[list[dict], list[dict]]:
    sources = sorted({video["source"] for video in videos})
    held = set(sources[::VALIDATION_EVERY])
    return [v for v in videos if v["source"] not in held], [v for v in videos if v["source"] in held]


def forward_last_blocks(model, images: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        x = model.patch_embed.proj(images).flatten(2).transpose(1, 2)
        x = torch.cat([model.cls_token.expand(len(x), -1, -1), x], dim=1) + model.pos_embed
        for block in model.blocks[:-UNFROZEN_BLOCKS]:
            x = block(x)
    for block in model.blocks[-UNFROZEN_BLOCKS:]:
        x = block(x)
    x = model.norm(x)
    return torch.cat([x[:, 0], x[:, 1:].mean(dim=1)], dim=1)


def frame_views(video: dict, position: int, rng: np.random.Generator) -> np.ndarray:
    paths = video["paths"]
    index = min(int(video["times"][position] * 5), len(paths) - 1)
    frame = cv2.imread(str(paths[index]))
    if frame is None:
        raise ValueError(f"Unreadable frame {paths[index]}")
    frame = np.clip(frame * rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
    return image_views(frame)


def finetune(videos: list[dict], target: Path, device, seed: int) -> None:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = load_backbone(semantic.BACKBONE, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = [*model.blocks[-UNFROZEN_BLOCKS:].parameters(), *model.norm.parameters()]
    for parameter in trainable:
        parameter.requires_grad_(True)
    head = nn.Sequential(nn.Dropout(0.5), nn.Linear(1536, len(semantic.ACTIONS))).to(device)
    optimizer = torch.optim.AdamW([{"params": trainable, "lr": LEARNING_RATE}, {"params": head.parameters(), "lr": 1e-3}],
                                  weight_decay=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    for video in videos:
        video["paths"] = sorted(Path(video["frames"]).glob("frame_*.jpg"))
    owners = np.concatenate([np.full(len(v["labels"]), i) for i, v in enumerate(videos)])
    positions = np.concatenate([np.arange(len(v["labels"])) for v in videos])
    labels = np.concatenate([v["labels"] for v in videos])
    sources = np.concatenate([np.full(len(v["labels"]), v["source"]) for v in videos])
    weights = balanced_weights(labels, sources)
    head.train()
    for step in range(STEPS):
        picks = rng.choice(len(labels), BATCH_FRAMES, p=weights)
        pixels = np.concatenate([frame_views(videos[owners[i]], positions[i], rng) for i in picks])
        target_labels = torch.from_numpy(labels[picks]).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            encoded = forward_last_blocks(model, torch.from_numpy(pixels).to(device)).reshape(BATCH_FRAMES, 1536)
            loss = nn.functional.cross_entropy(head(encoded), target_labels, label_smoothing=0.1)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % 100 == 0:
            print("step", step, round(float(loss), 4), flush=True)
    save_file({key: value.cpu().contiguous() for key, value in model.state_dict().items()}, str(target))


def collect(backbone_path: Path, cache: Path, device) -> list[dict]:
    """Training videos only are returned; test windows are never scored here."""
    cache.mkdir(parents=True, exist_ok=True)
    semantic.CACHE = cache
    backbone = load_backbone(backbone_path, device)
    train, _ = semantic.annotated_videos(backbone, device)
    pendulum_train, _ = semantic.pendulum_videos(backbone, device)
    del backbone
    torch.cuda.empty_cache()
    return train + pendulum_train


def gate_score(train: list[dict], valid: list[dict], device) -> dict:
    x = np.concatenate([semantic.window_inputs(v, semantic.ARM) for v in train])
    y = np.concatenate([v["labels"] for v in train])
    sources = np.concatenate([np.full(len(v["labels"]), v["source"]) for v in train])
    groups = {semantic.NAME: {"x": x, "y": y, "sources": sources}}
    members = [fit(groups, {semantic.NAME: len(semantic.ACTIONS)}, device, SEED + seed) for seed in range(3)]
    truth = np.concatenate([v["labels"] for v in valid])
    probabilities = np.concatenate([semantic.predict(members, v, device) for v in valid])
    return semantic.score(truth, probabilities)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen_cache = ROOT / "output/pendulum-improve-20261031/rgb-features"

    videos = collect(semantic.BACKBONE, frozen_cache, device)
    train, valid = split_sources(videos)
    print("gate train", len(train), "valid", len(valid), flush=True)
    frozen = gate_score(train, valid, device)
    gate_path = OUTPUT / "gate-backbone.safetensors"
    if not gate_path.is_file():
        finetune(train, gate_path, device, SEED)
    tuned_videos = collect(gate_path, OUTPUT / "gate-features", device)
    tuned_train, tuned_valid = split_sources(tuned_videos)
    tuned = gate_score(tuned_train, tuned_valid, device)
    adopted = tuned["macro_recall"] >= frozen["macro_recall"] + MIN_MACRO_RECALL_GAIN and tuned["accuracy"] >= frozen["accuracy"]
    result = {"frozen": frozen, "finetuned": tuned, "adopted": bool(adopted), "rule": {
        "min_macro_recall_gain": MIN_MACRO_RECALL_GAIN, "accuracy_must_not_drop": True},
        "validation_videos": [v["id"] for v in valid]}
    (OUTPUT / "gate.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)
    if not adopted:
        print("gate rejected; test videos not scored", flush=True)
        return

    final_path = OUTPUT / "final-backbone.safetensors"
    finetune(collect(semantic.BACKBONE, frozen_cache, device), final_path, device, SEED)
    semantic.BACKBONE = final_path
    semantic.CACHE = OUTPUT / "final-features"
    semantic.CACHE.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--output", str(OUTPUT / "final")]
    semantic.main()


if __name__ == "__main__":
    main()
