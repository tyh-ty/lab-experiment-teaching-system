"""DINOv2 features for the audited frames: the two RGB views plus the hand crop.

Runs in .venv-vla from local weights only. One npz per video holds global [frames, 1536]
(CLS tokens of the pad and center views), hand [frames, 768] and present [frames].
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from extract_hand_features import crop_square, fill_boxes
from real_lab_training import image_views

WEIGHTS = ROOT / "weights/dinov2-base"
BATCH_FRAMES = 32
VIEW_FEATURES = 768
MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)[None, :, None, None]
STD = np.asarray([0.229, 0.224, 0.225], np.float32)[None, :, None, None]


def to_imagenet(views: np.ndarray) -> np.ndarray:
    """The project's views are scaled to [-1, 1]; DINOv2 expects ImageNet normalization."""
    return ((views * 0.5 + 0.5) - MEAN) / STD


def encode(model: Dinov2Model, views: np.ndarray, device) -> np.ndarray:
    tensor = torch.from_numpy(to_imagenet(views)).to(device)
    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
        return model(pixel_values=tensor).last_hidden_state[:, 0].float().cpu().numpy()


def encode_video(paths: list[Path], boxes: np.ndarray, model: Dinov2Model, device) -> tuple[np.ndarray, np.ndarray]:
    global_features = np.zeros((len(paths), 2 * VIEW_FEATURES), np.float32)
    hand_features = np.zeros((len(paths), VIEW_FEATURES), np.float32)

    def load(index: int) -> tuple[np.ndarray, np.ndarray | None]:
        image = cv2.imread(str(paths[index]))
        if image is None:
            raise ValueError(f"Unreadable frame {paths[index]}")
        crop = crop_square(image, boxes[index]) if np.isfinite(boxes[index, 0]) else None
        return image_views(image), crop

    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(paths), BATCH_FRAMES):
            indices = list(range(start, min(start + BATCH_FRAMES, len(paths))))
            loaded = list(pool.map(load, indices))
            encoded = encode(model, np.concatenate([views for views, _ in loaded]), device)
            global_features[indices] = encoded.reshape(len(indices), 2 * VIEW_FEATURES)
            crops = [(i, crop) for i, (_, crop) in zip(indices, loaded, strict=True) if crop is not None]
            if crops:
                hand_features[[i for i, _ in crops]] = encode(model, np.stack([c for _, c in crops]), device)
    return global_features, hand_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lora-adapter", type=Path, default=None, help="Optional offline LoRA adapter directory or .safetensors")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Dinov2Model.from_pretrained(WEIGHTS, local_files_only=True).eval().to(device)
    if args.lora_adapter is not None:
        from train_dinov2_lora import load_dinov2_lora

        load_dinov2_lora(model, args.lora_adapter)
        model.eval().to(device)
    with args.list.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        output = args.output / f"{row['video_id']}.npz"
        if output.exists():
            continue
        paths = sorted(Path(row["frames_dir"]).glob("frame_*.jpg"))
        boxes = fill_boxes(np.load(args.boxes / f"{row['video_id']}.npy"))
        global_features, hand_features = encode_video(paths, boxes, model, device)
        temporary = output.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **{"global": global_features, "hand": hand_features, "present": np.isfinite(boxes[:, 0])})
        temporary.replace(output)
        print(row["video_id"], len(paths), flush=True)


if __name__ == "__main__":
    main()
