"""V-JEPA 2 clip features for the audited frames, from local safetensors weights.

Each clip is the 16 frames (3.2 s at 5 FPS) ending at a frame, taken every CLIP_STEP frames, so
only the past is used. One npz per video holds ends [clips] and features [clips, 2048]: the
mean encoder token joined with the SSv2 attention pooler output.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import VJEPA2ForVideoClassification

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/vjepa2-vitl-ssv2"
CLIP_FRAMES = 16
CLIP_STEP = 3
SIZE = 256
BATCH = 4
MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], np.float32)[:, None, None]


def clip_ends(frame_count: int, step: int = CLIP_STEP) -> np.ndarray:
    """Clip end frames, always including the last frame."""
    ends = np.arange(0, frame_count, step)
    return ends if not len(ends) or ends[-1] == frame_count - 1 else np.append(ends, frame_count - 1)


def clip_indices(end: int, length: int = CLIP_FRAMES) -> np.ndarray:
    """Frames of a clip ending at end; before the video start the first frame repeats."""
    return np.maximum(0, np.arange(end - length + 1, end + 1))


def load_frame(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable frame {path}")
    height, width = image.shape[:2]
    scale = SIZE / min(height, width)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    top, left = (resized.shape[0] - SIZE) // 2, (resized.shape[1] - SIZE) // 2
    return resized[top:top + SIZE, left:left + SIZE, ::-1].copy()


def encode_batch(model, frames: np.ndarray, batch_ends: list[int], device) -> np.ndarray:
    clips = np.stack([frames[clip_indices(end)] for end in batch_ends]).transpose(0, 1, 4, 2, 3).astype(np.float32) / 255
    tensor = torch.from_numpy((clips - MEAN) / STD).to(device)
    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
        tokens = model.vjepa2(pixel_values_videos=tensor, skip_predictor=True).last_hidden_state
        pooled = model.pooler(tokens)
    return torch.cat([tokens.mean(1), pooled], dim=1).float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VJEPA2ForVideoClassification.from_pretrained(WEIGHTS, local_files_only=True).eval().to(device)
    with args.list.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        output = args.output / f"{row['video_id']}.npz"
        if output.exists():
            continue
        paths = sorted(Path(row["frames_dir"]).glob("frame_*.jpg"))
        with ThreadPoolExecutor(6) as pool:
            frames = np.stack(list(pool.map(load_frame, paths)))
        ends = clip_ends(len(paths))
        chunks = [encode_batch(model, frames, ends[start:start + BATCH].tolist(), device) for start in range(0, len(ends), BATCH)]
        temporary = output.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, ends=ends, features=np.concatenate(chunks).astype(np.float32))
        temporary.replace(output)
        print(row["video_id"], len(paths), len(ends), flush=True)


if __name__ == "__main__":
    main()
