"""Frozen ViT features of a crop around the hands, aligned with the cached RGB features.

Runs in .venv-vla. --write-list records every audited video's frame folder for the box step;
without it, boxes become [frames, 768] features plus a presence flag in one npz per video.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"
MAX_FILL_FRAMES = 10  # A box stays valid for 2 seconds at 5 FPS.
CROP_MARGIN = 1.8
MINIMUM_CROP_SHARE = 0.3
BATCH = 64
VIEW_FEATURES = 768


def write_list(path: Path) -> None:
    import train_universal_semantic_model as semantic
    from action_benchmark_manifest import load_benchmark_manifest
    from improve_pendulum_action_model import BENCHMARK

    manifest = load_benchmark_manifest(Path(BENCHMARK), ROOT, allow_hash_mismatch=False)
    tests = {item.to_dataset_spec().dataset_id: item.to_dataset_spec().frames_dir
             for item in manifest.datasets_for("model1", "independent-test")}
    with SPLIT.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    resolved = [{"video_id": row["video_id"], "frames_dir": row["frames_dir"] or str(tests[row["video_id"]]),
                 "feature_frames": row["feature_frames"]} for row in rows]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(resolved[0]))
        writer.writeheader()
        writer.writerows(resolved)
    print("listed", len(resolved), semantic.NAME, flush=True)


def fill_boxes(boxes: np.ndarray, limit: int = MAX_FILL_FRAMES) -> np.ndarray:
    """Copy each frame's nearest detected box within limit frames; others stay NaN."""
    found = np.flatnonzero(np.isfinite(boxes[:, 0]))
    filled = np.full_like(boxes, np.nan)
    if not len(found):
        return filled
    positions = np.searchsorted(found, np.arange(len(boxes)))
    before, after = found[np.maximum(positions - 1, 0)], found[np.minimum(positions, len(found) - 1)]
    frames = np.arange(len(boxes))
    nearest = np.where(np.abs(frames - before) <= np.abs(after - frames), before, after)
    keep = np.abs(nearest - frames) <= limit
    filled[keep] = boxes[nearest[keep]]
    return filled


def crop_square(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Square region around a normalized box, kept inside the frame, as a 224 model input."""
    height, width = image.shape[:2]
    short = min(width, height)
    size = max((box[2] - box[0]) * width, (box[3] - box[1]) * height) * CROP_MARGIN
    side = int(np.clip(size, MINIMUM_CROP_SHARE * short, short))
    left = int(np.clip((box[0] + box[2]) / 2 * width - side / 2, 0, width - side))
    top = int(np.clip((box[1] + box[3]) / 2 * height - side / 2, 0, height - side))
    crop = cv2.resize(image[top:top + side, left:left + side], (224, 224), interpolation=cv2.INTER_AREA)
    return ((crop[:, :, ::-1].astype(np.float32) / 255 - 0.5) / 0.5).transpose(2, 0, 1)


def encode_video(paths: list[Path], boxes: np.ndarray, backbone, device) -> np.ndarray:
    features = np.zeros((len(paths), VIEW_FEATURES), np.float32)
    present = np.flatnonzero(np.isfinite(boxes[:, 0]))

    def load(index: int) -> np.ndarray:
        image = cv2.imread(str(paths[index]))
        if image is None:
            raise ValueError(f"Unreadable frame {paths[index]}")
        return crop_square(image, boxes[index])

    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(present), BATCH):
            chosen = present[start:start + BATCH]
            batch = torch.from_numpy(np.stack(list(pool.map(load, chosen)))).to(device)
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                features[chosen] = backbone(batch).float().cpu().numpy()
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--boxes", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write-list", action="store_true")
    args = parser.parse_args()
    if args.write_list:
        write_list(args.list)
        return
    from lab_operation_image_probe import load_backbone
    from predict_universal_video import BACKBONE

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(BACKBONE, device)
    with args.list.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        output = args.output / f"{row['video_id']}.npz"
        if output.exists():
            continue
        paths = sorted(Path(row["frames_dir"]).glob("frame_*.jpg"))
        boxes = fill_boxes(np.load(args.boxes / f"{row['video_id']}.npy"))
        features = encode_video(paths, boxes, backbone, device)
        np.savez_compressed(output, features=features, present=np.isfinite(boxes[:, 0]))
        print(row["video_id"], len(paths), "present", round(float(np.isfinite(boxes[:, 0]).mean()), 3), flush=True)


if __name__ == "__main__":
    main()
