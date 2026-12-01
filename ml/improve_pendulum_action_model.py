"""Frozen RGB + skeleton head for the six pendulum actions, measured on frozen test videos.

Hyperparameters are chosen only by leave-source-out cross validation on training
sources. The frozen independent videos are scored once, on exactly the windows
used by evaluate_action_independent_datasets.py, so the numbers are comparable.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from action_benchmark_manifest import load_benchmark_manifest
from evaluate_action_independent_datasets import labelled_windows, make_dataset_spec
from lab_operation_image_probe import load_backbone
from real_lab_training import image_views
from train_pendulum_action_model import LABELS, TARGET_FPS, DatasetSpec, load_dataset_features

BENCHMARK = "ml/benchmarks/simple-pendulum-v1.json"
TRAINING = ROOT / "ml/benchmarks/simple-pendulum-model1-training-v4-round11.json"
BACKBONE = ROOT / "output/real-lab-training-20261026/run-v1/backbone.safetensors"
DETECTOR = ROOT / "projects/public/models/lab-yolo/detector-legacy.onnx"
DETECTOR_CONFIG = ROOT / "projects/public/models/lab-yolo/detector-legacy-config.json"
OPERATION_FRAMES = {"BV1Zo4y1d7qV": "operation_frames_5fps"}
RGB_FPS = 5
CONTEXT_FRAMES = 6
CONTEXT_STEP = 3  # 0.6 s between RGB samples, so each window sees the last 3 s.
SEQUENCE_LENGTH = 12
TRAIN_STRIDE = 5  # 0.5 s between training windows.
SEED = 20261031
ARMS = {
    "skeleton": {"rgb": False, "skeleton": True, "center": False},
    "rgb": {"rgb": True, "skeleton": False, "center": False},
    "rgb_centered": {"rgb": True, "skeleton": False, "center": True},
    "rgb_skeleton": {"rgb": True, "skeleton": True, "center": False},
    "rgb_centered_skeleton": {"rgb": True, "skeleton": True, "center": True},
}
GRID = (
    {"hidden": 256, "dropout": 0.5, "weight_decay": 0.01},
    {"hidden": 256, "dropout": 0.7, "weight_decay": 0.1},
    {"hidden": 0, "dropout": 0.3, "weight_decay": 0.1},
)
EPOCHS = 30


def source_of(identifier: str) -> str:
    return identifier.split("-")[0]


def training_specs(test_sources: set[str]) -> list[DatasetSpec]:
    manifest = json.loads(TRAINING.read_text(encoding="utf-8"))
    specs = []
    for item in manifest["builtInDatasets"] + manifest["extraDatasets"]:
        directory = ROOT / item["directory"]
        name = directory.name
        if source_of(name) in test_sources or "ood" in name:
            continue
        frames = directory / OPERATION_FRAMES.get(name, "frames_5fps")
        if not (directory / "action_segments.csv").is_file() or not any(frames.glob("frame_*.jpg")):
            print("skip incomplete", name, flush=True)
            continue
        spec = make_dataset_spec(name, directory)
        specs.append(DatasetSpec(dataset_id=name, dataset_dir=directory, media_dir=spec.media_dir,
                                 frames_dir=frames, segments_csv=spec.segments_csv))
    return specs


def rgb_features(spec: DatasetSpec, cache_dir: Path, backbone, device) -> np.ndarray:
    cache = cache_dir / f"{spec.dataset_id}.npy"
    if cache.is_file():
        return np.load(cache)
    paths = sorted(spec.frames_dir.glob("frame_*.jpg"))
    chunks = []
    for start in range(0, len(paths), 32):
        views = []
        for path in paths[start:start + 32]:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Unreadable frame {path}")
            views.append(image_views(frame))
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            values = backbone(torch.from_numpy(np.concatenate(views)).to(device)).float().cpu().numpy()
        chunks.append(values.reshape(len(views), 1536))
    features = np.concatenate(chunks).astype(np.float32)
    np.save(cache, features)
    print("rgb", spec.dataset_id, len(features), flush=True)
    return features


def load_video(spec: DatasetSpec, cache_dir: Path, backbone, device, stride: int) -> dict:
    features, segments = load_dataset_features(
        spec, DETECTOR, DETECTOR_CONFIG, rebuild_object_cache=False,
        feature_schema="pendulum-person-pose-hand-hybrid-v3", label_mode="legacy",
    )
    windows, labels, metadata = labelled_windows(features, segments, SEQUENCE_LENGTH)
    keep = np.arange(0, len(labels), stride)
    return {
        "id": spec.dataset_id, "source": source_of(spec.dataset_id),
        "windows": windows[keep].astype(np.float32), "labels": labels[keep],
        "times": np.asarray([metadata[i]["timestamp_s"] for i in keep]),
        "rgb": rgb_features(spec, cache_dir, backbone, device),
    }


def window_inputs(video: dict, arm: dict) -> np.ndarray:
    """Pool only frames at or before each window end; causal centering uses only frames <= t."""
    parts = []
    if arm["rgb"]:
        raw_rgb = video["rgb"]
        if arm["center"]:
            counts = np.arange(1, len(raw_rgb) + 1, dtype=np.float64)[:, None]
            causal_mean = np.cumsum(raw_rgb, axis=0, dtype=np.float64) / counts
            rgb = (raw_rgb - causal_mean).astype(np.float32)
        else:
            rgb = raw_rgb
        ends = np.minimum((video["times"] * RGB_FPS).astype(int), len(rgb) - 1)
        chosen = np.maximum(0, ends[:, None] - CONTEXT_STEP * np.arange(CONTEXT_FRAMES - 1, -1, -1))
        context = rgb[chosen]
        parts += [context.mean(1), context[:, -1], context[:, -1] - context[:, 0]]
    if arm["skeleton"]:
        pose = video["windows"]
        parts += [pose.mean(2), pose.std(2), pose[:, :, -1] - pose[:, :, 0]]
    return np.concatenate(parts, axis=1).astype(np.float32)


def build_head(width: int, config: dict) -> nn.Module:
    if not config["hidden"]:
        return nn.Sequential(nn.Dropout(config["dropout"]), nn.Linear(width, len(LABELS)))
    return nn.Sequential(nn.Dropout(config["dropout"]), nn.Linear(width, config["hidden"]), nn.GELU(),
                         nn.Dropout(config["dropout"]), nn.Linear(config["hidden"], len(LABELS)))


def fit(x: np.ndarray, y: np.ndarray, sources: np.ndarray, config: dict, device, seed: int):
    torch.manual_seed(seed)
    mean, std = x.mean(0), x.std(0) + 1e-6
    data = torch.from_numpy((x - mean) / std).to(device)
    target = torch.from_numpy(y).to(device)
    # Every source and every class counts equally, so one long video cannot dominate.
    weights = np.zeros(len(y), np.float32)
    for source in set(sources):
        for label in set(y):
            picked = (sources == source) & (y == label)
            if picked.any():
                weights[picked] = 1 / np.sqrt(picked.sum())
    for label in set(y):
        weights[y == label] /= weights[y == label].sum()
    sample = torch.from_numpy(weights).to(device)
    model = build_head(x.shape[1], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=config["weight_decay"])
    steps = EPOCHS * max(1, len(y) // 128)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps)
    generator = torch.Generator(device=device).manual_seed(seed)
    model.train()
    for _ in range(steps):
        picks = torch.multinomial(sample, 128, replacement=True, generator=generator)
        loss = nn.functional.cross_entropy(model(data[picks]), target[picks], label_smoothing=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    model.eval()
    return model, mean, std


def probabilities(model, mean, std, x, device) -> np.ndarray:
    with torch.inference_mode():
        return model(torch.from_numpy((x - mean) / std).to(device)).softmax(1).cpu().numpy()


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    predicted = p.argmax(1)
    present = sorted(set(y.tolist()))
    return {"windows": int(len(y)), "correct": int((predicted == y).sum()),
            "accuracy": float((predicted == y).mean()),
            "macro_recall": float(np.mean([(predicted[y == c] == c).mean() for c in present]))}


def stack(videos: list[dict], arm: dict):
    return (np.concatenate([window_inputs(v, arm) for v in videos]),
            np.concatenate([v["labels"] for v in videos]),
            np.concatenate([np.full(len(v["labels"]), v["source"]) for v in videos]))


def cross_validate(videos: list[dict], device, folds: int) -> list[dict]:
    sources = sorted({v["source"] for v in videos})
    groups = [sources[i::folds] for i in range(folds)]
    rows = []
    for name, arm in ARMS.items():
        for config in GRID:
            scores, truth, seen = [], [], []
            for held in groups:
                train = [v for v in videos if v["source"] not in held]
                valid = [v for v in videos if v["source"] in held]
                x, y, s = stack(train, arm)
                model, mean, std = fit(x, y, s, config, device, SEED)
                vx, vy, _ = stack(valid, arm)
                seen.append(probabilities(model, mean, std, vx, device))
                truth.append(vy)
                scores.append(metrics(vy, seen[-1])["macro_recall"])
            overall = metrics(np.concatenate(truth), np.concatenate(seen))
            rows.append({"arm": name, **config, **overall, "fold_macro_recall": scores,
                         "selection": float(np.mean(scores))})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/pendulum-improve-20261031")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    started = time.monotonic()
    cache_dir = args.output / "rgb-features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_benchmark_manifest(Path(BENCHMARK), ROOT, allow_hash_mismatch=False)
    test_specs = [item.to_dataset_spec() for item in manifest.datasets_for("model1", "independent-test")]
    test_sources = {source_of(spec.dataset_id) for spec in test_specs}
    specs = training_specs(test_sources)
    if {source_of(spec.dataset_id) for spec in specs} & test_sources:
        raise ValueError("Training sources overlap the frozen test videos")
    backbone = load_backbone(BACKBONE, device)
    videos = [load_video(spec, cache_dir, backbone, device, TRAIN_STRIDE) for spec in specs]
    tests = [load_video(spec, cache_dir, backbone, device, 1) for spec in test_specs]
    del backbone
    print("train videos", len(videos), "sources", len({v["source"] for v in videos}),
          "windows", sum(len(v["labels"]) for v in videos), flush=True)

    rows = cross_validate(videos, device, args.folds)
    best = max(rows, key=lambda row: row["selection"])
    (args.output / "cross-validation.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    arm, config = ARMS[best["arm"]], {key: best[key] for key in ("hidden", "dropout", "weight_decay")}
    print("selected before test", best["arm"], config, flush=True)

    # Selection is final here. The frozen test videos are scored only after it.
    x, y, s = stack(videos, arm)
    members = [fit(x, y, s, config, device, SEED + seed) for seed in range(args.seeds)]
    per_video, truth, seen, csv_rows = [], [], [], []
    for video in tests:
        inputs = window_inputs(video, arm)
        p = np.mean([probabilities(m, mean, std, inputs, device) for m, mean, std in members], axis=0)
        per_video.append({"dataset": video["id"], **metrics(video["labels"], p)})
        truth.append(video["labels"])
        seen.append(p)
        csv_rows += [{"dataset": video["id"], "time_s": float(t), "truth": LABELS[int(a)],
                      "prediction": LABELS[int(b.argmax())], "confidence": float(b.max())}
                     for t, a, b in zip(video["times"], video["labels"], p, strict=True)]
    truth, seen = np.concatenate(truth), np.concatenate(seen)
    overall = metrics(truth, seen)
    predicted = seen.argmax(1)
    report = {
        "baseline_accuracy": 0.2751, "selected": best, "test_overall": overall, "test_per_video": per_video,
        "test_per_class": {label: {
            "windows": int((truth == i).sum()),
            "recall": float((predicted[truth == i] == i).mean()),
            "precision": float((truth[predicted == i] == i).mean()) if (predicted == i).any() else None,
        } for i, label in enumerate(LABELS)},
        "train_videos": [v["id"] for v in videos], "elapsed_seconds": time.monotonic() - started,
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with (args.output / "test-predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    if TARGET_FPS != 10:
        raise RuntimeError("Expected 10 FPS windows")
    main()
