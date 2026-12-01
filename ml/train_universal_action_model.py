"""One shared RGB action encoder with a step head per experiment.

The page tells the backend which experiment was selected, so one shared model
can answer with that experiment's own steps. Held-out videos never enter training
and every configuration comes from the pendulum source-held-out selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from action_benchmark_manifest import load_benchmark_manifest
from improve_pendulum_action_model import (
    ARMS, BACKBONE, BENCHMARK, TRAIN_STRIDE, load_video, rgb_features, source_of,
    training_specs, window_inputs,
)
from lab_operation_image_probe import load_backbone
from train_pendulum_action_model import DatasetSpec, LABELS

UNIVERSAL = ROOT / "ml/output/universal-action-datasets"
ROUNDS = ("universal-round2-20260826", "universal-round3-20260827", "electrical-circuit-20260826")
SLOTS = [f"实验步骤{index}" for index in range(1, 7)]
EXPERIMENTS = {"titration": "titration", "microscope": "microscope", "dna": "dna", "refraction": "optics",
               "specificheat": "thermodynamics", "specific-heat": "thermodynamics", "BV1sRMUeQEoN": "electricity"}
# 与 9 月各实验专用模型相同的留出视频，及其记录的准确率。
HOLDOUTS = {"refraction-10-BV1gnszzzEE5": 0.2182, "specificheat-5-BV1A14y1V7DJ": 0.2220,
            "titration-2-BV1j7411f7gv": 0.2913, "microscope-3-BV1uZ4y117Um": 0.3375, "dna-6-BV1V17czpEgB": 0.2544}
CONFIG = {"hidden": 256, "dropout": 0.7, "weight_decay": 0.1}
ARM = ARMS["rgb_centered"]
EPOCHS = 30
SEED = 20261031


def experiment_of(name: str) -> str:
    for prefix, experiment in EXPERIMENTS.items():
        if name.startswith(prefix):
            return experiment
    raise ValueError(f"Unknown experiment for {name}")


def slot_video(directory: Path, cache_dir: Path, backbone, device, stride: int) -> dict:
    spec = DatasetSpec(dataset_id=directory.name, dataset_dir=directory, media_dir=directory,
                       frames_dir=directory / "frames_5fps", segments_csv=directory / "action_segments.csv")
    rgb = rgb_features(spec, cache_dir, backbone, device)
    labels, times = [], []
    with spec.segments_csv.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            start, end = round(float(row["start_s"]) * 10) + 11, round(float(row["end_s"]) * 10)
            for tick in range(start, min(end, len(rgb) * 2)):
                labels.append(SLOTS.index(row["step_label"]))
                times.append(tick / 10)
    return {"id": directory.name, "source": directory.name.rsplit("-", 1)[-1],
            "experiment": experiment_of(directory.name), "labels": np.asarray(labels[::stride]),
            "times": np.asarray(times[::stride]), "rgb": rgb}


class UniversalActionModel(nn.Module):
    def __init__(self, width: int, classes: dict[str, int]) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Dropout(CONFIG["dropout"]), nn.Linear(width, CONFIG["hidden"]), nn.GELU(),
                                     nn.Dropout(CONFIG["dropout"]))
        self.heads = nn.ModuleDict({name: nn.Linear(CONFIG["hidden"], count) for name, count in classes.items()})

    def forward(self, x: torch.Tensor, experiment: str) -> torch.Tensor:
        return self.heads[experiment](self.encoder(x))


def balanced_weights(y: np.ndarray, sources: np.ndarray) -> np.ndarray:
    weights = np.zeros(len(y), np.float64)
    for source in set(sources):
        for label in set(y):
            picked = (sources == source) & (y == label)
            if picked.any():
                weights[picked] = 1 / np.sqrt(picked.sum())
    for label in set(y):
        weights[y == label] /= weights[y == label].sum()
    return weights / weights.sum()


def fit(
    groups: dict[str, dict],
    classes: dict[str, int],
    device,
    seed: int,
    *,
    stats_exclude_sources: set[str] | None = None,
    fixed_steps: int | None = None,
):
    if fixed_steps is not None:
        if isinstance(fixed_steps, bool) or not isinstance(fixed_steps, int) or fixed_steps <= 0:
            raise ValueError(f"fixed_steps must be a positive integer, got {fixed_steps!r}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pooled = np.concatenate([group["x"] for group in groups.values()])
    if stats_exclude_sources:
        stats_parts = [
            group["x"][~np.isin(group["sources"], list(stats_exclude_sources))]
            for group in groups.values()
        ]
        stats_pooled = np.concatenate(stats_parts)
        if len(stats_pooled) == 0:
            raise ValueError("No non-excluded samples available to compute normalization statistics")
    else:
        stats_pooled = pooled
    mean, std = stats_pooled.mean(0), stats_pooled.std(0) + 1e-6
    tensors = {name: (torch.from_numpy((g["x"] - mean) / std).to(device), torch.from_numpy(g["y"]).to(device),
                      balanced_weights(g["y"], g["sources"])) for name, g in groups.items()}
    model = UniversalActionModel(pooled.shape[1], classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=CONFIG["weight_decay"])
    steps = fixed_steps if fixed_steps is not None else EPOCHS * max(1, len(pooled) // 128)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps)
    names = list(tensors)
    model.train()
    for step in range(steps):
        name = names[step % len(names)]
        x, y, weights = tensors[name]
        picks = torch.from_numpy(rng.choice(len(y), 96, p=weights)).to(device)
        loss = nn.functional.cross_entropy(model(x[picks], name), y[picks], label_smoothing=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval(), mean, std


def score(members, video: dict, name: str, device) -> np.ndarray:
    x = window_inputs(video, ARM)
    with torch.inference_mode():
        return np.mean([model(torch.from_numpy((x - mean) / std).to(device), name).softmax(1).cpu().numpy()
                        for model, mean, std in members], axis=0)


def group(videos: list[dict], name: str) -> dict:
    part = [video for video in videos if video["experiment"] == name]
    return {"x": np.concatenate([window_inputs(video, ARM) for video in part]),
            "y": np.concatenate([video["labels"] for video in part]),
            "sources": np.concatenate([np.full(len(video["labels"]), video["source"]) for video in part])}


def evaluate(members, tests: list[dict], device) -> dict:
    rows = {}
    for video in tests:
        predicted = score(members, video, video["experiment"], device).argmax(1)
        rows[video["id"]] = {"experiment": video["experiment"], "windows": int(len(predicted)),
                             "correct": int((predicted == video["labels"]).sum()),
                             "accuracy": float((predicted == video["labels"]).mean()),
                             "predicted_classes": int(len(set(predicted.tolist())))}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/universal-action-20261031")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    started = time.monotonic()
    cache = ROOT / "output/pendulum-improve-20261031/rgb-features"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(BACKBONE, device)

    train, tests = [], []
    for folder in ROUNDS:
        for directory in sorted((UNIVERSAL / folder / "datasets").iterdir()):
            if directory.name in HOLDOUTS:
                tests.append(slot_video(directory, cache, backbone, device, 1))
            else:
                train.append(slot_video(directory, cache, backbone, device, TRAIN_STRIDE))
    manifest = load_benchmark_manifest(Path(BENCHMARK), ROOT, allow_hash_mismatch=False)
    pendulum_tests = [item.to_dataset_spec() for item in manifest.datasets_for("model1", "independent-test")]
    excluded = {source_of(spec.dataset_id) for spec in pendulum_tests}
    for spec in training_specs(excluded):
        train.append({**load_video(spec, cache, backbone, device, TRAIN_STRIDE), "experiment": "mechanics"})
    tests += [{**load_video(spec, cache, backbone, device, 1), "experiment": "mechanics"} for spec in pendulum_tests]
    del backbone
    if {video["source"] for video in train} & {video["source"] for video in tests}:
        raise ValueError("Held-out video sources appear in training")

    names = sorted({video["experiment"] for video in train})
    classes = {name: len(LABELS) if name == "mechanics" else len(SLOTS) for name in names}
    groups = {name: group(train, name) for name in names}
    print("train", {name: (len(g["y"]), len(set(g["sources"]))) for name, g in groups.items()}, flush=True)

    universal = [fit(groups, classes, device, SEED + seed) for seed in range(args.seeds)]
    separate_results = {}
    for name in names:
        members = [fit({name: groups[name]}, {name: classes[name]}, device, SEED + seed) for seed in range(args.seeds)]
        separate_results.update(evaluate(members, [v for v in tests if v["experiment"] == name], device))
    universal_results = evaluate(universal, tests, device)

    summary = {}
    for name in sorted({video["experiment"] for video in tests}):
        for label, results in (("universal", universal_results), ("separate", separate_results)):
            part = [row for row in results.values() if row["experiment"] == name]
            summary.setdefault(name, {})[label] = sum(r["correct"] for r in part) / sum(r["windows"] for r in part)
    report = {"config": CONFIG, "arm": "rgb_centered", "summary": summary, "universal": universal_results,
              "separate_control": separate_results, "september_specialized": HOLDOUTS, "pendulum_baseline": 0.2751,
              "train_windows": {name: int(len(g["y"])) for name, g in groups.items()},
              "train_sources": {name: sorted(set(g["sources"].tolist())) for name, g in groups.items()},
              "elapsed_seconds": time.monotonic() - started}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for index, (model, mean, std) in enumerate(universal):
        save_file({key: value.cpu() for key, value in model.state_dict().items()}, str(args.output / f"member-{index}.safetensors"))
        np.savez_compressed(args.output / f"member-{index}-normalization.npz", mean=mean, std=std)
    (args.output / "config.json").write_text(json.dumps({"classes": classes, "labels": {"mechanics": LABELS, "default": SLOTS}, "arm": "rgb_centered", **CONFIG}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"summary": summary, "september": HOLDOUTS}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
