"""One action vocabulary shared by every experiment, on frozen RGB video features.

Steps of any experiment are later described by which shared actions they need, so
one model serves them all. Whole videos are held out by source and never trained on;
the head configuration is fixed from the pendulum source-held-out selection.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from action_benchmark_manifest import load_benchmark_manifest
from improve_pendulum_action_model import (
    ARMS, BACKBONE, BENCHMARK, TRAIN_STRIDE, load_video, rgb_features, source_of, training_specs, window_inputs,
)
from lab_operation_image_probe import LABELS as OPS_LABELS, load_backbone
from train_pendulum_action_model import DatasetSpec, LABELS as PENDULUM_LABELS
from train_universal_action_model import CONFIG, fit

ACTIONS = ["background", "handle_equipment", "pour_transfer", "drip_titrate", "stir_mix", "filter", "heat", "weigh",
           "read_instrument", "adjust_instrument", "microscope_operate", "write_record", "observe_result", "ph_paper",
           "solid_handling", "fine_tools", "chromatography", "tlc", "measure_length", "measure_diameter",
           "release_timing", "observe_timing", "pull_scale", "hang_weight", "wire_connect", "insert_pin"]
PENDULUM_TO_ACTION = dict(zip(PENDULUM_LABELS, ["handle_equipment", "measure_length", "measure_diameter",
                                                "release_timing", "observe_timing", "write_record"], strict=True))
REAL_LAB_TO_ACTION = {"background": "background", "weighing": "weigh", "liquid_stirring": "stir_mix", "heating": "heat",
                      "filtration": "filter", "ph_paper": "ph_paper", "solid_handling": "solid_handling",
                      "pipette": "drip_titrate", "fine_tools": "fine_tools", "microscope": "microscope_operate",
                      "screen_imaging": "observe_result", "chromatography_column": "chromatography", "tlc_plate": "tlc"}
OPS_TO_ACTION = dict(zip(OPS_LABELS, ["weigh", "stir_mix", "heat", "filter", "ph_paper", "solid_handling",
                                      "drip_titrate", "fine_tools", "microscope_operate", "observe_result"], strict=True))
HOLDOUT_NAMES = {"titration-2-BV1j7411f7gv", "microscope-3-BV1uZ4y117Um", "dna-6-BV1V17czpEgB",
                 "refraction-10-BV1gnszzzEE5", "specificheat-5-BV1A14y1V7DJ", "alum-03"}
SAME_SESSION = "alum-03"
ARM = ARMS["rgb_centered"]
CACHE = ROOT / "output/pendulum-improve-20261031/rgb-features"
NAME = "universal"


def segment_video(identifier: str, source: str, frames: Path, segments: list, backbone, device, stride: int) -> dict:
    spec = DatasetSpec(dataset_id=identifier, dataset_dir=frames.parent, media_dir=frames.parent,
                       frames_dir=frames, segments_csv=frames.parent / "action_segments.csv")
    rgb = rgb_features(spec, CACHE, backbone, device)
    labels, times = [], []
    for start, end, action in segments:
        for tick in range(round(start * 10) + 11, min(round(end * 10), len(rgb) * 2)):
            labels.append(ACTIONS.index(action))
            times.append(tick / 10)
    return {"id": identifier, "source": source, "labels": np.asarray(labels[::stride], np.int64),
            "times": np.asarray(times[::stride]), "rgb": rgb, "frames": frames}


def annotated_videos(backbone, device) -> tuple[list[dict], list[dict]]:
    train, tests = [], []

    def add(identifier, source, frames, segments):
        held = identifier in HOLDOUT_NAMES
        video = segment_video(identifier, source, frames, segments, backbone, device, 1 if held else TRAIN_STRIDE)
        if len(video["labels"]):
            (tests if held else train).append(video)

    public = json.loads((ROOT / "ml/annotations/public-videos-20261031.json").read_text(encoding="utf-8"))
    HOLDOUT_NAMES.update(name.split("/")[1] for name in public["holdout"])
    for relative, segments in public["videos"].items():
        directory = ROOT / public["root"] / relative
        add(directory.name, directory.name, directory / "frames_5fps", segments)

    reviewed = json.loads((ROOT / "ml/annotations/universal-actions-20261031.json").read_text(encoding="utf-8"))
    for relative, segments in reviewed["videos"].items():
        directory = ROOT / reviewed["root"] / relative
        add(directory.name, directory.name.rsplit("-", 1)[-1], directory / "frames_5fps", segments)

    real_lab = json.loads((ROOT / "ml/annotations/real-lab-20261026.json").read_text(encoding="utf-8"))
    groups = {video["id"]: video["group_id"] for video in real_lab["videos"]}
    for key, group in groups.items():
        segments = [(s["start_s"], s["end_s"], REAL_LAB_TO_ACTION[s["label"]])
                    for s in real_lab["segments"] if s["video_id"] == key]
        base = "alum" if key.startswith("alum-") else "project-action-20261026"
        # 四段明矾是同一场录像，alum-03 只作诊断，不算独立测试，也不计入其他实验总分。
        add(key, f"{group}-diagnostic" if key == SAME_SESSION else group,
            ROOT / "datasets" / base / key / "frames_5fps", segments)

    for directory in sorted((ROOT / "datasets/ops-public").iterdir()):
        with (directory / "action_segments.csv").open(encoding="utf-8-sig") as stream:
            segments = [(float(row["start_s"]), float(row["end_s"]), OPS_TO_ACTION[OPS_LABELS[int(row["slot_index"])]])
                        for row in csv.DictReader(stream)]
        add(directory.name, directory.name, directory / "frames_5fps", segments)
    return train, tests


def pendulum_videos(backbone, device) -> tuple[list[dict], list[dict]]:
    manifest = load_benchmark_manifest(Path(BENCHMARK), ROOT, allow_hash_mismatch=False)
    test_specs = [item.to_dataset_spec() for item in manifest.datasets_for("model1", "independent-test")]
    excluded = {source_of(spec.dataset_id) for spec in test_specs}
    mapping = np.asarray([ACTIONS.index(PENDULUM_TO_ACTION[label]) for label in PENDULUM_LABELS])
    train = [{**load_video(spec, CACHE, backbone, device, TRAIN_STRIDE), "frames": spec.frames_dir}
             for spec in training_specs(excluded)]
    tests = [load_video(spec, CACHE, backbone, device, 1) for spec in test_specs]
    for video in train + tests:
        video["labels"] = mapping[video["labels"]]
    return train, tests


def predict(members, video: dict, device) -> np.ndarray:
    x = window_inputs(video, ARM)
    with torch.inference_mode():
        return np.mean([model(torch.from_numpy((x - mean) / std).to(device), NAME).softmax(1).cpu().numpy()
                        for model, mean, std in members], axis=0)


def score(y: np.ndarray, p: np.ndarray) -> dict:
    predicted = p.argmax(1)
    return {"windows": int(len(y)), "correct": int((predicted == y).sum()), "accuracy": float((predicted == y).mean()),
            "macro_recall": float(np.mean([(predicted[y == c] == c).mean() for c in sorted(set(y.tolist()))]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/universal-semantic-20261031-v2")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(BACKBONE, device)
    annotated_train, annotated_tests = annotated_videos(backbone, device)
    pendulum_train, pendulum_tests = pendulum_videos(backbone, device)
    del backbone
    train = annotated_train + pendulum_train
    if {v["source"] for v in train} & {v["source"] for v in annotated_tests + pendulum_tests}:
        raise ValueError("Held-out video sources appear in training")
    x = np.concatenate([window_inputs(v, ARM) for v in train])
    y = np.concatenate([v["labels"] for v in train])
    sources = np.concatenate([np.full(len(v["labels"]), v["source"]) for v in train])
    counts = {ACTIONS[c]: int((y == c).sum()) for c in range(len(ACTIONS))}
    print("train videos", len(train), "windows", len(y), counts, flush=True)
    groups = {NAME: {"x": x, "y": y, "sources": sources}}
    members = [fit(groups, {NAME: len(ACTIONS)}, device, 20261031 + seed) for seed in range(args.seeds)]

    per_video = {}
    for video in annotated_tests:
        per_video[video["id"]] = score(video["labels"], predict(members, video, device))
    # 单摆测试只比较这 6 个动作，才能和固定测试集上的历史结果同口径。
    allowed = sorted({ACTIONS.index(PENDULUM_TO_ACTION[label]) for label in PENDULUM_LABELS})
    masked_y, masked_p = [], []
    for video in pendulum_tests:
        probabilities = predict(members, video, device)
        masked = np.zeros_like(probabilities)
        masked[:, allowed] = probabilities[:, allowed]
        per_video[video["id"]] = score(video["labels"], masked)
        masked_y.append(video["labels"])
        masked_p.append(masked)
    all_y, all_p = np.concatenate(masked_y), np.concatenate(masked_p)
    independent = [v for v in annotated_tests if v["id"] != SAME_SESSION]
    other_y = np.concatenate([v["labels"] for v in independent])
    other_p = np.concatenate([predict(members, v, device) for v in independent])
    predicted = other_p.argmax(1)
    report = {"actions": ACTIONS, "config": CONFIG, "train_videos": [v["id"] for v in train], "train_windows": counts,
              "pendulum_masked_overall": score(all_y, all_p), "other_experiments_overall": score(other_y, other_p),
              "other_excluding_background": score(other_y[other_y != 0], other_p[other_y != 0]),
              "per_video": per_video,
              "per_action": {ACTIONS[c]: {"windows": int((other_y == c).sum()),
                                          "recall": float((predicted[other_y == c] == c).mean()),
                                          "precision": float((other_y[predicted == c] == c).mean()) if (predicted == c).any() else None}
                             for c in sorted(set(other_y.tolist()))},
              "elapsed_seconds": time.monotonic() - started}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for index, (model, mean, std) in enumerate(members):
        save_file({key: value.cpu() for key, value in model.state_dict().items()},
                  str(args.output / f"member-{index}.safetensors"))
        np.savez_compressed(args.output / f"member-{index}-normalization.npz", mean=mean, std=std)
    (args.output / "config.json").write_text(json.dumps({"actions": ACTIONS, **CONFIG}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
