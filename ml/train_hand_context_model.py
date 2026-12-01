"""Does looking at the hands generalize better than the whole scene?

Trains the served MLP head on RGB, hand-crop, and combined window features. The arm comes only
from leave-source-out folds of the training videos; held-out videos are scored afterwards.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import train_universal_semantic_model as semantic
from improve_pendulum_action_model import CONTEXT_FRAMES, CONTEXT_STEP, RGB_FPS
from lab_operation_image_probe import load_backbone
from predict_universal_video import MODEL_DIR, load_members
from train_temporal_segmentation import FOLDS, SEED, evaluate_tests, fold_sources, macro_recall, window_head_probabilities
from train_universal_action_model import fit

ARMS = ("rgb", "hand", "fusion")
MAX_ACCURACY_LOSS = 0.01


def hand_inputs(rgb_length: int, times: np.ndarray, features: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Past-context pooling as in the RGB head; frames without hands count as the video mean."""
    if len(features) != rgb_length:
        raise ValueError("Hand features are not aligned with RGB features")
    centered = np.zeros_like(features)
    if present.any():
        centered[present] = features[present] - features[present].mean(0)
    ends = np.minimum((times * RGB_FPS).astype(int), rgb_length - 1)
    chosen = np.maximum(0, ends[:, None] - CONTEXT_STEP * np.arange(CONTEXT_FRAMES - 1, -1, -1))
    context = centered[chosen]
    seen = present[chosen].mean(1, keepdims=True).astype(np.float32)
    return np.concatenate([context.mean(1), context[:, -1], context[:, -1] - context[:, 0], seen], axis=1).astype(np.float32)


class Inputs:
    """Window features of an arm; step scoring passes bare rgb arrays, so videos match by rgb object."""

    def __init__(self, directory: Path, videos: list[dict]) -> None:
        self.by_rgb = {}
        for video in videos:
            with np.load(directory / f"{video['id']}.npz") as stored:
                self.by_rgb[id(video["rgb"])] = (stored["features"], stored["present"])

    def __call__(self, video: dict, arm: str) -> np.ndarray:
        parts = []
        if arm in ("rgb", "fusion"):
            parts.append(semantic.window_inputs(video, semantic.ARM))
        if arm in ("hand", "fusion"):
            features, present = self.by_rgb[id(video["rgb"])]
            parts.append(hand_inputs(len(video["rgb"]), video["times"], features, present))
        return np.concatenate(parts, axis=1)


def fit_arm(videos: list[dict], inputs: Inputs, arm: str, device, seed: int):
    groups = {semantic.NAME: {"x": np.concatenate([inputs(v, arm) for v in videos]),
                              "y": np.concatenate([v["labels"] for v in videos]),
                              "sources": np.concatenate([np.full(len(v["labels"]), v["source"]) for v in videos])}}
    return fit(groups, {semantic.NAME: len(semantic.ACTIONS)}, device, seed)


def probabilities(members: list, x: np.ndarray, device) -> np.ndarray:
    with torch.inference_mode():
        return np.mean([model(torch.from_numpy((x - mean) / std).to(device), semantic.NAME).softmax(1).cpu().numpy()
                        for model, mean, std in members], axis=0)


def select_arm(trials: list[dict], control: str = "rgb", loss: float = MAX_ACCURACY_LOSS) -> dict:
    """Best macro recall that does not give up more than loss accuracy; the control always qualifies."""
    floor = next(t for t in trials if t["arm"] == control)["accuracy"] - loss
    return max((t for t in trials if t["accuracy"] >= floor or t["arm"] == control), key=lambda t: t["macro_recall"])


def cross_validate(train: list[dict], inputs: Inputs, device) -> dict:
    collected, truth = {arm: [] for arm in ARMS}, []
    for fold, held in enumerate(fold_sources(train, FOLDS, SEED)):
        inner = [v for v in train if v["source"] not in held]
        outer = [v for v in train if v["source"] in held]
        truth += [v["labels"] for v in outer]
        for arm in ARMS:
            member = fit_arm(inner, inputs, arm, device, SEED + fold)
            collected[arm] += [probabilities([member], inputs(v, arm), device) for v in outer]
            print("fold", fold, arm, flush=True)
    y = np.concatenate(truth)
    outputs = {arm: np.concatenate(collected[arm]) for arm in ARMS}
    outputs["rgb+hand"] = (outputs["rgb"] + outputs["hand"]) / 2
    trials = [{"arm": arm, "accuracy": float((p.argmax(1) == y).mean()), "macro_recall": macro_recall(y, p.argmax(1))}
              for arm, p in outputs.items()]
    return {"trials": trials, "selected": select_arm(trials), "rule": f"macro recall, accuracy loss at most {MAX_ACCURACY_LOSS}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists; choose a new output directory")
    args.output.mkdir(parents=True)
    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(semantic.BACKBONE, device)
    annotated_train, annotated_tests = semantic.annotated_videos(backbone, device)
    pendulum_train, pendulum_tests = semantic.pendulum_videos(backbone, device)
    del backbone
    train = annotated_train + pendulum_train
    inputs = Inputs(args.features, train + annotated_tests + pendulum_tests)

    selection = cross_validate(train, inputs, device)
    # 选择在碰留出视频之前写盘，防止事后按测试结果改选。
    (args.output / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=1), encoding="utf-8")
    print("selected", selection["selected"], flush=True)
    chosen = selection["selected"]["arm"]
    arms = chosen.split("+")
    members = {arm: [fit_arm(train, inputs, arm, device, SEED + seed) for seed in range(args.seeds)]
               for arm in {*arms, "rgb"}}
    head_members, _ = load_members(MODEL_DIR, device)

    def ensemble(names: list[str], video: dict) -> np.ndarray:
        return np.mean([probabilities(members[name], inputs(video, name), device) for name in names], axis=0)

    report = {"selection": selection, "train_videos": [v["id"] for v in train],
              "baseline_v3": evaluate_tests(lambda v: window_head_probabilities(head_members, v, device),
                                            annotated_tests, pendulum_tests, device),
              "control_rgb": evaluate_tests(lambda v: ensemble(["rgb"], v), annotated_tests, pendulum_tests, device),
              "candidate": evaluate_tests(lambda v: ensemble(arms, v), annotated_tests, pendulum_tests, device),
              "limitations": ["AI-reviewed weak labels on public videos that earlier work has already inspected.",
                              "Not a teacher gold standard or a new classroom test."],
              "elapsed_seconds": time.monotonic() - started}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in arms:
        for index, (model, mean, std) in enumerate(members[name]):
            save_file({key: value.cpu() for key, value in model.state_dict().items()},
                      str(args.output / f"{name}-member-{index}.safetensors"))
            np.savez_compressed(args.output / f"{name}-member-{index}-normalization.npz", mean=mean, std=std)
    for name in ("pendulum", "pendulum_excluding_suspect_sources", "other", "other_excluding_background",
                 "other_restricted_to_experiment", "steps"):
        print(name, "v3", report["baseline_v3"][name], "control", report["control_rgb"][name],
              "candidate", report["candidate"][name], flush=True)


if __name__ == "__main__":
    main()
