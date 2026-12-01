"""Give the rgb+hand blend the confidence level of a single model, then re-measure step scoring.

Averaging two models lowers confidence, and the page only accepts confident windows. The
temperature matches the acceptance rate of the single RGB head on out-of-fold training
predictions; no labels or held-out videos decide it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import train_hand_context_model as hand
import train_universal_semantic_model as semantic
from lab_operation_image_probe import load_backbone
from predict_universal_video import MINIMUM_CONFIDENCE
from train_temporal_segmentation import FOLDS, SEED, evaluate_tests, fold_sources
from train_universal_action_model import UniversalActionModel

TEMPERATURES = np.round(np.arange(0.3, 1.01, 0.02), 2)


def sharpen(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    powered = np.power(np.maximum(probabilities, 1e-12), 1 / temperature)
    return powered / powered.sum(1, keepdims=True)


def acceptance(probabilities: np.ndarray) -> float:
    return float((probabilities.max(1) >= MINIMUM_CONFIDENCE).mean())


def match_temperature(blend: np.ndarray, reference: np.ndarray) -> dict:
    target = acceptance(reference)
    rates = [(float(t), acceptance(sharpen(blend, float(t)))) for t in TEMPERATURES]
    best = min(rates, key=lambda item: abs(item[1] - target))
    return {"temperature": best[0], "acceptance": best[1], "target": target, "blend_uncalibrated": acceptance(blend)}


def load_arm(directory: Path, arm: str, device) -> list:
    members = []
    for path in sorted(directory.glob(f"{arm}-member-*.safetensors")):
        with np.load(path.with_name(f"{path.stem}-normalization.npz"), allow_pickle=False) as stored:
            mean, std = stored["mean"], stored["std"]
        model = UniversalActionModel(len(mean), {semantic.NAME: len(semantic.ACTIONS)})
        model.load_state_dict(load_file(str(path)))
        members.append((model.eval().to(device), mean, std))
    if not members:
        raise FileNotFoundError(f"No {arm} members in {directory}")
    return members


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists; choose a new output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(semantic.BACKBONE, device)
    annotated_train, annotated_tests = semantic.annotated_videos(backbone, device)
    pendulum_train, pendulum_tests = semantic.pendulum_videos(backbone, device)
    del backbone
    train = annotated_train + pendulum_train
    inputs = hand.Inputs(args.features, train + annotated_tests + pendulum_tests)

    collected = {"rgb": [], "hand": []}
    for fold, held in enumerate(fold_sources(train, FOLDS, SEED)):
        inner = [v for v in train if v["source"] not in held]
        outer = [v for v in train if v["source"] in held]
        for arm in collected:
            member = hand.fit_arm(inner, inputs, arm, device, SEED + fold)
            collected[arm] += [hand.probabilities([member], inputs(v, arm), device) for v in outer]
    rgb, hand_p = np.concatenate(collected["rgb"]), np.concatenate(collected["hand"])
    choice = match_temperature((rgb + hand_p) / 2, rgb)
    # 校准值在碰留出视频之前写盘。
    (args.output / "temperature.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print("temperature", choice, flush=True)

    members = {arm: load_arm(args.model, arm, device) for arm in collected}

    def candidate(video: dict) -> np.ndarray:
        blend = np.mean([hand.probabilities(members[arm], inputs(video, arm), device) for arm in members], axis=0)
        return sharpen(blend, choice["temperature"])

    report = evaluate_tests(candidate, annotated_tests, pendulum_tests, device)
    (args.output / "report.json").write_text(json.dumps({"temperature": choice, "candidate": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in ("pendulum", "pendulum_excluding_suspect_sources", "other", "other_excluding_background",
                 "other_restricted_to_experiment", "steps"):
        print(name, report[name], flush=True)


if __name__ == "__main__":
    main()
