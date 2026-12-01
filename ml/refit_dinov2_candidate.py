"""Refit the already selected DINOv2 candidate to keep its weights, then recheck its numbers.

The first run measured the candidate without saving heads. No selection happens here: arms,
seeds and temperature come from the earlier selection, so this is not a new look for choosing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))
import train_dinov2_context_model as dino
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import sharpen
from lab_operation_image_probe import load_backbone
from train_hand_context_model import fit_arm, probabilities
from train_temporal_segmentation import SEED, evaluate_tests

CHECKED = ("pendulum", "pendulum_excluding_suspect_sources", "other", "other_excluding_background", "other_restricted_to_experiment")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "output/dinov2-20261102")
    parser.add_argument("--vit-features", type=Path, default=ROOT / "output/hand-crop-20261102/features")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists; choose a new output directory")
    args.output.mkdir(parents=True)
    earlier = json.loads((args.work / "model/report.json").read_text(encoding="utf-8"))
    chosen, temperature = earlier["selection"]["selected"]["arm"], earlier["temperature"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(semantic.BACKBONE, device)
    annotated_train, annotated_tests = semantic.annotated_videos(backbone, device)
    pendulum_train, pendulum_tests = semantic.pendulum_videos(backbone, device)
    del backbone
    train = annotated_train + pendulum_train
    inputs = dino.Inputs(args.work / "features", args.vit_features, train + annotated_tests + pendulum_tests)
    arms = chosen.split("+")
    members = {arm: [fit_arm(train, inputs, arm, device, SEED + seed) for seed in range(args.seeds)] for arm in arms}
    dino.save_members(args.output, members, chosen, temperature)

    def candidate(video: dict) -> np.ndarray:
        return sharpen(np.mean([probabilities(members[arm], inputs(video, arm), device) for arm in arms], axis=0), temperature)

    report = evaluate_tests(candidate, annotated_tests, pendulum_tests, device)
    recheck = {name: {"first_run": earlier["candidate"][name]["accuracy"], "refit": report[name]["accuracy"]} for name in CHECKED}
    recheck["steps"] = {"first_run": earlier["candidate"]["steps"]["step_agreement"], "refit": report["steps"]["step_agreement"]}
    (args.output / "report.json").write_text(json.dumps({"chosen": chosen, "temperature": temperature, "candidate": report},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")
    (args.output / "recheck.json").write_text(json.dumps(recheck, indent=1), encoding="utf-8")
    print(json.dumps(recheck, indent=1), flush=True)


if __name__ == "__main__":
    main()
