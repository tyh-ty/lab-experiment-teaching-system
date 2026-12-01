"""Run a saved real-laboratory candidate on a video without action annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

from real_lab_training import (
    ROOT,
    digest,
    extract_features,
    load_candidate,
    make_timelines,
)


def main() -> None:
    import torch
    from lab_operation_image_probe import load_backbone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / "ml/cache/real-lab-rgb-v1")
    args = parser.parse_args()
    if (args.output / "timelines/input/timeline.json").exists():
        raise FileExistsError("Choose a new output directory for this prediction")
    torch.set_num_threads(4)
    weights_hash = digest(args.weights)
    model, mean, std, config = load_candidate(args.candidate, weights_hash)
    if config["feature_size"] != 1536 or config.get("frames_per_clip", 3) != 3:
        raise ValueError("Candidate does not match the RGB extraction protocol")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(args.weights, device).requires_grad_(False)
    record = extract_features(args.video, backbone, device, args.cache, weights_hash)
    data = {
        "labels": config["labels"],
        "videos": [{"id": "input", "source_role": "unlabelled-input"}],
    }
    make_timelines(model, data, {"input": record}, mean, std, args.output)
    print(args.output / "timelines/input/timeline.json", flush=True)


if __name__ == "__main__":
    main()
