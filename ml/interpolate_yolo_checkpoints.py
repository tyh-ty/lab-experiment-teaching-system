from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Linearly interpolate two compatible Ultralytics checkpoints."
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path.resolve(), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("model") is None:
        raise ValueError(f"Unsupported Ultralytics checkpoint: {path}")
    return checkpoint


def main() -> None:
    args = parse_args()
    if not 0 <= args.alpha <= 1:
        raise ValueError("--alpha must be between 0 and 1")
    base_checkpoint = load_checkpoint(args.base)
    candidate_checkpoint = load_checkpoint(args.candidate)
    base_model = copy.deepcopy(base_checkpoint["model"]).float()
    candidate_model = candidate_checkpoint["model"].float()
    base_state = base_model.state_dict()
    candidate_state = candidate_model.state_dict()
    if base_state.keys() != candidate_state.keys():
        raise ValueError("Checkpoint state dictionaries are incompatible")
    interpolated = {}
    for key, base_value in base_state.items():
        candidate_value = candidate_state[key]
        if base_value.shape != candidate_value.shape:
            raise ValueError(f"Shape mismatch for {key}")
        if base_value.is_floating_point():
            interpolated[key] = base_value.lerp(candidate_value, args.alpha)
        else:
            interpolated[key] = candidate_value if args.alpha >= 0.5 else base_value
    base_model.load_state_dict(interpolated, strict=True)
    output_checkpoint = copy.deepcopy(base_checkpoint)
    output_checkpoint["model"] = base_model.half()
    output_checkpoint["ema"] = None
    output_checkpoint["optimizer"] = None
    output_checkpoint["updates"] = None
    output_checkpoint["epoch"] = -1
    output_checkpoint["best_fitness"] = None
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_checkpoint, output_path)
    print(output_path)


if __name__ == "__main__":
    main()
