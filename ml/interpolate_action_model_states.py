"""Interpolate two compatible action-model state dictionaries and export ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from train_pendulum_action_model import (
    FEATURE_SIZE,
    LABELS,
    SEQUENCE_LENGTH,
    TemporalActionNet,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-a", type=Path, required=True)
    parser.add_argument("--state-b", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.alpha <= 1:
        raise ValueError("--alpha must be between zero and one")

    state_a = torch.load(args.state_a, map_location="cpu", weights_only=True)
    state_b = torch.load(args.state_b, map_location="cpu", weights_only=True)
    if state_a.keys() != state_b.keys():
        raise ValueError("State dictionaries have different keys")

    blended = {}
    for key in state_a:
        value_a = state_a[key]
        value_b = state_b[key]
        if value_a.shape != value_b.shape or value_a.dtype != value_b.dtype:
            raise ValueError(f"Incompatible tensor {key}")
        if torch.is_floating_point(value_a):
            blended[key] = value_a * (1 - args.alpha) + value_b * args.alpha
        else:
            blended[key] = value_b.clone() if args.alpha >= 0.5 else value_a.clone()

    model = TemporalActionNet(
        np.zeros((1, FEATURE_SIZE, 1), dtype=np.float32),
        np.ones((1, FEATURE_SIZE, 1), dtype=np.float32),
        len(LABELS),
        use_motion_branch=True,
    )
    model.load_state_dict(blended)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / "action-interpolated.pt"
    onnx_path = args.output_dir / "candidate.onnx"
    torch.save(blended, state_path)

    dummy = torch.zeros(1, FEATURE_SIZE, SEQUENCE_LENGTH, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    output = session.run(
        None, {session.get_inputs()[0].name: dummy.numpy()}
    )[0]
    if output.shape != (1, len(LABELS)):
        raise RuntimeError(f"Unexpected output shape {output.shape}")

    report = {
        "state_a": str(args.state_a.resolve()),
        "state_b": str(args.state_b.resolve()),
        "alpha_toward_b": args.alpha,
        "state_output": str(state_path.resolve()),
        "onnx_output": str(onnx_path.resolve()),
        "input_shape": [1, FEATURE_SIZE, SEQUENCE_LENGTH],
        "output_shape": list(output.shape),
        "size_bytes": onnx_path.stat().st_size,
    }
    (args.output_dir / "interpolation-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
