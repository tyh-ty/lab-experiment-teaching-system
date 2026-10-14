"""Train a correctness-aware confidence gate for a frozen action model."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from action_benchmark_manifest import resolve_path
from evaluate_action_independent_datasets import calculate_metrics
from train_pendulum_action_model import FEATURE_SIZE, LABELS, TemporalActionNet
from train_record_gate import collect_windows, encode_windows, gate_inputs


SEED = 20260901


class ConfidenceGate(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 96),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(1)


class ConfidenceGatedActionNet(nn.Module):
    def __init__(
        self,
        base: TemporalActionNet,
        gate: ConfidenceGate,
        minimum_scale: float,
        maximum_scale: float,
    ):
        super().__init__()
        self.base = base
        self.gate = gate
        self.minimum_scale = float(minimum_scale)
        self.maximum_scale = float(maximum_scale)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        embedding = self.base.encode_features(values)
        logits = self.base.classifier(embedding)
        gate_input = torch.cat((embedding, logits), dim=1)
        quality = torch.sigmoid(self.gate(gate_input))
        scale = self.minimum_scale + (
            self.maximum_scale - self.minimum_scale
        ) * quality
        return logits * scale[:, None]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--feature-schema", default="pendulum-person-pose-hand-hybrid-v3")
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument("--dataset", nargs=2, action="append", required=True, metavar=("NAME", "DIRECTORY"))
    parser.add_argument("--validation-dataset", nargs=2, action="append", required=True, metavar=("NAME", "DIRECTORY"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rebuild-object-cache", action="store_true")
    return parser.parse_args()


def select_scale_parameters(
    base_logits: np.ndarray,
    gate_logits: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, dict]:
    best: tuple[tuple[float, float, float], float, float, dict] | None = None
    for minimum_scale in (0.15, 0.25, 0.4, 0.6, 0.8, 1.0):
        for maximum_scale in (1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
            quality = 1 / (1 + np.exp(-gate_logits))
            scale = minimum_scale + (maximum_scale - minimum_scale) * quality
            probabilities = np.exp(base_logits * scale[:, None] - (base_logits * scale[:, None]).max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            metrics = calculate_metrics(
                labels,
                base_logits.argmax(axis=1),
                probabilities.max(axis=1),
                0.75,
                LABELS,
            )
            accepted_accuracy = float(metrics["accepted_accuracy"])
            coverage = float(metrics["coverage"])
            meets_accuracy = accepted_accuracy >= 0.5
            score = (1.0 if meets_accuracy else 0.0, coverage, accepted_accuracy)
            if best is None or score > best[0]:
                best = (score, minimum_scale, maximum_scale, metrics)
    if best is None:
        raise RuntimeError("Could not select confidence gate scales")
    return best[1], best[2], best[3]


def main() -> None:
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    root = args.root.resolve()
    model_path = resolve_path(root, args.model)
    output_dir = resolve_path(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(model_path, map_location="cpu", weights_only=True)
    base = TemporalActionNet(
        state["feature_mean"].numpy(),
        state["feature_std"].numpy(),
        len(LABELS),
        use_motion_branch=True,
    )
    base.load_state_dict(state)
    for parameter in base.parameters():
        parameter.requires_grad = False
    base.eval()

    train_pairs = [(name, resolve_path(root, Path(directory))) for name, directory in args.dataset]
    validation_pairs = [(name, resolve_path(root, Path(directory))) for name, directory in args.validation_dataset]
    train_windows, train_labels, train_meta = collect_windows(
        train_pairs, root, Path("ml/benchmarks/simple-pendulum-v1.json"), args.feature_schema, args.sequence_length, args.rebuild_object_cache
    )
    validation_windows, validation_labels, validation_meta = collect_windows(
        validation_pairs, root, Path("ml/benchmarks/simple-pendulum-v1.json"), args.feature_schema, args.sequence_length, args.rebuild_object_cache
    )
    train_embedding, train_logits = encode_windows(base, train_windows, args.batch_size)
    validation_embedding, validation_logits = encode_windows(base, validation_windows, args.batch_size)
    train_x = gate_inputs(train_embedding, train_logits)
    validation_x = gate_inputs(validation_embedding, validation_logits)
    train_y = (train_logits.argmax(axis=1) == train_labels).astype(np.float32)
    validation_y = (validation_logits.argmax(axis=1) == validation_labels).astype(np.float32)
    positive = max(1, int(train_y.sum()))
    negative = max(1, len(train_y) - positive)
    weights = np.where(train_y > 0.5, 0.5 / positive, 0.5 / negative)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=args.batch_size,
        sampler=WeightedRandomSampler(torch.from_numpy(weights.astype(np.double)), len(weights), replacement=True),
    )
    validation_tensor = torch.from_numpy(validation_x)
    validation_target = torch.from_numpy(validation_y)
    gate = ConfidenceGate(train_x.shape[1])
    optimizer = torch.optim.AdamW(gate.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    best_state = None
    best_loss = float("inf")
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        gate.train()
        total = 0.0
        count = 0
        for values, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(gate(values), target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(target)
            count += len(target)
        gate.eval()
        validation_loss = float(criterion(gate(validation_tensor), validation_target).detach())
        history.append({"epoch": epoch, "train_loss": total / max(1, count), "validation_loss": validation_loss})
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch} train={history[-1]['train_loss']:.4f} val={validation_loss:.4f}", flush=True)
        if validation_loss < best_loss - 1e-4:
            best_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in gate.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 15:
                break
    if best_state is None:
        raise RuntimeError("Confidence gate training produced no state")
    gate.load_state_dict(best_state)
    gate.eval()
    with torch.no_grad():
        validation_gate_logits = gate(validation_tensor).numpy()
    minimum_scale, maximum_scale, selected_validation = select_scale_parameters(
        validation_logits, validation_gate_logits, validation_labels
    )
    print(json.dumps({"minimum_scale": minimum_scale, "maximum_scale": maximum_scale, "validation": selected_validation}, ensure_ascii=False), flush=True)

    from train_record_gate import RecordGatedActionNet

    model = ConfidenceGatedActionNet(base, gate, minimum_scale, maximum_scale)
    model.eval()
    destination = output_dir / "candidate.onnx"
    dummy = torch.zeros(1, FEATURE_SIZE, args.sequence_length, dtype=torch.float32)
    torch.onnx.export(model, dummy, destination, input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    output = session.run(None, {session.get_inputs()[0].name: dummy.numpy()})[0]
    if tuple(output.shape) != (1, len(LABELS)):
        raise RuntimeError(f"Unexpected ONNX output shape {output.shape}")
    report = {
        "status": "correctness-gated-action-candidate",
        "base_model": str(model_path),
        "feature_schema": args.feature_schema,
        "sequence_length": args.sequence_length,
        "labels": LABELS,
        "minimum_scale": minimum_scale,
        "maximum_scale": maximum_scale,
        "train_windows": int(len(train_labels)),
        "train_correct_windows": int(train_y.sum()),
        "validation_windows": int(len(validation_labels)),
        "validation_correct_windows": int(validation_y.sum()),
        "train_datasets": train_meta,
        "validation_datasets": validation_meta,
        "history": history,
        "validation_metrics": selected_validation,
        "onnx": {"path": str(destination), "input_shape": [1, FEATURE_SIZE, args.sequence_length], "output_shape": list(output.shape)},
    }
    (output_dir / "training-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"onnx": str(destination), "validation": selected_validation}, ensure_ascii=False))


if __name__ == "__main__":
    main()
