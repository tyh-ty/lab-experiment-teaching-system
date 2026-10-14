"""Train a small record-action gate on top of a frozen six-class model.

The base action model remains responsible for all six classes.  The gate only
estimates whether a window belongs to the recording phase and adjusts the
existing record logit.  This targets the observed failure mode where the base
model predicts ``记录数据`` as a high-confidence default on unrelated frames.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from action_benchmark_manifest import load_benchmark_manifest, resolve_path
from evaluate_action_independent_datasets import calculate_metrics, labelled_windows
from train_pendulum_action_model import FEATURE_SIZE, TemporalActionNet, load_dataset_features


LABELS = [
    "静止/准备",
    "测量摆长",
    "测量摆球直径",
    "释放并开始计时",
    "观察并累计计时",
    "记录数据",
]
TARGET_FPS = 10
SEED = 20260901


class RecordGate(nn.Module):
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


class RecordGatedActionNet(nn.Module):
    def __init__(
        self,
        base: TemporalActionNet,
        gate: RecordGate,
        record_gain: float,
        record_bias: float,
    ):
        super().__init__()
        self.base = base
        self.gate = gate
        self.record_gain = float(record_gain)
        self.record_bias = float(record_bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        embedding = self.base.encode_features(values)
        logits = self.base.classifier(embedding)
        gate_input = torch.cat((embedding, logits), dim=1)
        gate_logit = self.gate(gate_input)
        record_adjustment = self.record_gain * (gate_logit + self.record_bias)
        output = torch.cat(
            (logits[:, :5], logits[:, 5:6] + record_adjustment[:, None]), dim=1
        )
        return output


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=Path("ml/benchmarks/simple-pendulum-v1.json"))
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


def make_spec(name: str, directory: Path):
    from train_pendulum_action_model import DatasetSpec

    return DatasetSpec(
        dataset_id=name,
        dataset_dir=directory,
        media_dir=directory / "mediapipe_action_lite_hands",
        frames_dir=directory / "frames_5fps",
        segments_csv=directory / "action_segments.csv",
    )


def collect_windows(
    pairs: list[tuple[str, Path]],
    root: Path,
    benchmark: Path,
    feature_schema: str,
    sequence_length: int,
    rebuild_object_cache: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    detector = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy.onnx"
    detector_config = root / "projects" / "public" / "models" / "lab-yolo" / "detector-legacy-config.json"
    windows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    dataset_meta: list[dict] = []
    for name, directory in pairs:
        spec = make_spec(name, directory)
        print(f"preparing {name}", flush=True)
        features, segments = load_dataset_features(
            spec,
            detector,
            detector_config,
            rebuild_object_cache,
            feature_schema=feature_schema,
            label_mode="legacy",
        )
        current_windows, current_labels, _ = labelled_windows(
            features, segments, sequence_length
        )
        windows.append(current_windows)
        labels.append(current_labels)
        dataset_meta.append({"name": name, "directory": str(directory), "windows": int(len(current_labels))})
    if not windows:
        raise ValueError("No labelled windows were collected")
    return np.concatenate(windows), np.concatenate(labels), dataset_meta


@torch.no_grad()
def encode_windows(
    base: TemporalActionNet,
    windows: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    base.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(windows.astype(np.float32))), batch_size=batch_size)
    embeddings: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    for (batch,) in loader:
        embedding = base.encode_features(batch)
        output = base.classifier(embedding)
        embeddings.append(embedding.cpu().numpy())
        logits.append(output.cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(logits)


def gate_inputs(embeddings: np.ndarray, logits: np.ndarray) -> np.ndarray:
    return np.concatenate((embeddings, logits), axis=1).astype(np.float32, copy=False)


def validation_metrics(
    base_logits: np.ndarray,
    gate_logits: np.ndarray,
    labels: np.ndarray,
    gain: float,
    bias: float,
) -> dict:
    combined = base_logits.copy()
    combined[:, 5] += gain * (gate_logits + bias)
    predicted = combined.argmax(axis=1)
    probabilities = np.exp(combined - combined.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return calculate_metrics(
        labels,
        predicted,
        probabilities.max(axis=1),
        0.75,
        LABELS,
    )


def choose_gate_parameters(
    base_logits: np.ndarray,
    gate_logits: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, dict]:
    best: tuple[tuple[float, float, float], float, float, dict] | None = None
    for gain in (0.35, 0.5, 0.75, 1.0, 1.35, 1.75, 2.25):
        for bias in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
            metrics = validation_metrics(base_logits, gate_logits, labels, gain, bias)
            score = (
                float(metrics["macro_recall_supported_classes"]),
                float(metrics["accuracy"]),
                float(metrics["accepted_accuracy"]),
            )
            if best is None or score > best[0]:
                best = (score, gain, bias, metrics)
    if best is None:
        raise RuntimeError("Could not select record-gate parameters")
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
    mean = state["feature_mean"].numpy()
    std = state["feature_std"].numpy()
    base = TemporalActionNet(
        mean,
        std,
        len(LABELS),
        use_motion_branch=True,
    )
    base.load_state_dict(state)
    for parameter in base.parameters():
        parameter.requires_grad = False
    base.eval()

    train_pairs = [(name, resolve_path(root, Path(directory))) for name, directory in args.dataset]
    validation_pairs = [
        (name, resolve_path(root, Path(directory)))
        for name, directory in args.validation_dataset
    ]
    train_windows, train_labels, train_meta = collect_windows(
        train_pairs,
        root,
        args.benchmark,
        args.feature_schema,
        args.sequence_length,
        args.rebuild_object_cache,
    )
    validation_windows, validation_labels, validation_meta = collect_windows(
        validation_pairs,
        root,
        args.benchmark,
        args.feature_schema,
        args.sequence_length,
        args.rebuild_object_cache,
    )
    train_embeddings, train_base_logits = encode_windows(base, train_windows, args.batch_size)
    validation_embeddings, validation_base_logits = encode_windows(base, validation_windows, args.batch_size)
    train_gate_x = gate_inputs(train_embeddings, train_base_logits)
    validation_gate_x = gate_inputs(validation_embeddings, validation_base_logits)
    train_gate_y = (train_labels == 5).astype(np.float32)
    validation_gate_y = (validation_labels == 5).astype(np.float32)
    positive = max(1, int(train_gate_y.sum()))
    negative = max(1, len(train_gate_y) - positive)
    sample_weights = np.where(train_gate_y > 0.5, 0.5 / positive, 0.5 / negative)
    sampler = WeightedRandomSampler(
        torch.from_numpy(sample_weights.astype(np.double)),
        num_samples=len(sample_weights),
        replacement=True,
    )
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_gate_x),
            torch.from_numpy(train_gate_y),
        ),
        batch_size=args.batch_size,
        sampler=sampler,
    )
    validation_x = torch.from_numpy(validation_gate_x)
    validation_y = torch.from_numpy(validation_gate_y)
    gate = RecordGate(train_gate_x.shape[1])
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
        for values, target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(gate(values), target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(target)
            count += len(target)
        gate.eval()
        validation_loss = float(criterion(gate(validation_x), validation_y))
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
        raise RuntimeError("Record gate training produced no state")
    gate.load_state_dict(best_state)
    gate.eval()
    with torch.no_grad():
        validation_gate_logits = gate(validation_x).numpy()
    record_gain, record_bias, selected_validation = choose_gate_parameters(
        validation_base_logits,
        validation_gate_logits,
        validation_labels,
    )
    print(
        json.dumps(
            {
                "record_gain": record_gain,
                "record_bias": record_bias,
                "validation": selected_validation,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    model = RecordGatedActionNet(base, gate, record_gain, record_bias)
    model.eval()
    destination = output_dir / "candidate.onnx"
    dummy = torch.zeros(1, FEATURE_SIZE, args.sequence_length, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        destination,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    output = session.run(None, {session.get_inputs()[0].name: dummy.numpy()})[0]
    if tuple(output.shape) != (1, len(LABELS)):
        raise RuntimeError(f"Unexpected ONNX output shape {output.shape}")
    report = {
        "status": "record-gated-action-candidate",
        "base_model": str(model_path),
        "feature_schema": args.feature_schema,
        "sequence_length": args.sequence_length,
        "labels": LABELS,
        "record_gain": record_gain,
        "record_bias": record_bias,
        "train_windows": int(len(train_labels)),
        "train_record_windows": int(train_gate_y.sum()),
        "validation_windows": int(len(validation_labels)),
        "validation_record_windows": int(validation_gate_y.sum()),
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
