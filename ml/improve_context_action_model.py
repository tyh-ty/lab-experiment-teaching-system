"""Reproducible regularized probes on the installed action candidate's fixed split.

Uses existing audited caches, selects on development validation only, and evaluates
the known diagnostic video only after selection. Never changes service defaults.
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from real_lab_training import digest, write_json
from safetensors.torch import load_file, save_file
from torch import nn
from vla_probe_model import TemporalHead, classification_metrics

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "output/action-context-20261027-v1"
ROLES = ("train", "validation", "diagnostic")
CHANNELS = {"global": [(0, 1536)], "rgb": [(0, 1536), (1792, 3328)], "all": [(0, 3328)]}
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_context():
    spec = importlib.util.spec_from_file_location(
        "context_experiment", PRIOR / "experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_features():
    """Rebuild the exact deployed feature layout without decoding new images."""
    context = load_context()
    data, records, sources, splits, short_maps, _ = context.old.prepare_data()
    maps, _ = context.make_maps(splits, records, short_maps)
    encoded, cache_hashes = {}, {}
    for video in data["videos"]:
        key = video["id"]
        path = PRIOR / "image-features" / f"{key}.npz"
        metadata = read_json(path.with_suffix(".json"))
        checksum = digest(path)
        if (
            checksum != metadata["cache_sha256"]
            or metadata["source_manifest"]
            != records[key]["identity"]["rgb_frame_manifest"]
            or metadata["backbone_sha256"] != digest(context.old.BACKBONE)
            or metadata["region_code_sha256"] != digest(PRIOR / "region_views.py")
        ):
            raise ValueError(f"Context cache identity mismatch: {key}")
        with np.load(path, allow_pickle=False) as cache:
            encoded[key] = {name: cache[name].copy() for name in cache.files}
        cache_hashes[key] = checksum
    state = torch.load(
        context.old.BASE / "initial-action-state.pt",
        map_location="cpu",
        weights_only=True,
    )
    skeleton = context.old.inherit_action_model(state, 13, 20261027)
    candidate = PRIOR / "candidate"
    config = read_json(candidate / "config.json")
    for name, field in (
        ("skeleton.safetensors", "skeleton_sha256"),
        ("head.onnx", "onnx_sha256"),
        ("head.safetensors", "head_state_sha256"),
        ("normalization.npz", "normalization_sha256"),
    ):
        if digest(candidate / name) != config[field]:
            raise ValueError(f"Baseline candidate checksum mismatch: {name}")
    skeleton.load_state_dict(
        load_file(str(candidate / "skeleton.safetensors")), strict=True
    )
    skeleton.eval()
    result = {}
    for role in ROLES:
        split = splits[role]
        with torch.inference_mode():
            body = torch.cat(
                [
                    skeleton.encode_features(torch.from_numpy(split["x"][i : i + 256]))
                    for i in range(0, len(split["y"]), 256)
                ]
            ).numpy()
        globals_, regions = [], []
        for row, selected in zip(split["rows"], maps[role], strict=True):
            cache = encoded[row["video_id"]]
            indices = np.searchsorted(cache["indices"], selected)
            np.testing.assert_array_equal(cache["indices"][indices], selected)
            globals_.append(cache["global_features"][indices])
            regions.append(cache["region_features"][indices])
        values = np.concatenate(
            [
                np.stack(globals_),
                np.repeat(body[:, None], 6, axis=1),
                np.stack(regions),
            ],
            axis=2,
        ).astype(np.float32)
        if values.shape != (len(split["y"]), 6, 3328) or not np.isfinite(values).all():
            raise ValueError(f"Invalid features: {role}")
        result[role] = {"x": values, "y": split["y"], "rows": split["rows"]}
    return result, {
        "cache_sha256": cache_hashes,
        "source_records": sources,
        "annotations_sha256": digest(context.old.BASE / "annotations.json"),
        "baseline_config_sha256": digest(candidate / "config.json"),
    }


class RidgeHead(nn.Module):
    """Train-normalized temporal summaries with an L2-regularized linear head."""

    def __init__(
        self,
        channels: str,
        mean: torch.Tensor,
        std: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        scale: float = 1.0,
    ):
        super().__init__()
        self.channels = channels
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("std", std.detach().clone())
        self.register_buffer("weight", weight.detach().clone())
        self.register_buffer("bias", bias.detach().clone())
        self.register_buffer("scale", torch.tensor(scale))

    def summarize(self, features: torch.Tensor) -> torch.Tensor:
        values = torch.cat(
            [features[:, :, start:end] for start, end in CHANNELS[self.channels]], dim=2
        )
        values = (values - self.mean) / self.std
        summary = torch.cat(
            [values.mean(1), values[:, -1], values[:, -1] - values[:, 0]], dim=1
        )
        return nn.functional.normalize(summary, dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return (self.summarize(features) @ self.weight + self.bias) * self.scale


class BlendedHead(nn.Module):
    def __init__(self, baseline: nn.Module, ridge: nn.Module, fraction: float):
        super().__init__()
        self.baseline, self.ridge, self.fraction = baseline, ridge, fraction

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.log(
            (1 - self.fraction) * self.baseline(features).softmax(1)
            + self.fraction * self.ridge(features).softmax(1)
            + 1e-12
        )


class NormalizedBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = TemporalHead(3328, 13, 128)
        self.head.load_state_dict(load_file(str(PRIOR / "candidate/head.safetensors")))
        with np.load(PRIOR / "candidate/normalization.npz", allow_pickle=False) as norm:
            self.register_buffer("mean", torch.from_numpy(norm["mean"]))
            self.register_buffer("std", torch.from_numpy(norm["std"]))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head((features - self.mean) / self.std)


def logits(model: nn.Module, x: np.ndarray, device: torch.device) -> torch.Tensor:
    model.to(device).eval()
    with torch.inference_mode():
        return torch.cat(
            [
                model(torch.from_numpy(x[i : i + 128]).to(device)).cpu()
                for i in range(0, len(x), 128)
            ]
        )


def metrics(y: np.ndarray, scores: torch.Tensor) -> dict:
    return classification_metrics(y, scores.argmax(1).numpy(), class_count=13)


def key(metric: dict) -> tuple:
    return metric["accuracy"], metric["macro_f1_all_classes"]


def train_probes(
    train: dict,
    validation: dict,
    baseline: nn.Module,
    device: torch.device,
    output: Path,
):
    """Only these two roles enter hyperparameter selection."""
    base_logits = logits(baseline, validation["x"], device)
    base_metric = metrics(validation["y"], base_logits)
    trials = [{"name": "baseline", "validation": base_metric}]
    winner, winner_metric, selection = (
        copy.deepcopy(baseline).cpu(),
        base_metric,
        {"name": "baseline"},
    )
    target = nn.functional.one_hot(torch.from_numpy(train["y"]).to(device), 13).float()
    target_mean = target.mean(0)
    train_tensor = torch.from_numpy(train["x"]).to(device)
    val_targets = torch.from_numpy(validation["y"])
    for channels, spans in CHANNELS.items():
        raw = torch.cat([train_tensor[:, :, start:end] for start, end in spans], dim=2)
        mean, std = raw.mean((0, 1)), raw.std((0, 1), correction=0).clamp_min(0.1)
        width = mean.numel() * 3
        probe = RidgeHead(
            channels, mean, std, torch.zeros(width, 13, device=device), target_mean
        )
        with torch.no_grad():
            features = probe.summarize(train_tensor)
            center = features.mean(0)
            features = features - center
            gram = features @ features.T
            eigenvalues, eigenvectors = torch.linalg.eigh(gram)
            projected_targets = eigenvectors.T @ (target - target_mean)
        for alpha in ALPHAS:
            probe.scale.fill_(1.0)
            dual = eigenvectors @ (
                projected_targets / (eigenvalues.clamp_min(0)[:, None] + alpha)
            )
            weight = features.T @ dual
            probe.weight.copy_(weight)
            probe.bias.copy_(target_mean - center @ weight)
            raw_logits = logits(probe, validation["x"], device)
            # One scalar chosen only for development NLL; accuracy is unaffected.
            scales = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
            scale = min(
                scales,
                key=lambda s: float(
                    nn.functional.cross_entropy(raw_logits * s, val_targets)
                ),
            )
            probe.scale.fill_(scale)
            ridge_logits = raw_logits * scale
            for fraction in (1.0, 0.25, 0.5, 0.75):
                blended = torch.log(
                    (1 - fraction) * base_logits.softmax(1)
                    + fraction * ridge_logits.softmax(1)
                    + 1e-12
                )
                metric = metrics(validation["y"], blended)
                trial = {
                    "name": f"ridge-{channels}",
                    "alpha": alpha,
                    "ridge_fraction": fraction,
                    "score_scale": scale,
                    "validation": metric,
                }
                trials.append(trial)
                if key(metric) > key(winner_metric):
                    winner = BlendedHead(
                        copy.deepcopy(baseline).cpu(),
                        copy.deepcopy(probe).cpu(),
                        fraction,
                    )
                    winner_metric = metric
                    selection = {k: v for k, v in trial.items() if k != "validation"}
            print(
                channels,
                alpha,
                "ridge accuracy",
                metrics(validation["y"], ridge_logits)["accuracy"],
                "best",
                winner_metric["accuracy"],
                flush=True,
            )
        write_json(output / "trials.json", trials)
    return winner, trials, selection


def evaluate(
    model: nn.Module, splits: dict, device: torch.device, prefix: str, output: Path
):
    results = {}
    for role in ROLES:
        scores = logits(model, splits[role]["x"], device)
        results[role] = metrics(splits[role]["y"], scores)
        with (output / f"{prefix}-{role}-predictions.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "video_id",
                    "segment_id",
                    "time_s",
                    "truth",
                    "prediction",
                    "confidence",
                ],
            )
            writer.writeheader()
            for row, target, probs in zip(
                splits[role]["rows"],
                splits[role]["y"],
                scores.softmax(1).numpy(),
                strict=True,
            ):
                writer.writerow(
                    {
                        **row,
                        "truth": int(target),
                        "prediction": int(probs.argmax()),
                        "confidence": float(probs.max()),
                    }
                )
    return results


def train_regularized_heads(train, validation, baseline, device, output):
    """Bounded smoothing/mixup ablation; known diagnostic is never passed in."""
    arms = (
        ("smooth", 5e-5, 0.0, False, False),
        ("mixup", 1e-4, 0.4, False, False),
        ("source-class-mixup", 1e-4, 0.4, True, False),
        ("head-mixup", 2e-4, 0.4, True, True),
    )
    base_metric = metrics(validation["y"], logits(baseline, validation["x"], device))
    winner, winner_metric, selection = (
        copy.deepcopy(baseline).cpu(),
        base_metric,
        {"name": "baseline"},
    )
    trials = [{"name": "baseline", "validation": base_metric}]
    x = torch.from_numpy(train["x"]).to(device)
    y = torch.from_numpy(train["y"]).to(device)
    counts = Counter(
        (row["video_id"], int(label))
        for row, label in zip(train["rows"], train["y"], strict=True)
    )
    source_weights = np.asarray(
        [
            1 / np.sqrt(counts[row["video_id"], int(label)])
            for row, label in zip(train["rows"], train["y"], strict=True)
        ],
        np.float32,
    )
    source_weights = torch.from_numpy(
        np.minimum(source_weights / source_weights.mean(), 3)
    ).to(device)
    epochs = 40
    for name, learning_rate, mixup, grouped, freeze in arms:
        torch.manual_seed(20261031)
        rng = np.random.default_rng(20261031)
        generator = torch.Generator().manual_seed(20261031)
        model = copy.deepcopy(baseline).to(device)
        if freeze:
            model.head.projection.requires_grad_(False)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=learning_rate,
            weight_decay=0.05,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        history = []
        arm_metric, arm_state, best_epoch = (
            base_metric,
            copy.deepcopy(model).cpu().state_dict(),
            0,
        )
        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.0
            for indices in torch.randperm(len(y), generator=generator).split(128):
                indices = indices.to(device)
                batch = x[indices]
                targets = y[indices]
                batch_weights = (
                    source_weights[indices]
                    if grouped
                    else torch.ones(len(indices), device=device)
                )
                amount = float(rng.beta(mixup, mixup)) if mixup else 1.0
                order = torch.randperm(len(indices), device=device)
                mixed = amount * batch + (1 - amount) * batch[order]
                mixed = mixed + torch.randn_like(mixed) * model.std * 0.025
                optimizer.zero_grad(set_to_none=True)
                scores = model(mixed)
                loss_a = nn.functional.cross_entropy(
                    scores, targets, label_smoothing=0.05, reduction="none"
                )
                loss_b = nn.functional.cross_entropy(
                    scores, targets[order], label_smoothing=0.05, reduction="none"
                )
                loss = (
                    amount * batch_weights * loss_a
                    + (1 - amount) * batch_weights[order] * loss_b
                ).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite regularized training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            scheduler.step()
            metric = metrics(validation["y"], logits(model, validation["x"], device))
            history.append(
                {"epoch": epoch, "loss": total / len(y), "validation": metric}
            )
            if key(metric) > key(arm_metric):
                arm_metric, best_epoch = metric, epoch
                arm_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            if epoch % 10 == 0:
                print(
                    name,
                    epoch,
                    "validation",
                    metric["accuracy"],
                    "best",
                    arm_metric["accuracy"],
                    flush=True,
                )
        model.load_state_dict(arm_state, strict=True)
        save_file(arm_state, str(output / f"{name}.safetensors"))
        write_json(output / f"{name}-history.json", history)
        trial = {
            "name": name,
            "epoch": best_epoch,
            "validation": arm_metric,
            "learning_rate": learning_rate,
            "mixup_alpha": mixup,
            "source_class_weighting": grouped,
            "freeze_projection": freeze,
            "weight_decay": 0.05,
            "label_smoothing": 0.05,
            "epochs": epochs,
        }
        trials.append(trial)
        if key(arm_metric) > key(winner_metric):
            winner, winner_metric = copy.deepcopy(model).cpu(), arm_metric
            selection = {k: v for k, v in trial.items() if k != "validation"}
        write_json(output / "trials.json", trials)
    return winner, trials, selection


def package(model: nn.Module, output: Path, validation_x: np.ndarray, selection: dict):
    candidate = output / "candidate"
    shutil.copytree(PRIOR / "candidate", candidate)
    model.cpu().eval()
    save_file(model.state_dict(), str(candidate / "head.safetensors"))
    torch.onnx.export(
        model,
        torch.from_numpy(validation_x[:1]),
        str(candidate / "head.onnx"),
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    config = read_json(candidate / "config.json")
    config.pop("selected_epoch", None)
    if "epoch" in selection:
        config["selected_epoch"] = selection["epoch"]
    config.update(
        {
            "head_state_sha256": digest(candidate / "head.safetensors"),
            "onnx_sha256": digest(candidate / "head.onnx"),
            "head_type": "regularized-temporal-ridge-blend"
            if selection["name"].startswith("ridge-")
            else "regularized-temporal-head",
            "selection": selection,
            "confidence_calibrated": False,
            "note": "Reused development split; see ../report.json. Not an independent classroom test.",
        }
    )
    write_json(candidate / "config.json", config)
    (candidate / "README.md").write_text(
        "# Experimental action candidate\n\n"
        "Input: six causal observations, float32 [1,6,3328]; identical feature order to the prior package.\n"
        "Use head.onnx for inference: all active normalization is embedded.\n"
        "normalization.npz is the inherited baseline normalization, used by the baseline branch only. "
        "Ridge normalization, when present, is also stored in head.safetensors and the ONNX graph.\n"
        "The state dictionary format is defined by ml/improve_context_action_model.py; "
        "do not load it directly into the old TemporalHead class.\n"
        "See ../report.json for validation and known-diagnostic results and limitations. "
        "No new independent-classroom or operation-quality evaluation is available.\n"
        "Model probabilities and inherited acceptance thresholds are not independently calibrated.\n"
        "This package does not change the running service default.\n",
        encoding="utf-8",
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(candidate / "head.onnx"), options, providers=["CPUExecutionProvider"]
    )
    errors = []
    for x in validation_x[:: max(1, len(validation_x) // 32)]:
        with torch.inference_mode():
            expected = model(torch.from_numpy(x[None])).numpy()
        actual = session.run(None, {"features": x[None]})[0]
        np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4)
        errors.append(float(np.abs(actual - expected).max()))
    return {
        "tested_windows": len(errors),
        "max_abs_error": max(errors),
        "onnx_sha256": config["onnx_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("ridge", "regularized"), default="ridge")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory to preserve previous runs")
    args.output.mkdir(parents=True)
    source_snapshot = args.output / "training-source.py"
    shutil.copyfile(Path(__file__), source_snapshot)
    source_checksum = digest(source_snapshot)
    torch.set_num_threads(2)
    torch.manual_seed(20261031)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, provenance = prepare_features()
    np.savez_compressed(
        args.output / "fixed-features.npz",
        **{
            f"{role}_{field}": splits[role][field]
            for role in ROLES
            for field in ("x", "y")
        },
    )
    baseline = NormalizedBaseline().eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    original = ort.InferenceSession(
        str(PRIOR / "candidate/head.onnx"), options, providers=["CPUExecutionProvider"]
    )
    expected = logits(
        baseline, splits["validation"]["x"][:8], torch.device("cpu")
    ).numpy()
    actual = np.concatenate(
        [
            original.run(None, {"features": x[None]})[0]
            for x in splits["validation"]["x"][:8]
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)
    print("Baseline reload/ONNX check passed; fitting development probes", flush=True)
    fitter = train_probes if args.method == "ridge" else train_regularized_heads
    selected, trials, selection = fitter(
        splits["train"], splits["validation"], baseline, device, args.output
    )
    selected_validation = metrics(
        splits["validation"]["y"], logits(selected, splits["validation"]["x"], device)
    )
    if key(selected_validation) != max(key(trial["validation"]) for trial in trials):
        raise RuntimeError("Selected model predictions disagree with selection metrics")
    # Selection is committed before the diagnostic role is evaluated.
    write_json(args.output / "selection.json", selection)
    baseline_metrics = evaluate(baseline, splits, device, "baseline", args.output)
    improved_metrics = evaluate(selected, splits, device, "selected", args.output)
    exported = package(selected, args.output, splits["validation"]["x"], selection)
    report = {
        "baseline": baseline_metrics,
        "selected": improved_metrics,
        "selection": selection,
        "onnx_verification": exported,
        "provenance": provenance,
        "trials": len(trials),
        "selection_role": "reused within-session development validation",
        "diagnostic_used_for_selection": False,
        "independent_test_available": False,
        "service_default_changed": False,
        "script_sha256": source_checksum,
        "fixed_features_sha256": digest(args.output / "fixed-features.npz"),
        "method": args.method,
        "torch": torch.__version__,
        "device": str(device),
        "limitations": [
            "Same recording sessions in train and validation; heavily reused development split.",
            "Diagnostic alum-03 is already known, not an independent test.",
            "No operation-quality or teacher-score accuracy target; TLC has no validation support.",
            "Probabilities and acceptance thresholds have no independent calibration validation.",
        ],
    }
    write_json(args.output / "report.json", report)
    print(
        json.dumps(
            {
                "baseline": {r: baseline_metrics[r]["accuracy"] for r in ROLES},
                "selected": {r: improved_metrics[r]["accuracy"] for r in ROLES},
                "selection": selection,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
