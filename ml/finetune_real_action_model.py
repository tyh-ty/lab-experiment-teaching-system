"""Fixed CPU head-control/partial continuation; never deploys or replaces assets.

Requires an independent, exact rebuilt-cache audit. Only validation macro-F1
selects checkpoints and the final candidate; diagnostic is evaluated once after
selection. Both arms retain the original 285x12 two-branch TemporalActionNet.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from continue_real_action_model import (
    BASE_SHA256,
    DETECTOR_SHA256,
    PROTOCOL,
    ROOT,
    arrays,
    emit_timelines,
    inherit_action_model,
    perception_mask,
    probabilities,
    session,
)
from real_lab_training import digest, label_support, load_annotations, write_json
from safetensors.torch import load_file, save_file
from vla_probe_model import classification_metrics

EPOCHS = 40
ARMS = ("head-control", "partial")
ROLES = ("train", "validation", "diagnostic")
INPUT = {"feature_size": 285, "sequence_length": 12, "fps": 10, "layout": "BCT"}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def project_path(value: str) -> Path:
    path = Path(value.replace("\\", "/"))
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_records(
    report: dict[str, Any],
    data: dict[str, Any],
    report_path: Path,
    audit_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read only bound caches; never infer identity or silently rebuild inputs."""
    audit = read_json(audit_path)
    require(
        audit.get("status") == "passed"
        and audit.get("protocol") == PROTOCOL
        and audit.get("baseline_report_sha256") == digest(report_path),
        "Independent cache audit status/protocol/baseline report checksum mismatch",
    )
    detector_config_path = report_path.parent / "detector-config.json"
    detector_config_hash = digest(detector_config_path)
    object_config_hash = hashlib.sha256(
        json.dumps(read_json(detector_config_path), sort_keys=True).encode()
    ).hexdigest()
    entries = report["source_and_feature_records"]
    audited = {row["video_id"]: row for row in audit["records"]}
    expected_ids = {row["id"] for row in data["videos"]}
    require(
        len(entries) == len(expected_ids) == len(audited) == len(audit["records"])
        and {row["id"] for row in entries} == expected_ids == set(audited),
        "Cache audit/source record video identity mismatch",
    )
    records, inputs = {}, []
    videos = {row["id"]: row for row in data["videos"]}
    for entry in entries:
        uid = entry["id"]
        path = project_path(entry["cache"])
        metadata_path = path.with_suffix(".json")
        metadata = read_json(metadata_path)
        identity = entry["identity"]
        verified = audited[uid]
        checksum = digest(path)
        require(
            project_path(verified["combined_cache"]) == path
            and verified.get("sha256") == checksum
            and verified.get("frames") == entry["samples"]
            and verified.get("source_csv_and_rgb_hashes_verified") is True
            and verified.get("combined_features_rebuilt_exactly_equal") is True,
            f"Independent rebuilt cache checksum/verification mismatch: {uid}",
        )
        require(
            metadata.get("identity") == identity
            and metadata.get("equipment_cache_provenance")
            == entry["equipment_cache_provenance"]
            == identity["equipment_cache_sha256"]
            and metadata.get("samples") == entry["samples"]
            and metadata.get("last_observed_time_s") == entry["last_observed_time_s"]
            and project_path(metadata["cache"]) == path
            and identity.get("protocol") == PROTOCOL
            and identity.get("detector") == DETECTOR_SHA256
            and identity.get("detector_config") == detector_config_hash
            and entry["filename"] == videos[uid]["filename"]
            and entry["group_id"] == videos[uid]["group_id"],
            f"Feature cache metadata identity mismatch: {uid}",
        )
        for key in (
            "source",
            "pose",
            "hands",
            "rgb_frame_manifest",
            "equipment_cache_sha256",
            "detector",
            "detector_config",
        ):
            value = identity.get(key, "")
            require(
                isinstance(value, str)
                and len(value) == 64
                and all(c in "0123456789abcdef" for c in value),
                f"Invalid source feature hash: {uid}/{key}",
            )
        if "cache_sha256" in metadata:
            require(
                metadata["cache_sha256"] == checksum, f"Cache checksum mismatch: {uid}"
            )
        object_path = path.with_name(f"{uid}-objects.npz")
        object_metadata_path = object_path.with_suffix(".json")
        objects_meta = read_json(object_metadata_path)
        object_hash = digest(object_path)
        object_identity = objects_meta["identity"]
        require(
            objects_meta.get("cache_sha256")
            == object_hash
            == identity["equipment_cache_sha256"]
            and object_identity.get("frame_manifest_sha256")
            == identity["rgb_frame_manifest"]
            and object_identity.get("detector_sha256") == DETECTOR_SHA256
            and object_identity.get("config_sha256") == object_config_hash
            and object_identity.get("decoder_protocol")
            == "original-five-equipment-channels-v1",
            f"Objects cache checksum/identity mismatch: {uid}",
        )
        with np.load(object_path, allow_pickle=False) as archive:
            objects = archive["features"]
        require(
            objects.ndim == 2
            and objects.shape[1] == 25
            and len(objects) > 0
            and np.isfinite(objects).all(),
            f"Invalid objects cache: {uid}",
        )
        with np.load(path, allow_pickle=False) as archive:
            raw, times = archive["features"], archive["times"]
        require(
            times.ndim == 1
            and len(times) > 0
            and raw.shape == (len(times), 285)
            and raw.dtype == np.float32
            and len(times) == entry["samples"]
            and np.isfinite(raw).all()
            and np.isfinite(times).all()
            and (np.diff(times) > 0).all()
            and float(times[-1]) == entry["last_observed_time_s"],
            f"Invalid aligned finite feature cache: {uid}",
        )
        records[uid] = {**entry, "features": raw, "times": times}
        inputs.append(
            {
                "video_id": uid,
                "identity": identity,
                "cache": str(path),
                "cache_sha256": checksum,
                "metadata_sha256": digest(metadata_path),
                "objects_sha256": object_hash,
                "objects_metadata_sha256": digest(object_metadata_path),
                "samples": len(times),
            }
        )
    return records, inputs


def validate_splits(
    splits: dict[str, Any], report: dict[str, Any], classes: int
) -> None:
    for role in ROLES:
        split = splits[role]
        x, y = split["x"], split["y"]
        expected = (report["metrics"].get(role) or {}).get("samples", 0)
        require(len(y) == expected, f"Baseline {role} window count mismatch")
        require(
            x.shape == (len(y), 285, 12)
            and len(split["rows"]) == len(y)
            and np.isfinite(x).all()
            and y.ndim == 1
            and ((y >= 0) & (y < classes)).all(),
            f"Invalid {role} arrays",
        )
    require(len(splits["train"]["y"]) > 0, "Empty train split")
    require(
        len(splits["validation"]["y"]) >= 3, "validation needs at least three windows"
    )


def configure_arm(model: Any, arm: str) -> list[str]:
    require(arm in ARMS, "Unknown fixed arm")
    prefixes = ("classifier.",) + (
        ("temporal.3.", "motion_temporal.3.") if arm == "partial" else ()
    )
    names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
        if parameter.requires_grad:
            names.append(name)
    # Frozen and late branch dropout remain off in BOTH arms. Same head dropout.
    model.eval()
    return names


def class_weights(train_y: np.ndarray, classes: int) -> np.ndarray:
    """sqrt inverse training count, max-normalized; absent train labels get zero."""
    counts = np.bincount(train_y, minlength=classes)
    weights = np.zeros(classes, np.float32)
    present = counts > 0
    require(bool(present.any()), "Empty training labels")
    weights[present] = 1 / np.sqrt(counts[present])
    return weights / weights.max()


def evaluate(
    model: Any, split: dict[str, Any], labels: list[dict[str, Any]]
) -> dict[str, Any]:
    """All-window metrics first; perception coverage is never a selection filter."""
    present = perception_mask(split["x"])
    metric = None
    if len(split["y"]):
        metric = classification_metrics(
            split["y"],
            probabilities(model, split["x"]).argmax(1),
            class_count=len(labels),
        )
        for row, label in zip(metric["per_class"], labels, strict=True):
            row.update(label)
    return {
        "all_windows": metric,
        "perception": {
            "present": int(present.sum()),
            "missing": int((~present).sum()),
            "coverage": float(present.mean()) if len(present) else None,
            "excluded_from_metrics": 0,
        },
    }


def train_arm(
    model: Any,
    train: dict[str, Any],
    validation: dict[str, Any],
    *,
    epochs: int,
    seed: int,
    arm: str = "synthetic",
) -> dict[str, Any]:
    """No diagnostic argument exists. Use the same RNG/order and head LR in both arms."""
    require(epochs > 0, "Positive epochs required")
    for role, split in (("train", train), ("validation", validation)):
        require(
            len(split["y"]) > 0
            and split["x"].shape == (len(split["y"]), 285, 12)
            and np.isfinite(split["x"]).all(),
            f"Nonempty finite {role} required",
        )
    model.cpu()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    classes = model.classifier[-1].out_features
    weights = class_weights(train["y"], classes)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    head, branch = [], []
    trainable = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            trainable.append(name)
            (head if name.startswith("classifier.") else branch).append(parameter)
    groups = [{"params": head, "lr": 2e-4}]
    if branch:
        groups.append({"params": branch, "lr": 2e-5})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    initial = copy.deepcopy(model.state_dict())
    targets = torch.from_numpy(train["y"])
    best_score, best_state, best_epoch = -1.0, None, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.eval()
        model.classifier.train()
        loss_sum, samples = 0.0, 0
        for indices in torch.randperm(len(targets), generator=generator).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(
                model(torch.from_numpy(train["x"][indices.numpy()])), targets[indices]
            )
            require(bool(torch.isfinite(loss)), "Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head + branch, 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
            samples += len(indices)
        metric = classification_metrics(
            validation["y"],
            probabilities(model, validation["x"]).argmax(1),
            class_count=classes,
        )
        score = metric["macro_f1_all_classes"]
        require(np.isfinite(score), "Nonfinite validation score")
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / samples,
                "validation_macro_f1_all_classes": score,
            }
        )
        if epoch % 10 == 0 or epoch == epochs:
            print(
                f"{arm} epoch {epoch}/{epochs}: validation macro-F1(all)={score:.8f}",
                flush=True,
            )
        if score > best_score:  # Earliest epoch wins exact ties.
            best_score, best_state, best_epoch = (
                score,
                copy.deepcopy(model.state_dict()),
                epoch,
            )
    model.load_state_dict(best_state, strict=True)
    model.eval()
    changed = {
        name: not torch.equal(value, initial[name])
        for name, value in model.state_dict().items()
    }
    require(
        not any(value for name, value in changed.items() if name not in trainable),
        "Frozen branches/normalization changed",
    )
    return {
        "epochs": history,
        "best_epoch": best_epoch,
        "best_validation_macro_f1_all_classes": best_score,
        "selection_split": "validation",
        "epoch_tie_preference": "earliest",
        "seed": seed,
        "train_label_counts": np.bincount(train["y"], minlength=classes).tolist(),
        "class_weights": weights.tolist(),
        "class_weighting": "sqrt_inverse_count_max_normalized_train_only",
        "head_lr": 2e-4,
        "branch_lr": 2e-5,
        "weight_decay": 0.01,
        "grad_clip_norm": 1.0,
        "branch_dropout": "disabled_in_both_arms",
        "head_dropout": "original_0.20",
        "trainable_parameters": trainable,
        "state_changed_vs_warmstart": changed,
        "all_parameters_changed_vs_warmstart": {
            name: changed[name] for name, _ in model.named_parameters()
        },
        "frozen_parameters_and_normalization_exactly_unchanged": True,
    }


def choose_candidate(validation_scores: dict[str, float]) -> str:
    order = ("baseline", *ARMS)
    require(
        set(validation_scores) == set(order),
        "Exactly baseline and two fixed arms required",
    )
    require(
        all(np.isfinite(v) for v in validation_scores.values()), "Scores must be finite"
    )
    return max(order, key=lambda name: validation_scores[name])


def export_selected(
    model: Any,
    original: dict[str, Any],
    labels: list[dict[str, Any]],
    validation: dict[str, Any],
    output: Path,
    seed: int,
) -> dict[str, Any]:
    output.mkdir(exist_ok=False)
    weights = output / "action.safetensors"
    save_file(model.state_dict(), str(weights))
    reloaded = inherit_action_model(original, len(labels), seed)
    reloaded.load_state_dict(load_file(str(weights)), strict=True)
    require(
        all(
            torch.equal(v, reloaded.state_dict()[n])
            for n, v in model.state_dict().items()
        ),
        "Strict saved state reload mismatch",
    )
    reloaded.eval()
    probes = np.concatenate(
        (
            validation["x"][:3],
            np.random.default_rng(20261026)
            .normal(size=(8, 285, 12))
            .astype(np.float32),
        )
    )
    with torch.inference_mode():
        expected = reloaded(torch.from_numpy(probes)).numpy()
        np.testing.assert_array_equal(expected, model(torch.from_numpy(probes)).numpy())
    onnx = output / "action.onnx"
    torch.onnx.export(
        reloaded,
        torch.zeros((1, 285, 12)),
        onnx,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    observed = session(onnx).run(None, {"input": probes})[0]
    np.testing.assert_allclose(expected, observed, rtol=2e-4, atol=2e-4)
    write_json(
        output / "action-config.json",
        {
            "model_family": "TemporalActionNet",
            "protocol": PROTOCOL,
            "labels": labels,
            "input": INPUT,
            "output": f"{len(labels)} semantic logits; apply softmax",
            "scoring_enabled": False,
            "automatic_deployment_allowed": False,
            "onnx_sha256": digest(onnx),
            "state_sha256": digest(weights),
            "base_checkpoint_sha256": BASE_SHA256,
        },
    )
    return {
        "validation_samples": 3,
        "random_samples": 8,
        "random_seed": 20261026,
        "rtol": 2e-4,
        "atol": 2e-4,
        "max_abs_difference": float(np.abs(expected - observed).max()),
        "strict_reload_equal": True,
        "onnx_sha256": digest(onnx),
        "state_sha256": digest(weights),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Own a new output directory immediately; failures cannot masquerade as runs."""
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = output / "run-status.json"
    try:
        write_json(status, {"status": "running", "automatic_deployment_allowed": False})
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        baseline = args.baseline_dir.resolve()
        report_path = baseline / "training-report.json"
        report = read_json(report_path)
        annotations = baseline / "annotations.json"
        require(
            digest(annotations) == report["annotation_sha256"],
            "Annotations checksum mismatch",
        )
        require(report["protocol"] == PROTOCOL, "Baseline protocol mismatch")
        data = load_annotations(annotations)
        require(
            len(data["videos"]) == 8, "Exactly eight bound timeline videos required"
        )
        config = read_json(baseline / "action-config.json")
        ids = [row["id"] for row in data["labels"]]
        require(
            ids
            == [row["id"] for row in report["labels"]]
            == [row["id"] for row in config["labels"]]
            and config["protocol"] == PROTOCOL
            and config["input"] == INPUT,
            "Baseline label order/input metadata identity mismatch",
        )
        checkpoint = baseline / "initial-action-state.pt"
        require(
            digest(checkpoint) == BASE_SHA256 == report["base_checkpoint_sha256"],
            "Original checkpoint BASE_SHA256 mismatch",
        )
        warmstart_path = baseline / "action.safetensors"
        warmstart_hash = digest(warmstart_path)
        require(warmstart_hash == config["state_sha256"], "Warmstart checksum mismatch")
        original = torch.load(checkpoint, map_location="cpu", weights_only=True)
        warmstart = load_file(str(warmstart_path), device="cpu")
        model = inherit_action_model(original, len(ids), args.seed)
        model.load_state_dict(warmstart, strict=True)
        require(
            all(
                torch.equal(value, original[name])
                for name, value in warmstart.items()
                if not name.startswith("classifier.")
            ),
            "Warmstart branches/normalization differ from original checkpoint",
        )
        records, cache_inputs = load_records(
            report, data, report_path, args.cache_audit
        )
        splits = arrays(data, records)
        validate_splits(splits, report, len(ids))
        require(
            read_json(baseline / "annotation-audit.json")["segments"]
            == splits["audit"],
            "Original annotation split/window audit mismatch",
        )
        data["labels"] = label_support(
            data["labels"], splits["train"]["y"], splits["validation"]["y"]
        )
        labels = data["labels"]
        comparison = {
            "baseline": {
                role: evaluate(model, splits[role], labels)
                for role in ("train", "validation")
            }
        }
        for metric_name in ("accuracy", "macro_f1_all_classes"):
            require(
                np.isclose(
                    comparison["baseline"]["validation"]["all_windows"][metric_name],
                    report["metrics"]["validation"][metric_name],
                    rtol=1e-7,
                    atol=1e-9,
                ),
                f"Baseline validation {metric_name} reproduction mismatch",
            )
        scores = {
            "baseline": comparison["baseline"]["validation"]["all_windows"][
                "macro_f1_all_classes"
            ]
        }
        fits = {}
        # Only train and validation are handed to either arm. No diagnostic inspection.
        for arm in ARMS:
            candidate = inherit_action_model(original, len(ids), args.seed)
            candidate.load_state_dict(warmstart, strict=True)
            configure_arm(candidate, arm)
            print(f"Starting {arm}: {EPOCHS} epochs, cpu threads=2", flush=True)
            fit = train_arm(
                candidate,
                splits["train"],
                splits["validation"],
                epochs=EPOCHS,
                seed=args.seed,
                arm=arm,
            )
            arm_dir = output / arm
            arm_dir.mkdir()
            save_file(candidate.state_dict(), str(arm_dir / "best.safetensors"))
            # Assert best weights can actually be loaded strictly.
            candidate.load_state_dict(
                load_file(str(arm_dir / "best.safetensors")), strict=True
            )
            fit["best_weights_sha256"] = digest(arm_dir / "best.safetensors")
            write_json(arm_dir / "epochs.json", fit)
            write_csv(arm_dir / "epochs.csv", fit["epochs"])
            fits[arm] = fit
            comparison[arm] = {
                role: evaluate(candidate, splits[role], labels)
                for role in ("train", "validation")
            }
            scores[arm] = comparison[arm]["validation"]["all_windows"][
                "macro_f1_all_classes"
            ]
        selected = choose_candidate(scores)
        selected_path = (
            warmstart_path
            if selected == "baseline"
            else output / selected / "best.safetensors"
        )
        model.load_state_dict(load_file(str(selected_path)), strict=True)
        model.eval()
        # Exactly one diagnostic evaluation, after the selection decision is fixed.
        metrics = {
            **copy.deepcopy(comparison[selected]),
            "diagnostic": evaluate(model, splits["diagnostic"], labels),
        }
        export = export_selected(
            model,
            original,
            labels,
            splits["validation"],
            output / "selected",
            args.seed,
        )
        emit_timelines(model, data, records, output)
        comparison_rows = []
        for candidate_name, roles in comparison.items():
            for role, result in roles.items():
                metric = result["all_windows"]
                comparison_rows.append(
                    {
                        "candidate": candidate_name,
                        "role": role,
                        **{
                            key: metric[key]
                            for key in (
                                "samples",
                                "accuracy",
                                "macro_f1_all_classes",
                                "macro_f1_supported_classes",
                            )
                        },
                        "perception_coverage": result["perception"]["coverage"],
                        "selected": candidate_name == selected,
                    }
                )
        write_json(output / "comparison.json", comparison)
        write_csv(output / "comparison.csv", comparison_rows)
        result = {
            "model_family": "existing-project-TemporalActionNet",
            "protocol": PROTOCOL,
            "input": INPUT,
            "labels": labels,
            "device": "cpu",
            "cpu_threads": 2,
            "independent_test_available": False,
            "automatic_deployment_allowed": False,
            "scoring_enabled": False,
            "seed": args.seed,
            "epochs_per_arm": EPOCHS,
            "base_checkpoint": str(checkpoint),
            "base_checkpoint_sha256": digest(checkpoint),
            "warmstart": str(warmstart_path),
            "warmstart_sha256": warmstart_hash,
            "baseline_report_sha256": digest(report_path),
            "annotation_sha256": digest(annotations),
            "cache_audit": str(args.cache_audit.resolve()),
            "cache_audit_sha256": digest(args.cache_audit),
            "source_and_feature_records": cache_inputs,
            "source_features_sha256": hashlib.sha256(
                json.dumps(cache_inputs, sort_keys=True).encode()
            ).hexdigest(),
            "window_counts": {role: len(splits[role]["y"]) for role in ROLES},
            "fit": fits,
            "comparison": comparison,
            "selected": selected,
            "selection": {
                "split": "validation",
                "metric": "macro_f1_all_classes",
                "all_windows_including_missing_perception": True,
                "scores": scores,
                "tie_preference": ["baseline", *ARMS],
                "baseline_retained_as_candidate": True,
                "diagnostic_used": False,
                "diagnostic_evaluations": 1,
                "non_degradation": "validation metric only; not guaranteed on new sessions",
            },
            "metrics": metrics,
            "export": export,
            "limitations": [
                "Training and validation share recording sessions; this is not an independent test.",
                "Diagnostic is previously examined same-batch data, evaluated only for the final selected candidate.",
                "All annotated windows, including absent-perception samples, remain in metrics and selection.",
                "Perception coverage is reported separately; semantic logits are uncalibrated.",
                "No operation correctness, experimental success or safety grading is learned or emitted.",
                "Original five equipment channels and normalization are unchanged; close-up domain limitations remain.",
                "No automatic deployment is permitted; independent evaluation and human review are required.",
            ],
        }
        write_json(output / "training-report.json", result)
        write_json(output / "annotation-audit.json", {"segments": splits["audit"]})
        write_json(
            status,
            {
                "status": "completed",
                "selected": selected,
                "automatic_deployment_allowed": False,
            },
        )
        return result
    except BaseException as exc:
        write_json(
            status,
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "automatic_deployment_allowed": False,
            },
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=ROOT / "output/action-continue-20261026/verified/run-v1",
    )
    parser.add_argument(
        "--cache-audit",
        type=Path,
        default=ROOT / "output/action-finetune-20261026/cache-audit.json",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "output/action-finetune-20261026/run-v1"
    )
    parser.add_argument("--seed", type=int, default=20261026)
    result = run(parser.parse_args())
    print(
        json.dumps(
            {
                "selected": result["selected"],
                "validation_scores": result["selection"]["scores"],
                "automatic_deployment_allowed": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
