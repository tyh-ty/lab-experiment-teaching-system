"""Safety contracts for controlled continuation of the original action model."""

import copy
import hashlib
import json
from argparse import Namespace

import finetune_real_action_model as finetune
import numpy as np
import pytest
import torch
from continue_real_action_model import PROTOCOL, arrays, inherit_action_model
from real_lab_training import digest, load_annotations, write_json
from safetensors.torch import save_file
from train_pendulum_action_model import TemporalActionNet


@pytest.fixture(autouse=True)
def cpu_budget():
    torch.set_num_threads(2)


def original_state():
    torch.manual_seed(7)
    model = TemporalActionNet(
        np.zeros((1, 285, 1), np.float32),
        np.ones((1, 285, 1), np.float32),
        6,
        use_motion_branch=True,
    )
    return copy.deepcopy(model.state_dict())


def split(seed=1, count=8):
    x = np.random.default_rng(seed).normal(size=(count, 285, 12)).astype(np.float32)
    if count:
        x[0] = 0  # No perception must remain in the all-window denominator.
    return {"x": x, "y": np.arange(count, dtype=np.int64) % 2}


@pytest.mark.parametrize("arm", ["partial", "head-control"])
def test_trainable_layers_and_frozen_parameters_after_real_optimizer_steps(arm):
    model = inherit_action_model(original_state(), 2, 1)
    before = copy.deepcopy(model.state_dict())
    names = finetune.configure_arm(model, arm)
    prefixes = ("classifier.",) + (
        ("temporal.3.", "motion_temporal.3.") if arm == "partial" else ()
    )
    assert set(names) == {
        n for n, _ in model.named_parameters() if n.startswith(prefixes)
    }
    fit = finetune.train_arm(model, split(), split(2), epochs=2, seed=4)
    assert fit["best_epoch"] in {0, 1, 2}
    assert len(fit["epochs"]) == 2
    for name, tensor in model.state_dict().items():
        if not name.startswith(prefixes):
            assert torch.equal(tensor, before[name]), name
    # Exercise an optimizer step independently of validation fallback.
    finetune.configure_arm(model, arm)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    model.eval()
    optimizer.zero_grad()
    model(torch.from_numpy(split()["x"])).sum().backward()
    optimizer.step()
    assert any(not torch.equal(model.state_dict()[n], before[n]) for n in names)
    for name, value in before.items():
        if not name.startswith(prefixes):
            assert torch.equal(model.state_dict()[name], value), name


def test_validation_only_selection_diagnostic_poison_and_deterministic_ties():
    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("diagnostic accessed during selection")

    scores = {"baseline": 0.4, "head-control": 0.3, "partial": 0.2}
    assert finetune.choose_candidate(scores) == "baseline"
    scores.update({"partial": 0.4, "head-control": 0.4})
    assert finetune.choose_candidate(scores) == "baseline"
    scores.update({"partial": 0.5, "head-control": 0.5})
    assert finetune.choose_candidate(scores) == "head-control"
    model = inherit_action_model(original_state(), 2)
    finetune.configure_arm(model, "partial")
    # Training API deliberately accepts only train and validation, not diagnostic.
    splits = {"train": split(), "validation": split(2), "diagnostic": Poison()}
    finetune.train_arm(model, splits["train"], splits["validation"], epochs=1, seed=1)
    with pytest.raises(ValueError, match="finite"):
        finetune.choose_candidate({**scores, "partial": float("nan")})


def test_class_weighting_uses_train_counts_only_and_max_normalization():
    weights = finetune.class_weights(np.array([0, 0, 0, 0, 1]), 3)
    np.testing.assert_allclose(weights, [0.5, 1, 0])


def test_empty_validation_fails_before_optimizer():
    model = inherit_action_model(original_state(), 2)
    finetune.configure_arm(model, "head-control")
    with pytest.raises(ValueError, match="validation"):
        finetune.train_arm(model, split(), split(count=0), epochs=1, seed=1)


def synthetic_baseline(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline"
    cache = tmp_path / "feature-cache"
    baseline.mkdir()
    cache.mkdir()
    write_json(baseline / "detector-config.json", {"original": True})
    detector_config_hash = digest(baseline / "detector-config.json")
    object_config_hash = hashlib.sha256(
        json.dumps({"original": True}, sort_keys=True).encode()
    ).hexdigest()
    state = original_state()
    torch.save(state, baseline / "initial-action-state.pt")
    monkeypatch.setattr(
        finetune, "BASE_SHA256", digest(baseline / "initial-action-state.pt")
    )
    model = inherit_action_model(state, 2)
    save_file(model.state_dict(), str(baseline / "action.safetensors"))
    videos = [
        {"id": f"video-{i}", "filename": f"video-{i}.mp4", "group_id": "same-session"}
        for i in range(8)
    ]
    annotations = {
        "schema_version": 1,
        "labels": [{"id": "a"}, {"id": "b"}],
        "videos": videos,
        "diagnostic_videos": ["video-0"],
        "segments": [
            {
                "video_id": video["id"],
                "label": "a" if i % 2 else "b",
                "start_s": 0,
                "end_s": 6,
            }
            for i, video in enumerate(videos)
        ],
    }
    write_json(baseline / "annotations.json", annotations)
    records, entries, audit_entries = {}, [], []
    for i, video in enumerate(videos):
        path = cache / f"{video['id']}.npz"
        raw = np.random.default_rng(i).normal(size=(61, 285)).astype(np.float32)
        times = np.arange(61) / 10
        np.savez_compressed(path, features=raw, times=times)
        objects = cache / f"{video['id']}-objects.npz"
        np.savez_compressed(objects, features=np.zeros((31, 25), np.float32))
        checksum = digest(objects)
        identity = {
            "source": "a" * 64,
            "pose": "b" * 64,
            "hands": "c" * 64,
            "rgb_frame_manifest": "d" * 64,
            "equipment_cache_sha256": checksum,
            "detector": finetune.DETECTOR_SHA256,
            "detector_config": detector_config_hash,
            "protocol": PROTOCOL,
        }
        metadata = {
            "identity": identity,
            "equipment_cache_provenance": checksum,
            "samples": 61,
            "last_observed_time_s": 6.0,
            "cache": str(path),
        }
        write_json(path.with_suffix(".json"), metadata)
        write_json(
            objects.with_suffix(".json"),
            {
                "identity": {
                    "frame_manifest_sha256": "d" * 64,
                    "detector_sha256": finetune.DETECTOR_SHA256,
                    "config_sha256": object_config_hash,
                    "decoder_protocol": "original-five-equipment-channels-v1",
                },
                "cache_sha256": checksum,
            },
        )
        entries.append({**video, **metadata})
        records[video["id"]] = {**metadata, "features": raw, "times": times}
        audit_entries.append(
            {
                "video_id": video["id"],
                "combined_cache": str(path),
                "sha256": digest(path),
                "frames": len(times),
                "source_csv_and_rgb_hashes_verified": True,
                "combined_features_rebuilt_exactly_equal": True,
            }
        )
    data = load_annotations(baseline / "annotations.json")
    splits = arrays(data, records)
    report = {
        "base_checkpoint_sha256": finetune.BASE_SHA256,
        "annotation_sha256": digest(baseline / "annotations.json"),
        "protocol": PROTOCOL,
        "labels": annotations["labels"],
        "source_and_feature_records": entries,
        "metrics": {
            role: {"samples": len(splits[role]["y"])}
            for role in ("train", "validation", "diagnostic")
        },
    }
    report["metrics"]["validation"].update(
        finetune.evaluate(model, splits["validation"], data["labels"])["all_windows"]
    )
    write_json(baseline / "training-report.json", report)
    write_json(baseline / "annotation-audit.json", {"segments": splits["audit"]})
    write_json(
        baseline / "action-config.json",
        {
            "protocol": PROTOCOL,
            "labels": annotations["labels"],
            "input": {
                "feature_size": 285,
                "sequence_length": 12,
                "fps": 10,
                "layout": "BCT",
            },
            "state_sha256": digest(baseline / "action.safetensors"),
        },
    )
    audit = tmp_path / "cache-audit.json"
    write_json(
        audit,
        {
            "status": "passed",
            "protocol": PROTOCOL,
            "baseline_report_sha256": digest(baseline / "training-report.json"),
            "records": audit_entries,
        },
    )
    return Namespace(
        baseline_dir=baseline, cache_audit=audit, output=tmp_path / "run", seed=1
    )


@pytest.mark.parametrize(
    "corruption",
    [
        "identity",
        "features",
        "objects",
        "audit",
        "missing-audit",
        "audit-flag",
        "audit-ids",
        "objects-metadata",
        "features-shape",
        "annotations",
        "checkpoint",
        "warmstart",
        "label-order",
        "window-audit",
    ],
)
def test_bad_cache_or_unbound_audit_fails_closed(tmp_path, monkeypatch, corruption):
    args = synthetic_baseline(tmp_path, monkeypatch)
    cache = tmp_path / "feature-cache"
    if corruption == "identity":
        path = cache / "video-0.json"
        record = json.loads(path.read_text())
        record["identity"]["source"] = "0" * 64
        write_json(path, record)
    elif corruption == "features":
        with (cache / "video-0.npz").open("ab") as stream:
            stream.write(b"corruption")
    elif corruption == "objects":
        with (cache / "video-0-objects.npz").open("ab") as stream:
            stream.write(b"corruption")
    elif corruption == "audit":
        record = json.loads(args.cache_audit.read_text())
        record["baseline_report_sha256"] = "0" * 64
        write_json(args.cache_audit, record)
    elif corruption == "missing-audit":
        args.cache_audit.unlink()
    elif corruption in {"audit-flag", "audit-ids"}:
        record = json.loads(args.cache_audit.read_text())
        if corruption == "audit-flag":
            record["records"][0]["combined_features_rebuilt_exactly_equal"] = False
        else:
            record["records"].pop()
        write_json(args.cache_audit, record)
    elif corruption == "objects-metadata":
        path = cache / "video-0-objects.json"
        record = json.loads(path.read_text())
        record["identity"]["config_sha256"] = "0" * 64
        write_json(path, record)
    elif corruption == "features-shape":
        path = cache / "video-0.npz"
        np.savez_compressed(
            path, features=np.zeros((61, 284), np.float32), times=np.arange(61) / 10
        )
        record = json.loads(args.cache_audit.read_text())
        record["records"][0]["sha256"] = digest(path)
        write_json(args.cache_audit, record)
    elif corruption in {"annotations", "checkpoint", "warmstart"}:
        name = {
            "annotations": "annotations.json",
            "checkpoint": "initial-action-state.pt",
            "warmstart": "action.safetensors",
        }[corruption]
        with (args.baseline_dir / name).open("ab") as stream:
            stream.write(b"corruption")
    elif corruption == "label-order":
        path = args.baseline_dir / "action-config.json"
        record = json.loads(path.read_text())
        record["labels"].reverse()
        write_json(path, record)
    else:
        write_json(args.baseline_dir / "annotation-audit.json", {"segments": []})
    with pytest.raises((ValueError, FileNotFoundError)):
        finetune.run(args)
    assert (
        json.loads((args.output / "run-status.json").read_text())["status"] == "failed"
    )
    assert not (args.output / "selected").exists()


def test_minimal_synthetic_run_exports_only_selected_and_diagnostic_once(
    tmp_path, monkeypatch
):
    args = synthetic_baseline(tmp_path, monkeypatch)
    monkeypatch.setattr(finetune, "EPOCHS", 1)
    calls = []
    original_evaluate = finetune.evaluate

    def observed(model, split, labels):
        if len(split["y"]) == 6:  # One diagnostic episode = six guarded windows.
            calls.append(1)
        return original_evaluate(model, split, labels)

    monkeypatch.setattr(finetune, "evaluate", observed)
    finetune.run(args)
    report = json.loads((args.output / "training-report.json").read_text())
    assert report["independent_test_available"] is False
    assert report["automatic_deployment_allowed"] is False
    assert len(calls) == 1
    assert report["export"]["validation_samples"] == 3
    assert report["export"]["random_samples"] == 8
    assert report["export"]["strict_reload_equal"] is True
    assert report["metrics"]["diagnostic"]["all_windows"]["samples"] == 6
    assert len(list(args.output.rglob("*.onnx"))) == 1
    assert len(list((args.output / "timelines").glob("*/timeline.json"))) == 8
    assert (args.output / "selected/action.safetensors").is_file()
    for arm in ("head-control", "partial"):
        assert (args.output / arm / "best.safetensors").is_file()
        record = json.loads((args.output / arm / "epochs.json").read_text())
        assert set(record["state_changed_vs_warmstart"]) == set(original_state())
    assert (
        json.loads((args.output / "run-status.json").read_text())["status"]
        == "completed"
    )
    with pytest.raises(FileExistsError):
        finetune.run(args)
    assert (
        json.loads((args.output / "run-status.json").read_text())["status"]
        == "completed"
    )


def test_count_drift_and_empty_val_rejected(tmp_path, monkeypatch):
    args = synthetic_baseline(tmp_path, monkeypatch)
    data = load_annotations(args.baseline_dir / "annotations.json")
    report = json.loads((args.baseline_dir / "training-report.json").read_text())
    records, _ = finetune.load_records(
        report, data, args.baseline_dir / "training-report.json", args.cache_audit
    )
    splits = arrays(data, records)
    report["metrics"]["validation"]["samples"] += 1
    with pytest.raises(ValueError, match="count"):
        finetune.validate_splits(splits, report, 2)


def test_metrics_retain_unobservable_samples_and_separate_coverage():
    model = inherit_action_model(original_state(), 2)
    inputs = split()
    result = finetune.evaluate(model, inputs, [{"id": "a"}, {"id": "b"}])
    assert result["all_windows"]["samples"] == 8
    assert result["perception"]["missing"] >= 1
    assert result["perception"]["present"] + result["perception"]["missing"] == 8
