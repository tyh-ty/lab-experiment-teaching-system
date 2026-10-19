"""Regression tests for the frozen-backbone experiment's data and training contract."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from vla_probe_backbone import freeze_module, load_prefix_weights
from vla_probe_data import (
    build_samples,
    cache_signature,
    load_manifest,
    prepare_manifest,
    read_segments,
)
from vla_probe_model import TemporalHead, classification_metrics, fit_head, standardize


def make_data(tmp_path, *, overlap=False):
    entries = []
    for split, source in (
        ("train", "BV1aaaaaaaaa"),
        ("validation", "BV1bbbbbbbbb"),
        ("test", "BV1ccccccccc"),
    ):
        directory = tmp_path / split
        frames = directory / "frames_5fps"
        frames.mkdir(parents=True)
        for index in range(51):
            (frames / f"frame_{index:04d}.jpg").write_bytes(b"image")
        annotations = directory / "action_segments.csv"
        with annotations.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["start_s", "end_s", "step_label"])
            writer.writerows([(0, 4, "测量摆长"), (5, 10, "记录摆线长度")])
        entries.append(
            {
                "id": split,
                "sourceId": "BV1aaaaaaaaa" if overlap else source,
                "split": split,
                "directory": split,
                "annotationSha256": hashlib.sha256(
                    annotations.read_bytes()
                ).hexdigest(),
            }
        )
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"schemaVersion": 1, "datasets": entries}), encoding="utf-8"
    )
    return path


def test_source_overlap_fails_before_feature_extraction(tmp_path):
    with pytest.raises(ValueError, match="source.*split"):
        load_manifest(make_data(tmp_path, overlap=True), tmp_path)


def test_annotation_change_is_rejected(tmp_path):
    path = make_data(tmp_path)
    (tmp_path / "train/action_segments.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="annotation.*hash"):
        load_manifest(path, tmp_path)


def test_prepare_reads_chinese_utf8_manifest_and_preserves_roles(tmp_path):
    fixture = make_data(tmp_path)
    entries = json.loads(fixture.read_text())["datasets"]
    benchmark_dir = tmp_path / "ml/benchmarks"
    benchmark_dir.mkdir(parents=True)
    # Source names must identify the original video; fixture frame folders are renamed too.
    for entry in entries:
        old = tmp_path / entry["directory"]
        new = tmp_path / entry["sourceId"]
        old.rename(new)
        entry["directory"] = new.name
    training = {
        "builtInDatasets": [entries[0]],
        "extraDatasets": [{**entries[1], "role": "validation"}],
    }
    benchmark = {
        "description": "中文实验",
        "datasets": [
            {**entries[2], "roles": {"model1": "independent-test"}},
            {**entries[0], "roles": {"model1": "seen-source-test"}},
        ],
    }
    (benchmark_dir / "simple-pendulum-model1-training-v3.json").write_text(
        json.dumps(training, ensure_ascii=False), encoding="utf-8"
    )
    (benchmark_dir / "simple-pendulum-v1.json").write_text(
        json.dumps(benchmark, ensure_ascii=False), encoding="utf-8"
    )
    output = tmp_path / "prepared.json"
    prepare_manifest(tmp_path, output)
    assert [entry["split"] for entry in load_manifest(output, tmp_path)] == [
        "train",
        "validation",
        "test",
    ]


def test_samples_never_cross_labels_or_annotation_gaps(tmp_path):
    manifest = load_manifest(make_data(tmp_path), tmp_path)
    samples = build_samples(
        manifest, frames_per_clip=3, window_seconds=1.2, stride_seconds=1
    )
    assert {sample["split"] for sample in samples} == {"train", "validation", "test"}
    assert {sample["label_id"] for sample in samples} == {1, 5}
    for sample in samples:
        assert len(sample["frames"]) == 3
        assert sample["end_s"] - sample["start_s"] == pytest.approx(1.0)
        assert sample["end_s"] < 4 or sample["start_s"] >= 5
        assert all(Path(frame).is_file() for frame in sample["frames"])


@pytest.mark.parametrize(
    "text",
    [
        "0,2,实验步骤1",
        "0,nan,测量摆长",
        "2,1,测量摆长",
        "0,3,测量摆长\n2,4,测量摆球直径",
    ],
)
def test_invalid_or_ordinal_annotations_are_not_silently_remapped(tmp_path, text):
    path = tmp_path / "labels.csv"
    path.write_text("start_s,end_s,step_label\n" + text, encoding="utf-8")
    with pytest.raises(ValueError):
        read_segments(path)


def test_missing_frame_fails_instead_of_shifting_sample_time(tmp_path):
    manifest = load_manifest(make_data(tmp_path), tmp_path)
    for path in (tmp_path / "train/frames_5fps").glob("*.jpg"):
        path.unlink()
    with pytest.raises(FileNotFoundError):
        build_samples(manifest)


def test_explicit_alternate_frame_directory(tmp_path):
    path = make_data(tmp_path)
    document = json.loads(path.read_text())
    (tmp_path / "train/frames_5fps").rename(tmp_path / "train/operation_frames_5fps")
    document["datasets"][0]["framesDirectory"] = "operation_frames_5fps"
    path.write_text(json.dumps(document), encoding="utf-8")
    samples = build_samples(load_manifest(path, tmp_path))
    assert any("operation_frames_5fps" in sample["frames"][0] for sample in samples)


def test_clips_have_enough_initial_history_for_12_frame_baseline(tmp_path):
    manifest = load_manifest(make_data(tmp_path), tmp_path)
    samples = build_samples(manifest)
    assert all(sample["end_s"] >= 1.1 for sample in samples)
    for sample in samples:
        segment_start = 0.0 if sample["label_id"] == 1 else 5.0
        assert sample["end_s"] - 1.1 >= segment_start - 1e-6


def test_cache_invalidates_when_image_or_protocol_changes(tmp_path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"first")
    protocol = {"model_revision": "abc", "prompt": "observe", "size": 512}
    first = cache_signature(frame, protocol)
    frame.write_bytes(b"second")
    assert cache_signature(frame, protocol) != first
    assert cache_signature(frame, {**protocol, "prompt": "new"}) != cache_signature(
        frame, protocol
    )


def test_standardization_uses_training_statistics_only():
    train = np.array([[[0.0, 2.0]], [[2.0, 2.0]]], dtype=np.float32)
    validation = np.array([[[101.0, 2.0]]], dtype=np.float32)
    normalized, mean, std = standardize(train)
    assert np.isfinite(normalized).all()
    assert np.allclose(mean, [1, 2])
    assert np.allclose((validation - mean) / std, [[[100, 0]]])


def test_metrics_include_unsupported_classes_and_reject_bad_input():
    metrics = classification_metrics([0, 0, 1], [0, 1, 1], class_count=3)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert len(metrics["per_class"]) == 3
    assert metrics["per_class"][2]["support"] == 0
    with pytest.raises(ValueError):
        classification_metrics([0], [3], class_count=3)


def test_only_small_head_is_trained_and_checkpoint_uses_validation():
    torch.set_num_threads(1)
    rng = np.random.default_rng(7)
    labels = np.tile(np.arange(2), 20)
    x = rng.normal(0, 0.03, (40, 3, 4)).astype(np.float32)
    x += labels[:, None, None] * 3
    original = x.copy()
    model, history = fit_head(
        x[:30],
        labels[:30],
        x[30:],
        labels[30:],
        class_count=2,
        epochs=35,
        seed=7,
        learning_rate=0.02,
    )
    assert isinstance(model, TemporalHead)
    assert history["selection_split"] == "validation"
    assert history["trainable_scope"] == "head-only"
    assert history["best_validation"]["accuracy"] > 0.9
    assert np.array_equal(x, original)
    assert sum(p.numel() for p in model.parameters()) < 100_000


def test_training_rejects_nonfinite_features_or_missing_class():
    x = np.zeros((4, 3, 4), np.float32)
    labels = np.array([0, 1, 0, 1])
    broken = x.copy()
    broken[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_head(broken, labels, x, labels, class_count=2, epochs=1)
    with pytest.raises(ValueError, match="class"):
        fit_head(x, np.zeros(4, dtype=int), x, labels, class_count=2, epochs=1)


def test_backbone_is_eval_and_has_no_trainable_parameters():
    backbone = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.5))
    freeze_module(backbone)
    assert not backbone.training
    assert all(not parameter.requires_grad for parameter in backbone.parameters())
    x = torch.ones(1, 4)
    assert torch.equal(backbone(x), backbone(x))


def test_vla_prefix_loading_is_strict_and_does_not_accept_missing_weights(tmp_path):
    from safetensors.torch import save_file

    module = torch.nn.Linear(2, 2)
    prefix = "model.vlm_with_expert.vlm.model."
    checkpoint = tmp_path / "weights.safetensors"
    save_file(
        {
            prefix + "weight": torch.ones(2, 2),
            prefix + "bias": torch.zeros(2),
            "model.action_out_proj.weight": torch.ones(4, 4),
        },
        str(checkpoint),
    )
    load_prefix_weights(module, checkpoint)
    assert torch.equal(module.weight, torch.ones(2, 2))
    save_file({prefix + "weight": torch.ones(2, 2)}, str(checkpoint))
    with pytest.raises(RuntimeError, match="Missing key"):
        load_prefix_weights(module, checkpoint)
