"""Protect annotation, source isolation, and temporal evidence contracts."""

import json
from pathlib import Path

import numpy as np
import pytest
from real_lab_training import (
    assign_roles,
    build_windows,
    cache_key,
    decode_candidate_segments,
    load_annotations,
    validate_split_claim,
)


def manifest(tmp_path: Path, segments: list[dict] | None = None) -> Path:
    data = {
        "schema_version": 1,
        "labels": [
            {"id": "background", "name": "背景"},
            {"id": "weigh", "name": "称量"},
        ],
        "videos": [{"id": "one", "filename": "one.mp4", "group_id": "session-one"}],
        "segments": segments
        or [
            {"video_id": "one", "start_s": 0, "end_s": 8, "label": "weigh"},
            {"video_id": "one", "start_s": 10, "end_s": 18, "label": "weigh"},
        ],
    }
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_annotations_assign_stable_ids_and_retain_outcomes(tmp_path):
    path = manifest(tmp_path)
    data = load_annotations(path)
    assert data["segments"][0]["id"] == "one:000"
    assert data["segments"][1]["id"] == "one:001"


@pytest.mark.parametrize(
    "change",
    [
        {"start_s": float("nan")},
        {"end_s": -1},
        {"label": "unknown"},
        {"video_id": "missing"},
    ],
)
def test_invalid_annotation_fails_before_training(tmp_path, change):
    row = {"video_id": "one", "start_s": 0, "end_s": 8, "label": "weigh"}
    row.update(change)
    with pytest.raises(ValueError):
        load_annotations(manifest(tmp_path, [row]))


def test_overlapping_and_duplicate_video_annotations_are_rejected(tmp_path):
    path = manifest(
        tmp_path,
        [
            {"video_id": "one", "start_s": 0, "end_s": 8, "label": "weigh"},
            {"video_id": "one", "start_s": 7, "end_s": 12, "label": "weigh"},
        ],
    )
    with pytest.raises(ValueError, match="overlap"):
        load_annotations(path)
    data = json.loads(path.read_text())
    data["videos"].append(dict(data["videos"][0]))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        load_annotations(path)


def test_validation_holds_out_whole_episodes_and_keeps_singletons_in_training(tmp_path):
    data = load_annotations(manifest(tmp_path))
    roles = assign_roles(data)
    assert roles == {"one:000": "train", "one:001": "validation"}
    data["segments"] = data["segments"][:1]
    assert set(assign_roles(data).values()) == {"train"}


def test_same_session_is_never_presented_as_an_independent_test():
    rows = [{"group_id": "same", "role": "train"}, {"group_id": "same", "role": "test"}]
    with pytest.raises(ValueError, match="group"):
        validate_split_claim(rows)
    rows[1]["role"] = "diagnostic"
    assert validate_split_claim(rows) is False
    rows[1].update(group_id="new", role="test")
    assert validate_split_claim(rows) is True


def test_clips_use_only_observed_frames_inside_their_own_episode():
    times = np.arange(12, dtype=float)
    features = np.arange(24, dtype=np.float32).reshape(12, 2)
    segment = {"id": "s", "start_s": 3.0, "end_s": 9.0, "label": "weigh"}
    x, endpoints = build_windows(features, times, segment)
    assert endpoints.tolist() == [6.0, 7.0]
    assert x.shape == (2, 3, 2)
    assert x[0, :, 0].tolist() == [8, 10, 12]
    assert x[1, :, 0].tolist() == [10, 12, 14]
    altered = features.copy()
    altered[8:] = 999
    np.testing.assert_array_equal(build_windows(altered, times, segment)[0], x)


def test_missing_or_shifted_samples_are_not_silently_reindexed():
    segment = {"id": "s", "start_s": 0.0, "end_s": 10.0, "label": "weigh"}
    times = np.array([0, 1, 2, 3, 6, 7, 8, 9], dtype=float)
    x, endpoints = build_windows(np.zeros((len(times), 2), np.float32), times, segment)
    assert endpoints.tolist() == [3.0, 8.0]
    assert len(x) == 2
    with pytest.raises(ValueError, match="increasing"):
        build_windows(np.zeros((3, 2)), np.array([1.0, 1.0, 2.0]), segment)


def test_cache_identity_includes_video_weights_and_transform_protocol():
    key = cache_key("video", "weights", "protocol")
    assert key != cache_key("video-other", "weights", "protocol")
    assert key != cache_key("video", "weights-other", "protocol")
    assert key != cache_key("video", "weights", "protocol-other")


def test_low_confidence_or_margin_creates_unknown_and_breaks_segments():
    probabilities = np.array(
        [[0.05, 0.95], [0.1, 0.9], [0.48, 0.52], [0.05, 0.95], [0.1, 0.9]]
    )
    labels = [{"id": "background", "name": "背景"}, {"id": "weigh", "name": "称量"}]
    decoded, segments = decode_candidate_segments(np.arange(5.0), probabilities, labels)
    assert decoded == ["weigh", "weigh", "unknown", "weigh", "weigh"]
    assert [(row["start_s"], row["end_s"]) for row in segments] == [
        (0.0, 1.0),
        (3.0, 4.0),
    ]
    assert all(row["score"] is None for row in segments)


def test_disabled_class_remains_unknown_even_with_high_confidence():
    labels = [
        {"id": "background", "name": "背景"},
        {"id": "plate", "name": "薄层板", "inference_enabled": False},
    ]
    decoded, segments = decode_candidate_segments(
        np.arange(3.0), np.array([[0.01, 0.99]] * 3), labels
    )
    assert decoded == ["unknown"] * 3
    assert segments == []


def test_saved_candidate_round_trips_and_rejects_corrupted_assets(tmp_path):
    import torch
    from real_lab_training import PROTOCOL, digest, load_candidate
    from safetensors.torch import save_file
    from vla_probe_model import TemporalHead, probabilities

    torch.manual_seed(1)
    model = TemporalHead(4, 2, hidden_size=2).eval()
    save_file(model.state_dict(), str(tmp_path / "head.safetensors"))
    np.savez(tmp_path / "normalization.npz", mean=np.zeros(4), std=np.ones(4))
    config = {
        "protocol": PROTOCOL,
        "feature_size": 4,
        "hidden_size": 2,
        "labels": [{"id": "background"}, {"id": "action"}],
        "head_sha256": digest(tmp_path / "head.safetensors"),
        "normalization_sha256": digest(tmp_path / "normalization.npz"),
        "backbone_sha256": "weights",
        "scoring_enabled": False,
    }
    (tmp_path / "head-config.json").write_text(json.dumps(config))
    restored, mean, std, _ = load_candidate(tmp_path, "weights")
    samples = np.ones((2, 3, 4), dtype=np.float32)
    np.testing.assert_allclose(
        probabilities(model, samples), probabilities(restored, (samples - mean) / std)
    )
    with pytest.raises(ValueError, match="backbone"):
        load_candidate(tmp_path, "other")
    with (tmp_path / "normalization.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="hash"):
        load_candidate(tmp_path, "weights")


def test_training_support_disables_unvalidated_singleton_without_hiding_it():
    from real_lab_training import label_support

    labels = [{"id": "common"}, {"id": "singleton"}]
    updated = label_support(labels, np.array([0] * 8 + [1]), np.array([0] * 3))
    assert updated[0]["inference_enabled"] is True
    assert updated[1]["inference_enabled"] is False
    assert updated[1]["training_windows"] == 1
    assert "inference_enabled" not in labels[1]


def test_timeline_requires_no_annotations_and_preserves_input_role(tmp_path):
    import torch
    from real_lab_training import make_timelines
    from vla_probe_model import TemporalHead

    model = TemporalHead(4, 2, hidden_size=2).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.classifier[-1].bias[1] = 10
    data = {
        "labels": [{"id": "background"}, {"id": "weigh"}],
        "videos": [{"id": "input", "source_role": "unlabelled-input"}],
    }
    record = {
        "features": np.ones((6, 4), np.float32),
        "times": np.arange(6.0),
        "sha256": "source",
        "duration_s": 6.0,
    }
    make_timelines(model, data, {"input": record}, np.zeros(4), np.ones(4), tmp_path)
    result = json.loads((tmp_path / "timelines/input/timeline.json").read_text())
    assert result["source_role"] == "unlabelled-input"
    assert result["scoring_enabled"] is False
    assert result["segments"][0]["start_s"] == 2.0
    assert result["segments"][0]["score"] is None
    assert "segments" not in data  # No gold action labels supplied to inference.


def test_real_decoder_cache_round_trip_and_corruption_fail_loudly(tmp_path):
    import cv2
    import torch
    from real_lab_training import extract_features

    video = tmp_path / "frames.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (48, 32))
    assert writer.isOpened()
    for index in range(20):
        writer.write(np.full((32, 48, 3), index * 10, np.uint8))
    writer.release()

    class StubBackbone(torch.nn.Module):
        def forward(self, batch):
            return torch.zeros((len(batch), 768))

    cached = extract_features(
        video, StubBackbone(), torch.device("cpu"), tmp_path / "cache", "weights"
    )
    assert cached["times"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert cached["features"].shape == (5, 1536)
    reused = extract_features(
        video, None, torch.device("cpu"), tmp_path / "cache", "weights"
    )
    np.testing.assert_array_equal(reused["features"], cached["features"])
    cache_path = Path(cached["cache"])
    np.savez(
        cache_path,
        features=np.full((5, 1536), np.nan),
        times=np.arange(5.0),
        duration=5.0,
    )
    with pytest.raises(ValueError, match="cached"):
        extract_features(
            video, None, torch.device("cpu"), tmp_path / "cache", "weights"
        )


def test_training_orchestration_writes_reloadable_ungraded_candidate(
    tmp_path, monkeypatch
):
    import argparse

    import lab_operation_image_probe
    import real_lab_training as training
    import torch

    path = manifest(
        tmp_path,
        [
            {"video_id": "one", "start_s": 0, "end_s": 9, "label": "background"},
            {"video_id": "one", "start_s": 12, "end_s": 21, "label": "background"},
            {"video_id": "one", "start_s": 24, "end_s": 33, "label": "weigh"},
            {"video_id": "one", "start_s": 36, "end_s": 45, "label": "weigh"},
        ],
    )
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"stub-backbone")
    monkeypatch.setattr(
        lab_operation_image_probe, "load_backbone", lambda *_: torch.nn.Identity()
    )
    raw = np.repeat(
        np.where(np.arange(46) < 24, -1.0, 1.0)[:, None], 1536, axis=1
    ).astype(np.float32)
    monkeypatch.setattr(
        training,
        "extract_features",
        lambda *_: {
            "features": raw,
            "times": np.arange(46.0),
            "duration_s": 46.0,
            "sha256": "source",
            "cache": "stub",
        },
    )
    output = tmp_path / "candidate"
    args = argparse.Namespace(
        annotations=path,
        output=output,
        weights=weights,
        source_dir=tmp_path,
        cache=tmp_path / "cache",
        epochs=2,
        seed=1,
    )
    training.run(args)
    report = json.loads((output / "report.json").read_text())
    assert report["independent_test_available"] is False
    assert report["scoring_enabled"] is False
    assert report["metrics"]["diagnostic"] is None
    assert (output / "annotations.json").read_bytes() == path.read_bytes()
    assert (output / "backbone.safetensors").read_bytes() == weights.read_bytes()
    restored, mean, std, config = training.load_candidate(
        output, training.digest(weights)
    )
    assert mean.shape == std.shape == (1536,)
    assert restored.training is False
    assert all(label["inference_enabled"] for label in config["labels"])
    with pytest.raises(FileExistsError):
        training.run(args)
