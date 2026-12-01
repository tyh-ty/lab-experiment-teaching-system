"""Check isolated time splits, unknown exposure, and checkpoint metric scope."""

import copy

import numpy as np
import pytest
import torch
from adapt_known_pendulum_source import (
    adaptation_loss,
    read_public_records,
    selection_key,
    split_user_rows,
    user_metrics,
    validate_annotations,
)


def annotations():
    return {
        "training_permission": "research_known_source_adaptation_only",
        "teacher_confirmed": False,
        "segments": [
            {"start_s": a, "end_s": b, "label_id": label}
            for a, b, label in [
                (2, 11.8, "measure_diameter"),
                (14.5, 34.5, "measure_length"),
                (52.5, 75.5, "measure_length"),
                (98.2, 99.8, "release_timing"),
                (99.8, 143, "observe_timing"),
                (150, 195, "unknown"),
            ]
        ],
    }


def test_actual_context_frames_are_disjoint_and_short_release_is_train_only():
    times = np.arange(996) / 5
    rows, audit = split_user_rows(times, annotations())
    train_frames = {i for r in rows["train"] for i in r["context_indices"]}
    validation_frames = {i for r in rows["validation"] for i in r["context_indices"]}
    assert not train_frames.intersection(validation_frames)
    assert any(
        r.get("exclusion_reason") == "context observation shared with validation"
        for r in rows["excluded"]
    )
    assert {
        r["event_id"] for r in rows["train"] if r["label_id"] == "measure_length"
    } == {1}
    assert {
        r["event_id"] for r in rows["validation"] if r["label_id"] == "measure_length"
    } == {2}
    assert any(r["label_id"] == "release_timing" for r in rows["train"])
    assert not any(r["label_id"] == "release_timing" for r in rows["validation"])
    assert audit["minimum_endpoint_gap_s"] == 3.6


def test_split_refuses_missing_supported_class_instead_of_relabeling():
    data = annotations()
    data["segments"][0]["end_s"] = 4
    with pytest.raises(ValueError, match="too short"):
        split_user_rows(np.arange(996) / 5, data)


def test_permission_and_record_labels_cannot_be_silently_changed():
    data = annotations()
    data["training_permission"] = "general_training"
    with pytest.raises(ValueError, match="permission"):
        validate_annotations(data)
    data = annotations()
    data["segments"][-1]["label_id"] = "record"
    with pytest.raises(ValueError, match="Unsupported"):
        validate_annotations(data)


def test_unknown_rejections_do_not_dominate_known_class_selection():
    known_p = np.array([[0.01, 0.95, 0.01, 0.01, 0.01, 0.01]], np.float32)
    many_unknown = np.repeat(np.full((1, 6), 1 / 6, np.float32), 1000, axis=0)
    short = user_metrics(np.array([1, -1]), np.concatenate([known_p, many_unknown[:1]]))
    long = user_metrics(
        np.array([1] + [-1] * 1000), np.concatenate([known_p, many_unknown])
    )
    assert selection_key(short) == selection_key(long) == (1.0, 1.0)
    assert long["unknown_false_acceptance_rate"] == 0


def test_unknown_exposure_trains_towards_uniform_not_prepare_or_record():
    scores = torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        requires_grad=True,
    )
    logp = scores.log_softmax(1)
    teacher = logp[:1].detach().exp()
    loss, terms = adaptation_loss(
        logp, torch.tensor([0]), teacher, torch.tensor([1, -1])
    )
    loss.backward()
    assert np.isfinite(terms["unknown_uniform_kl"])
    assert scores.grad[2, 0] > 0
    assert bool((scores.grad[2, 1:] < 0).all())


def test_public_rgb_cache_tampering_is_rejected(tmp_path):
    cache = tmp_path / "rgb.npy"
    np.save(cache, np.zeros((20, 1536), np.float32))
    audit = {
        "records": [
            {
                "role": "train",
                "id": "sample",
                "cache": str(cache),
                "cache_sha256": "0" * 64,
                "frames_directory": str(tmp_path / "frames"),
            }
        ]
    }
    with pytest.raises(ValueError, match="RGB cache hash"):
        read_public_records(copy.deepcopy(audit), "train")
