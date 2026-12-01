"""Decode-time causality and ungraded timeline safeguards."""

import hashlib
import inspect
import json

import cv2
import numpy as np
import pytest
from predict_pendulum_rgb_video import (
    ACTION_IDS,
    VideoClock,
    choose_context,
    digest,
    merge_segments,
    prediction_row,
    sample_observations,
    validate_candidate,
)
from real_lab_training import image_views


class FakeCapture:
    def __init__(self, pts):
        self.pts = iter(pts)
        self.current = None

    def read(self):
        try:
            self.current = next(self.pts)
        except StopIteration:
            return False, None
        return True, np.zeros((2, 2, 3), np.uint8)

    def get(self, key):
        assert key == cv2.CAP_PROP_POS_MSEC
        return self.current


def test_sampler_uses_actual_pts_and_rejects_duplicate_timestamps():
    clock = VideoClock()
    rows = list(sample_observations(FakeCapture([2500, 2600, 2700, 2910]), clock))
    np.testing.assert_allclose([r[1] for r in rows], [0, 0.2, 0.41])
    assert clock.origin_pts_s == 2.5
    assert clock.last_pts_s == 2.91
    with pytest.raises(ValueError, match="strictly increasing"):
        list(sample_observations(FakeCapture([0, 0]), VideoClock()))


def test_context_does_not_use_future_observations_or_video_mean():
    times = np.arange(40) * 0.2
    indices, startup = choose_context(times, 16)
    np.testing.assert_array_equal(indices, [1, 4, 7, 10, 13, 16])
    assert not startup and (indices <= 16).all()
    times[17:] += 100
    np.testing.assert_array_equal(choose_context(times, 16)[0], indices)
    early, padded = choose_context(np.asarray([0, 0.21]), 1)
    np.testing.assert_array_equal(early, [0, 0, 0, 0, 0, 1])
    assert padded


def test_large_timestamp_gap_is_rejected_in_sampler_and_context():
    with pytest.raises(ValueError, match="timestamp gap"):
        list(sample_observations(FakeCapture([0, 200, 100000]), VideoClock()))
    with pytest.raises(ValueError, match="too sparse"):
        choose_context(np.asarray([0, 0.2, 100.0]), 2)


def test_segments_never_fill_unobserved_gaps():
    config = {"action_ids": ACTION_IDS, "labels": [str(i) for i in range(6)]}
    rows = [
        prediction_row(
            np.asarray([0.9, 0.02, 0.02, 0.02, 0.02, 0.02]),
            config,
            time,
            time,
            np.zeros(6, int),
            np.zeros(6),
            True,
        )
        for time in (0.0, 0.2, 100.0)
    ]
    with pytest.raises(ValueError, match="Unobserved gap"):
        merge_segments(rows, 100.1)
    with pytest.raises(ValueError, match="Unobserved gap"):
        merge_segments(rows[:2], 100.0)


def test_uncertain_predictions_and_actual_segment_times_remain_ungraded():
    config = {"action_ids": ACTION_IDS, "labels": [str(i) for i in range(6)]}
    rows = []
    for time, p in [
        (0.03, [0.9, 0.02, 0.02, 0.02, 0.02, 0.02]),
        (0.26, [0.8, 0.04, 0.04, 0.04, 0.04, 0.04]),
        (0.48, [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]),
    ]:
        rows.append(
            prediction_row(
                np.asarray(p),
                config,
                time,
                time + 5,
                np.zeros(6, int),
                np.zeros(6),
                True,
            )
        )
    segments = merge_segments(rows, 0.61)
    assert [(r["actionId"], r["start"], r["end"]) for r in segments] == [
        ("prepare", 0.03, 0.48),
        ("unknown", 0.48, 0.61),
    ]
    assert all(r["score"] is None and r["requires_review"] for r in segments)


def test_candidate_hash_validation_detects_tampering(tmp_path):
    for filename in ("head.onnx", "head.safetensors", "backbone.safetensors"):
        (tmp_path / filename).write_bytes(filename.encode())
    config = {
        "arm": "rgb",
        "action_ids": ACTION_IDS,
        "labels": [str(i) for i in range(6)],
        "onnx_sha256": digest(tmp_path / "head.onnx"),
        "state_sha256": digest(tmp_path / "head.safetensors"),
        "backbone_sha256": digest(tmp_path / "backbone.safetensors"),
        "image_views_code_sha256": hashlib.sha256(
            inspect.getsource(image_views).encode()
        ).hexdigest(),
        "rgb_extraction_batch_frames": 32,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    validate_candidate(tmp_path, tmp_path / "backbone.safetensors")
    (tmp_path / "head.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_candidate(tmp_path, tmp_path / "backbone.safetensors")
