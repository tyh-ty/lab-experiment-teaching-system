import importlib

import numpy as np
import pytest


def test_context_mapping_is_causal_and_rejects_unsupported_sampling():
    module = importlib.import_module("predict_experiment_video")
    times = np.arange(61) / 10
    indices = module.context_indices(times, 51)
    assert len(indices) == 6
    assert np.all(times[::2][indices] <= times[51])
    assert times[51] - times[::2][indices[0]] <= 3.200001
    with pytest.raises(ValueError):
        module.context_indices(np.array([0, 0.1, 0.8]), 2)


def test_unknown_disabled_and_background_never_become_scored_actions():
    module = importlib.import_module("predict_experiment_video")
    labels = [
        {"id": "weighing", "inference_enabled": True},
        {"id": "tlc_plate", "inference_enabled": False},
        {"id": "background", "inference_enabled": True},
    ]
    config = {"labels": labels, "minimum_confidence": 0.65, "minimum_margin": 0.15}
    assert module.accept_label(np.array([0.8, 0.1, 0.1]), config) == "weighing"
    assert module.accept_label(np.array([0.1, 0.8, 0.1]), config) == "unknown"
    assert module.accept_label(np.array([0.4, 0.3, 0.3]), config) == "unknown"
    assert module.accept_label(np.array([0.1, 0.1, 0.8]), config) == "background"


def test_segments_do_not_bridge_unknown_or_decode_gaps():
    module = importlib.import_module("predict_experiment_video")
    rows = [
        {"time": 3, "label": "weighing", "confidence": 0.9},
        {"time": 3.5, "label": "weighing", "confidence": 0.8},
        {"time": 4, "label": "unknown", "confidence": 0.4},
        {"time": 4.5, "label": "weighing", "confidence": 0.9},
        {"time": 8, "label": "weighing", "confidence": 0.9},
    ]
    segments = module.merge_observations(rows, 8.2)
    assert len(segments) == 3
    assert segments[0]["start"] == 3
    assert segments[0]["end"] == 4
    assert segments[-1]["end"] == 8.2
    assert all(segment.get("score") is None for segment in segments)


def test_replay_contains_the_observed_context_and_never_future_frames():
    module = importlib.import_module("predict_experiment_video")
    segments = module.merge_observations(
        [
            {
                "time": 3.1,
                "contextStart": 0,
                "contextEnd": 3.1,
                "label": "weighing",
                "confidence": 0.9,
            },
            {
                "time": 3.6,
                "contextStart": 0.4,
                "contextEnd": 3.6,
                "label": "weighing",
                "confidence": 0.8,
            },
        ],
        4,
    )
    assert len(segments) == 1
    assert segments[0]["start"] == 0
    assert segments[0]["end"] == 3.6
    assert segments[0]["decisionTime"] == 3.1


def test_sampling_uses_observed_decoder_clock_and_normalizes_origin():
    module = importlib.import_module("predict_experiment_video")

    class Capture:
        def __init__(self, timestamps):
            self.timestamps, self.index = timestamps, -1

        def read(self):
            self.index += 1
            return (
                (True, self.index)
                if self.index < len(self.timestamps)
                else (False, None)
            )

        def get(self, _property):
            return self.timestamps[self.index]

    sampled = list(
        module.sample_observed_frames(
            Capture([150000, 150033, 150080, 150125, 150167, 150210]), 0
        )
    )
    assert [frame for frame, _time in sampled] == [0, 3, 5]
    assert np.allclose([time for _frame, time in sampled], [0, 0.125, 0.210])
    with pytest.raises(ValueError):
        list(module.sample_observed_frames(Capture([0, 0]), 0))
