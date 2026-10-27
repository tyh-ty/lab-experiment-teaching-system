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
    labels = [{"id": "weighing", "inference_enabled": True},
              {"id": "tlc_plate", "inference_enabled": False},
              {"id": "background", "inference_enabled": True}]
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
