"""Tests for SafetyYOLO per-class IoU-NMS and causal RGB centering (no future-frame leakage)."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np

from emotion_safety import SafetyYOLO


def _make_yolo_with_fake_output(raw_output: np.ndarray) -> SafetyYOLO:
    detector = SafetyYOLO.__new__(SafetyYOLO)
    detector.sess = MagicMock()
    detector.sess.run.return_value = [raw_output[None, :, :]]
    return detector


def test_safety_yolo_nms_suppresses_overlapping_same_class_and_keeps_distinct_objects():
    raw = np.zeros((6, 8400), dtype=np.float32)
    # Candidate 0: gloves at (100, 100, 80x80), conf=0.92
    raw[:, 0] = [100.0, 100.0, 80.0, 80.0, 0.92, 0.05]
    # Candidate 1: overlapping duplicate gloves at (104, 102, 80x80), conf=0.81 -> should be suppressed
    raw[:, 1] = [104.0, 102.0, 80.0, 80.0, 0.81, 0.04]
    # Candidate 2: adjacent second glove at (300, 100, 80x80), conf=0.85 -> should be kept
    raw[:, 2] = [300.0, 100.0, 80.0, 80.0, 0.85, 0.02]
    # Candidate 3: cup overlapping candidate 0 at (100, 100, 80x80), conf=0.88 -> different class, must be kept
    raw[:, 3] = [100.0, 100.0, 80.0, 80.0, 0.05, 0.88]

    detector = _make_yolo_with_fake_output(raw)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    dets = detector.detect(frame, nms_thresh=0.45)

    assert len(dets) == 3
    gloves = [d for d in dets if d["label"] == "防护手套"]
    cups = [d for d in dets if d["label"] == "水杯/饮料瓶"]
    assert len(gloves) == 2
    assert {g["confidence"] for g in gloves} == {0.92, 0.85}
    assert len(cups) == 1
    assert cups[0]["confidence"] == 0.88


def test_causal_rgb_centering_has_zero_future_frame_leakage(monkeypatch):
    import importlib
    import types

    ml_dir = Path(__file__).resolve().parents[1] / "ml"
    if str(ml_dir) not in sys.path:
        sys.path.insert(0, str(ml_dir))
    # Stub heavy optional ML imports not needed for testing pure numpy window_inputs.
    monkeypatch.setitem(
        sys.modules,
        "lab_operation_image_probe",
        types.SimpleNamespace(load_backbone=lambda *a, **kw: None),
    )
    sys.modules.pop("improve_pendulum_action_model", None)
    mod = importlib.import_module("improve_pendulum_action_model")

    rng = np.random.default_rng(42)
    base_rgb = rng.normal(size=(12, 8)).astype(np.float32)
    future_rgb = rng.normal(loc=50.0, scale=10.0, size=(20, 8)).astype(np.float32)
    # Keep all query timestamps strictly within the prefix frames [0, len(base_rgb) - 1].
    times = np.array([0, 2, 5, 8, 11], dtype=np.float32) / float(mod.RGB_FPS)
    windows = rng.normal(size=(len(times), 4, 6)).astype(np.float32)

    arm = {"rgb": True, "skeleton": True, "center": True}
    short_video = {"rgb": base_rgb, "times": times, "windows": windows}
    extended_video = {
        "rgb": np.concatenate([base_rgb, future_rgb], axis=0),
        "times": times,
        "windows": windows,
    }

    out_short = mod.window_inputs(short_video, arm)
    out_extended = mod.window_inputs(extended_video, arm)
    np.testing.assert_allclose(out_short, out_extended, rtol=1e-6, atol=1e-6)


def test_predict_universal_video_causal_centering_matches_training(monkeypatch):
    import importlib
    import types

    ml_dir = Path(__file__).resolve().parents[1] / "ml"
    if str(ml_dir) not in sys.path:
        sys.path.insert(0, str(ml_dir))
    monkeypatch.setitem(
        sys.modules,
        "lab_operation_image_probe",
        types.SimpleNamespace(load_backbone=lambda *a, **kw: None),
    )
    sys.modules.pop("predict_universal_video", None)
    pred = importlib.import_module("predict_universal_video")

    rng = np.random.default_rng(7)
    base_rgb = rng.normal(size=(12, 8)).astype(np.float32)
    future_rgb = rng.normal(loc=40.0, scale=5.0, size=(15, 8)).astype(np.float32)
    times = np.array([0, 3, 6, 11], dtype=np.float32) / float(pred.RGB_FPS)

    out_short = pred.window_inputs(base_rgb, times)
    out_extended = pred.window_inputs(np.concatenate([base_rgb, future_rgb], axis=0), times)
    np.testing.assert_allclose(out_short, out_extended, rtol=1e-6, atol=1e-6)
