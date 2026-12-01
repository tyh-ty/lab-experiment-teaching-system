"""Universal whole-video recognition contracts, using synthetic features only."""

import numpy as np
import pytest
from improve_pendulum_action_model import ARMS
from improve_pendulum_action_model import window_inputs as training_inputs
from predict_universal_video import (
    DEFAULT_BLEND_WEIGHT,
    MINIMUM_SEGMENT_SECONDS,
    blend_probabilities,
    iter_timestamped_rgb_frames,
    recognize,
    restrict,
    sharpen,
    to_observations,
    window_inputs,
    window_times,
)

ACTIONS = ["background", "weigh", "heat"]


def probabilities(rows):
    return np.asarray(rows, dtype=np.float64)


def test_serving_inputs_match_the_training_layout():
    rgb = np.random.default_rng(1).normal(size=(50, 1536)).astype(np.float32)
    times = window_times(len(rgb))
    expected = training_inputs({"rgb": rgb, "times": times}, ARMS["rgb_centered"])
    np.testing.assert_array_equal(window_inputs(rgb, times), expected)


def test_actions_outside_the_experiment_cannot_be_predicted():
    masked = restrict(probabilities([[0.1, 0.7, 0.2]]), ACTIONS, ["heat"])
    assert masked[0, 1] == 0
    assert masked.argmax() == 2
    assert masked.sum() == pytest.approx(1)


def test_long_confident_run_becomes_one_observation():
    rows = probabilities([[0.0, 0.9, 0.1]] * 8)
    times = 1.2 + np.arange(8) * 0.5
    found = to_observations(rows, times, ACTIONS)
    assert [(item["label"], item["start"], item["end"]) for item in found] == [("weigh", 0.7, 4.7)]


def test_short_runs_background_and_uncertain_windows_are_not_evidence():
    times = 1.2 + np.arange(12) * 0.5
    # 短于当前最短段要求的动作、背景段、置信度低于当前门限的窗口都不产生证据。
    # 长度按 MINIMUM_SEGMENT_SECONDS 推导，避免把某个具体常数抄进测试。
    short = max(1, int(np.ceil(MINIMUM_SEGMENT_SECONDS / 0.5)) - 1)
    rows = probabilities([[0.9, 0.1, 0.0]] * 4 + [[0.0, 0.9, 0.1]] * short
                         + [[0.34, 0.33, 0.33]] * (12 - 4 - short))
    assert to_observations(rows, times, ACTIONS) == []


def test_video_too_short_for_a_window_has_no_observations():
    assert recognize(np.zeros((0, 3)), np.zeros(0), ACTIONS, ["weigh"]) == []


def test_blend_probabilities_and_instant_v3_rollback():
    p_v3 = probabilities([[0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
    p_dino = probabilities([[0.1, 0.2, 0.7], [0.2, 0.7, 0.1]])
    # Rollback w=0 returns exact p_v3 without sharpening distortion
    p_rb, w_rb = blend_probabilities(p_v3, p_dino, weight_dino=0.0, temperature=0.9)
    assert w_rb == 0.0
    np.testing.assert_allclose(p_rb, p_v3)

    # Default research parameter w=0.58
    p_58, w_58 = blend_probabilities(p_v3, p_dino, weight_dino=DEFAULT_BLEND_WEIGHT, temperature=0.9)
    assert w_58 == pytest.approx(0.58)
    expected = sharpen(0.42 * p_v3 + 0.58 * p_dino, 0.9)
    np.testing.assert_allclose(p_58, expected)


def test_blend_redox_bg_adaptive_decay_protects_high_bg_video():
    # High mean background (>= 0.40) decays effective weight to 0.0 (pure v3)
    p_v3_high_bg = probabilities([[0.45, 0.35, 0.20]] * 10)
    p_dino = probabilities([[0.10, 0.10, 0.80]] * 10)
    p_out, w_eff = blend_probabilities(p_v3_high_bg, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=True)
    assert w_eff == 0.0
    np.testing.assert_allclose(p_out, p_v3_high_bg)


def fake_video(monkeypatch, timestamps):
    import cv2

    class Capture:
        position = -1
        released = False

        def isOpened(self):
            return True

        def read(self):
            self.position += 1
            if self.position >= len(timestamps):
                return False, None
            return True, np.full((2, 2, 3), self.position, np.uint8)

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_MSEC:
                return timestamps[self.position] * 1000
            if prop == cv2.CAP_PROP_FPS:
                return 1000  # Known bogus WebM metadata must never determine elapsed time.
            raise AssertionError(prop)

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    return capture


def test_vfr_sampling_uses_pts_with_causal_hold_and_normalized_origin(monkeypatch):
    capture = fake_video(monkeypatch, [4.0, 4.1, 4.35, 4.61])
    frames = list(iter_timestamped_rgb_frames("vfr.webm"))
    assert [int(frame[0, 0, 0]) for frame in frames] == [0, 1, 2, 2]
    assert capture.released


@pytest.mark.parametrize("timestamps", [[0, 0], [0.2, 0.1], [0, float("nan")], []])
def test_unreliable_timestamps_fail_and_release_decoder(monkeypatch, timestamps):
    capture = fake_video(monkeypatch, timestamps)
    with pytest.raises(ValueError):
        list(iter_timestamped_rgb_frames("broken.webm"))
    assert capture.released


def test_cfr_sampling_preserves_exact_grid_frames(monkeypatch):
    fake_video(monkeypatch, [i / 25 for i in range(26)])
    frames = list(iter_timestamped_rgb_frames("cfr.mp4"))
    assert [int(frame[0, 0, 0]) for frame in frames] == [0, 5, 10, 15, 20, 25]
