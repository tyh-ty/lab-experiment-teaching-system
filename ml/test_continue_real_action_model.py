"""Continuation must inherit the installed action network, never a ViT."""

import numpy as np
import pytest
import torch
from continue_real_action_model import (
    action_windows,
    frozen_state_equal,
    inherit_action_model,
    perception_mask,
)
from train_pendulum_action_model import TemporalActionNet


def original_state():
    torch.manual_seed(7)
    model = TemporalActionNet(
        np.zeros((1, 285, 1), np.float32),
        np.ones((1, 285, 1), np.float32),
        6,
        use_motion_branch=True,
    )
    return {name: value.clone() for name, value in model.state_dict().items()}


def test_only_last_output_layer_is_replaced_and_original_layers_are_copied():
    state = original_state()
    model = inherit_action_model(state, 13, seed=1)
    for name, value in state.items():
        if name.startswith("classifier.3."):
            continue
        assert torch.equal(model.state_dict()[name], value), name
    assert model.classifier[-1].out_features == 13
    assert model.use_motion_branch is True
    assert {name for name, p in model.named_parameters() if p.requires_grad} == {
        "classifier.0.weight",
        "classifier.0.bias",
        "classifier.3.weight",
        "classifier.3.bias",
    }


def test_missing_original_backbone_weights_fail_instead_of_random_initialization():
    state = original_state()
    del state["temporal.0.weight"]
    with pytest.raises(RuntimeError):
        inherit_action_model(state, 13, seed=1)


def test_frozen_layers_and_normalization_remain_identical_after_head_training():
    state = original_state()
    model = inherit_action_model(state, 3, seed=1).eval()
    x = torch.randn((2, 285, 12))
    before = model.encode_features(x).detach().clone()
    optimizer = torch.optim.SGD(model.classifier.parameters(), lr=0.01)
    optimizer.zero_grad()
    model(x).sum().backward()
    optimizer.step()
    assert frozen_state_equal(model, state)
    torch.testing.assert_close(model.encode_features(x), before, rtol=0, atol=0)
    with torch.no_grad():
        model.feature_mean.add_(1)
    assert not frozen_state_equal(model, state)


def test_12_frame_windows_are_causal_guarded_and_do_not_cross_gaps():
    times = np.arange(0, 8, 0.1)
    raw = np.repeat(np.arange(len(times))[:, None], 285, axis=1).astype(np.float32)
    row = {"start_s": 1.0, "end_s": 6.0}
    x, ends = action_windows(raw, times, row)
    assert x.shape[1:] == (285, 12)
    assert ends[0] == pytest.approx(3.1)
    assert ends[-1] < 5.0
    assert x[0, 0, 0] == 20 and x[0, 0, -1] == 31
    changed = raw.copy()
    changed[60:] = -999
    np.testing.assert_array_equal(action_windows(changed, times, row)[0], x)
    broken = times.copy()
    broken[30:] += 0.5
    _, broken_ends = action_windows(raw, broken, row)
    assert not any(3.5 <= t <= 4.5 for t in broken_ends)


def test_empty_or_shape_mismatched_action_features_fail():
    with pytest.raises(ValueError):
        action_windows(
            np.zeros((5, 284)), np.arange(5.0), {"start_s": 0.0, "end_s": 5.0}
        )


def test_no_body_hands_or_equipment_evidence_is_not_a_semantic_action():
    x = np.zeros((4, 285, 12), np.float32)
    x[1, 258, :] = 1
    x[2, [3, 7, 11, 15], :] = 0.9
    x[3, 260, :] = 0.8
    assert perception_mask(x).tolist() == [False, True, True, True]


def test_original_equipment_channels_and_nms_are_preserved():
    from continue_real_action_model import object_frame
    from train_pendulum_action_model import ACTION_OBJECT_LABELS

    output = np.zeros((1, 9, 2), np.float32)
    output[0, :4, :] = np.array([[320, 320], [320, 320], [100, 100], [100, 100]])
    output[0, 8, :] = [0.9, 0.7]  # Same stopwatch box, lower duplicate suppressed.

    class Detector:
        def get_inputs(self):
            return [type("Input", (), {"name": "images"})()]

        def run(self, *_):
            return [output]

    config = {
        "input": {"padValue": 114},
        "defaultConfidenceThreshold": 0.2,
        "classes": [{"prompt": label} for label in ACTION_OBJECT_LABELS],
        "nms": {"iouThreshold": 0.45},
    }
    result = object_frame(np.zeros((640, 640, 3), np.uint8), Detector(), config)
    assert result.shape == (25,)
    np.testing.assert_allclose(result[20:], [0.9, 0.5, 0.5, 100 / 640, 100 / 640])
    assert not result[:20].any()


def test_actual_frozen_embedding_training_changes_only_the_original_classifier():
    from continue_real_action_model import train_classifier

    state = original_state()
    model = inherit_action_model(state, 2, seed=1)
    initial_classifier = model.classifier[0].weight.detach().clone()
    x = np.random.default_rng(1).normal(size=(8, 285, 12)).astype(np.float32)
    split = {"x": x, "y": np.array([0, 1] * 4)}
    result = train_classifier(
        model, {"train": split, "validation": split}, epochs=2, seed=1
    )
    assert result["best_epoch"] in {1, 2}
    assert frozen_state_equal(model, state)
    assert not torch.equal(initial_classifier, model.classifier[0].weight)


def test_empty_optional_diagnostic_predictions_do_not_crash():
    from continue_real_action_model import probabilities

    model = inherit_action_model(original_state(), 3)
    assert probabilities(model, np.empty((0, 285, 12), np.float32)).shape == (0, 3)


def test_equipment_cache_pins_all_frames_and_ignores_unverified_legacy(
    tmp_path, monkeypatch
):
    import continue_real_action_model as continuation
    import cv2

    frames = tmp_path / "frames_5fps"
    frames.mkdir()
    for index in range(6):
        cv2.imwrite(
            str(frames / f"frame_{index:06d}.jpg"), np.zeros((16, 16, 3), np.uint8)
        )
    np.savez(
        tmp_path / "action_object_features_5fps.npz", features=np.full((6, 25), 99)
    )
    calls = []

    def encoded(image, *_):
        calls.append(1)
        return np.full(25, image.mean(), np.float32)

    monkeypatch.setattr(continuation, "object_frame", encoded)
    target = tmp_path / "verified/objects.npz"
    first, checksum = continuation.equipment_features(tmp_path, None, {}, target)
    assert not first.any() and len(calls) == 6  # Does not trust the legacy cache.
    continuation.equipment_features(tmp_path, None, {}, target)
    assert len(calls) == 6
    # Modify an interior frame absent from the former first/middle/last spot checks.
    cv2.imwrite(str(frames / "frame_000001.jpg"), np.full((16, 16, 3), 80, np.uint8))
    changed, new_checksum = continuation.equipment_features(tmp_path, None, {}, target)
    assert len(calls) == 12 and new_checksum != checksum and changed[1, 0] == 80
    with target.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        continuation.equipment_features(tmp_path, None, {}, target)
