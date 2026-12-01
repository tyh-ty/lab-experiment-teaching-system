"""Causality, strict cache bounds and reload/ONNX contracts for pendulum packaging."""

import json

import numpy as np
import onnxruntime as ort
import pytest
import torch
from package_pendulum_rgb_candidate import (
    Candidate,
    Member,
    build_head,
    context_indices,
    digest,
    load_candidate,
    select_causal,
    summarize_numpy,
)
from safetensors.torch import save_file


def test_selection_ignores_centered_arms_and_test_scores():
    def row(arm, score):
        return {
            "arm": arm,
            "selection": score,
            "fold_macro_recall": [score, score],
            "test_accuracy": 1 - score,
        }

    best = select_causal(
        [row("rgb_centered", 1.0), row("rgb", 0.4), row("skeleton", 0.3)]
    )
    assert best["arm"] == "rgb"
    with pytest.raises(ValueError, match="mean source-fold"):
        select_causal(
            [{"arm": "rgb", "selection": 0.7, "fold_macro_recall": [0.2, 0.4]}]
        )


def test_context_is_causal_and_explicitly_pads_only_startup():
    chosen, padded = context_indices(np.asarray([1.1, 3.1, 4.0]), 21)
    assert padded == 1
    np.testing.assert_array_equal(chosen[0], [0, 0, 0, 0, 2, 5])
    assert (chosen <= np.asarray([5, 15, 20])[:, None]).all()
    with pytest.raises(ValueError, match="refusing end clamping"):
        context_indices(np.asarray([4.2]), 21)


def test_future_observations_cannot_change_past_context():
    rng = np.random.default_rng(7)
    rgb = rng.standard_normal((60, 1536), dtype=np.float32)
    selected, _ = context_indices(np.asarray([3.2]), len(rgb))
    before = rgb[selected].copy()
    rgb[17:] = 1e6
    np.testing.assert_array_equal(before, rgb[selected])


@pytest.mark.parametrize(
    "arm,width", [("rgb", 4608), ("skeleton", 855), ("rgb_skeleton", 5463)]
)
def test_reload_and_onnx_match_numpy_summary_without_unused_input_requirement(
    tmp_path, arm, width
):
    torch.manual_seed(12)
    structure = {"hidden": 0, "dropout": 0.3, "weight_decay": 0.1}
    mean, std = np.zeros(width, np.float32), np.ones(width, np.float32)
    members = [Member(build_head(width, structure), mean, std) for _ in range(2)]
    model = Candidate(arm, members).eval()
    rgb, pose = torch.randn(1, 6, 1536), torch.randn(1, 285, 12)
    summary = torch.from_numpy(summarize_numpy(rgb.numpy(), pose.numpy(), arm))
    with torch.inference_mode():
        reference = (
            torch.stack([m(summary) for m in model.members]).mean(0).log().numpy()
        )
        actual = model(rgb, pose).numpy()
    np.testing.assert_allclose(actual, reference, atol=2e-6, rtol=2e-6)
    save_file(model.state_dict(), str(tmp_path / "head.safetensors"))
    config = {
        "arm": arm,
        "structure": structure,
        "seeds": [1, 2],
        "state_sha256": digest(tmp_path / "head.safetensors"),
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    loaded, _ = load_candidate(tmp_path)
    with torch.inference_mode():
        np.testing.assert_array_equal(loaded(rgb, pose).numpy(), actual)
    path = tmp_path / "head.onnx"
    torch.onnx.export(
        loaded,
        (rgb, pose),
        str(path),
        input_names=["rgb_features", "pose"],
        output_names=["log_probabilities"],
        opset_version=17,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    runtime = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    values = {"rgb_features": rgb.numpy(), "pose": pose.numpy()}
    inputs = {i.name: values[i.name] for i in runtime.get_inputs()}
    np.testing.assert_allclose(
        runtime.run(None, inputs)[0], actual, atol=3e-4, rtol=3e-4
    )
