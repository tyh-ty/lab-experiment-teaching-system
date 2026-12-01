"""Protect independent ridge fits and the deployed raw-feature interface."""

import numpy as np
import onnxruntime as ort
import torch
from improve_context_action_model import RidgeHead


def test_model_buffers_do_not_mutate_training_statistics():
    mean = torch.zeros(1536)
    std = torch.ones(1536)
    weights = torch.zeros(4608, 13)
    target_mean = torch.full((13,), 1 / 13)
    model = RidgeHead("global", mean, std, weights, target_mean)
    model.bias.add_(1)
    model.mean.add_(2)
    model.std.mul_(3)
    model.weight.add_(4)
    torch.testing.assert_close(target_mean, torch.full((13,), 1 / 13))
    torch.testing.assert_close(mean, torch.zeros(1536))
    torch.testing.assert_close(std, torch.ones(1536))
    torch.testing.assert_close(weights, torch.zeros(4608, 13))


def test_ridge_export_preserves_raw_input_predictions(tmp_path):
    torch.manual_seed(7)
    model = RidgeHead(
        "rgb",
        torch.zeros(3072),
        torch.ones(3072),
        torch.randn(9216, 13),
        torch.zeros(13),
        8.0,
    ).eval()
    x = torch.randn(1, 6, 3328)
    path = tmp_path / "head.onnx"
    torch.onnx.export(
        model,
        x,
        path,
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    runtime = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    with torch.inference_mode():
        expected = model(x).numpy()
    actual = runtime.run(None, {"features": x.numpy()})[0]
    np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4)
