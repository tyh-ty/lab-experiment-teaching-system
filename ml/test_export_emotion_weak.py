"""Ensure packaging changes only the six selected head tensors."""
import unittest

import numpy as np

from onnx import helper, numpy_helper

import export_emotion_weak as export


class ExportTests(unittest.TestCase):
    def fixture(self):
        state = {"w1": np.ones((64, 384), np.float32), "b1": np.ones(64, np.float32), "w2": np.ones((7, 64), np.float32), "b2": np.ones(7, np.float32), "mean": np.ones(384, np.float32), "scale": np.ones(384, np.float32)}
        tensors = [numpy_helper.from_array(np.zeros_like(value), key) for key, value in state.items()]
        tensors.append(numpy_helper.from_array(np.array([42.], np.float32), "backbone.protected"))
        model = helper.make_model(helper.make_graph([], "test", [], [], tensors))
        return model, state

    def test_replaces_only_head_preserving_backbone_bytes(self):
        model, state = self.fixture()
        before = model.graph.initializer[-1].SerializeToString()
        export.replace_head(model, state)
        self.assertEqual(model.graph.initializer[-1].SerializeToString(), before)
        for tensor in model.graph.initializer[:-1]:
            np.testing.assert_array_equal(numpy_helper.to_array(tensor), state[tensor.name])

    def test_rejects_wrong_shape_and_missing_keys(self):
        model, state = self.fixture()
        state["w1"] = np.zeros((384, 64), np.float32)
        with self.assertRaises(ValueError):
            export.replace_head(model, state)
        model, state = self.fixture()
        del state["scale"]
        with self.assertRaises(ValueError):
            export.replace_head(model, state)

    def test_rejects_nonfinite_or_nonpositive_scale(self):
        for value in (0., -1., float("nan")):
            model, state = self.fixture()
            state["scale"][0] = value
            with self.assertRaises(ValueError):
                export.replace_head(model, state)

    def test_supports_coherent_128_hidden_merged_head(self):
        model, state = self.fixture()
        state["w1"] = np.ones((128, 384), np.float32)
        state["b1"] = np.ones(128, np.float32)
        state["w2"] = np.ones((7, 128), np.float32)
        export.replace_head(model, state)
        shapes = {v.name: tuple(v.dims) for v in model.graph.initializer}
        self.assertEqual(shapes["w1"], (128, 384))
        self.assertEqual(shapes["w2"], (7, 128))


if __name__ == "__main__":
    unittest.main()
