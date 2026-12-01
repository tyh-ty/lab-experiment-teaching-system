import unittest

import numpy as np

import blend_emotion_weak as blend
import train_emotion_weak as weak


class BlendTests(unittest.TestCase):
    def state(self, seed):
        rng = np.random.default_rng(seed)
        return {"w1": rng.normal(size=(64, 384)).astype(np.float32), "b1": rng.normal(size=64).astype(np.float32),
                "w2": rng.normal(size=(7, 64)).astype(np.float32), "b2": rng.normal(size=7).astype(np.float32),
                "mean": np.zeros(384, np.float32), "scale": np.ones(384, np.float32)}

    def test_merged_head_equals_logit_blend_including_endpoints(self):
        first, second = self.state(1), self.state(2)
        rng = np.random.default_rng(3)
        arrays = {"features": rng.normal(size=(4, 384)).astype(np.float32), "logits": rng.normal(size=(4, 7)).astype(np.float32)}
        for alpha in (0, .1, .5, 1):
            merged = blend.merge(first, second, alpha)
            expected = (1 - alpha) * weak.predict(arrays, first) + alpha * weak.predict(arrays, second)
            np.testing.assert_allclose(weak.predict(arrays, merged), expected, atol=1e-4, rtol=1e-4)

    def test_rejects_scaler_drift_and_invalid_alpha(self):
        first, second = self.state(1), self.state(2)
        second["mean"][0] = .1
        with self.assertRaises(ValueError):
            blend.merge(first, second, .5)
        for alpha in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                blend.merge(first, first, alpha)


if __name__ == "__main__":
    unittest.main()
