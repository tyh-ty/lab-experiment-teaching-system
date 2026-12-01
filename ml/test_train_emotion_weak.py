"""Behavioral checks for the isolated weak-expression experiment."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import train_emotion_weak as weak


class WeakTrainingTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.tile(np.arange(7), 2)
        self.sources = np.repeat(["fer", "expw"], 7)

    def test_domain_masses_and_weak_boost(self):
        weights = weak.sample_weights(self.truth, self.sources, 1.0, 2.0)
        self.assertAlmostEqual(float(weights[:7].sum()), 0.5)
        self.assertAlmostEqual(float(weights[7:].sum()), 0.5)
        self.assertAlmostEqual(float(weights[1] / weights[0]), 2.0)
        self.assertAlmostEqual(float(weights.sum()), 1.0)

    def test_inverse_weight_balances_unequal_support(self):
        truth = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6])
        weights = weak.sample_weights(truth, np.repeat("fer", len(truth)), 1, 1)
        self.assertAlmostEqual(float(weights[truth == 0].sum()), float(weights[truth == 1].sum()))

    def test_missing_domain_class_fails(self):
        with self.assertRaises(ValueError):
            weak.sample_weights(np.array([0, 1]), np.array(["fer", "fer"]), 1, 1)

    def test_invalid_weight_inputs_fail(self):
        for power, boost in [(-1, 1), (1, 0), (float("nan"), 1)]:
            with self.assertRaises(ValueError):
                weak.sample_weights(self.truth, self.sources, power, boost)
        with self.assertRaises(ValueError):
            weak.sample_weights(self.truth, self.sources[:-1], 1, 1)

    def test_focal_zero_is_cross_entropy(self):
        z = torch.tensor([[2., -1., 0., 1., 0., 0., 0.], [-2., 1., 3., 0., 1., 0., 0.]])
        y = torch.tensor([0, 1])
        torch.testing.assert_close(weak.focal_terms(z, y, 0), torch.nn.functional.cross_entropy(z, y, reduction="none"))

    def test_focal_emphasizes_hard_examples_and_has_gradients(self):
        z = torch.tensor([[6., 0., 0., 0., 0., 0., 0.], [-6., 0., 0., 0., 0., 0., 0.]], requires_grad=True)
        y = torch.zeros(2, dtype=torch.long)
        ce = weak.focal_terms(z, y, 0)
        focal = weak.focal_terms(z, y, 2)
        ratio = (focal / ce).detach()
        self.assertLess(float(ratio[0]), float(ratio[1]))
        focal.mean().backward()
        self.assertTrue(bool(torch.isfinite(z.grad).all()))

    def test_focal_extreme_logits_are_finite(self):
        z = torch.tensor([[10000., -10000., 0., 0., 0., 0., 0.]])
        self.assertTrue(bool(torch.isfinite(weak.focal_terms(z, torch.tensor([1]), 2)).all()))
        with self.assertRaises(ValueError):
            weak.focal_terms(z, torch.tensor([1]), -1)

    def test_hard_mining_only_boosts_misclassified_weak_examples(self):
        z = np.eye(7, dtype=np.float32)[self.truth] * 5
        z[1] = np.eye(7)[0] * 5
        z[0] = np.eye(7)[1] * 5
        factors = weak.hard_factors(self.truth, z, 2)
        self.assertEqual(factors[1], 2)
        self.assertEqual(factors[0], 1)
        self.assertEqual(factors[2], 1)

    def test_metrics_include_all_seven_classes(self):
        z = np.eye(7)[self.truth]
        metrics = weak.metrics(self.truth, z)
        self.assertEqual(metrics["accuracy"], 1)
        self.assertEqual(metrics["per_class"]["fear"]["recall"], 1)
        self.assertEqual(np.asarray(metrics["confusion"]).shape, (7, 7))

    def test_selection_rejects_test_roles(self):
        m = weak.metrics(self.truth, np.eye(7)[self.truth])
        with self.assertRaises(ValueError):
            weak.selection_score({"test_fer": m})

    def test_protection_rejects_accuracy_and_neutral_collapse(self):
        m = weak.metrics(self.truth, np.eye(7)[self.truth])
        baseline = {r: json.loads(json.dumps(m)) for r in weak.VAL}
        candidate = json.loads(json.dumps(baseline))
        self.assertTrue(weak.protected(candidate, baseline))
        candidate["val_fer"]["accuracy"] -= .006
        self.assertFalse(weak.protected(candidate, baseline))
        candidate = json.loads(json.dumps(baseline))
        candidate["val_expw"]["per_class"]["neutral"]["recall"] -= .04
        self.assertFalse(weak.protected(candidate, baseline))

    def test_receipt_rejects_tampered_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "val_fer.npz"
            np.savez(path, features=np.zeros((14, 384), np.float32), logits=np.eye(7)[self.truth].astype(np.float32), truth=self.truth)
            receipt = {"npz_sha256": weak.sha256(path), "n": 14, "row_sha256": "rows", "checkpoint_sha256": weak.CHECKPOINT_SHA, "precision": "FP32", "preprocess": weak.PREPROCESS}
            path.with_suffix(".json").write_text(json.dumps(receipt))
            self.assertEqual(len(weak.load_cache(path, "rows")["truth"]), 14)
            receipt["npz_sha256"] = "wrong"
            path.with_suffix(".json").write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                weak.load_cache(path, "rows")

    def test_warm_head_predicts_numpy_equivalently(self):
        rng = np.random.default_rng(1)
        state = {"w1": rng.normal(size=(64, 384)).astype(np.float32), "b1": np.zeros(64, np.float32), "w2": rng.normal(size=(7, 64)).astype(np.float32), "b2": np.zeros(7, np.float32), "mean": np.zeros(384, np.float32), "scale": np.ones(384, np.float32)}
        array = {"features": rng.normal(size=(4, 384)).astype(np.float32), "logits": np.zeros((4, 7), np.float32)}
        head = weak.Head(state).eval()
        actual = head(torch.from_numpy(array["features"])).detach().numpy()
        np.testing.assert_allclose(actual, weak.predict(array, state), atol=5e-5, rtol=5e-5)

    def test_write_once_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "receipt.json"
            weak.save_once(path, {"stage": 1})
            with self.assertRaises(FileExistsError):
                weak.save_once(path, {"stage": 2})
            self.assertEqual(json.loads(path.read_text()), {"stage": 1})

    def test_pretest_guard_rejects_changed_script_or_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script, tests, inputs = [root / name for name in ("train.py", "test.py", "input.json")]
            for path in (script, tests, inputs):
                path.write_text("original")

            protocol = {"script_sha256": weak.sha256(script), "tests_sha256": weak.sha256(tests), "inputs": {str(inputs): weak.sha256(inputs)}}
            weak.verify_frozen_inputs(protocol, script, tests)
            for path in (script, tests, inputs):
                path.write_text("changed during training")
                with self.assertRaises(ValueError):
                    weak.verify_frozen_inputs(protocol, script, tests)
                path.write_text("original")

    def test_json_manifest_reads_explicit_utf8(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "数据清单.json"
            path.write_text('{"source":"表情识别"}', encoding="utf-8")
            self.assertEqual(weak.read_json(path)["source"], "表情识别")


if __name__ == "__main__":
    unittest.main()
