"""Unit tests for the neutral/sadness boundary experiment."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_emotion_boundary as tb  # noqa: E402
import train_emotion_weak as weak  # noqa: E402

N, S, F, D = tb.NEUTRAL, tb.SADNESS, tb.FEAR, tb.DISGUST


def values_from(confusions):
    out = {}
    for role, cm in confusions.items():
        cm = np.asarray(cm)
        truth = np.repeat(np.arange(7), cm.sum(1))
        pred = np.concatenate([np.repeat(np.arange(7), cm[i]) for i in range(7)])
        logits = np.eye(7)[pred]
        out[role] = weak.metrics(truth, logits)
    return out


def diag_cm(n=10):
    return np.eye(7, dtype=int) * n


class PooledMetricTests(unittest.TestCase):
    def test_pooled_weak_recall_is_not_mean_of_domain_recalls(self):
        a, b, c = diag_cm(), diag_cm(), diag_cm()
        # val_fer: fear 1 of 2 correct; val_raf: fear 9 of 10; val_expw: perfect with 10/10
        a[F] = 0; a[F, F] = 1; a[F, N] = 1
        b[F] = 0; b[F, F] = 9; b[F, N] = 1
        v = values_from({"val_fer": a, "val_raf": b, "val_expw": c})
        pooled = (1 + 9 + 10 + 10 + 10 + 10) / (2 + 10 + 10 + 10 + 10 + 10)
        self.assertAlmostEqual(tb.pooled_weak_recall(v), pooled)
        mean = np.mean([v[r]["per_class"][k]["recall"] for r in tb.VAL for k in ("fear", "disgust")])
        self.assertNotAlmostEqual(tb.pooled_weak_recall(v), float(mean))

    def test_pooled_ns_f1_and_confusion_counts(self):
        a = diag_cm()
        a[N, N], a[N, S] = 6, 4
        v = values_from({"val_fer": a, "val_raf": diag_cm(), "val_expw": diag_cm()})
        cm = tb.pooled_confusion(v)
        self.assertEqual(tb.ns_confusions(cm), {"neutral_to_sadness": 4, "sadness_to_neutral": 0})
        f1_n = 2 * 1 * (26 / 30) / (1 + 26 / 30)
        f1_s = 2 * (30 / 34) * 1 / (30 / 34 + 1)
        self.assertAlmostEqual(tb.pooled_ns_f1(v), (f1_n + f1_s) / 2)

    def test_selection_score_formula(self):
        v = values_from({r: diag_cm() for r in tb.VAL})
        self.assertAlmostEqual(tb.selection_score(v), 1.0)

    def test_selection_rejects_test_roles(self):
        v = values_from({"val_fer": diag_cm(), "val_raf": diag_cm(), "test_fer": diag_cm()})
        with self.assertRaises(ValueError):
            tb.selection_score(v)
        with self.assertRaises(ValueError):
            tb.fit_calibration({"val_fer": np.zeros((7, 7)), "val_raf": np.zeros((7, 7)), "holdout_expw": np.zeros((7, 7))}, {}, [])


class ConsecutiveRuleTests(unittest.TestCase):
    def test_requires_k_consecutive_eligible_improvements(self):
        sel = tb.ConsecutiveSelector(0, .5, "warm", k=3)
        self.assertFalse(sel.update(1, .6, True, "e1"))
        self.assertFalse(sel.update(2, .6, True, "e2"))
        self.assertFalse(sel.update(3, .4, True, "e3"))  # streak broken
        self.assertFalse(sel.update(4, .7, True, "e4"))
        self.assertFalse(sel.update(5, .7, False, "e5"))  # unprotected breaks streak
        self.assertFalse(sel.update(6, .7, True, "e6"))
        self.assertFalse(sel.update(7, .71, True, "e7"))
        self.assertTrue(sel.update(8, .72, True, "e8"))
        self.assertEqual(sel.best["epoch"], 8)
        self.assertEqual(sel.best["payload"], "e8")
        # after replacement the bar rises and the streak restarts
        self.assertFalse(sel.update(9, .73, True, "e9"))
        self.assertFalse(sel.update(10, .71, True, "e10"))
        self.assertEqual(sel.best["epoch"], 8)

    def test_single_spike_never_selected(self):
        sel = tb.ConsecutiveSelector(0, .5, "warm", k=3)
        for epoch, score in enumerate([.9, .4, .9, .4, .9], 1):
            sel.update(epoch, score, True, epoch)
        self.assertEqual(sel.best["epoch"], 0)


class WeightingTests(unittest.TestCase):
    def test_hard_boost_cap_and_expw_exclusion(self):
        truth = np.array([D, D, F, N])
        sources = np.array(["fer", "expw", "raf", "fer"])
        logits = np.eye(7)[[N, N, N, S]]
        f = tb.hard_factors(truth, sources, logits, 1.25, ["expw"])
        np.testing.assert_allclose(f, [1.25, 1., 1.25, 1.])
        with self.assertRaises(ValueError):
            tb.hard_factors(truth, sources, logits, 1.75, ["expw"])

    def test_capped_factor_limits_domain_mass(self):
        weights = np.full(10, .1)
        mask = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
        sources = np.repeat("fer", 10)
        factors, applied = tb.capped_factors(weights, mask, sources, 1.25, .15)
        boosted = (weights * factors)[mask].sum() / (weights * factors).sum()
        self.assertEqual(applied["fer"], 1.0)  # already 40% > 15%, so no boost
        mask2 = np.zeros(10, bool); mask2[0] = True
        factors2, applied2 = tb.capped_factors(weights, mask2, sources, 1.25, .15)
        self.assertAlmostEqual(applied2["fer"], 1.25)
        weights3 = np.array([.14] + [.86 / 9] * 9)
        factors3, applied3 = tb.capped_factors(weights3, mask2, sources, 1.25, .15)
        w = weights3 * factors3
        self.assertAlmostEqual(w[0] / w.sum(), .15)
        self.assertLess(applied3["fer"], 1.25)
        self.assertLessEqual(boosted, .41)

    def test_ns_boundary_mask(self):
        truth = np.array([N, S, N, F, S])
        logits = np.zeros((5, 7))
        logits[0, [N, S]] = [2., 1.5]   # close top-2 pair -> boundary
        logits[1, [N, S]] = [3., 0.]    # sadness predicted neutral -> swapped
        logits[2, [N, S]] = [5., 1.]    # confident, not boundary
        logits[3, [N, S]] = [2., 1.9]   # true fear -> never
        logits[4, [S, 0]] = [2., 1.9]   # top2 is sadness+anger -> no
        np.testing.assert_array_equal(tb.ns_boundary_mask(truth, logits, 1.0), [True, True, False, False, False])

    def test_normalize_domains(self):
        w = tb.normalize_domains(np.array([1., 3., 2.]), np.array(["a", "a", "b"]))
        self.assertAlmostEqual(w[:2].sum(), .5)
        self.assertAlmostEqual(w[2], .5)


class LossAndCalibrationTests(unittest.TestCase):
    def test_cost_margin_only_touches_pair(self):
        z = torch.zeros(2, 7)
        y = torch.tensor([N, F])
        out = tb.cost_adjusted_logits(z, y, tb.margin_matrix(.5))
        self.assertEqual(float(out[0, S]), .5)
        self.assertEqual(float(out[0].abs().sum()), .5)
        self.assertEqual(float(out[1].abs().sum()), 0.)
        ce0 = torch.nn.functional.cross_entropy(z, y, reduction="none")
        ce1 = torch.nn.functional.cross_entropy(out, y, reduction="none")
        self.assertGreater(float(ce1[0]), float(ce0[0]))
        self.assertAlmostEqual(float(ce1[1]), float(ce0[1]))

    def test_pair_hinge(self):
        z = torch.zeros(3, 7)
        z[0, N], z[0, S] = 2., 0.     # gap 2 >= margin -> 0
        z[1, S], z[1, N] = .3, 0.     # gap .3 -> .7
        y = torch.tensor([N, S, F])
        np.testing.assert_allclose(tb.pair_hinge(z, y, 1.).numpy(), [0., .7, 0.], atol=1e-6)

    def test_apply_bias_does_not_mutate(self):
        z = np.zeros((1, 7))
        out = tb.apply_bias(z, .4)
        self.assertEqual(out[0, S], .4)
        self.assertEqual(z[0, S], 0.)

    def test_calibration_recovers_bias_on_validation(self):
        rng = np.random.default_rng(0)
        logits, truths = {}, {}
        for r in tb.VAL:
            truth = np.repeat(np.arange(7), 40)
            z = np.eye(7)[truth] * 3 + rng.normal(0, .1, (len(truth), 7))
            sad = truth == S
            z[sad, N] = z[sad, S] + .3   # sadness pushed to neutral by .3
            logits[r], truths[r] = z, truth
        bias, score, values = tb.fit_calibration(logits, truths, [])
        self.assertGreater(bias, .3)
        self.assertLessEqual(bias, 1.0)
        self.assertGreater(score, tb.selection_score({r: weak.metrics(truths[r], logits[r]) for r in tb.VAL}))

    def test_calibration_keeps_zero_without_gain(self):
        truth = np.repeat(np.arange(7), 20)
        logits = {r: np.eye(7)[truth] * 5. for r in tb.VAL}
        bias, _, _ = tb.fit_calibration(logits, {r: truth for r in tb.VAL}, [])
        self.assertEqual(bias, 0.)

    def test_head_matches_numpy_predict_for_128_hidden(self):
        rng = np.random.default_rng(1)
        state = {"w1": rng.normal(size=(128, 384)).astype(np.float32), "b1": rng.normal(size=128).astype(np.float32),
                 "w2": rng.normal(size=(7, 128)).astype(np.float32) * .01, "b2": np.zeros(7, np.float32),
                 "mean": np.zeros(384, np.float32), "scale": np.ones(384, np.float32)}
        x = rng.normal(size=(5, 384)).astype(np.float32)
        head = tb.Head(state, 0.).eval()
        with torch.no_grad():
            torch_out = head(torch.from_numpy(x)).numpy()
        ref = weak.predict({"features": x, "logits": np.zeros((5, 7), np.float32)}, state)
        np.testing.assert_allclose(torch_out, ref, rtol=1e-4, atol=1e-4)

    def test_gap_analysis(self):
        cm = diag_cm(9)
        cm[N, S] = 3
        g = tb.gap_analysis(cm)
        self.assertEqual(g["top"][0], {"truth": "neutral", "predicted": "sadness", "count": 3, "accuracy_if_fixed": 1.0})
        self.assertEqual(g["errors"], 3)


if __name__ == "__main__":
    unittest.main()
