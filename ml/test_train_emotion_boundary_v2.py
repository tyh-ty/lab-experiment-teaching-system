"""Unit tests for round 2 (single-baseline, sample-size-aware guards, gated neutral/sadness correction)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_emotion_boundary_v2 as v2  # noqa: E402
import train_emotion_weak as weak  # noqa: E402

N, S, F, D = v2.NEUTRAL, v2.SADNESS, v2.FEAR, v2.DISGUST


def values_from(confusions):
    out = {}
    for role, cm in confusions.items():
        cm = np.asarray(cm)
        truth = np.repeat(np.arange(7), cm.sum(1))
        pred = np.concatenate([np.repeat(np.arange(7), cm[i]) for i in range(7)])
        out[role] = weak.metrics(truth, np.eye(7)[pred])
    return out


def diag(n=100):
    return np.eye(7, dtype=int) * n


def base_values():
    return values_from({r: diag() for r in v2.VAL})


class PooledMetricTests(unittest.TestCase):
    def test_pooled_macro_f1_uses_summed_confusion(self):
        a = diag(10)
        a[F, F], a[F, N] = 0, 10  # fer: fear entirely wrong (10 images)
        v = values_from({"val_fer": a, "val_raf": diag(100), "val_expw": diag(100)})
        cm = v2.pooled_confusion(v)
        self.assertEqual(int(cm[F, F]), 200)
        st = v2.cm_stats(cm)
        mean_domain = np.mean([v[r]["macro_f1"] for r in v2.VAL])
        self.assertNotAlmostEqual(st["macro_f1"], float(mean_domain))
        self.assertAlmostEqual(st["recall"][F], 200 / 210)

    def test_pooled_weak_recall_counts_summed(self):
        a = diag(10)
        a[D, D], a[D, N] = 2, 8
        v = values_from({"val_fer": a, "val_raf": diag(10), "val_expw": diag(10)})
        cm = v2.pooled_confusion(v)
        self.assertAlmostEqual(v2.pooled_weak_recall(cm), (30 + 22) / 60)

    def test_score_perfect_is_one_and_rejects_test_roles(self):
        self.assertAlmostEqual(v2.selection_score(base_values()), 1.0)
        bad = values_from({"val_fer": diag(), "val_raf": diag(), "test_fer": diag()})
        for fn in (v2.selection_score, v2.pooled_confusion):
            with self.assertRaises(ValueError):
                fn(bad)
        with self.assertRaises(ValueError):
            v2.guard_report(bad, base_values())
        with self.assertRaises(ValueError):
            v2.fit_pairwise({"val_fer": np.zeros((7, 7)), "val_raf": np.zeros((7, 7)), "holdout_expw": np.zeros((7, 7))},
                            {}, base_values())


class BinomialGuardTests(unittest.TestCase):
    def test_allowed_drop_small_and_large(self):
        self.assertEqual(v2.allowed_drop(16, .625), 2)        # FER disgust: at most 2 images
        self.assertEqual(v2.allowed_drop(0, 0.), 0)
        expected = math.ceil(1.96 * math.sqrt(1128 * .861 * .139))
        self.assertEqual(v2.allowed_drop(1128, .861), expected)
        self.assertEqual(v2.allowed_drop(100, 1.0), 2)          # p0=1 -> floor of 2 images

    def test_tiny_class_collapse_is_caught(self):
        base = values_from({"val_fer": diag(), "val_raf": diag(), "val_expw": diag()})
        b = diag()
        b[D] = 0
        b[D, D] = 10
        base = values_from({"val_fer": b, "val_raf": diag(), "val_expw": diag()})
        ok = b.copy(); ok[D, D], ok[D, N] = 8, 2          # lose 2 images -> allowed
        bad = b.copy(); bad[D, D], bad[D, N] = 7, 3       # lose 3 images -> blocked
        r_ok = v2.guard_report(values_from({"val_fer": ok, "val_raf": diag(), "val_expw": diag()}), base)
        r_bad = v2.guard_report(values_from({"val_fer": bad, "val_raf": diag(), "val_expw": diag()}), base)
        self.assertNotIn("class_correct/val_fer/disgust", r_ok["failed"])
        self.assertIn("class_correct/val_fer/disgust", r_bad["failed"])

    def test_accuracy_and_pooled_guards(self):
        base = base_values()
        c = diag()
        c[N, N], c[N, S] = 90, 10
        r = v2.guard_report(values_from({"val_fer": c, "val_raf": diag(), "val_expw": diag()}), base)
        self.assertIn("accuracy/val_fer", r["failed"])          # 690/700 < 1-.005
        self.assertNotIn("accuracy/val_raf", r["failed"])
        names = {x["name"] for x in r["checks"]}
        self.assertTrue({"pooled_macro_f1", "pooled_neutral_recall", "pooled_sadness_recall"} <= names)
        self.assertEqual(len(r["checks"]), 3 + 3 + 21)
        self.assertTrue(v2.guard_report(base, base)["passed"])

    def test_sadness_recall_guard(self):
        base = base_values()
        cms = {r: diag() for r in v2.VAL}
        for r in v2.VAL:
            cms[r][S, S], cms[r][S, N] = 90, 10                 # pooled sadness recall .90 < 1-.03
        r = v2.guard_report(values_from(cms), base)
        self.assertIn("pooled_sadness_recall", r["failed"])


class ConsecutiveTests(unittest.TestCase):
    def test_k3_flags(self):
        flags = v2.accepted_flags([True, True, False, True, True, True, True], 3)
        self.assertEqual(flags, [False, False, False, False, False, True, True])
        with self.assertRaises(ValueError):
            v2.accepted_flags([True], 0)

    def test_choose_epoch_none_when_spiky(self):
        hist = [{"epoch": i + 1, "score": .9, "eligible": e} for i, e in enumerate([True, False, True, True, False])]
        self.assertIsNone(v2.choose_epoch(hist))

    def test_choose_epoch_best_accepted_earliest_tie(self):
        scores = [.6, .7, .8, .5, .8, .8, .8]
        elig = [True, True, True, False, True, True, True]
        hist = [{"epoch": i + 1, "score": s, "eligible": e} for i, (s, e) in enumerate(zip(scores, elig))]
        # accepted epochs: 3 (score .8) and 7 (score .8); epoch 5/6 not accepted (streak too short)
        self.assertEqual(v2.choose_epoch(hist), 3)


class DeadlockLogicTests(unittest.TestCase):
    def test_epoch_record_eligibility(self):
        base = base_values()
        base_score = v2.selection_score(base)
        same = v2.epoch_record(1, 0., base, base, base_score)
        self.assertTrue(same["guards_passed"])
        self.assertFalse(same["beats_baseline"])                # equal score never beats
        self.assertFalse(same["eligible"])

    def test_old_fer_f1_gate_is_not_used(self):
        # FER disgust drops 2 of 16 images: FER macro-F1 falls >.01 but no new guard fires.
        b = diag(); b[D] = 0; b[D, D] = 16
        c = b.copy(); c[D, D], c[D, N] = 14, 2
        base = values_from({"val_fer": b, "val_raf": diag(), "val_expw": diag()})
        cand = values_from({"val_fer": c, "val_raf": diag(), "val_expw": diag()})
        self.assertLess(cand["val_fer"]["macro_f1"], base["val_fer"]["macro_f1"] - .01)
        self.assertTrue(v2.guard_report(cand, base)["passed"])


class PairwiseCorrectionTests(unittest.TestCase):
    def test_gate_only_touches_ns_top2(self):
        z = np.zeros((3, 7))
        z[0, [N, S]] = [2., 1.8]          # top2 {N,S}
        z[1, [N, 0]] = [2., 1.8]          # top2 {N,anger}
        z[2, [S, N, F]] = [3., 2.9, 2.95]  # top2 {S,F}
        np.testing.assert_array_equal(v2.ns_gate(z), [True, False, False])
        out = v2.pairwise_correct(z, .5)
        self.assertEqual(out[0].argmax(), S)
        np.testing.assert_array_equal(out[1:], z[1:])
        self.assertEqual(z[0, S], 1.8)    # no mutation

    def test_negative_bias_keeps_argmax_inside_pair(self):
        z = np.zeros((1, 7))
        z[0, [S, N, F]] = [3., 2.9, 2.0]
        out = v2.pairwise_correct(z, -1.0)
        self.assertEqual(out[0].argmax(), N)

    def test_fit_recovers_shift_and_zero_when_no_gain(self):
        rng = np.random.default_rng(0)
        logits, truths = {}, {}
        for r in v2.VAL:
            truth = np.repeat(np.arange(7), 60)
            z = np.eye(7)[truth] * 3 + rng.normal(0, .05, (len(truth), 7))
            sad = truth == S
            z[sad, N] = z[sad, S] + rng.uniform(0, .4, sad.sum())   # sadness pulled toward neutral
            logits[r], truths[r] = z, truth
        base = {r: weak.metrics(truths[r], logits[r]) for r in v2.VAL}
        bias, obj, obj0, values = v2.fit_pairwise(logits, truths, base)
        self.assertGreaterEqual(bias, .4)
        self.assertGreater(obj, obj0 + v2.PAIR["min_gain"])
        clean = {r: np.eye(7)[truths[r]] * 5. for r in v2.VAL}
        cb = {r: weak.metrics(truths[r], clean[r]) for r in v2.VAL}
        self.assertEqual(v2.fit_pairwise(clean, truths, cb)[0], 0.)


class WinnerTests(unittest.TestCase):
    def test_start_kept_on_ties_and_ineligible_ignored(self):
        sel = {"a": {"raw": {"eligible": False, "score": .9}, "pairwise": {"eligible": True, "score": .5}}}
        self.assertEqual(v2.choose_winner(sel, .5)["arm"], "start")
        sel["a"]["pairwise"]["score"] = .6
        w = v2.choose_winner(sel, .5)
        self.assertEqual((w["arm"], w["mode"]), ("a", "pairwise"))


if __name__ == "__main__":
    unittest.main()
