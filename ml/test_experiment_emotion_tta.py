import unittest
import copy
import numpy as np
import experiment_emotion_tta as experiment
import train_emotion_weak as weak


class ExperimentTests(unittest.TestCase):
    def test_validation_rows_never_request_combined_test_pixel_container(self):
        original = {'source': 'fer', 'id': 'fer/123', 'truth': 0, 'hash': 'h',
                    'storage': {'kind': 'fer_eval_npz', 'path': 'combined.npz', 'index': 9}}
        rows = experiment.validation_rows({}, lambda role, manifest: [original], 'training.csv.zip')
        for role in weak.VAL:
            self.assertEqual(rows[role][0]['storage'], {'kind': 'fer_csv', 'path': 'training.csv.zip', 'member': 'fer2013.csv', 'row': 123})
        self.assertEqual(original['storage']['kind'], 'fer_eval_npz')

    def test_tta_averages_logits_not_features(self):
        first = np.array([[10., 0., 0., 0., 0., 0., 0.]], np.float32)
        second = np.array([[0., 6., 0., 0., 0., 0., 0.]], np.float32)
        np.testing.assert_array_equal(experiment.average_logits(first, second), (first + second) / 2)
        with self.assertRaises(ValueError):
            experiment.average_logits(first, second[:, :6])

    def test_selection_rejects_test_roles(self):
        with self.assertRaises(ValueError):
            experiment.selection_score({'test_fer': {}})

    def test_pooled_weak_recall_uses_support(self):
        truth = np.arange(7)
        m = weak.metrics(truth, np.eye(7))
        values = {r: m for r in weak.VAL}
        self.assertAlmostEqual(experiment.selection_score(values), 1.)
        values = copy.deepcopy(values)
        for role in weak.VAL:
            values[role]['per_class']['fear'].update(support=100, recall=1.)
            values[role]['per_class']['disgust'].update(support=1, recall=0.)
        self.assertAlmostEqual(experiment.selection_score(values), .8 + .2 * 100 / 101)

    def test_calibration_is_bounded_and_centered(self):
        rng = np.random.default_rng(1)
        truth = np.tile(np.arange(7), 3)
        z = rng.normal(size=(21, 7)).astype(np.float32)
        arrays = {r: {'truth': truth, 'logits': z} for r in weak.VAL}
        bias = experiment.fit_bias(arrays)
        self.assertLessEqual(float(np.max(np.abs(bias))), .250001)
        self.assertAlmostEqual(float(bias.mean()), 0., places=6)
        with self.assertRaises(ValueError):
            experiment.fit_bias({'test_fer': arrays['val_fer']})


if __name__ == '__main__':
    unittest.main()
