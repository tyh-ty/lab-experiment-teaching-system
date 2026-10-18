"""Protect the feature contract between historical training and live inference."""

import ast
import math
import unittest
from pathlib import Path

import numpy as np

import action_features as runtime


class ActionFeatureTests(unittest.TestCase):
    def test_runtime_normalization_matches_training_on_missing_and_visible_landmarks(self):
        source = (Path(__file__).resolve().parents[1] / 'ml/train_pendulum_action_model.py').read_text(encoding='utf-8')
        # Load only the pure feature functions, without importing a training runtime.
        function_names = {name for name in vars(runtime) if callable(getattr(runtime, name)) and not name.startswith('__')}
        functions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in function_names]
        namespace = {'np': np, 'math': math, **{name: getattr(runtime, name) for name in (
            'ACTION_OBJECT_LABELS', 'FEATURE_SCHEMA_V1', 'FEATURE_SCHEMA_V2', 'FEATURE_SCHEMA_V3')}}
        exec(compile(ast.Module(body=functions, type_ignores=[]), '<training-feature-contract>', 'exec'), namespace)
        features = np.random.default_rng(42).random((60, 285), dtype=np.float32)
        features[0] = 0
        features[1:5, :132] = 0  # missing pose; hands and objects may still be visible
        features[5:15, 11 * 4 + 3] = 0  # partially occluded shoulders
        features[15:25, 23 * 4 + 3] = 0  # partially occluded hips
        features[25:35, 258:260] = 0  # absent hands must remain zero/preserved
        features[35:45, 260:] = 0
        for schema in (runtime.FEATURE_SCHEMA_V1, runtime.FEATURE_SCHEMA_V2, runtime.FEATURE_SCHEMA_V3):
            expected = namespace['apply_feature_schema'](features, schema)
            actual = runtime.apply_feature_schema(features, schema)
            np.testing.assert_allclose(actual, expected, atol=1e-7)
            self.assertTrue(np.isfinite(actual).all())
        self.assertEqual(runtime.apply_feature_schema(features[0], runtime.FEATURE_SCHEMA_V3).shape, (285,))

    def test_invalid_feature_rank_and_unknown_schema_fail_explicitly(self):
        with self.assertRaises(ValueError):
            runtime.normalize_person_action_features(np.zeros((1, 1, 285)))
        with self.assertRaises(ValueError):
            runtime.apply_feature_schema(np.zeros((1, 285)), 'unsupported-schema')

    def test_face_shaped_hand_false_positive_is_filtered(self):
        pose = np.zeros(132)
        pose[:4] = [.5, .3, 0, 1]
        pose[28:32] = [.45, .3, 0, 1]
        pose[32:36] = [.55, .3, 0, 1]
        hand = np.tile([.5, .3, 0], 21)
        self.assertTrue(runtime.is_face_false_positive_hand(hand, pose))
        self.assertFalse(runtime.is_face_false_positive_hand(np.tile([.1, .8, 0], 21), pose))
        pose[0] = -1
        self.assertFalse(runtime.is_face_false_positive_hand(hand, pose))

    def test_object_geometry_and_overlap(self):
        box = np.array([.1, .1, .3, .3])
        self.assertAlmostEqual(runtime.intersection_over_union(box, box), 1)
        self.assertEqual(runtime.intersection_over_union(box, np.zeros(4)), 0)
        self.assertTrue(runtime.geometry_passes({}, box))
        self.assertFalse(runtime.geometry_passes({}, np.zeros(4)))
        self.assertFalse(runtime.geometry_passes({'geometry': {'minAreaRatio': .2}}, box))


if __name__ == '__main__':
    unittest.main()
