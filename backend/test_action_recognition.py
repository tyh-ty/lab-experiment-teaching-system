import unittest
from pathlib import Path

import numpy as np

from action_recognition import ActionRecognizer, capabilities, encode_landmarks


class ActionRecognitionTests(unittest.TestCase):
    def test_unsupported_experiment_never_uses_pendulum_labels(self):
        recognizer = ActionRecognizer('titration')
        self.assertFalse(recognizer.supported)
        self.assertIsNone(recognizer.rubric)

    def test_mechanics_model_has_semantic_labels_and_matching_input(self):
        recognizer = ActionRecognizer('mechanics')
        recognizer.load()
        self.assertEqual(recognizer.session.get_inputs()[0].shape, [1, 285, 12])
        self.assertIn('测量摆长', recognizer.config['labels'])
        self.assertEqual(sum(s['points'] for s in recognizer.rubric['steps']), 100)
        self.assertTrue(any(len(step['actions']) > 1 for step in recognizer.rubric['steps']))
        self.assertFalse(any('prepare' in step['actions'] for step in recognizer.rubric['steps']))

    def test_empty_perception_cannot_produce_an_accepted_action(self):
        recognizer = ActionRecognizer('mechanics')
        recognizer.load()
        prediction = recognizer.predict(np.zeros((12, 285), np.float32), 1.2)
        self.assertFalse(prediction['accepted'])

    def test_landmark_encoding_preserves_training_feature_layout(self):
        class Point:
            x, y, z, visibility = .2, .3, -.1, .9
        features = encode_landmarks([Point()] * 33, [[Point()] * 21], np.zeros(25))
        self.assertEqual(features.shape, (285,))
        np.testing.assert_allclose(features[:4], [.2, .3, -.1, .9])
        np.testing.assert_allclose(features[132:135], [.2, .3, -.1])
        self.assertEqual(features[258], 1)
        self.assertEqual(features[259], 0)

    def test_capabilities_do_not_advertise_untrained_experiments(self):
        self.assertEqual([item['experimentId'] for item in capabilities()], ['mechanics'])

    def test_missing_video_is_an_error_not_an_empty_success(self):
        with self.assertRaises(ValueError):
            ActionRecognizer('mechanics').analyze_video(Path('missing-test-video.mp4'))


if __name__ == '__main__':
    unittest.main()
