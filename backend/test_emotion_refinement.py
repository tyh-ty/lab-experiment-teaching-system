import unittest

from emotion_safety import refine_emotion_prediction


class EmotionRefinementTests(unittest.TestCase):
    def test_bilateral_smile_overrides_false_negative_prediction(self):
        probabilities = {
            "calm": 0.20,
            "happy": 0.03,
            "surprised": 0.00,
            "tense": 0.03,
            "uncomfortable": 0.74,
        }
        blendshapes = {
            "mouthSmileLeft": 0.405,
            "mouthSmileRight": 0.301,
            "cheekSquintLeft": 0.0,
            "cheekSquintRight": 0.0,
            "mouthFrownLeft": 0.0003,
            "mouthFrownRight": 0.0004,
            "browInnerUp": 0.146,
            "mouthShrugLower": 0.004,
        }

        kind, label, confidence, refined, signals = refine_emotion_prediction(
            probabilities, blendshapes=blendshapes
        )

        self.assertEqual(kind, "happy")
        self.assertEqual(label, "愉悦表情")
        self.assertGreater(confidence, 0.60)
        self.assertGreater(refined["happy"], refined["uncomfortable"])
        self.assertTrue(signals["stableSmile"])

    def test_ambiguous_prediction_is_rejected(self):
        kind, label, confidence, _, _ = refine_emotion_prediction({
            "calm": 0.30,
            "happy": 0.26,
            "surprised": 0.10,
            "tense": 0.18,
            "uncomfortable": 0.16,
        })

        self.assertEqual(kind, "uncertain")
        self.assertEqual(label, "表情不确定")
        self.assertAlmostEqual(confidence, 0.30)

    def test_one_sided_mouth_motion_does_not_force_happy(self):
        kind, _, _, _, signals = refine_emotion_prediction(
            {
                "calm": 0.60,
                "happy": 0.08,
                "surprised": 0.05,
                "tense": 0.12,
                "uncomfortable": 0.15,
            },
            blendshapes={
                "mouthSmileLeft": 0.55,
                "mouthSmileRight": 0.04,
            },
        )

        self.assertEqual(kind, "calm")
        self.assertFalse(signals["stableSmile"])


if __name__ == "__main__":
    unittest.main()
