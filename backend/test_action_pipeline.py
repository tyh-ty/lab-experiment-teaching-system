"""Actions must be observed before they can contribute to a step or score."""

import unittest

from action_pipeline import assemble_steps, evaluate_actions, segment_actions


def samples(action, start, seconds=1, confidence=0.95):
    return [{"time": round(start + i / 10, 3), "actionId": action,
             "label": action, "confidence": confidence, "accepted": confidence >= .75}
            for i in range(round(seconds * 10))]


RUBRIC = {
    "id": "test-v1", "minimumCoverage": .5, "sequencePenalty": 5,
    "steps": [
        {"id": "measure", "name": "测量", "actions": ["align", "read"], "points": 60},
        {"id": "record", "name": "记录", "actions": ["write"], "points": 40},
    ],
}


class ActionPipelineTests(unittest.TestCase):
    def test_adjacent_predictions_become_an_independent_action_segment(self):
        segments = segment_actions(samples("write", 0) + samples("align", 1))
        self.assertEqual([s["actionId"] for s in segments], ["write", "align"])
        self.assertAlmostEqual(segments[0]["start"], 0)
        self.assertAlmostEqual(segments[0]["end"], 1)

    def test_low_confidence_and_short_noise_do_not_become_actions(self):
        self.assertEqual(segment_actions(samples("read", 0, confidence=.4)), [])
        self.assertEqual(segment_actions(samples("read", 0, seconds=.2)), [])

    def test_unknown_gap_does_not_create_a_long_completed_action(self):
        stream = samples("read", 0, seconds=.3) + samples("read", 2, seconds=.3)
        self.assertEqual(segment_actions(stream), [])

    def test_a_step_requires_all_of_its_actions(self):
        steps = assemble_steps(segment_actions(samples("align", 0)), RUBRIC)
        self.assertEqual(steps[0]["status"], "partial")
        self.assertEqual(steps[0]["missingActions"], ["read"])
        self.assertFalse(steps[0]["detected"])

    def test_composite_step_retains_each_action_as_video_evidence(self):
        segments = segment_actions(samples("align", 0) + samples("read", 1))
        steps = assemble_steps(segments, RUBRIC)
        self.assertTrue(steps[0]["detected"])
        self.assertEqual([e["actionId"] for e in steps[0]["evidence"]], ["align", "read"])

    def test_actions_in_wrong_internal_order_do_not_complete_a_step(self):
        steps = assemble_steps(segment_actions(samples("read", 0) + samples("align", 1)), RUBRIC)
        self.assertFalse(steps[0]["detected"])

    def test_step_order_is_measured_from_video_not_forced_to_rubric(self):
        stream = samples("write", 0) + samples("align", 1) + samples("read", 2)
        result = evaluate_actions(stream, RUBRIC)
        self.assertEqual([e["stepId"] for e in result["stepEvents"]], ["record", "measure"])
        self.assertEqual(result["overallScore"], 95)
        self.assertEqual(result["deductions"][0]["code"], "STEP_ORDER")
        self.assertTrue(all(s["detected"] for s in result["steps"]))

    def test_unrelated_actions_cannot_be_renamed_as_required_steps(self):
        result = evaluate_actions(samples("unrelated", 0), RUBRIC)
        self.assertEqual(result["overallScore"], 0)
        self.assertFalse(any(s["detected"] for s in result["steps"]))
        self.assertEqual(result["actionSegments"][0]["actionId"], "unrelated")

    def test_uncertainty_produces_no_score_instead_of_a_passing_default(self):
        result = evaluate_actions(samples("read", 0, confidence=.4), RUBRIC)
        self.assertIsNone(result["overallScore"])
        self.assertEqual(result["scoringStatus"], "insufficient_evidence")

    def test_repeated_action_evidence_cannot_be_spent_on_two_steps(self):
        rubric = {**RUBRIC, "steps": [
            {"id": "one", "name": "第一次读数", "actions": ["read"], "points": 50},
            {"id": "two", "name": "第二次读数", "actions": ["read"], "points": 50},
        ]}
        result = evaluate_actions(samples("read", 0), rubric)
        self.assertEqual(sum(s["detected"] for s in result["steps"]), 1)
        self.assertEqual(result["overallScore"], 50)

    def test_blank_input_and_unsupported_experiment_have_no_score(self):
        self.assertIsNone(evaluate_actions([], RUBRIC)["overallScore"])
        result = evaluate_actions(samples("read", 0), None)
        self.assertIsNone(result["overallScore"])
        self.assertEqual(result["scoringStatus"], "unsupported")

    def test_non_finite_or_non_monotonic_predictions_are_rejected(self):
        with self.assertRaises(ValueError):
            segment_actions(samples("read", 1) + samples("read", 0))
        with self.assertRaises(ValueError):
            segment_actions([{**samples("read", 0)[0], "confidence": float("nan")}])


if __name__ == "__main__":
    unittest.main()
