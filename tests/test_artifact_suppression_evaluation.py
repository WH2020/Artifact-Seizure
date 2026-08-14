import unittest

import numpy as np

from Seizure_Detection.evaluate_artifact_suppression import (
    _eligible,
    _score_summary,
    _strict_json_value,
)


class ArtifactSuppressionEvaluationTests(unittest.TestCase):
    def test_score_summary_reports_fixed_probability_cutoffs(self):
        summary = _score_summary([0.1, 0.5, 0.8, 0.95])
        self.assertEqual(summary["windows"], 4)
        self.assertEqual(summary["fraction_at_least_0_5"], 0.75)
        self.assertEqual(summary["fraction_at_least_0_75"], 0.5)
        self.assertEqual(summary["fraction_at_least_0_9"], 0.25)

    def test_strict_json_value_replaces_nonfinite_values(self):
        converted = _strict_json_value({"values": [np.nan, np.inf, np.float64(0.5)]})
        self.assertEqual(converted, {"values": [None, None, 0.5]})

    def test_eligibility_applies_both_validation_constraints(self):
        result = {"event": {"event_sensitivity": 0.8, "alarm_duty_cycle": 0.1}}
        self.assertTrue(_eligible(result, 0.8, 0.1))
        self.assertFalse(_eligible(result, 0.81, 0.1))
        self.assertFalse(_eligible(result, 0.8, 0.09))


if __name__ == "__main__":
    unittest.main()
