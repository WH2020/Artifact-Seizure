import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from diagnose_ceribell_false_notifications import (
    build_diagnostics,
    build_summary,
    classify_notifications,
    validate_split_identities,
)
from optimized_pipeline.burden import Notification
from optimized_pipeline.postprocessing import Interval


class FalseNotificationDiagnosticTests(unittest.TestCase):
    def test_strict_and_short_event_ignore_views_diverge(self):
        notes = [Notification("r", 5.0, "event_marker", 0.2), Notification("r", 25.0, "event_marker", 0.2)]
        states = classify_notifications([Interval("r", 20.0, 40.0)], [Interval("r", 0.0, 8.0)], notes, 0.0, 0.0)
        self.assertEqual(states, ["short_event_match", "target_match"])
        patient, false, episodes = build_diagnostics({("gate80", "event_marker"): notes}, [Interval("r", 20.0, 40.0)], [Interval("r", 0.0, 8.0)], {"r": "p"}, None, early_seconds=0.0, post_seconds_by_tier={"event_marker": 0.0}, lookback_seconds_by_tier={"event_marker": 10.0}, episode_gap_seconds=30.0)
        self.assertEqual(len(false), 1)
        self.assertEqual(false[0]["view"], "strict")
        self.assertEqual(patient[0]["cumulative_false_fraction"], 1.0)
        self.assertEqual(episodes[0]["duration_seconds"], 0.0)

    def test_patient_pareto_and_episode_coalescing(self):
        notes = [Notification("a", 1.0, "event_marker", 0.1), Notification("a", 10.0, "event_marker", 0.3), Notification("b", 2.0, "event_marker", 0.2)]
        patient, false, episodes = build_diagnostics({("gate80", "event_marker"): notes}, [], [], {"a": "p1", "b": "p2"}, None, early_seconds=0.0, post_seconds_by_tier={"event_marker": 0.0}, lookback_seconds_by_tier={"event_marker": 10.0}, episode_gap_seconds=10.0)
        strict = [row for row in patient if row["view"] == "strict"]
        self.assertEqual(strict[0]["patient_id"], "p1")
        self.assertAlmostEqual(strict[0]["cumulative_false_fraction"], 2 / 3)
        self.assertEqual(len([row for row in episodes if row["view"] == "strict"]), 2)
        self.assertEqual(len(false), 6)

    def test_candidate_evidence_only_uses_available_rows(self):
        notes = [Notification("r", 5.0, "event_marker", 0.1)]
        candidates = {
            "record_ids": np.asarray(["r", "r", "r"]), "starts_seconds": np.asarray([1.0, 4.0, 6.0]),
            "ends_seconds": np.asarray([2.0, 4.5, 7.0]),
            "feature_window_starts_seconds": np.asarray([0.0, 3.0, 5.0]),
            "confirmation_probability": np.asarray([0.99, 0.2, 0.9]), "adjusted_probability_at_onset": np.asarray([0.99, 0.3, 0.8]),
            "seizure_probability_at_onset": np.asarray([0.99, 0.4, 0.9]), "artifact_probability_at_onset": np.asarray([0.1, 0.1, 0.2]),
        }
        _, false, _ = build_diagnostics({("confirmation460", "event_marker"): notes}, [], [], {"r": "p"}, candidates, early_seconds=0.0, post_seconds_by_tier={"event_marker": 0.0}, lookback_seconds_by_tier={"event_marker": 2.0}, episode_gap_seconds=0.0)
        self.assertEqual(false[0]["candidate_count_available"], 1)
        self.assertAlmostEqual(false[0]["confirmation_probability_max"], 0.2)
        self.assertEqual(false[0]["candidate_npz_row_at_max_confirmation"], 1)

    def test_gate_does_not_bind_confirmation_candidates_and_summary_concentrates(self):
        notes = [Notification("r", 5.0, "event_marker", 0.1)]
        patient, false, _ = build_diagnostics(
            {("gate80", "event_marker"): notes}, [], [], {"r": "p"},
            {"record_ids": np.asarray(["r"])}, early_seconds=0.0,
            post_seconds_by_tier={"event_marker": 0.0},
            lookback_seconds_by_tier={"event_marker": 10.0}, episode_gap_seconds=0.0,
        )
        self.assertNotIn("confirmation_probability_max", false[0])
        summary = build_summary(patient, false)["gate80/event_marker/strict"]
        self.assertEqual(summary["false_notifications"], 1)
        self.assertEqual(summary["patients_with_false_notifications"], 1)
        self.assertEqual(summary["top10_cumulative_fraction"], 1.0)

    def test_split_leakage_is_rejected(self):
        dev = {"patients": {"p"}}
        evaluation = {"patients": {"p"}}
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_split_identities(dev, evaluation, {})


if __name__ == "__main__":
    unittest.main()
