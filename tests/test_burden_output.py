import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from evaluate_ceribell_inspired_output import (
    _evaluate_output,
    _select_epoch_threshold,
    candidate_confirmation_evidence_decisions,
    causal_gate_evidence_decisions,
)
from optimized_pipeline.burden import (
    BurdenConfig,
    EVENT_MARK_LEVEL,
    Notification,
    build_burden_notifications,
    build_burden_trace,
    build_event_marker_notifications,
    notification_metrics,
    notification_reference_metrics,
)
from optimized_pipeline.contracts import WindowBatch
from optimized_pipeline.postprocessing import AlarmConfig, Interval


class BurdenOutputTests(unittest.TestCase):
    @staticmethod
    def _batch(size=5):
        return WindowBatch(
            features=np.zeros((size, 80), dtype=np.float32),
            labels=np.zeros(size, dtype=np.int8),
            patient_ids=np.asarray(["p"] * size),
            record_ids=np.asarray(["r"] * size),
            starts_seconds=np.arange(size, dtype=float),
            window_seconds=1.0,
            feature_schema_id="ceribell8_robust80_v1",
        )

    def test_gate_duration_confirmation_is_causal_and_does_not_backfill(self):
        batch = self._batch()
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=2.0,
            merge_gap_seconds=0.0,
            refractory_seconds=99.0,
        )
        decisions = causal_gate_evidence_decisions(
            batch,
            np.asarray([0.9, 0.9, 0.9, 0.1, 0.1]),
            np.zeros(5),
            config,
        )
        self.assertEqual(decisions.tolist(), [0, 1, 1, 0, 0])

    def test_candidate_run_uses_only_its_onset_confirmation(self):
        batch = self._batch()
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=0.0,
        )
        candidate_batch = {
            "record_ids": np.asarray(["r", "r"]),
            "feature_window_starts_seconds": np.asarray([0.0, 3.0]),
        }
        decisions, missing = candidate_confirmation_evidence_decisions(
            batch,
            np.asarray([0.9, 0.9, 0.1, 0.9, 0.1]),
            np.zeros(5),
            config,
            candidate_batch,
            np.asarray([0.9, 0.1]),
            confirmation_threshold=0.5,
        )
        self.assertEqual(missing, 0)
        self.assertEqual(decisions.tolist(), [1, 1, 0, 0, 0])

    def test_sliding_confirmation_is_causal_record_local_and_drops_partial_tail(self):
        config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=2.0,
            burden_window_seconds=20.0,
            minimum_history_seconds=10.0,
        )
        points = build_burden_trace(
            [
                Interval("a", 8.0, 12.0),
                Interval("b", 0.0, 2.0),
            ],
            {"a": 25.0, "b": 10.0, "c": 9.9},
            config,
        )
        self.assertEqual(len(points), 17)
        self.assertEqual(
            [(p.record_id, p.available_at_seconds) for p in points[:2]],
            [("a", 10.0), ("a", 11.0)],
        )
        a = [point for point in points if point.record_id == "a"]
        b = [point for point in points if point.record_id == "b"]
        self.assertTrue(a[0].epoch_positive)   # [0, 10] has two seconds.
        self.assertFalse(a[10].epoch_positive)  # Current [19, 20] is not evidence.
        self.assertFalse(a[11].epoch_positive)
        self.assertFalse(b[0].epoch_positive)  # Evidence ended before confirmation.
        self.assertEqual(a[-1].available_at_seconds, 25.0)

    def test_future_evidence_does_not_change_emitted_prefix(self):
        config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=30.0,
            minimum_history_seconds=10.0,
        )
        first = build_burden_trace(
            [Interval("r", 1.0, 2.0)], {"r": 30.0}, config
        )
        second = build_burden_trace(
            [Interval("r", 1.0, 2.0), Interval("r", 21.0, 22.0)],
            {"r": 30.0},
            config,
        )
        self.assertEqual(first[:11], second[:11])

    def test_marker_and_hysteretic_burden_notification(self):
        config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=30.0,
            minimum_history_seconds=10.0,
            notification_threshold=0.5,
            reset_threshold=0.25,
            notification_cooldown_seconds=0.0,
        )
        points = build_burden_trace(
            [
                Interval("r", 0.0, 20.0),
                Interval("r", 80.0, 100.0),
            ],
            {"r": 120.0},
            config,
        )
        markers = build_event_marker_notifications(points)
        burden = build_burden_notifications(points, config)
        self.assertEqual([item.time_seconds for item in markers], [10.0, 81.0])
        self.assertEqual({item.level for item in markers}, {EVENT_MARK_LEVEL})
        self.assertNotIn(EVENT_MARK_LEVEL, {item.level for item in burden})
        self.assertEqual([item.time_seconds for item in burden], [15.0, 95.0])

    def test_burden_counts_accepted_seconds_with_fixed_window_denominator(self):
        config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=10.0,
            burden_window_seconds=300.0,
            minimum_history_seconds=1.0,
        )
        points = build_burden_trace(
            [Interval("r", 0.0, 20.0)], {"r": 320.0}, config
        )
        by_time = {point.available_at_seconds: point for point in points}
        self.assertNotIn(9.0, by_time)
        self.assertAlmostEqual(by_time[10.0].burden_fraction, 10.0 / 300.0)
        self.assertAlmostEqual(by_time[20.0].burden_fraction, 20.0 / 300.0)
        self.assertAlmostEqual(by_time[310.0].burden_fraction, 10.0 / 300.0)
        self.assertAlmostEqual(by_time[320.0].burden_fraction, 0.0)

    def test_single_evidence_second_is_not_dilated_in_burden(self):
        config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=30.0,
            minimum_history_seconds=1.0,
        )
        points = build_burden_trace(
            [Interval("r", 9.0, 10.0)], {"r": 40.0}, config
        )
        self.assertTrue(points[0].epoch_positive)
        self.assertAlmostEqual(points[0].burden_fraction, 1.0 / 30.0)
        self.assertAlmostEqual(points[-1].burden_fraction, 0.0)

    def test_record_boundary_resets_confirmation_burden_and_marker_state(self):
        config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=20.0,
            minimum_history_seconds=1.0,
        )
        points = build_burden_trace(
            [Interval("a", 19.0, 20.0), Interval("b", 0.0, 1.0)],
            {"a": 20.0, "b": 10.0},
            config,
        )
        b = [point for point in points if point.record_id == "b"]
        self.assertEqual(b[0].evidence_seconds, 1.0)
        self.assertAlmostEqual(b[0].burden_fraction, 1.0 / 20.0)
        self.assertEqual(
            [
                (item.record_id, item.time_seconds)
                for item in build_event_marker_notifications(points)
            ],
            [("a", 20.0)],
        )

    def test_short_events_can_count_false_or_be_ignored(self):
        config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=20.0,
            minimum_history_seconds=10.0,
        )
        points = build_burden_trace(
            [Interval("r", 8.0, 10.0), Interval("r", 20.0, 22.0)],
            {"r": 40.0},
            config,
        )
        notifications = build_event_marker_notifications(points)
        target = [Interval("r", 20.0, 35.0)]
        short = [Interval("r", 8.0, 10.0)]
        strict = notification_metrics(
            target, notifications, {"r": 40.0}, post_event_tolerance_seconds=10.0
        )
        ignored = notification_metrics(
            target,
            notifications,
            {"r": 40.0},
            post_event_tolerance_seconds=10.0,
            ignored_events=short,
        )
        self.assertEqual(strict.detected_events, 1)
        self.assertEqual(strict.false_notifications, 1)
        self.assertEqual(ignored.false_notifications, 0)
        self.assertEqual(ignored.ignored_notifications, 1)

    def test_truth_burden_crossings_use_one_fixed_model_independent_config(self):
        split_data = {
            "durations": {"r": 120.0},
            "target_events": [Interval("r", 0.0, 35.0)],
            "short_events": [],
        }
        truth_config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=50.0,
            minimum_history_seconds=10.0,
            notification_cooldown_seconds=0.0,
        )
        crossing_counts = []
        for prediction_threshold in (1.0, 5.0):
            prediction_config = BurdenConfig(
                epoch_seconds=10.0,
                minimum_evidence_seconds=prediction_threshold,
                burden_window_seconds=50.0,
                minimum_history_seconds=10.0,
                notification_cooldown_seconds=0.0,
            )
            result = _evaluate_output(
                [Interval("r", 0.0, 20.0)],
                split_data,
                prediction_config,
                truth_config,
                burden_levels=(0.1, 0.3),
                early_tolerance=0.0,
                marker_post_tolerance=10.0,
                burden_post_tolerance=30.0,
            )
            crossing_counts.append(
                tuple(
                    result["tiers"][tier]["truth_burden_crossings"]
                    for tier in ("burden_10pct", "burden_30pct")
                )
            )
        self.assertEqual(crossing_counts[0], crossing_counts[1])

    def test_false_notification_denominator_excludes_matching_tolerances(self):
        metrics = notification_metrics(
            [Interval("r", 100.0, 120.0)],
            [],
            {"r": 200.0},
            early_tolerance_seconds=30.0,
            post_event_tolerance_seconds=10.0,
        )
        self.assertAlmostEqual(metrics.scored_non_target_hours, 140.0 / 3600.0)

    def test_tolerance_edges_are_lower_inclusive_and_upper_exclusive(self):
        event = [Interval("r", 100.0, 120.0)]
        durations = {"r": 200.0}
        at_early_edge = notification_metrics(
            event,
            [Notification("r", 70.0, EVENT_MARK_LEVEL, 0.0)],
            durations,
            early_tolerance_seconds=30.0,
            post_event_tolerance_seconds=10.0,
        )
        at_post_edge = notification_metrics(
            event,
            [Notification("r", 130.0, EVENT_MARK_LEVEL, 0.0)],
            durations,
            early_tolerance_seconds=30.0,
            post_event_tolerance_seconds=10.0,
        )
        self.assertEqual(at_early_edge.detected_events, 1)
        self.assertEqual(at_post_edge.detected_events, 0)
        self.assertEqual(at_post_edge.false_notifications, 1)

    def test_crossing_matcher_maximizes_one_to_one_matches_before_latency(self):
        reference = [
            Notification("r", 4.0, "truth", 0.1),
            Notification("r", 10.0, "truth", 0.1),
        ]
        predicted = [
            Notification("r", 0.0, "prediction", 0.1),
            Notification("r", 6.0, "prediction", 0.1),
        ]
        metrics = notification_reference_metrics(
            reference, predicted, tolerance_seconds=6.0
        )
        self.assertEqual(metrics["detected_reference_notifications"], 2)
        self.assertEqual(metrics["false_predicted_notifications"], 0)
        self.assertEqual(metrics["median_crossing_latency_seconds"], -4.0)

    def test_dev_sensitivity_constraint_has_no_best_effort_fallback(self):
        config = BurdenConfig(
            epoch_seconds=10.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=20.0,
            minimum_history_seconds=1.0,
        )
        split_data = {
            "durations": {"r": 40.0},
            "target_events": [Interval("r", 0.0, 20.0)],
            "short_events": [],
        }
        selected, grid, source, floor, met = _select_epoch_threshold(
            [Interval("r", 0.0, 1.0)],
            split_data,
            config,
            evidence_seconds_grid=(2.0, 3.0),
            maximum_sensitivity_loss=0.02,
            early_tolerance=0.0,
            post_tolerance=0.0,
            source_window_seconds=1.0,
        )
        self.assertEqual(source.event_sensitivity, 1.0)
        self.assertEqual(floor, 0.98)
        self.assertFalse(any(item["eligible"] for item in grid))
        self.assertFalse(met)
        self.assertIsNone(selected)


if __name__ == "__main__":
    unittest.main()
