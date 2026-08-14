import math
import unittest

import numpy as np

from Seizure_Detection.optimized_pipeline.features import (
    FEATURE_SCHEMA_ID,
    _channel_features,
    extract_robust_features,
    make_window_labels,
)
from Seizure_Detection.optimized_pipeline.metrics import (
    event_metrics,
    labels_to_intervals,
    window_metrics,
)
from Seizure_Detection.optimized_pipeline.postprocessing import (
    AlarmConfig,
    Interval,
    artifact_adjusted_probability,
    build_alarm_intervals,
    causal_vote,
)
from Seizure_Detection.optimized_pipeline.calibration import PlattCalibrator
from Seizure_Detection.optimized_pipeline.contracts import WindowBatch
from Seizure_Detection.optimized_pipeline.selection import select_alarm_config
from Seizure_Detection.optimized_pipeline.splitting import grouped_train_validation_test_split
from Seizure_Detection.optimized_pipeline.train import train_integrated_detector
from Seizure_Detection.prepare_chbmit_optimized import (
    CASE_TO_SUBJECT,
    TARGET_ELECTRODE_PAIRS,
    parse_summary,
)
from Seizure_Detection.prepare_siena_optimized import _valid_segments, _window_labels


class FeatureTests(unittest.TestCase):
    def test_feature_shape_and_finite_values(self):
        sampling_rate = 256
        time = np.arange(sampling_rate * 2) / sampling_rate
        data = np.column_stack(
            [np.sin(2 * np.pi * frequency * time) for frequency in (4, 8, 16, 32)]
        )
        features = extract_robust_features(data, sampling_rate)
        self.assertEqual(features.shape, (2, 40))
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(FEATURE_SCHEMA_ID, "temporal4_robust40_v1")

    def test_vectorized_features_match_scalar_reference(self):
        rng = np.random.default_rng(11)
        data = rng.normal(size=(512, 4))
        actual = extract_robust_features(data, 256)
        expected = np.vstack(
            [
                np.concatenate(
                    [_channel_features(window[:, channel], 256) for channel in range(4)]
                )
                for window in data.reshape(2, 256, 4)
            ]
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_siena_mask_splits_valid_monitoring_segments(self):
        class Interval:
            def __init__(self, start, end):
                self.start_seconds = start
                self.end_seconds = end

        self.assertEqual(
            _valid_segments(100.0, (Interval(20.0, 30.0), Interval(60.0, 70.0))),
            ((0.0, 20.0), (30.0, 60.0), (70.0, 100.0)),
        )

    def test_siena_window_labels_use_half_window_overlap(self):
        class Interval:
            start_seconds = 1.5
            end_seconds = 2.5

        np.testing.assert_array_equal(_window_labels([0.0, 1.0, 2.0, 3.0], (Interval(),), 1.0), [0, 1, 1, 0])

    def test_labels_use_fraction_of_full_window_and_drop_tail(self):
        labels = np.zeros(18, dtype=int)
        labels[2:6] = 1
        labels[8:13] = 1
        result = make_window_labels(labels, sampling_rate_hz=4, window_seconds=2, min_fraction=0.5)
        np.testing.assert_array_equal(result, [1, 1])

    def test_chbmit_summary_parser_supports_numbered_seizures(self):
        import tempfile
        from pathlib import Path

        content = """File Name: chb01_01.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 10 seconds
Seizure 1 End Time: 20 seconds
Seizure 2 Start Time: 30 seconds
Seizure 2 End Time: 40 seconds
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.txt"
            path.write_text(content, encoding="utf-8")
            self.assertEqual(parse_summary(path)["chb01_01.edf"], ((10.0, 20.0), (30.0, 40.0)))
        self.assertEqual(
            TARGET_ELECTRODE_PAIRS,
            (("F7", "T7"), ("T7", "P7"), ("F8", "T8"), ("T8", "P8")),
        )
        self.assertEqual(CASE_TO_SUBJECT["chb21"], "chb01")

    def test_chbmit_summary_parser_rejects_declared_count_mismatch(self):
        import tempfile
        from pathlib import Path

        content = """File Name: chb01_01.edf
Number of Seizures in File: 2
Seizure Start Time: 10 seconds
Seizure End Time: 20 seconds
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.txt"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "declared seizure count"):
                parse_summary(path)


class SplitTests(unittest.TestCase):
    def test_group_split_is_disjoint_and_reproducible(self):
        groups = np.repeat(["p1", "p2", "p3", "p4", "p5"], [4, 3, 5, 2, 6])
        first = grouped_train_validation_test_split(groups, random_state=7)
        second = grouped_train_validation_test_split(groups, random_state=7)
        np.testing.assert_array_equal(first.train, second.train)
        all_indices = np.concatenate((first.train, first.validation, first.test))
        np.testing.assert_array_equal(np.sort(all_indices), np.arange(groups.size))
        self.assertFalse(set(groups[first.train]) & set(groups[first.validation]))
        self.assertFalse(set(groups[first.train]) & set(groups[first.test]))
        self.assertFalse(set(groups[first.validation]) & set(groups[first.test]))

    def test_group_split_can_require_both_classes(self):
        groups = np.repeat(["p1", "p2", "p3", "p4", "p5", "p6"], 4)
        labels = np.tile([0, 0, 1, 1], 6)
        split = grouped_train_validation_test_split(groups, labels=labels, random_state=3)
        self.assertEqual(np.unique(labels[split.train]).size, 2)
        self.assertEqual(np.unique(labels[split.validation]).size, 2)
        self.assertEqual(np.unique(labels[split.test]).size, 2)

    def test_group_split_reserves_multiple_test_groups_when_available(self):
        groups = np.repeat([f"p{index}" for index in range(14)], 4)
        labels = np.tile([0, 0, 1, 1], 14)
        split = grouped_train_validation_test_split(groups, labels=labels, random_state=42)
        self.assertEqual(len(np.unique(groups[split.train])), 8)
        self.assertEqual(len(np.unique(groups[split.validation])), 3)
        self.assertEqual(len(np.unique(groups[split.test])), 3)

    def test_fixed_test_groups_do_not_depend_on_labels(self):
        groups = np.repeat([f"p{index}" for index in range(8)], 4)
        labels_a = np.tile([0, 0, 1, 1], 8)
        labels_b = np.concatenate(
            [
                [0, 0, 0, 1] if index % 2 else [0, 1, 1, 1]
                for index in range(8)
            ]
        )
        first = grouped_train_validation_test_split(
            groups, labels=labels_a, random_state=17
        )
        second = grouped_train_validation_test_split(
            groups, labels=labels_b, random_state=17
        )
        self.assertEqual(
            set(groups[first.test].tolist()), set(groups[second.test].tolist())
        )

    def test_fixed_test_split_does_not_require_both_test_classes(self):
        groups = np.repeat([f"p{index}" for index in range(8)], 4)
        fixed = grouped_train_validation_test_split(groups, random_state=23)
        test_groups = set(groups[fixed.test].tolist())
        labels = np.tile([0, 0, 1, 1], 8)
        labels[np.isin(groups, list(test_groups))] = 0
        split = grouped_train_validation_test_split(
            groups, labels=labels, random_state=23
        )
        self.assertEqual(test_groups, set(groups[split.test].tolist()))


class AlarmTests(unittest.TestCase):
    def test_artifact_gate_preserves_high_confidence_override(self):
        adjusted = artifact_adjusted_probability(
            np.asarray([0.8, 0.95, 0.7]),
            np.asarray([1.0, 1.0, 0.0]),
            artifact_suppression=1.0,
            seizure_override_threshold=0.9,
        )
        np.testing.assert_allclose(adjusted, [0.0, 0.95, 0.7])

    def test_causal_vote_does_not_use_future_windows(self):
        np.testing.assert_array_equal(causal_vote([1, 0, 1, 0], 3, 2), [0, 0, 1, 0])

    def test_vectorized_causal_vote_matches_scalar_reference(self):
        predictions = np.random.default_rng(7).integers(0, 2, size=257, dtype=np.int8)
        for window_size, votes_required in ((1, 1), (3, 2), (5, 3), (11, 7)):
            expected = []
            for index in range(predictions.size):
                start = max(0, index - window_size + 1)
                expected.append(int(predictions[start : index + 1].sum() >= votes_required))
            np.testing.assert_array_equal(
                causal_vote(predictions, window_size, votes_required), expected
            )

    def test_vectorized_causal_vote_matches_scalar_reference(self):
        rng = np.random.default_rng(17)
        for size in (0, 1, 2, 7, 64):
            values = rng.integers(0, 2, size=size, dtype=np.int8)
            for window_size in (1, 2, 5):
                for votes_required in range(1, window_size + 1):
                    expected = np.asarray(
                        [
                            int(
                                values[max(0, index - window_size + 1) : index + 1].sum()
                                >= votes_required
                            )
                            for index in range(size)
                        ],
                        dtype=np.int8,
                    )
                    np.testing.assert_array_equal(
                        causal_vote(values, window_size, votes_required), expected
                    )

    def test_alarm_builder_merges_and_applies_refractory_period(self):
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=1.0,
            refractory_seconds=3.0,
        )
        alarms = build_alarm_intervals(
            seizure_probability=[0.8, 0.8, 0.0, 0.8, 0.0, 0.0, 0.8],
            artifact_probability=np.zeros(7),
            record_ids=["r1"] * 7,
            starts_seconds=np.arange(7, dtype=float),
            window_seconds=1.0,
            config=config,
        )
        self.assertEqual(alarms, [Interval("r1", 0.0, 4.0)])

    def test_short_runs_are_merged_before_minimum_duration_filter(self):
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=2.0,
            merge_gap_seconds=1.0,
            refractory_seconds=0.0,
        )
        alarms = build_alarm_intervals(
            seizure_probability=[0.8, 0.0, 0.8],
            artifact_probability=np.zeros(3),
            record_ids=["r1"] * 3,
            starts_seconds=np.arange(3, dtype=float),
            window_seconds=1.0,
            config=config,
        )
        self.assertEqual(alarms, [Interval("r1", 0.0, 3.0)])

    def test_alarm_continuing_after_refractory_is_not_discarded(self):
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=3.0,
        )
        alarms = build_alarm_intervals(
            seizure_probability=[0.8, 0.0, 0.8, 0.8, 0.8, 0.8],
            artifact_probability=np.zeros(6),
            record_ids=["r1"] * 6,
            starts_seconds=np.arange(6, dtype=float),
            window_seconds=1.0,
            config=config,
        )
        self.assertEqual(
            alarms,
            [Interval("r1", 0.0, 1.0), Interval("r1", 4.0, 6.0)],
        )

    def test_alarm_output_is_prefix_invariant(self):
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=3,
            votes_required=2,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=0.0,
        )
        probabilities = np.asarray([0.8, 0.8, 0.0, 0.8, 0.0])
        prefix = build_alarm_intervals(
            probabilities[:3], np.zeros(3), ["r1"] * 3, np.arange(3), 1.0, config
        )
        complete = build_alarm_intervals(
            probabilities, np.zeros(5), ["r1"] * 5, np.arange(5), 1.0, config
        )
        self.assertEqual(prefix[0].start_seconds, complete[0].start_seconds)

    def test_records_are_processed_independently(self):
        config = AlarmConfig(vote_window=1, votes_required=1, min_alarm_seconds=1.0)
        alarms = build_alarm_intervals(
            [0.8, 0.8], [0.0, 0.0], ["r1", "r2"], [0.0, 0.0], 1.0, config
        )
        self.assertEqual(alarms, [Interval("r1", 0.0, 1.0), Interval("r2", 0.0, 1.0)])

    def test_interleaved_records_and_unsorted_times_are_grouped_correctly(self):
        config = AlarmConfig(
            vote_window=1,
            votes_required=1,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=0.0,
        )
        alarms = build_alarm_intervals(
            [0.8, 0.8, 0.8, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            ["r2", "r1", "r1", "r2"],
            [1.0, 1.0, 0.0, 0.0],
            1.0,
            config,
        )
        self.assertEqual(
            alarms,
            [Interval("r1", 0.0, 2.0), Interval("r2", 1.0, 2.0)],
        )

    def test_interleaved_records_are_sorted_before_voting(self):
        config = AlarmConfig(
            vote_window=2,
            votes_required=2,
            min_alarm_seconds=1.0,
            merge_gap_seconds=0.0,
            refractory_seconds=0.0,
        )
        alarms = build_alarm_intervals(
            [0.8, 0.8, 0.8, 0.8],
            [0.0, 0.0, 0.0, 0.0],
            ["r1", "r2", "r1", "r2"],
            [1.0, 0.0, 0.0, 1.0],
            1.0,
            config,
        )
        self.assertEqual(
            alarms,
            [Interval("r1", 1.0, 2.0), Interval("r2", 1.0, 2.0)],
        )

    def test_time_gaps_reset_vote_and_do_not_create_long_alarms(self):
        config = AlarmConfig(
            seizure_threshold=0.5,
            artifact_suppression=0.0,
            vote_window=2,
            votes_required=2,
            min_alarm_seconds=1.0,
            merge_gap_seconds=200.0,
            refractory_seconds=0.0,
        )
        alarms = build_alarm_intervals(
            [0.8, 0.8], [0.0, 0.0], ["r1", "r1"], [0.0, 100.0], 1.0, config
        )
        self.assertEqual(alarms, [])


class MetricTests(unittest.TestCase):
    def test_window_metrics(self):
        metrics = window_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(metrics.true_positives, 1)
        self.assertEqual(metrics.false_positives, 1)
        self.assertEqual(metrics.false_negatives, 1)
        self.assertEqual(metrics.true_negatives, 1)
        self.assertAlmostEqual(metrics.sensitivity, 0.5)
        self.assertAlmostEqual(metrics.specificity, 0.5)

    def test_event_metrics_count_false_alarms_and_latency(self):
        true_events = [Interval("r1", 10.0, 20.0), Interval("r1", 40.0, 50.0)]
        alarms = [Interval("r1", 12.0, 18.0), Interval("r1", 25.0, 27.0)]
        metrics = event_metrics(true_events, alarms, {"r1": 3600.0})
        self.assertEqual(metrics.detected_events, 1)
        self.assertEqual(metrics.missed_events, 1)
        self.assertEqual(metrics.false_alarms, 1)
        self.assertAlmostEqual(metrics.event_sensitivity, 0.5)
        self.assertAlmostEqual(metrics.median_detection_latency_seconds, 2.0)
        self.assertTrue(math.isclose(metrics.false_alarms_per_hour, 1 / (3580 / 3600)))

    def test_alarm_duty_cycle_excludes_alarm_time_inside_seizures(self):
        true_events = [Interval("r1", 10.0, 20.0)]
        alarms = [Interval("r1", 10.0, 20.0), Interval("r1", 30.0, 40.0)]
        metrics = event_metrics(true_events, alarms, {"r1": 100.0})
        self.assertAlmostEqual(metrics.alarm_duty_cycle, 10.0 / 90.0)

    def test_repeated_alarm_inside_seizure_is_censored_not_false(self):
        true_events = [Interval("r1", 10.0, 30.0)]
        alarms = [Interval("r1", 12.0, 14.0), Interval("r1", 20.0, 22.0)]
        metrics = event_metrics(true_events, alarms, {"r1": 100.0})
        self.assertEqual(metrics.detected_events, 1)
        self.assertEqual(metrics.false_alarms, 0)
        self.assertEqual(metrics.censored_alarms, 1)

    def test_alarm_matching_ignored_event_is_not_false(self):
        metrics = event_metrics(
            [Interval("r1", 10.0, 30.0)],
            [Interval("r1", 12.0, 14.0), Interval("r1", 42.0, 44.0)],
            {"r1": 100.0},
            ignored_events=[Interval("r1", 40.0, 45.0)],
        )
        self.assertEqual(metrics.detected_events, 1)
        self.assertEqual(metrics.false_alarms, 0)
        self.assertEqual(metrics.ignored_alarms, 1)
        self.assertAlmostEqual(metrics.nonseizure_hours, 75.0 / 3600.0)

    def test_long_alarm_starting_too_early_does_not_detect_later_event(self):
        metrics = event_metrics(
            [Interval("r1", 100.0, 110.0)],
            [Interval("r1", 0.0, 105.0)],
            {"r1": 200.0},
        )
        self.assertEqual(metrics.detected_events, 0)
        self.assertEqual(metrics.false_alarms, 1)

    def test_alarm_onset_inside_early_tolerance_detects_event(self):
        metrics = event_metrics(
            [Interval("r1", 100.0, 110.0)],
            [Interval("r1", 75.0, 80.0)],
            {"r1": 200.0},
            early_detection_tolerance_seconds=30.0,
        )
        self.assertEqual(metrics.detected_events, 1)
        self.assertEqual(metrics.false_alarms, 0)
        self.assertEqual(metrics.median_detection_latency_seconds, -25.0)

    def test_metrics_reject_intervals_outside_record_duration(self):
        with self.assertRaises(ValueError):
            event_metrics([], [Interval("r1", 90.0, 110.0)], {"r1": 100.0})

    def test_label_intervals_do_not_bridge_missing_time(self):
        intervals = labels_to_intervals([1, 1], ["r1", "r1"], [0.0, 100.0], 1.0)
        self.assertEqual(
            intervals,
            [Interval("r1", 0.0, 1.0), Interval("r1", 100.0, 101.0)],
        )


class CalibrationTests(unittest.TestCase):
    def test_platt_calibrator_returns_finite_monotonic_probabilities(self):
        raw = np.asarray([0.05, 0.15, 0.3, 0.7, 0.85, 0.95])
        labels = np.asarray([0, 0, 0, 1, 1, 1])
        calibrated = PlattCalibrator().fit(raw, labels).transform(raw)
        self.assertTrue(np.isfinite(calibrated).all())
        self.assertTrue(np.all(np.diff(calibrated) >= 0))
        self.assertTrue(np.all((calibrated >= 0) & (calibrated <= 1)))

    def test_platt_calibrator_handles_conflicting_extreme_scores(self):
        raw = np.asarray([1e-6, 1e-6, 0.5])
        labels = np.asarray([0, 1, 0])
        calibrator = PlattCalibrator().fit(raw, labels)
        calibrated = calibrator.transform(raw)
        self.assertTrue(np.isfinite(calibrated).all())
        self.assertAlmostEqual(calibrated[0], calibrated[1])
        self.assertGreater(calibrated[0], 0.01)
        self.assertLess(calibrated[0], 0.99)

    def test_platt_calibrator_rejects_nonfinite_probabilities(self):
        with self.assertRaises(ValueError):
            PlattCalibrator().fit([0.1, np.nan], [0, 1])


class TrainingValidationTests(unittest.TestCase):
    def test_operating_point_selection_enforces_sensitivity_floor(self):
        with self.assertRaisesRegex(ValueError, "no alarm configuration"):
            select_alarm_config(
                labels=[0, 1],
                seizure_probability=[0.0, 0.0],
                artifact_probability=[0.0, 0.0],
                record_ids=["p::r", "p::r"],
                starts_seconds=[0.0, 1.0],
                window_seconds=1.0,
                record_durations_seconds={"p::r": 2.0},
                minimum_event_sensitivity=1.0,
            )

    def test_operating_point_selection_rejects_always_on_alarm(self):
        with self.assertRaisesRegex(ValueError, "duty cycle"):
            select_alarm_config(
                labels=[0, 0, 1, 0],
                seizure_probability=[1.0, 1.0, 1.0, 1.0],
                artifact_probability=[0.0, 0.0, 0.0, 0.0],
                record_ids=["p::r"] * 4,
                starts_seconds=[0.0, 1.0, 2.0, 3.0],
                window_seconds=1.0,
                record_durations_seconds={"p::r": 4.0},
                minimum_event_sensitivity=1.0,
                maximum_alarm_duty_cycle=0.1,
                seizure_thresholds=(0.5,),
                artifact_suppressions=(0.0,),
                vote_options=((1, 1),),
                minimum_alarm_seconds=(1.0,),
                merge_gap_seconds=(0.0,),
                refractory_seconds=(0.0,),
            )

    def test_training_rejects_patient_id_collisions_across_datasets(self):
        def batch():
            return WindowBatch(
                features=np.zeros((6, 40)),
                labels=np.asarray([0, 1, 0, 1, 0, 1]),
                patient_ids=np.asarray(["shared"] * 6),
                record_ids=np.asarray(["r"] * 6),
                starts_seconds=np.arange(6, dtype=float),
                window_seconds=1.0,
                feature_schema_id=FEATURE_SCHEMA_ID,
            )

        with self.assertRaisesRegex(ValueError, "patient IDs overlap"):
            train_integrated_detector(batch(), batch(), {})


if __name__ == "__main__":
    unittest.main()
