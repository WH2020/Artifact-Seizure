import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.contracts import WindowBatch
from optimized_pipeline.postprocessing import Interval
from train_tusz_sequential_confirmation import (
    CandidateRuns,
    assert_disjoint_split_patients,
    balanced_training_weights,
    enumerate_candidate_seconds,
    extract_causal_features,
    label_candidate_seconds,
    load_evaluation_after_freeze,
    merge_event_rows,
    sample_training_rows,
    sequential_alarms,
    select_hard_constrained_threshold,
)


def _batch(features=None, patient_ids=None, record_ids=None, starts=None):
    if features is None:
        features = np.arange(6 * 80, dtype=np.float32).reshape(6, 80)
    size = features.shape[0]
    return WindowBatch(
        features=features,
        labels=np.zeros(size, dtype=np.int8),
        patient_ids=np.asarray(patient_ids if patient_ids is not None else ["p"] * size),
        record_ids=np.asarray(record_ids if record_ids is not None else ["r"] * size),
        starts_seconds=np.asarray(starts if starts is not None else np.arange(size), dtype=float),
        window_seconds=1.0,
        feature_schema_id="ceribell8_robust80_v1",
    )


class SequentialConfirmationTests(unittest.TestCase):
    def test_causal_feature_extraction_uses_current_and_past_only(self):
        batch = _batch()
        first = extract_causal_features(batch, np.asarray([2]))
        changed = batch.features.copy()
        changed[3:] += 10000
        second = extract_causal_features(_batch(changed), np.asarray([2]))

        self.assertEqual(first.shape, (1, 460))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(first[0, 80:160], batch.features[1:3].mean(axis=0))
        np.testing.assert_allclose(first[0, 240:320], batch.features[0:3].mean(axis=0))

    def test_causal_history_resets_after_source_timing_gap(self):
        features = np.arange(4 * 80, dtype=np.float32).reshape(4, 80)
        batch = _batch(features=features, starts=[0.0, 1.0, 10.0, 11.0])
        extracted = extract_causal_features(batch, np.asarray([2]))

        np.testing.assert_array_equal(extracted[0, 80:160], features[2])
        np.testing.assert_array_equal(extracted[0, 240:320], features[2])
        np.testing.assert_array_equal(extracted[0, 160:240], np.zeros(80))
        np.testing.assert_array_equal(extracted[0, 320:400], np.zeros(80))

    def test_run_expansion_scores_every_aligned_causal_second(self):
        runs = CandidateRuns(
            patient_ids=np.asarray(["p"]),
            record_ids=np.asarray(["r"]),
            starts_seconds=np.asarray([2.0]),
            ends_seconds=np.asarray([5.0]),
        )
        rows = enumerate_candidate_seconds(_batch(), runs)

        self.assertEqual(rows["source_indices"].tolist(), [1, 2, 3])
        self.assertEqual(rows["feature_window_starts_seconds"].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(rows["starts_seconds"].tolist(), [2.0, 3.0, 4.0])
        self.assertEqual(rows["run_ids"].tolist(), [0, 0, 0])

    def test_negative_sampling_caps_episodes_and_balances_patients(self):
        labels = np.asarray([1, 1, 1, 1] + [0] * 12, dtype=np.int8)
        event_indices = np.asarray([10, 10, 11, 11] + [-1] * 12)
        patient_ids = np.asarray(["pos"] * 4 + ["a"] * 8 + ["b"] * 4)
        run_ids = np.asarray([90, 90, 91, 91, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3])
        selected, summary = sample_training_rows(
            labels,
            event_indices,
            patient_ids,
            run_ids,
            positive_rows_per_event=2,
            negative_rows_per_episode=2,
            negative_rows_per_patient=10,
            random_state=7,
        )

        selected_negative = selected[labels[selected] == 0]
        selected_positive = selected[labels[selected] == 1]
        self.assertEqual(summary["positive_rows_per_event_cap"], 2)
        self.assertEqual([np.sum(event_indices[selected_positive] == event) for event in (10, 11)], [2, 2])
        self.assertEqual([np.sum(patient_ids[selected_negative] == patient) for patient in ("a", "b")], [4, 4])
        self.assertTrue(all(np.sum(run_ids[selected_negative] == run) <= 2 for run in (0, 1, 2, 3)))

    def test_sampling_caps_each_group_without_shrinking_all_to_smallest(self):
        labels = np.asarray([1] * 7 + [0] * 8, dtype=np.int8)
        event_indices = np.asarray([1] + [2] * 6 + [-1] * 8)
        patients = np.asarray(["pos"] * 7 + ["a"] + ["b"] * 7)
        runs = np.arange(15)
        selected, summary = sample_training_rows(
            labels,
            event_indices,
            patients,
            runs,
            positive_rows_per_event=4,
            negative_rows_per_episode=1,
            negative_rows_per_patient=5,
            random_state=3,
        )
        self.assertEqual(summary["positive_rows_per_event_min"], 1)
        self.assertEqual(summary["positive_rows_per_event_max"], 4)
        self.assertEqual(summary["negative_rows_per_patient_min"], 1)
        self.assertEqual(summary["negative_rows_per_patient_max"], 5)
        self.assertEqual(int(np.sum(labels[selected] == 1)), 5)
        self.assertEqual(int(np.sum(labels[selected] == 0)), 6)

    def test_training_weights_balance_classes_events_and_negative_patients(self):
        labels = np.asarray([1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
        event_indices = np.asarray([10, 10, 11, -1, -1, -1, -1])
        patients = np.asarray(["x", "x", "x", "a", "b", "b", "b"])
        weights = balanced_training_weights(labels, event_indices, patients)
        self.assertAlmostEqual(weights[labels == 1].sum(), labels.size / 2)
        self.assertAlmostEqual(weights[labels == 0].sum(), labels.size / 2)
        self.assertAlmostEqual(weights[event_indices == 10].sum(), weights[event_indices == 11].sum())
        self.assertAlmostEqual(weights[patients == "a"].sum(), weights[patients == "b"].sum())

    def test_short_event_rows_are_ignored_and_long_event_rows_are_positive(self):
        rows = {
            "record_ids": np.asarray(["r", "r", "r"]),
            "starts_seconds": np.asarray([1.0, 10.0, 30.0]),
            "ends_seconds": np.asarray([2.0, 11.0, 31.0]),
        }
        events = [
            {"interval": Interval("r", 0.0, 5.0)},
            {"interval": Interval("r", 9.0, 21.0)},
        ]
        labels, event_indices = label_candidate_seconds(rows, events, 10.0)

        self.assertEqual(labels.tolist(), [-1, 1, 0])
        self.assertEqual(event_indices.tolist(), [0, 1, -1])

    def test_overlapping_and_adjacent_annotations_merge_before_duration_labeling(self):
        rows = [
            {"patient_id": "p", "record_id": "r", "interval": Interval("r", 1.0, 5.0)},
            {"patient_id": "p", "record_id": "r", "interval": Interval("r", 4.0, 8.0)},
            {"patient_id": "p", "record_id": "r", "interval": Interval("r", 8.0, 13.0)},
            {"patient_id": "p", "record_id": "r", "interval": Interval("r", 13.5, 14.0)},
            {"patient_id": "p", "record_id": "r", "interval": Interval("r", 20.0, 22.0)},
        ]
        merged = merge_event_rows(rows)
        self.assertEqual(
            [(row["interval"].start_seconds, row["interval"].end_seconds) for row in merged],
            [(1.0, 14.0), (20.0, 22.0)],
        )
        candidates = {
            "record_ids": np.asarray(["r", "r"]),
            "starts_seconds": np.asarray([7.0, 20.0]),
            "ends_seconds": np.asarray([8.0, 21.0]),
        }
        labels, _ = label_candidate_seconds(candidates, merged, 10.0)
        self.assertEqual(labels.tolist(), [1, -1])

    def test_split_patients_must_be_disjoint(self):
        assert_disjoint_split_patients({"train": {"p1"}, "dev": {"p2"}, "eval": {"p3"}})
        with self.assertRaisesRegex(ValueError, "train/dev patient overlap"):
            assert_disjoint_split_patients({"train": {"p1"}, "dev": {"p1"}})

    def test_eval_loader_requires_frozen_dev_settings(self):
        with patch("train_tusz_sequential_confirmation.WindowBatch.from_npz") as loader:
            with self.assertRaisesRegex(RuntimeError, "only be loaded after"):
                load_evaluation_after_freeze("eval.npz", {})
            loader.assert_not_called()

            frozen = {
                "frozen_at_utc": "2026-01-01T00:00:00+00:00",
                "confirmation_threshold": 0.1,
                "vote_window": 3,
                "votes_required": 2,
                "override_threshold": None,
                "early_detection_tolerance_seconds": 30.0,
                "short_event_policy": "ignore merged events with duration <= threshold",
                "calibrator": {"slope": 1.0, "intercept": 0.0, "fitted": True},
            }
            load_evaluation_after_freeze("eval.npz", frozen)
            loader.assert_called_once_with("eval.npz")

    def test_event_marker_constraint_rejects_sensitivity_loss_without_fallback(self):
        rows = {
            "record_ids": np.asarray(["r1", "r2"]),
            "run_ids": np.asarray([0, 1]),
            "starts_seconds": np.asarray([1.0, 1.0]),
            "ends_seconds": np.asarray([2.0, 2.0]),
        }
        events = [Interval("r1", 1.0, 15.0), Interval("r2", 1.0, 15.0)]
        durations = {"r1": 20.0, "r2": 20.0}
        source = [Interval("r1", 1.0, 2.0), Interval("r2", 1.0, 2.0)]
        probability = np.asarray([0.9, 0.1])

        selected, grid, source_metrics = select_hard_constrained_threshold(
            rows,
            probability,
            events,
            durations,
            source,
            thresholds=(0.0, 0.5),
            vote_configs=((1, 1),),
            maximum_sensitivity_loss=0.02,
            minimum_false_alarm_reduction=0.0,
            tolerance_seconds=0.0,
        )
        self.assertEqual(source_metrics.event_sensitivity, 1.0)
        self.assertEqual(selected["threshold"], 0.0)
        self.assertEqual([item["eligible"] for item in grid], [True, False])
        rejected, rejected_grid, _ = select_hard_constrained_threshold(
            rows,
            probability,
            events,
            durations,
            source,
            thresholds=(0.5,),
            vote_configs=((1, 1),),
            maximum_sensitivity_loss=0.02,
            minimum_false_alarm_reduction=0.0,
            tolerance_seconds=0.0,
        )
        self.assertIsNone(rejected)
        self.assertFalse(rejected_grid[0]["eligible"])

    def test_event_marker_constraint_requires_false_alarm_reduction(self):
        rows = {
            "record_ids": np.asarray(["r1", "n1"]),
            "run_ids": np.asarray([0, 1]),
            "starts_seconds": np.asarray([1.0, 1.0]),
            "ends_seconds": np.asarray([2.0, 2.0]),
        }
        events = [Interval("r1", 1.0, 15.0)]
        durations = {"r1": 20.0, "n1": 20.0}
        source = [Interval("r1", 1.0, 2.0), Interval("n1", 1.0, 2.0)]
        selected, grid, _ = select_hard_constrained_threshold(
            rows,
            np.asarray([0.9, 0.9]),
            events,
            durations,
            source,
            thresholds=(0.0, 0.5),
            vote_configs=((1, 1),),
            maximum_sensitivity_loss=0.02,
            minimum_false_alarm_reduction=0.30,
            tolerance_seconds=0.0,
        )
        self.assertIsNone(selected)
        self.assertFalse(any(item["eligible"] for item in grid))

    def test_causal_vote_filters_isolated_seconds_without_backfill(self):
        rows = {
            "record_ids": np.asarray(["r"] * 4),
            "run_ids": np.asarray([0] * 4),
            "starts_seconds": np.asarray([1.0, 2.0, 3.0, 4.0]),
            "ends_seconds": np.asarray([2.0, 3.0, 4.0, 5.0]),
        }
        probability = np.asarray([0.9, 0.1, 0.9, 0.9])
        alarms = sequential_alarms(
            rows,
            probability,
            threshold=0.5,
            vote_window=3,
            votes_required=2,
        )
        self.assertEqual(
            [(alarm.start_seconds, alarm.end_seconds) for alarm in alarms],
            [(3.0, 5.0)],
        )

    def test_high_confidence_override_recovers_only_high_isolated_second(self):
        rows = {
            "record_ids": np.asarray(["r"] * 3),
            "run_ids": np.asarray([0] * 3),
            "starts_seconds": np.asarray([1.0, 2.0, 3.0]),
            "ends_seconds": np.asarray([2.0, 3.0, 4.0]),
        }
        alarms = sequential_alarms(
            rows,
            np.asarray([0.9, 0.1, 0.6]),
            threshold=0.5,
            vote_window=3,
            votes_required=2,
            override_threshold=0.8,
        )
        self.assertEqual(
            [(alarm.start_seconds, alarm.end_seconds) for alarm in alarms],
            [(1.0, 2.0), (3.0, 4.0)],
        )

    def test_high_confidence_override_must_exceed_low_threshold(self):
        rows = {
            "record_ids": np.asarray(["r"]),
            "run_ids": np.asarray([0]),
            "starts_seconds": np.asarray([1.0]),
            "ends_seconds": np.asarray([2.0]),
        }
        with self.assertRaisesRegex(ValueError, "greater than threshold"):
            sequential_alarms(
                rows,
                np.asarray([0.9]),
                threshold=0.5,
                vote_window=3,
                votes_required=2,
                override_threshold=0.5,
            )

    def test_threshold_selector_records_override_configuration(self):
        rows = {
            "record_ids": np.asarray(["r1", "r1", "n1", "n1"]),
            "run_ids": np.asarray([0, 0, 1, 1]),
            "starts_seconds": np.asarray([1.0, 2.0, 1.0, 2.0]),
            "ends_seconds": np.asarray([2.0, 3.0, 2.0, 3.0]),
        }
        events = [Interval("r1", 1.0, 15.0)]
        durations = {"r1": 20.0, "n1": 20.0}
        source = [Interval("r1", 1.0, 3.0), Interval("n1", 1.0, 3.0)]
        selected, grid, _ = select_hard_constrained_threshold(
            rows,
            np.asarray([0.9, 0.01, 0.01, 0.01]),
            events,
            durations,
            source,
            thresholds=(0.05,),
            vote_configs=((2, 2),),
            override_thresholds=(0.8,),
            maximum_sensitivity_loss=0.02,
            minimum_false_alarm_reduction=0.0,
            tolerance_seconds=0.0,
        )
        self.assertEqual(len(grid), 2)
        self.assertIsNone(grid[0]["override_threshold"])
        self.assertEqual(grid[1]["override_threshold"], 0.8)
        self.assertEqual(selected["override_threshold"], 0.8)


if __name__ == "__main__":
    unittest.main()
