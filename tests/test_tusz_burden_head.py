import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.burden import BurdenConfig, build_soft_burden_trace
from optimized_pipeline.calibration import PlattCalibrator
from optimized_pipeline.contracts import WindowBatch
from train_tusz_burden_head import (
    extract_timeline_features,
    load_full_timeline,
    prepare_causal_history,
    patient_equal_weights,
    sample_patient_occupancy_rows,
)


class SoftBurdenTraceTests(unittest.TestCase):
    def test_probability_weights_only_covered_seconds(self):
        config = BurdenConfig(
            epoch_seconds=1.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=10.0,
            minimum_history_seconds=1.0,
        )
        points = build_soft_burden_trace(
            ["r", "r"],
            [1.0, 4.0],
            [2.0, 5.0],
            [0.25, 0.75],
            {"r": 12.0},
            config,
        )
        by_time = {point.available_at_seconds: point for point in points}
        self.assertAlmostEqual(by_time[2.0].burden_fraction, 0.025)
        self.assertAlmostEqual(by_time[5.0].burden_fraction, 0.1)
        self.assertAlmostEqual(by_time[12.0].burden_fraction, 0.075)

    def test_future_probability_does_not_change_emitted_prefix(self):
        config = BurdenConfig(
            epoch_seconds=1.0,
            minimum_evidence_seconds=1.0,
            burden_window_seconds=10.0,
            minimum_history_seconds=1.0,
        )
        first = build_soft_burden_trace(
            ["r"], [1.0], [2.0], [0.5], {"r": 10.0}, config
        )
        second = build_soft_burden_trace(
            ["r", "r"],
            [1.0, 8.0],
            [2.0, 9.0],
            [0.5, 1.0],
            {"r": 10.0},
            config,
        )
        self.assertEqual(first[:7], second[:7])

    def test_overlapping_probability_intervals_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_soft_burden_trace(
                ["r", "r"],
                [0.0, 0.5],
                [1.0, 1.5],
                [0.5, 0.5],
                {"r": 2.0},
            )


class BurdenHeadTrainingTests(unittest.TestCase):
    def test_vectorized_features_match_established_causal_schema(self):
        from train_tusz_sequential_confirmation import extract_causal_features

        rng = np.random.default_rng(3)
        batch = WindowBatch(
            features=rng.normal(size=(12, 80)).astype(np.float32),
            labels=np.zeros(12, dtype=np.int8),
            patient_ids=np.asarray(["p"] * 6 + ["q"] * 6),
            record_ids=np.asarray(["r"] * 6 + ["s"] * 6),
            starts_seconds=np.asarray(list(range(6)) + list(range(6)), dtype=float),
            window_seconds=1.0,
            feature_schema_id="ceribell8_robust80_v1",
        )
        indices = np.asarray([0, 1, 5, 6, 11])
        expected = extract_causal_features(batch, indices)
        actual = extract_timeline_features(
            batch, indices, prepare_causal_history(batch)
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_sampling_weights_restore_patient_prevalence_and_equal_totals(self):
        labels = np.asarray([1] * 2 + [0] * 8 + [1] * 8 + [0] * 2)
        patients = np.asarray(["a"] * 10 + ["b"] * 10)
        selected, weights, summary = sample_patient_occupancy_rows(
            labels,
            patients,
            maximum_rows_per_patient=6,
            minimum_positive_rows_per_patient=3,
            random_state=7,
        )
        selected_patients = patients[selected]
        selected_labels = labels[selected]
        patient_totals = {
            patient: weights[selected_patients == patient].sum()
            for patient in ("a", "b")
        }
        self.assertAlmostEqual(patient_totals["a"], patient_totals["b"])
        for patient, expected in (("a", 0.2), ("b", 0.8)):
            mask = selected_patients == patient
            fraction = weights[mask & (selected_labels == 1)].sum() / weights[mask].sum()
            self.assertAlmostEqual(fraction, expected)
        self.assertEqual(summary["sampled_rows"], 12)

    def test_sampling_rejects_fully_ignored_training_input(self):
        with self.assertRaisesRegex(ValueError, "no labeled train rows"):
            sample_patient_occupancy_rows(
                np.asarray([-1, -1], dtype=np.int8),
                np.asarray(["a", "b"]),
            )

    def test_calibration_weights_equalize_patient_totals(self):
        labels = np.asarray([1, 0, 0, 1, 0])
        patients = np.asarray(["a", "a", "a", "b", "b"])
        weights = patient_equal_weights(labels, patients)
        self.assertAlmostEqual(weights[patients == "a"].sum(), weights[patients == "b"].sum())

    def test_weighted_platt_matches_explicit_row_repetition(self):
        probability = np.asarray([0.1, 0.4, 0.8])
        labels = np.asarray([0, 1, 1])
        weighted = PlattCalibrator().fit(
            probability, labels, sample_weight=np.asarray([3.0, 1.0, 2.0])
        )
        repeated = PlattCalibrator().fit(
            np.repeat(probability, [3, 1, 2]),
            np.repeat(labels, [3, 1, 2]),
        )
        self.assertAlmostEqual(weighted.slope, repeated.slope, places=8)
        self.assertAlmostEqual(weighted.intercept, repeated.intercept, places=8)

    def test_eval_loader_requires_frozen_protocol_before_file_access(self):
        with self.assertRaisesRegex(RuntimeError, "after protocol freeze"):
            load_full_timeline("does-not-exist.npz", "eval")


if __name__ == "__main__":
    unittest.main()
