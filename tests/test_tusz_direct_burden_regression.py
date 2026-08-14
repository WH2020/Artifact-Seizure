import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.postprocessing import Interval
from train_tusz_direct_burden_regression import (
    _fingerprint,
    _freeze_token,
    _parse_args,
    causal_probability_history_features,
    predict_direct_burden,
    trailing_burden_target,
    verify_frozen_fingerprints,
)
from train_tusz_sequential_confirmation import assert_disjoint_split_patients


class CausalProbabilityHistoryTests(unittest.TestCase):
    def test_future_probability_does_not_change_emitted_prefix(self):
        patients = np.asarray(["p"] * 8)
        records = np.asarray(["r"] * 8)
        starts = np.arange(8, dtype=float)
        first = np.linspace(0.1, 0.8, 8)
        second = first.copy()
        second[5:] = [1.0, 0.0, 1.0]

        first_features = causal_probability_history_features(
            patients, records, starts, first
        )
        second_features = causal_probability_history_features(
            patients, records, starts, second
        )

        self.assertEqual(first_features.shape, (8, 13))
        np.testing.assert_array_equal(first_features[:5], second_features[:5])

    def test_record_and_time_gap_reset_every_history_window(self):
        features = causal_probability_history_features(
            ["p", "p", "p", "q"],
            ["r", "r", "r", "s"],
            [0.0, 1.0, 5.0, 0.0],
            [0.2, 0.4, 0.9, 0.7],
        )
        for row, expected in ((2, 0.9), (3, 0.7)):
            np.testing.assert_allclose(features[row, 1::2], expected)
            np.testing.assert_allclose(features[row, 2::2], 0.0)


class BurdenTargetTests(unittest.TestCase):
    @staticmethod
    def _event(end_seconds):
        return [{
            "patient_id": "p",
            "record_id": "r",
            "interval": Interval("r", 0.0, float(end_seconds)),
        }]

    def test_target_uses_fixed_300_second_denominator_during_warmup(self):
        starts = np.arange(20, dtype=float)
        target = trailing_burden_target(
            ["p"] * 20,
            ["r"] * 20,
            starts,
            {"r": 20.0},
            self._event(20.0),
        )
        self.assertAlmostEqual(float(target[0]), 1.0 / 300.0)
        self.assertAlmostEqual(float(target[-1]), 20.0 / 300.0)

    def test_event_of_exactly_ten_seconds_is_excluded(self):
        target = trailing_burden_target(
            ["p"] * 20,
            ["r"] * 20,
            np.arange(20, dtype=float),
            {"r": 20.0},
            self._event(10.0),
        )
        np.testing.assert_array_equal(target, 0.0)

    def test_incomplete_record_timeline_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "timeline is incomplete"):
            trailing_burden_target(
                ["p"] * 2,
                ["r"] * 2,
                [0.0, 2.0],
                {"r": 2.0},
                [],
            )


class DirectBurdenContractTests(unittest.TestCase):
    def test_prediction_is_clipped_to_unit_interval(self):
        class Model:
            @staticmethod
            def predict(features):
                return np.asarray([-0.2, 0.5, 1.2])

        predicted = predict_direct_burden(Model(), np.zeros((3, 13)))
        np.testing.assert_array_equal(predicted, [0.0, 0.5, 1.0])

    def test_train_and_dev_patients_must_be_disjoint(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            assert_disjoint_split_patients(
                {"train": {"p1", "p2"}, "dev": {"p2", "p3"}}
            )

    def test_command_line_contract_has_no_eval_input(self):
        required = [
            "--v11-dir", "v11",
            "--train-oof", "train.npz",
            "--train-durations", "train.json",
            "--train-events-csv", "train.csv",
            "--dev-data", "dev.npz",
            "--dev-durations", "dev.json",
            "--dev-events-csv", "dev.csv",
            "--output-dir", "output",
        ]
        with patch.object(sys, "argv", ["program", *required]):
            args = _parse_args()
        self.assertFalse(any(name.startswith("eval") for name in vars(args)))

    def test_frozen_fingerprint_verification_detects_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / f"file{index}.bin" for index in range(4)]
            for index, path in enumerate(paths):
                path.write_bytes(bytes([index]))
            values = {
                "source": _fingerprint(paths[0]),
                "train_input_fingerprints": {"input": _fingerprint(paths[1])},
                "source_dependencies": {"dependency": _fingerprint(paths[2])},
                "frozen_artifacts": {"artifact": _fingerprint(paths[3])},
            }
            protocol = {**values, "freeze_token": _freeze_token(values)}
            self.assertTrue(verify_frozen_fingerprints(protocol))
            paths[1].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "frozen fingerprint changed"):
                verify_frozen_fingerprints(protocol)


if __name__ == "__main__":
    unittest.main()
