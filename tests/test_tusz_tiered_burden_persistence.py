import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from train_tusz_tiered_burden_persistence import (
    _build_persistent_probability_notifications_many,
    _parse_args,
    build_persistent_probability_notifications,
    persistent_threshold_metric_table,
    select_persistent_joint_working_point,
)


class PersistentStateMachineTests(unittest.TestCase):
    def test_notification_fires_after_exact_consecutive_persistence(self):
        values = np.full(100, 0.1)
        values[60:64] = 0.9
        notifications = build_persistent_probability_notifications(
            ["p"] * 100, ["r"] * 100, np.arange(100, dtype=float), values,
            threshold=0.8, level="tier30", persistence_seconds=4,
            cooldown_seconds=300.0, minimum_history_seconds=60.0,
        )
        self.assertEqual([(n.record_id, n.time_seconds) for n in notifications], [("r", 64.0)])

    def test_long_run_that_starts_before_minimum_history_fires_at_history_boundary(self):
        values = np.full(100, 0.9)
        notifications = build_persistent_probability_notifications(
            ["p"] * 100, ["r"] * 100, np.arange(100, dtype=float), values,
            threshold=0.8, level="tier30", persistence_seconds=5,
            cooldown_seconds=300.0, minimum_history_seconds=60.0,
        )
        self.assertEqual([n.time_seconds for n in notifications], [60.0])

    def test_future_prefix_invariance(self):
        values = np.full(140, 0.1)
        values[60:66] = 0.9
        first = build_persistent_probability_notifications(
            ["p"] * 140, ["r"] * 140, np.arange(140, dtype=float), values,
            0.8, "tier30", persistence_seconds=5,
        )
        changed = values.copy()
        changed[90:] = 1.0
        second = build_persistent_probability_notifications(
            ["p"] * 140, ["r"] * 140, np.arange(140, dtype=float), changed,
            0.8, "tier30", persistence_seconds=5,
        )
        self.assertEqual(first[0], second[0])

    def test_record_and_gap_reset_persistence_counter(self):
        patient = ["p"] * 8
        records = ["r1"] * 4 + ["r2"] * 4
        starts = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0]
        values = [0.9] * 8
        notifications = build_persistent_probability_notifications(
            patient, records, starts, values, 0.8, "tier30", persistence_seconds=3,
            minimum_history_seconds=0.0, cooldown_seconds=300.0,
        )
        self.assertEqual([(n.record_id, n.time_seconds) for n in notifications], [("r1", 3.0)])

    def test_hysteresis_and_cooldown_allow_rearm_only_after_low_probability(self):
        values = np.full(500, 0.1)
        values[60:66] = 0.9
        values[200:206] = 0.9
        values[250:256] = 0.5  # below threshold, above reset threshold
        values[400:406] = 0.9
        notifications = build_persistent_probability_notifications(
            ["p"] * values.size, ["r"] * values.size, np.arange(values.size, dtype=float),
            values, 0.8, "tier30", persistence_seconds=5,
            minimum_history_seconds=60.0, cooldown_seconds=300.0, reset_ratio=0.8,
        )
        self.assertEqual([n.time_seconds for n in notifications], [65.0, 405.0])

    def test_run_started_during_cooldown_fires_when_cooldown_expires(self):
        values = np.full(410, 0.1)
        values[60:66] = 0.9
        values[100:400] = 0.9
        notifications = build_persistent_probability_notifications(
            ["p"] * values.size, ["r"] * values.size, np.arange(values.size, dtype=float),
            values, 0.8, "tier30", persistence_seconds=5,
            minimum_history_seconds=60.0, cooldown_seconds=300.0, reset_ratio=0.8,
        )
        self.assertEqual([n.time_seconds for n in notifications], [65.0, 365.0])

    def test_multi_configuration_matches_individual_scans(self):
        values = np.full(120, 0.1)
        values[60:70] = 0.9
        patients = ["p"] * values.size
        records = ["r"] * values.size
        starts = np.arange(values.size, dtype=float)
        many = _build_persistent_probability_notifications_many(
            patients, records, starts, values, [(0.8, 1), (0.8, 5), (0.9, 3)], "tier30",
            minimum_history_seconds=60.0,
        )
        for configuration in ((0.8, 1), (0.8, 5), (0.9, 3)):
            self.assertEqual(
                many[configuration],
                build_persistent_probability_notifications(
                    patients, records, starts, values, configuration[0], "tier30",
                    persistence_seconds=configuration[1], minimum_history_seconds=60.0,
                ),
            )


class SelectionTests(unittest.TestCase):
    @staticmethod
    def _row(threshold, persistence, sensitivity, false_rate):
        return {
            "threshold": threshold,
            "persistence_seconds": persistence,
            "reference_sensitivity": sensitivity,
            "false_escalations_per_hour": false_rate,
        }

    def test_joint_selection_enforces_threshold_and_persistence_order(self):
        tables = {
            "tier10": [self._row(0.3, 1, 0.4, 1.0)],
            "tier30": [self._row(0.8, 60, 0.08, 0.5)],
            "tier90": [self._row(0.9, 1, 0.0, 0.0)],
        }
        selected = select_persistent_joint_working_point(tables)
        self.assertIsNotNone(selected)
        self.assertLessEqual(selected["tiers"]["tier10"]["threshold"], selected["tiers"]["tier30"]["threshold"])
        self.assertLessEqual(selected["tiers"]["tier30"]["threshold"], selected["tiers"]["tier90"]["threshold"])

    def test_zero_sensitivity_or_unsafe_rate_is_rejected(self):
        tables = {
            "tier10": [self._row(0.3, 1, 0.0, 0.0)],
            "tier30": [self._row(0.8, 60, 0.08, 0.7)],
            "tier90": [self._row(0.9, 1, 0.0, 0.0)],
        }
        self.assertIsNone(select_persistent_joint_working_point(tables))

    def test_metric_table_reports_persistence_configuration(self):
        probabilities = np.zeros(80, dtype=float)
        probabilities[60:65] = 1.0
        target = np.zeros(80, dtype=float)
        target[60:65] = 1.0
        table = persistent_threshold_metric_table(
            ["p"] * 80, ["r"] * 80, np.arange(80, dtype=float), probabilities,
            target, 0.3, [(0.8, 5)], 1.0,
        )
        self.assertEqual(table[0]["threshold"], 0.8)
        self.assertEqual(table[0]["persistence_seconds"], 5)


class ProtocolTests(unittest.TestCase):
    def test_cli_has_no_eval_argument(self):
        required = [
            "--v11-dir", "v11", "--v12-dir", "v12", "--v13-dir", "v13",
            "--train-oof", "train.npz", "--train-durations", "train.json",
            "--train-events-csv", "train.csv", "--dev-data", "dev.npz",
            "--dev-durations", "dev.json", "--dev-events-csv", "dev.csv",
            "--output-dir", "output",
        ]
        with patch.object(sys, "argv", ["program", *required]):
            args = _parse_args()
        self.assertFalse(any(name.startswith("eval") for name in vars(args)))


if __name__ == "__main__":
    unittest.main()
