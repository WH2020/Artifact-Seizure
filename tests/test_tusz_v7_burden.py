import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from evaluate_tusz_v7_burden import (
    EXPECTED_SCHEMA,
    FrozenOutputProtocol,
    _assert_v7_settings,
    _event_views,
    accepted_intervals,
    accepted_second_decisions,
    evaluate_split,
    freeze_output_protocol,
    load_candidate_split,
    merge_event_rows,
)
from optimized_pipeline.postprocessing import Interval


def _metrics():
    return {
        "feature_dim": 460,
        "frozen_settings": {
            "confirmation_threshold": 0.01,
            "vote_window": 5,
            "votes_required": 3,
            "override_threshold": 0.03475,
        },
        "target_policy": {
            "episode_normalization": (
                "annotations separated by <=1 second merged per record before duration classification"
            )
        },
        "dev_event_marker_constraint": {
            "selected_metrics": {
                "event_sensitivity": 0.96,
                "false_alarms_per_hour": 120.0,
            },
            "sensitivity_floor": 0.95,
            "false_alarms_per_hour_ceiling": 125.0,
        },
    }


def _rows(probability, records=None, runs=None, split="dev"):
    probability = np.asarray(probability, dtype=float)
    size = probability.size
    records = np.asarray(records if records is not None else ["r"] * size)
    runs = np.asarray(runs if runs is not None else np.zeros(size, dtype=int))
    starts = np.arange(size, dtype=float)
    return {
        "run_ids": runs,
        "patient_ids": np.asarray(["tusz::p"] * size),
        "record_ids": records,
        "starts_seconds": starts,
        "ends_seconds": starts + 1.0,
        "confirmation_probability": probability,
        "confirmation_threshold": np.asarray(0.01),
        "vote_window": np.asarray(5),
        "votes_required": np.asarray(3),
        "override_threshold": np.asarray(0.03475),
        "window_seconds": np.asarray(1.0),
        "feature_schema_id": np.asarray(EXPECTED_SCHEMA),
        "split": np.asarray(split),
    }


class TuszV7BurdenTests(unittest.TestCase):
    def setUp(self):
        self.protocol = FrozenOutputProtocol("now", "dev", "token")

    def test_v7_vote_is_causal_override_is_immediate_and_run_state_resets(self):
        rows = _rows(
            [0.02, 0.02, 0.02, 0.0, 0.04, 0.02, 0.02],
            runs=[0, 0, 0, 0, 1, 1, 1],
        )
        decisions = accepted_second_decisions(rows, self.protocol)
        self.assertEqual(decisions.tolist(), [False, False, True, True, True, False, True])

    def test_future_probability_does_not_change_emitted_prefix(self):
        prefix = _rows([0.02, 0.0, 0.02, 0.0])
        extended = _rows([0.02, 0.0, 0.02, 0.0, 0.02, 0.02])
        first = accepted_second_decisions(prefix, self.protocol)
        second = accepted_second_decisions(extended, self.protocol)
        self.assertEqual(first.tolist(), second[:4].tolist())

    def test_run_may_not_cross_record_boundary(self):
        rows = _rows([0.02, 0.02], records=["a", "b"], runs=[7, 7])
        with self.assertRaisesRegex(ValueError, "crosses a patient or record"):
            accepted_second_decisions(rows, self.protocol)

    def test_accepted_intervals_do_not_merge_across_run_boundary(self):
        rows = _rows([0.04, 0.04], runs=[1, 2])
        intervals = accepted_intervals(rows, self.protocol)
        self.assertEqual(intervals, [Interval("r", 0.0, 1.0), Interval("r", 1.0, 2.0)])

    def test_eval_gate_fails_before_loader_is_called(self):
        calls = []

        def loader(*args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("loader must not be reached")

        with self.assertRaisesRegex(RuntimeError, "after burden output parameters freeze"):
            load_candidate_split("eval.npz", "eval", _metrics(), loader=loader)
        self.assertEqual(calls, [])

    def test_v7_configuration_mismatch_is_rejected(self):
        rows = _rows([0.02])
        _assert_v7_settings(rows, _metrics(), "dev")
        rows["vote_window"] = np.asarray(3)
        with self.assertRaisesRegex(ValueError, "vote_window"):
            _assert_v7_settings(rows, _metrics(), "dev")

    def test_event_merge_and_short_event_boundary_match_v7(self):
        rows = [
            {"patient_id": "tusz::p", "record_id": "r", "interval": Interval("r", 0.0, 5.0)},
            {"patient_id": "tusz::p", "record_id": "r", "interval": Interval("r", 6.0, 10.0)},
            {"patient_id": "tusz::p", "record_id": "r", "interval": Interval("r", 12.0, 22.1)},
        ]
        merged = merge_event_rows(rows)
        long_events, short_events = _event_views(merged)
        self.assertEqual(short_events, [Interval("r", 0.0, 10.0)])
        self.assertEqual(long_events, [Interval("r", 12.0, 22.1)])

    def test_record_boundary_resets_burden_hysteresis_and_cooldown(self):
        rows = _rows(
            [0.04] * 60,
            records=["a"] * 30 + ["b"] * 30,
            runs=[1] * 30 + [2] * 30,
            split="eval",
        )
        rows["starts_seconds"] = np.asarray(list(range(30)) * 2, dtype=float)
        rows["ends_seconds"] = rows["starts_seconds"] + 1.0
        protocol = FrozenOutputProtocol(
            "now",
            "dev",
            "token",
            minimum_history_seconds=1.0,
        )
        result = evaluate_split(
            rows,
            {"a": 30.0, "b": 30.0},
            [
                {"patient_id": "tusz::p", "record_id": "a", "interval": Interval("a", 0.0, 30.0)},
                {"patient_id": "tusz::p", "record_id": "b", "interval": Interval("b", 0.0, 30.0)},
            ],
            [],
            protocol,
        )
        tier = result["tiers"]["burden_10pct"]
        self.assertEqual(result["recording_hours"], 60.0 / 3600.0)
        self.assertEqual(tier["predicted_crossings"], 2)
        self.assertEqual(tier["truth_crossings"], 2)
        self.assertEqual(result["record_boundary_resets"]["transitions"], 1)

    def test_frozen_protocol_uses_comparable_crossing_tolerance_and_history(self):
        protocol = freeze_output_protocol(
            _rows([0.02]),
            _metrics(),
            {"sha256": "abc"},
        )
        self.assertEqual(protocol.minimum_history_seconds, 60.0)
        self.assertEqual(protocol.crossing_match_tolerance_seconds, 10.0)
        self.assertEqual(
            protocol.crossing_sensitivity_tolerances_seconds,
            (10.0, 60.0, 300.0),
        )

    def test_freeze_rejects_upstream_dev_constraint_failure(self):
        metrics = _metrics()
        metrics["dev_event_marker_constraint"]["selected_metrics"][
            "false_alarms_per_hour"
        ] = 126.0
        with self.assertRaisesRegex(RuntimeError, "hard constraints"):
            freeze_output_protocol(_rows([0.02]), metrics, {"sha256": "abc"})

    def test_short_event_strict_and_ignore_views_are_both_reported(self):
        rows = _rows([0.04], split="eval")
        result = evaluate_split(
            rows,
            {"r": 20.0},
            [{"patient_id": "tusz::p", "record_id": "r", "interval": Interval("r", 0.0, 1.0)}],
            [],
            self.protocol,
        )
        views = result["event_mark_auxiliary"]["merged_episode_view"]
        self.assertEqual(views["strict"]["false_notifications"], 1)
        self.assertEqual(views["short_event_ignore"]["false_notifications"], 0)
        self.assertEqual(views["short_event_ignore"]["ignored_notifications"], 1)


if __name__ == "__main__":
    unittest.main()
