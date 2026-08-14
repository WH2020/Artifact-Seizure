import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.selection import (
    select_alarm_config,
    select_seizure_only_alarm_config,
)
from optimized_pipeline.postprocessing import Interval


class SeizureOnlySelectionTests(unittest.TestCase):
    def test_cached_selector_matches_exhaustive_ungated_search(self):
        labels = np.asarray(
            [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
            dtype=np.int8,
        )
        probability = np.asarray(
            [
                0.1,
                0.2,
                0.9,
                0.8,
                0.7,
                0.1,
                0.65,
                0.1,
                0.1,
                0.2,
                0.1,
                0.85,
                0.75,
                0.1,
                0.7,
                0.1,
            ],
            dtype=float,
        )
        record_ids = np.asarray(["patient::record"] * labels.size)
        starts = np.arange(labels.size, dtype=float)
        durations = {"patient::record": float(labels.size)}
        search = {
            "minimum_event_sensitivity": 0.5,
            "maximum_alarm_duty_cycle": 1.0,
            "early_detection_tolerance_seconds": 0.0,
            "seizure_thresholds": (0.4, 0.6),
            "vote_options": ((1, 1), (3, 2)),
            "minimum_alarm_seconds": (1.0, 2.0),
            "merge_gap_seconds": (0.0, 2.0),
            "refractory_seconds": (0.0, 3.0),
        }
        expected = select_alarm_config(
            labels,
            probability,
            np.zeros_like(probability),
            record_ids,
            starts,
            1.0,
            durations,
            artifact_suppressions=(0.0,),
            **search,
        )
        actual = select_seizure_only_alarm_config(
            labels,
            probability,
            record_ids,
            starts,
            1.0,
            durations,
            **search,
        )

        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])

    def test_exact_events_are_not_collapsed_by_window_labels(self):
        labels = np.asarray([0, 1, 1, 0], dtype=np.int8)
        probability = np.asarray([0.1, 0.9, 0.9, 0.1], dtype=float)
        record_ids = np.asarray(["record"] * 4)
        _, metrics = select_seizure_only_alarm_config(
            labels,
            probability,
            record_ids,
            np.arange(4, dtype=float),
            1.0,
            {"record": 4.0},
            minimum_event_sensitivity=0.5,
            maximum_alarm_duty_cycle=1.0,
            seizure_thresholds=(0.5,),
            vote_options=((1, 1),),
            minimum_alarm_seconds=(1.0,),
            merge_gap_seconds=(0.0,),
            refractory_seconds=(0.0,),
            true_events=(
                Interval("record", 1.0, 1.4),
                Interval("record", 1.6, 2.0),
            ),
        )

        self.assertEqual(metrics.events, 2)


if __name__ == "__main__":
    unittest.main()
