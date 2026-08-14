import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from optimized_pipeline.contracts import WindowBatch
from optimized_pipeline.postprocessing import AlarmConfig, Interval
from train_tusz_candidate_confirmation import (
    extract_candidate_features,
    finalize_confirmed_alarms,
    issue_candidate_alarms,
    label_candidate_alarms,
)


class CandidateConfirmationTests(unittest.TestCase):
    def test_labels_one_match_and_censors_repeated_event_candidate(self):
        events = [Interval("r", 5.0, 8.0)]
        alarms = [
            Interval("r", 1.0, 2.0),
            Interval("r", 5.0, 6.0),
            Interval("r", 7.0, 8.0),
        ]
        labels, matched = label_candidate_alarms(events, alarms, 0.0)
        self.assertEqual(labels.tolist(), [0, 1, -1])
        self.assertEqual(matched.tolist(), [-1, 0, -1])

    def test_candidate_features_are_460_dimensional_and_causal(self):
        base = np.arange(4 * 80, dtype=np.float32).reshape(4, 80)
        batch = WindowBatch(
            features=base,
            labels=np.asarray([0, 0, 1, 0], dtype=np.int8),
            patient_ids=np.asarray(["p"] * 4),
            record_ids=np.asarray(["r"] * 4),
            starts_seconds=np.arange(4, dtype=float),
            window_seconds=1.0,
            feature_schema_id="ceribell8_robust80_v1",
        )
        alarm = [Interval("r", 2.0, 3.0)]
        issued_alarm = [Interval("r", 3.0, 4.0)]
        config = AlarmConfig(artifact_suppression=0.1)
        first = extract_candidate_features(
            batch,
            alarm,
            issued_alarm,
            np.asarray([1]),
            np.asarray([0]),
            np.full(4, 0.5),
            np.zeros(4),
            config,
        )["features"]
        changed = base.copy()
        changed[3] += 10000
        second = extract_candidate_features(
            WindowBatch(
                features=changed,
                labels=batch.labels,
                patient_ids=batch.patient_ids,
                record_ids=batch.record_ids,
                starts_seconds=batch.starts_seconds,
                window_seconds=1.0,
                feature_schema_id=batch.feature_schema_id,
            ),
            alarm,
            issued_alarm,
            np.asarray([1]),
            np.asarray([0]),
            np.full(4, 0.5),
            np.zeros(4),
            config,
        )["features"]
        self.assertEqual(first.shape, (1, 460))
        np.testing.assert_array_equal(first, second)

    def test_candidate_issuance_waits_for_window_end_and_drops_record_end(self):
        feature_alarms = [
            Interval("r", 1.0, 2.0),
            Interval("r", 4.0, 5.0),
        ]
        aligned, issued = issue_candidate_alarms(
            feature_alarms,
            {"r": 5.0},
            window_seconds=1.0,
        )
        self.assertEqual(aligned, feature_alarms[:1])
        self.assertEqual(issued, [Interval("r", 2.0, 3.0)])

    def test_refractory_is_applied_after_confirmation(self):
        candidates = {
            "record_ids": np.asarray(["r", "r", "r"]),
            "starts_seconds": np.asarray([1.0, 3.0, 10.0]),
            "ends_seconds": np.asarray([2.0, 4.0, 11.0]),
        }
        alarms = finalize_confirmed_alarms(
            candidates,
            np.asarray([0.9, 0.9, 0.9]),
            threshold=0.5,
            refractory_seconds=5.0,
        )
        self.assertEqual([(a.start_seconds, a.end_seconds) for a in alarms], [(1.0, 2.0), (10.0, 11.0)])


if __name__ == "__main__":
    unittest.main()
