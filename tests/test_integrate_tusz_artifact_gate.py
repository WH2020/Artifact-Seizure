import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from integrate_tusz_artifact_gate import select_gate_config
from optimized_pipeline.contracts import WindowBatch
from optimized_pipeline.postprocessing import AlarmConfig, Interval


class TuszArtifactGateSelectionTests(unittest.TestCase):
    def test_dev_selection_prefers_gate_that_removes_false_alarm(self):
        batch = WindowBatch(
            features=np.zeros((8, 2), dtype=np.float32),
            labels=np.asarray([0, 0, 1, 1, 0, 0, 0, 0], dtype=np.int8),
            patient_ids=np.asarray(["p"] * 8),
            record_ids=np.asarray(["r"] * 8),
            starts_seconds=np.arange(8, dtype=float),
            window_seconds=1.0,
            feature_schema_id="schema",
        )
        seizure = np.asarray([0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9])
        artifact = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        selected, candidates = select_gate_config(
            batch,
            {"r": 8.0},
            [Interval("r", 2.0, 4.0)],
            seizure,
            artifact,
            AlarmConfig(
                seizure_threshold=0.5,
                artifact_suppression=0.0,
                seizure_override_threshold=1.0,
                vote_window=1,
                votes_required=1,
                min_alarm_seconds=1.0,
                merge_gap_seconds=0.0,
                refractory_seconds=0.0,
            ),
            tolerance_seconds=0.0,
            minimum_event_sensitivity=1.0,
            maximum_alarm_duty_cycle=1.0,
            suppressions=(0.0, 1.0),
            override_thresholds=(1.0,),
        )

        self.assertEqual(len(candidates), 2)
        self.assertEqual(selected["config"].artifact_suppression, 1.0)
        self.assertEqual(selected["result"]["event"]["false_alarms"], 0)
        self.assertEqual(selected["result"]["event"]["detected_events"], 1)


if __name__ == "__main__":
    unittest.main()
