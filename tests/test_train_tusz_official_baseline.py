import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

import train_tusz_official_baseline as baseline
from optimized_pipeline.contracts import WindowBatch


class OfficialTuszBaselineTests(unittest.TestCase):
    def test_training_loader_releases_identity_contract_from_return_value(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "train.npz"
            batch = WindowBatch(
                features=np.arange(24, dtype=np.float32).reshape(4, 6),
                labels=np.asarray([0, 1, 0, 1], dtype=np.int8),
                patient_ids=np.asarray(["p1", "p1", "p2", "p2"]),
                record_ids=np.asarray(["r1", "r1", "r2", "r2"]),
                starts_seconds=np.asarray([0.0, 1.0, 0.0, 1.0]),
                window_seconds=1.0,
                feature_schema_id="schema",
            )
            batch.to_npz(path)
            result = baseline._load_training_arrays(
                path,
                {"p1::r1": 2.0, "p2::r2": 2.0},
            )

            self.assertEqual(result[0].shape, (4, 6))
            self.assertEqual(result[2], "schema")
            self.assertEqual(result[4], {"p1", "p2"})
            self.assertEqual(result[5], {"r1", "r2"})

    def test_event_table_supports_utf8_bom_and_preserves_exact_intervals(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "events.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "split",
                        "patient_id",
                        "record_id",
                        "start_seconds",
                        "stop_seconds",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "split": "dev",
                        "patient_id": "p1",
                        "record_id": "r1",
                        "start_seconds": "1.25",
                        "stop_seconds": "1.75",
                    }
                )

            rows = baseline._load_event_table(path, "dev")

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["interval"].start_seconds, 1.25)
            self.assertEqual(rows[0]["interval"].end_seconds, 1.75)


if __name__ == "__main__":
    unittest.main()
