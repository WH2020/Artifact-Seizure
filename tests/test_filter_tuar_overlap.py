import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))

from filter_tuar_overlap import filter_batch
from optimized_pipeline.contracts import WindowBatch


class FilterTuarOverlapTests(unittest.TestCase):
    def test_custom_exclusion_list_removes_all_matching_patient_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source.npz"
            output = root / "nested" / "filtered.npz"
            audit = root / "nested" / "audit.json"
            WindowBatch(
                features=np.arange(24, dtype=np.float32).reshape(4, 6),
                labels=np.asarray([0, 1, 1, 0], dtype=np.int8),
                patient_ids=np.asarray(
                    ["tuar::keep", "tuar::drop_a", "tuar::drop_b", "tuar::keep"]
                ),
                record_ids=np.asarray(["r1", "r2", "r3", "r1"]),
                starts_seconds=np.asarray([0.0, 0.0, 0.0, 1.0]),
                window_seconds=1.0,
                feature_schema_id="schema",
            ).to_npz(source)

            result = filter_batch(
                source,
                output,
                audit,
                overlap_tokens=("drop_b", "drop_a", "missing"),
            )
            filtered = WindowBatch.from_npz(output)

            self.assertEqual(filtered.patient_ids.tolist(), ["tuar::keep"] * 2)
            self.assertEqual(result["excluded_patients_present"], ["drop_a", "drop_b"])
            self.assertEqual(result["excluded_window_count"], 2)
            self.assertEqual(result["remaining_overlap_tokens"], [])
            self.assertEqual(json.loads(audit.read_text(encoding="utf-8")), result)


if __name__ == "__main__":
    unittest.main()
