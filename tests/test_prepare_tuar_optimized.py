import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))
import prepare_tuar_optimized as tuar
from optimized_pipeline.contracts import WindowBatch


class TuarConverterTests(unittest.TestCase):
    def test_annotation_labels_use_old_target_names_and_exclude_any_seizure_overlap(self):
        artifact = (("F7-T3", 0.49, 1.0, "eyem"), ("T3-T5", 2.0, 2.5, "musc"))
        seizure = (("FP1-F7", 1.9, 2.1, "tcsz"), ("F8-T4", 3.0, 4.0, "bckg"))
        np.testing.assert_array_equal(tuar.window_artifact_labels(3, artifact), [1, 0, 1])
        np.testing.assert_array_equal(tuar.seizure_overlap_mask(3, seizure), [False, True, True])

    def test_discovery_requires_regular_csv_and_reads_all_three_montages(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for montage in tuar.MONTAGES:
                directory = root / "edf" / montage
                directory.mkdir(parents=True)
                (directory / f"p_{montage}.edf").touch()
                (directory / f"p_{montage}.csv").write_text("channel,start_time,stop_time,label,confidence\n")
            missing = root / "edf" / tuar.MONTAGES[0] / "missing.edf"
            missing.touch()
            self.assertEqual(len(tuar.discover_records(root)), 3)

    def test_annotation_clipping_tracks_edf_tail_overrun_and_validates_seizure_labels(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "annotations.csv"
            path.write_text(
                "channel,start_time,stop_time,label,confidence\nF7-T3,2.0,4.5,eyem,1\n",
                encoding="utf-8",
            )
            rows, audit = tuar._annotations_clipped_to_duration(path, 3.0)
            self.assertEqual(rows, (("F7-T7", 2.0, 3.0, "eyem"),))
            self.assertEqual(audit["out_of_bounds_rows"], 1)
            self.assertEqual(audit["maximum_overrun_seconds"], 1.5)
            path.write_text(
                "channel,start_time,stop_time,label,confidence\nF7-T3,0,1,eyem,1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unexpected seizure label"):
                tuar._annotations_clipped_to_duration(path, 3.0, seizure_csv=True)

    def test_conversion_writes_contract_and_audit(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            montage = root / "edf" / "01_tcp_ar"
            montage.mkdir(parents=True)
            edf = montage / "patientx_s001_t000.edf"
            edf.touch()
            (montage / "patientx_s001_t000.csv").write_text(
                "# header\nchannel,start_time,stop_time,label,confidence\nF7-T3,0.0,0.5,eyem,1\n",
                encoding="utf-8",
            )
            (montage / "patientx_s001_t000_seiz.csv").write_text(
                "channel,start_time,stop_time,label,confidence\nF7-T3,1.2,1.4,tcsz,1\n",
                encoding="utf-8",
            )
            output, audit = root / "batch.npz", root / "audit.json"
            signals = np.tile(np.arange(256 * 3, dtype=float)[:, None], (1, 4))
            with mock.patch.object(tuar, "read_resampled_bipolar_signals", return_value=(signals, 256.0, 768, 3.0)):
                batch = tuar.convert_tuar(root, output, audit)
            self.assertEqual(batch.size, 2)
            self.assertEqual(batch.patient_ids[0], "tuar::patientx")
            self.assertEqual(batch.record_ids[0], "01_tcp_ar::patientx_s001_t000.edf")
            self.assertEqual(batch.labels.tolist(), [1, 0])
            self.assertEqual(WindowBatch.from_npz(output).feature_schema_id, "temporal4_robust40_v1")
            payload = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(payload["records"][0]["excluded_seizure_windows"], 1)
            self.assertEqual(payload["records"][0]["artifact_positive_windows_excluded_by_seizure"], 0)


if __name__ == "__main__":
    unittest.main()
