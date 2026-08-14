import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))
import prepare_tusz_optimized as tusz
from optimized_pipeline.contracts import WindowBatch


def _make_record(
    root,
    split="train",
    patient="patient_a",
    session="s001_2020",
    montage="04_tcp_le_a",
    duration=5.0,
    rows="TERM,0,0,seiz,1\nTERM,1.2,2.8,seiz,1\n",
):
    directory = root / split / patient / session / montage
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{patient}_s001_t000"
    edf = directory / f"{stem}.edf"
    edf.write_bytes(b"edf")
    csv_bi = directory / f"{stem}.csv_bi"
    csv_bi.write_text(
        "# version = csv_v1.0.0\n"
        f"# duration = {duration:.4f} secs\n"
        "channel,start_time,stop_time,label,confidence\n"
        + rows,
        encoding="utf-8",
    )
    return edf, csv_bi


class DiscoveryTests(unittest.TestCase):
    def test_discovers_supported_fourth_montage_and_reports_orphan(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            edf, _ = _make_record(root)
            records, anomalies = tusz.discover_records(root, "train")
            self.assertEqual(anomalies, [])
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].edf_path, edf)
            (edf.parent / "orphan.csv_bi").write_text("x", encoding="utf-8")
            _, anomalies = tusz.discover_records(root, "train")
            self.assertEqual(anomalies[0]["type"], "orphan_csv_bi")


class AnnotationTests(unittest.TestCase):
    def test_zero_length_seizure_is_audited_and_not_windowized(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _make_record(root)
            record = tusz.discover_records(root, "train")[0][0]
            starts, labels, audit = tusz._window_annotations(record, 5.0, 5)
            self.assertEqual(starts.tolist(), [0.0, 1.0, 2.0, 3.0, 4.0])
            self.assertEqual(labels.tolist(), [0, 1, 1, 0, 0])
            self.assertEqual(audit["raw_seizure_rows"], 2)
            self.assertEqual(audit["valid_merged_events"], 1)
            self.assertEqual(audit["windowized_events"], 1)
            self.assertEqual(
                audit["annotation_anomalies"][0]["type"],
                "invalid_seizure_interval",
            )


class ConversionTests(unittest.TestCase):
    def test_split_conversion_writes_aligned_batch_and_audit(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "source"
            _make_record(root)
            output = Path(temporary_directory) / "output"
            staging = Path(temporary_directory) / "staging"
            fake_features = np.arange(400, dtype=np.float32).reshape(5, 80)
            with mock.patch.object(
                tusz,
                "_extract_record_features",
                return_value=(fake_features, 250.0, 5.0),
            ):
                audit = tusz.convert_split(
                    data_root=root,
                    output_dir=output,
                    split="train",
                    staging_dir=staging,
                )
            windows = output / "tusz_v2_0_6_train_ceribell8_windows.npz"
            batch = WindowBatch.from_npz(windows)
            self.assertEqual(batch.features.shape, (5, 80))
            self.assertTrue(np.isfinite(batch.features).all())
            self.assertEqual(batch.labels.tolist(), [0, 1, 1, 0, 0])
            self.assertEqual(batch.patient_ids.tolist(), ["tusz::patient_a"] * 5)
            self.assertEqual(audit["invalid_annotation_rows"], 1)
            self.assertEqual(audit["windowized_events"], 1)
            saved_audit = json.loads(
                (output / "tusz_v2_0_6_train_ceribell8_audit.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(saved_audit["retained_windows"], 5)
            self.assertFalse(any(staging.rglob("*.features.f32")))


if __name__ == "__main__":
    unittest.main()
