import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))
import prepare_tuep_optimized as tuep
from optimized_pipeline.contracts import WindowBatch
from optimized_pipeline.features import CERIBELL_FEATURE_SCHEMA_ID


CSV_HEADER = "channel,start_time,stop_time,label,confidence\n"


def _make_record(root, diagnosis="00_epilepsy", patient="patient_a", session="s001_2020", montage="01_tcp_ar", rows="TERM,0,2,bckg,1\n"):
    directory = root / diagnosis / patient / session / montage
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{patient}_s001_t000"
    edf = directory / f"{stem}.edf"
    edf.write_bytes(b"edf")
    csv_path = directory / f"{stem}.csv"
    csv_path.write_text(CSV_HEADER + "FP1-F7,0,2,bckg,1\n", encoding="utf-8")
    csv_bi = directory / f"{stem}.csv_bi"
    csv_bi.write_text(CSV_HEADER + rows, encoding="utf-8")
    return edf, csv_path, csv_bi


class DiscoveryTests(unittest.TestCase):
    def test_discovery_uses_exact_layout_and_requires_both_annotations(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            edf, _, csv_bi = _make_record(root)
            ignored = root / "00_epilepsy" / "patient_a" / "s001_2020" / "04_tcp_le_a"
            ignored.mkdir()
            (ignored / "ignored.edf").touch()
            records = tuep.discover_records(root)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].edf_path, edf)
            csv_bi.unlink()
            with self.assertRaisesRegex(ValueError, "unpaired"):
                tuep.discover_records(root)

    def test_discovery_rejects_orphan_annotations(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            edf, _, _ = _make_record(root)
            (edf.parent / "orphan.csv_bi").write_text(CSV_HEADER, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unpaired"):
                tuep.discover_records(root)


class AnnotationTests(unittest.TestCase):
    def test_rejects_unknown_channel_and_label(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "x.csv_bi"
            path.write_text(CSV_HEADER + "FP1-F7,0,1,seiz,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "channel"):
                tuep.read_binary_annotations(path, 2)
            path.write_text(CSV_HEADER + "TERM,0,1,fnsz,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "label"):
                tuep.read_binary_annotations(path, 2)

    def test_ignores_invalid_background_but_rejects_invalid_seizure(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "x.csv_bi"
            path.write_text(
                CSV_HEADER + "TERM,0,-5.145,bckg,1\n", encoding="utf-8"
            )
            rows, audit = tuep.read_binary_annotations(path, 10)
            self.assertEqual(rows, ())
            self.assertEqual(audit["raw_label_counts"], {"bckg": 1})
            self.assertEqual(audit["ignored_invalid_background_rows"], 1)

            path.write_text(
                CSV_HEADER + "TERM,0,0,seiz,1\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "invalid annotation row"):
                tuep.read_binary_annotations(path, 10)

    def test_clips_duration_and_labels_exact_half_window(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "x.csv_bi"
            path.write_text(
                CSV_HEADER
                + "TERM,-1,0.5,seiz,1\n"
                + "TERM,1.5,4,seiz,1\n"
                + "TERM,4,5,seiz,1\n",
                encoding="utf-8",
            )
            rows, audit = tuep.read_binary_annotations(path, 3)
            self.assertEqual(rows, ((0.0, 0.5, "seiz"), (1.5, 3.0, "seiz")))
            self.assertEqual(audit["clipped_annotation_rows"], 3)
            self.assertEqual(audit["dropped_outside_duration_rows"], 1)
            _, labels, events = tuep.window_seizure_labels(
                3, [(start, stop) for start, stop, _ in rows]
            )
            self.assertEqual(labels.tolist(), [1, 1, 1])
            self.assertEqual(events, 2)

    def test_merges_overlap_but_not_adjacent_independent_events(self):
        intervals = ((0.0, 1.0), (0.75, 1.5), (1.5, 2.0), (3.0, 4.0))
        self.assertEqual(
            tuep.merge_overlapping_events(intervals),
            ((0.0, 1.5), (1.5, 2.0), (3.0, 4.0)),
        )
        _, labels, event_count = tuep.window_seizure_labels(4, intervals)
        self.assertEqual(labels.tolist(), [1, 1, 0, 1])
        self.assertEqual(event_count, 3)


class StagingTests(unittest.TestCase):
    def test_source_files_are_copied_locally_and_can_skip_the_edf(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _make_record(root)
            record = tuep.discover_records(root)[0]
            staging = root / "staging"
            staging.mkdir()
            local_record, copied = tuep._stage_record_sources(
                staging, record, root, include_edf=True
            )
            self.assertEqual(local_record.edf_path.read_bytes(), b"edf")
            self.assertEqual(local_record.csv_bi_path.read_bytes(), record.csv_bi_path.read_bytes())
            self.assertEqual(len(copied), 3)
            tuep._remove_staged_sources(copied)
            self.assertFalse(any(path.exists() for path in copied))

            local_record, copied = tuep._stage_record_sources(
                staging, record, root, include_edf=False
            )
            self.assertEqual(local_record.edf_path, record.edf_path)
            self.assertEqual(len(copied), 2)
            tuep._remove_staged_sources(copied)

    def test_atomic_sidecar_resume_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _make_record(root)
            record = tuep.discover_records(root)[0]
            staging = root / "staging"
            staging.mkdir()
            feature_path, sidecar_path = tuep._staging_paths(staging, record, root)
            features = np.arange(160, dtype=np.float32).reshape(2, 80)
            tuep._write_staged_features(
                feature_path, sidecar_path, features, record, root, 250.0, 2.0
            )
            self.assertFalse(Path(str(feature_path) + ".partial").exists())
            reusable = tuep._load_valid_staging_features(
                feature_path, sidecar_path, record, root
            )
            self.assertIsNotNone(reusable)
            feature_map = reusable[0]
            np.testing.assert_array_equal(feature_map, features)
            tuep._close_memmap(feature_map)
            with feature_path.open("r+b") as handle:
                handle.seek(0)
                handle.write(b"xxxx")
            self.assertIsNone(
                tuep._load_valid_staging_features(feature_path, sidecar_path, record, root)
            )

    def test_resume_rejects_annotation_or_sidecar_tampering(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _, _, csv_bi = _make_record(root)
            record = tuep.discover_records(root)[0]
            staging = root / "staging"
            staging.mkdir()
            feature_path, sidecar_path = tuep._staging_paths(staging, record, root)
            features = np.ones((2, 80), dtype=np.float32)
            tuep._write_staged_features(
                feature_path, sidecar_path, features, record, root, 250.0, 2.0
            )
            csv_bi.write_text(CSV_HEADER + "TERM,0,1,seiz,1\n", encoding="utf-8")
            self.assertIsNone(
                tuep._load_valid_staging_features(feature_path, sidecar_path, record, root)
            )
            csv_bi.write_text(CSV_HEADER + "TERM,0,2,bckg,1\n", encoding="utf-8")
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            payload["duration_seconds"] = 999.0
            sidecar_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIsNone(
                tuep._load_valid_staging_features(feature_path, sidecar_path, record, root)
            )


class ConversionTests(unittest.TestCase):
    def test_conversion_writes_batch_durations_audit_ids_and_cleans_staging(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _make_record(
                root,
                diagnosis="00_epilepsy",
                patient="patient_a",
                session="s002_2021",
                montage="02_tcp_le",
                rows="TERM,0.5,1.0,seiz,1\nTERM,1.0,3.0,bckg,1\n",
            )
            output = root / "out" / "batch.npz"
            durations = root / "out" / "durations.json"
            audit = root / "out" / "audit.json"
            staging = root / "stage"
            fake_features = np.arange(240, dtype=np.float32).reshape(3, 80)
            with mock.patch.object(
                tuep,
                "_extract_record_features",
                return_value=(fake_features, 250.0, 3.0),
            ):
                batch = tuep.convert_tuep(
                    root, output, durations, audit, staging_dir=staging
                )
            self.assertEqual(batch.features.shape, (3, 80))
            self.assertEqual(batch.labels.tolist(), [1, 0, 0])
            self.assertEqual(batch.patient_ids.tolist(), ["tuep::patient_a"] * 3)
            self.assertEqual(
                batch.record_ids[0],
                "s002_2021::02_tcp_le::patient_a_s001_t000.edf",
            )
            self.assertEqual(batch.feature_schema_id, CERIBELL_FEATURE_SCHEMA_ID)
            self.assertFalse(staging.exists())
            loaded = WindowBatch.from_npz(output)
            np.testing.assert_array_equal(loaded.features, fake_features)
            duration_payload = json.loads(durations.read_text(encoding="utf-8"))
            stream_id = (
                "tuep::patient_a::s002_2021::02_tcp_le::patient_a_s001_t000.edf"
            )
            self.assertEqual(duration_payload[stream_id], 3.0)
            payload = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(payload["channel_order"], list(tuep.CERIBELL8_CHANNELS))
            self.assertEqual(payload["feature_dim"], 80)
            self.assertEqual(payload["positive_patients"], 1)
            self.assertEqual(payload["diagnosis_record_counts"], {"00_epilepsy": 1})
            self.assertEqual(payload["source_montage_counts"], {"02_tcp_le": 1})
            self.assertEqual(payload["source_sampling_rate_counts"], {"250.0": 1})
            self.assertEqual(payload["pairing_anomaly_count"], 0)


if __name__ == "__main__":
    unittest.main()
