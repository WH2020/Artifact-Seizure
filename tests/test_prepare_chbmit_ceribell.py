import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from Seizure_Detection.optimized_pipeline.contracts import WindowBatch
from Seizure_Detection.prepare_chbmit_optimized import (
    CERIBELL_CHANNELS,
    _extract_record_features,
    _load_valid_staging_features,
    _selected_signal_specs,
    convert_chbmit,
)
import Seizure_Detection.prepare_chbmit_optimized as chbmit


ELECTRODES = ("FP1", "F7", "T7", "P7", "O1", "FP2", "F8", "T8", "P8", "O2")


class FakeEdfReader:
    def __init__(self, labels, signals=None, sampling_rate=256.0):
        self._labels = list(labels)
        self._sampling_rate = sampling_rate
        if signals is None:
            signals = np.zeros((256, len(labels)), dtype=float)
        self._signals = np.asarray(signals, dtype=float)
        self.closed = False

    def getSignalLabels(self):
        return self._labels

    def getSampleFrequency(self, index):
        return self._sampling_rate

    def getPhysicalDimension(self, index):
        return "uV"

    def getFileDuration(self):
        return self._signals.shape[0] / self._sampling_rate

    def getNSamples(self):
        return np.full(len(self._labels), self._signals.shape[0], dtype=int)

    def readSignal(self, index, start, size):
        return self._signals[start : start + size, index]

    def close(self):
        self.closed = True


class CeribellChannelSelectionTests(unittest.TestCase):
    def _select(self, labels):
        return _selected_signal_specs(
            FakeEdfReader(labels),
            "chb12/chb12_01.edf",
            montage="ceribell8",
            include_channel_audit=True,
        )

    def test_chb12_direct_bipolar_channels_use_ceribell_order(self):
        specs, _, rate, sources = self._select([f"EEG {name}-REF" for name in CERIBELL_CHANNELS])

        self.assertEqual(specs, [(index, None) for index in range(8)])
        self.assertEqual(rate, 256.0)
        self.assertEqual([source["channel"] for source in sources], list(CERIBELL_CHANNELS))
        self.assertEqual({source["source_type"] for source in sources}, {"direct"})

    def test_chb12_common_cs2_reference_is_subtracted_pairwise(self):
        labels = [f"EEG {electrode}-CS2" for electrode in ELECTRODES]

        specs, _, _, sources = self._select(labels)

        expected = [
            (ELECTRODES.index(left), ELECTRODES.index(right))
            for left, right in (channel.split("-") for channel in CERIBELL_CHANNELS)
        ]
        self.assertEqual(specs, expected)
        self.assertEqual(
            {source["construction"] for source in sources},
            {"common_cs2_reference_subtraction"},
        )

    def test_chb12_single_electrode_reference_is_subtracted_pairwise(self):
        labels = [f"EEG {electrode}-REF" for electrode in ELECTRODES]

        specs, _, _, sources = self._select(labels)

        expected = [
            (ELECTRODES.index(left), ELECTRODES.index(right))
            for left, right in (channel.split("-") for channel in CERIBELL_CHANNELS)
        ]
        self.assertEqual(specs, expected)
        self.assertEqual(
            {source["construction"] for source in sources},
            {"single_electrode_reference_subtraction"},
        )

    def test_zero_one_alias_is_only_accepted_for_expected_o1(self):
        labels = [f"EEG {electrode}-CS2" for electrode in ELECTRODES]
        labels[ELECTRODES.index("O1")] = "EEG 01-CS2"

        _, _, _, sources = self._select(labels)

        p7_o1 = sources[CERIBELL_CHANNELS.index("P7-O1")]
        self.assertEqual(p7_o1["source_channels"], ["P7-CS2", "01-CS2"])
        self.assertEqual(p7_o1["corrections"][0]["correction"], "01->O1")

        labels[ELECTRODES.index("T7")] = "EEG 01-CS2"
        with self.assertRaisesRegex(ValueError, "cannot construct target channel F7-T7"):
            self._select(labels)

    def test_missing_required_channel_reports_target(self):
        labels = [channel for channel in CERIBELL_CHANNELS if channel != "P8-O2"]
        with self.assertRaisesRegex(ValueError, "cannot construct target channel P8-O2"):
            self._select(labels)


class CeribellExtractionAndAuditTests(unittest.TestCase):
    def test_extraction_passes_eight_channels_in_declared_order_and_writes_80_features(self):
        labels = list(reversed(CERIBELL_CHANNELS))
        time = np.arange(256, dtype=float) / 256.0
        by_channel = {
            channel: (index + 1) * np.sin(2 * np.pi * (index + 2) * time)
            for index, channel in enumerate(CERIBELL_CHANNELS)
        }
        signals = np.column_stack([by_channel[label] for label in labels])
        readers = []

        def reader_factory(_):
            reader = FakeEdfReader(labels, signals)
            readers.append(reader)
            return reader

        captured = {}

        def fake_features(data, sampling_rate, window_seconds):
            captured["data"] = data.copy()
            captured["sampling_rate"] = sampling_rate
            return np.tile(np.arange(80, dtype=float), (1, 1))

        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory) / "features.f32"
            fake_pyedflib = SimpleNamespace(EdfReader=reader_factory)
            with mock.patch.dict("sys.modules", {"pyedflib": fake_pyedflib}), mock.patch.object(
                chbmit, "extract_ceribell_features", side_effect=fake_features
            ):
                features, _, _, sources = _extract_record_features(
                    Path(directory) / "chb12_01.edf",
                    staging,
                    1.0,
                    montage="ceribell8",
                    include_channel_audit=True,
                )
                self.assertEqual(features.shape, (1, 80))
                np.testing.assert_allclose(
                    captured["data"],
                    np.column_stack([by_channel[channel] for channel in CERIBELL_CHANNELS]),
                )
                self.assertEqual([source["channel"] for source in sources], list(CERIBELL_CHANNELS))
                del features
            self.assertTrue(all(reader.closed for reader in readers))

    def test_extraction_rejects_wrong_feature_dimension(self):
        labels = list(CERIBELL_CHANNELS)
        fake_pyedflib = SimpleNamespace(
            EdfReader=lambda _: FakeEdfReader(labels, np.zeros((256, 8)))
        )
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            "sys.modules", {"pyedflib": fake_pyedflib}
        ), mock.patch.object(
            chbmit, "extract_ceribell_features", return_value=np.zeros((1, 79))
        ):
            with self.assertRaisesRegex(ValueError, r"expected \(1, 80\)"):
                _extract_record_features(
                    Path(directory) / "chb12_01.edf",
                    Path(directory) / "features.f32",
                    1.0,
                    montage="ceribell8",
                )

    def test_conversion_records_montage_schema_order_dimension_and_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            patient_dir = root / "chb12"
            patient_dir.mkdir()
            edf = patient_dir / "chb12_01.edf"
            edf.touch()
            (root / "RECORDS").write_text("chb12/chb12_01.edf\n", encoding="utf-8")
            (root / "RECORDS-WITH-SEIZURES").write_text("", encoding="utf-8")
            (patient_dir / "chb12-summary.txt").write_text(
                "File Name: chb12_01.edf\nNumber of Seizures in File: 0\n",
                encoding="utf-8",
            )
            output = root / "batch.npz"
            durations = root / "durations.json"
            audit = root / "audit.json"

            def fake_extract(_, staging_path, __, montage, include_channel_audit):
                self.assertEqual(montage, "ceribell8")
                self.assertTrue(include_channel_audit)
                features = np.memmap(
                    staging_path, dtype=np.float32, mode="w+", shape=(1, 80)
                )
                features[:] = 0.0
                sources = [
                    {
                        "channel": channel,
                        "source_type": "direct",
                        "construction": "direct_bipolar",
                        "source_channels": [channel],
                        "corrections": [],
                    }
                    for channel in CERIBELL_CHANNELS
                ]
                return features, 256.0, 1.0, sources

            with mock.patch.object(chbmit, "_extract_record_features", side_effect=fake_extract):
                convert_chbmit(
                    root,
                    output,
                    durations,
                    patients=["chb12"],
                    audit_output=audit,
                    montage="ceribell8",
                )

            batch = WindowBatch.from_npz(output)
            self.assertEqual(batch.features.shape, (1, 80))
            self.assertEqual(batch.feature_schema_id, "ceribell8_robust80_v1")
            payload = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(payload["montage"], "ceribell8")
            self.assertEqual(payload["channel_order"], list(CERIBELL_CHANNELS))
            self.assertEqual(payload["feature_dim"], 80)
            self.assertEqual(payload["records"][0]["feature_dim"], 80)
            self.assertEqual(len(payload["records"][0]["channel_sources"]), 8)


class StagingResumeTests(unittest.TestCase):
    @staticmethod
    def _channel_sources():
        return [
            {
                "channel": channel,
                "source_type": "direct",
                "construction": "direct_bipolar",
                "source_channels": [channel],
                "corrections": [],
            }
            for channel in CERIBELL_CHANNELS
        ]

    def _metadata(self):
        return (
            [(index, None) for index in range(8)],
            [(1.0, None) for _ in range(8)],
            256.0,
            2.0,
            512,
            self._channel_sources(),
        )

    @staticmethod
    def _write_staging(path, values):
        feature_map = np.memmap(path, dtype=np.float32, mode="w+", shape=values.shape)
        feature_map[:] = values
        feature_map.flush()
        del feature_map

    def test_staging_validation_rejects_wrong_size_nonfinite_and_zero_windows(self):
        valid = np.ones((2, 80), dtype=np.float32)
        invalid_cases = {
            "wrong_size": np.ones((1, 80), dtype=np.float32),
            "nonfinite": valid.copy(),
            "zero_window": valid.copy(),
        }
        invalid_cases["nonfinite"][0, 5] = np.nan
        invalid_cases["zero_window"][1] = 0.0

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            chbmit, "_record_metadata", return_value=self._metadata()
        ):
            staging = Path(directory) / "record.features.f32"
            for name, values in invalid_cases.items():
                with self.subTest(name=name):
                    self._write_staging(staging, values)
                    result = _load_valid_staging_features(
                        Path(directory) / "record.edf",
                        staging,
                        1.0,
                        montage="ceribell8",
                    )
                    self.assertIsNone(result)

    def test_conversion_reuses_valid_staging_and_rebuilds_metadata_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            patient_dir = root / "chb12"
            patient_dir.mkdir()
            edf = patient_dir / "chb12_01.edf"
            edf.touch()
            (root / "RECORDS").write_text("chb12/chb12_01.edf\n", encoding="utf-8")
            (root / "RECORDS-WITH-SEIZURES").write_text("", encoding="utf-8")
            (patient_dir / "chb12-summary.txt").write_text(
                "File Name: chb12_01.edf\nNumber of Seizures in File: 0\n",
                encoding="utf-8",
            )
            output = root / "batch.npz"
            durations = root / "durations.json"
            audit = root / "audit.json"
            staging_root = root / "staging"
            staging_root.mkdir()
            staging = staging_root / "chb12_chb12_01.features.f32"
            expected = np.arange(160, dtype=np.float32).reshape(2, 80) + 1.0
            self._write_staging(staging, expected)

            with mock.patch.object(
                chbmit, "_record_metadata", return_value=self._metadata()
            ), mock.patch.object(chbmit, "_extract_record_features") as extract:
                convert_chbmit(
                    root,
                    output,
                    durations,
                    patients=["chb12"],
                    audit_output=audit,
                    staging_dir=staging_root,
                    montage="ceribell8",
                    resume_staging=True,
                )

            extract.assert_not_called()
            batch = WindowBatch.from_npz(output)
            np.testing.assert_array_equal(batch.features, expected)
            self.assertEqual(batch.labels.tolist(), [0, 0])
            self.assertEqual(
                json.loads(durations.read_text(encoding="utf-8")),
                {"chbmit::chb12::chb12_01.edf": 2.0},
            )
            payload = json.loads(audit.read_text(encoding="utf-8"))
            self.assertTrue(payload["records"][0]["staging_reused"])
            self.assertEqual(len(payload["records"][0]["channel_sources"]), 8)
            self.assertFalse(staging_root.exists())


if __name__ == "__main__":
    unittest.main()
