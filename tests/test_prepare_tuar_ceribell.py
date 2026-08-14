import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Seizure_Detection"))
import prepare_tuar_optimized as tuar
from optimized_pipeline.contracts import WindowBatch
from optimized_pipeline.features import (
    CERIBELL_FEATURE_COUNT,
    CERIBELL_FEATURE_SCHEMA_ID,
    FEATURE_SCHEMA_ID,
)


class _ReferenceEdfReader:
    ELECTRODES = ("FP1", "F7", "T3", "T5", "O1", "FP2", "F8", "T4", "T6", "O2")

    def __init__(self):
        levels = (10.0, 7.0, 3.0, 2.0, 1.0, 20.0, 8.0, 4.0, 2.0, 0.0)
        self._signals = [np.full(256, level, dtype=float) for level in levels]
        self.closed = False

    def getSignalLabels(self):
        return [f"EEG {electrode}-REF" for electrode in self.ELECTRODES]

    def getSampleFrequency(self, _index):
        return 256.0

    def getNSamples(self):
        return np.full(len(self.ELECTRODES), 256, dtype=int)

    def getPhysicalDimension(self, _index):
        return "uV"

    def readSignal(self, index):
        return self._signals[index].copy()

    def getFileDuration(self):
        return 1.0

    def close(self):
        self.closed = True


def _make_record(root, artifact_rows, seizure_rows=()):
    montage_dir = root / "edf" / "01_tcp_ar"
    montage_dir.mkdir(parents=True)
    edf = montage_dir / "patientx_s001_t000.edf"
    edf.touch()
    header = "channel,start_time,stop_time,label,confidence\n"
    (montage_dir / "patientx_s001_t000.csv").write_text(
        "# NEDC annotation preamble\n" + header + "".join(artifact_rows),
        encoding="utf-8",
    )
    if seizure_rows:
        (montage_dir / "patientx_s001_t000_seiz.csv").write_text(
            header + "".join(seizure_rows), encoding="utf-8"
        )
    return edf


class TuarCeribellTests(unittest.TestCase):
    def test_reference_electrodes_form_eight_ordered_bipolars(self):
        reader = _ReferenceEdfReader()
        fake_pyedflib = types.SimpleNamespace(EdfReader=lambda _path: reader)
        with mock.patch.dict(sys.modules, {"pyedflib": fake_pyedflib}):
            signals, sampling_rate, source_samples, duration = (
                tuar.read_resampled_bipolar_signals("record.edf", montage="ceribell8")
            )

        self.assertEqual(signals.shape, (256, 8))
        np.testing.assert_allclose(signals[0], [3.0, 4.0, 1.0, 1.0, 12.0, 4.0, 2.0, 2.0])
        self.assertEqual(sampling_rate, 256.0)
        self.assertEqual(source_samples, 256)
        self.assertEqual(duration, 1.0)
        self.assertTrue(reader.closed)

    def test_ceribell_labels_include_frontal_and_posterior_channels(self):
        annotations = (
            ("FP1-F7", 0.0, 0.5, "eyem"),
            ("T5-O1", 1.0, 1.5, "musc"),
            ("T6-O2", 2.5, 3.0, "elec"),
            ("F7-T3", 3.0, 3.5, "musc"),
        )
        np.testing.assert_array_equal(
            tuar.window_artifact_labels(4, annotations, montage="ceribell8"),
            [1, 1, 1, 1],
        )
        np.testing.assert_array_equal(
            tuar.window_artifact_labels(4, annotations),
            [0, 0, 0, 1],
        )

    def test_ceribell_conversion_writes_80_feature_schema_and_audit(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _make_record(
                root,
                artifact_rows=(
                    "FP1-F7,0.0,0.5,eyem,1\n",
                    "T5-O1,2.0,2.5,musc,1\n",
                ),
                seizure_rows=("FP1-F7,1.2,1.4,tcsz,1\n",),
            )
            output, audit = root / "batch.npz", root / "audit.json"
            samples = np.arange(256 * 3, dtype=float)
            signals = np.column_stack([samples + channel for channel in range(8)])
            with mock.patch.object(
                tuar,
                "read_resampled_bipolar_signals",
                return_value=(signals, 256.0, 768, 3.0),
            ) as read_signals:
                batch = tuar.convert_tuar(
                    root, output, audit, montage="ceribell8"
                )

            read_signals.assert_called_once_with(
                root / "edf" / "01_tcp_ar" / "patientx_s001_t000.edf",
                montage="ceribell8",
            )
            self.assertEqual(batch.features.shape, (2, CERIBELL_FEATURE_COUNT))
            self.assertEqual(batch.labels.tolist(), [1, 1])
            self.assertEqual(batch.feature_schema_id, CERIBELL_FEATURE_SCHEMA_ID)
            saved = WindowBatch.from_npz(output)
            self.assertEqual(saved.features.shape, (2, CERIBELL_FEATURE_COUNT))
            self.assertEqual(saved.feature_schema_id, CERIBELL_FEATURE_SCHEMA_ID)

            payload = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(payload["montage"], "ceribell8")
            self.assertEqual(payload["channel_order"], list(tuar.CERIBELL8_CHANNELS))
            self.assertEqual(payload["feature_dim"], CERIBELL_FEATURE_COUNT)
            self.assertEqual(payload["channel_mapping"]["T5-O1"], "P7-O1")
            self.assertEqual(payload["channel_mapping"]["T6-O2"], "P8-O2")
            self.assertEqual(payload["excluded_seizure_windows"], 1)

    def test_default_temporal4_conversion_remains_compatible(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _make_record(
                root,
                artifact_rows=("F7-T3,0.0,0.5,musc,1\n",),
            )
            output, audit = root / "batch.npz", root / "audit.json"
            samples = np.arange(256 * 2, dtype=float)
            signals = np.column_stack([samples + channel for channel in range(4)])
            with mock.patch.object(
                tuar,
                "read_resampled_bipolar_signals",
                return_value=(signals, 256.0, 512, 2.0),
            ):
                batch = tuar.convert_tuar(root, output, audit)

            self.assertEqual(batch.features.shape, (2, 40))
            self.assertEqual(batch.labels.tolist(), [1, 0])
            self.assertEqual(batch.feature_schema_id, FEATURE_SCHEMA_ID)
            payload = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(payload["montage"], "temporal4")
            self.assertEqual(payload["channel_order"], list(tuar.TEMPORAL4_CHANNELS))
            self.assertEqual(payload["feature_dim"], 40)
            self.assertEqual(payload["feature_schema_id"], FEATURE_SCHEMA_ID)


if __name__ == "__main__":
    unittest.main()
