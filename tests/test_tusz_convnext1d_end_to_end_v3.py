import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SEIZURE_DIR = ROOT / "Seizure_Detection"
if str(SEIZURE_DIR) not in sys.path:
    sys.path.insert(0, str(SEIZURE_DIR))

from optimized_pipeline.convnext1d_end_to_end import (  # noqa: E402
    CausalConvNeXt1DEndToEnd,
    EndToEndConvNeXtConfig,
    TrainingSamplePlan,
)
from optimized_pipeline.convnext1d_end_to_end_single_fold import (  # noqa: E402
    score_records_dense,
)


source_v3 = importlib.import_module(
    "optimized_pipeline.convnext1d_end_to_end_signal_source_v3"
)
fold_v3 = importlib.import_module(
    "optimized_pipeline.convnext1d_end_to_end_single_fold_v3"
)
evidence_v3 = importlib.import_module(
    "optimized_pipeline.convnext1d_end_to_end_evidence_v3"
)
preparer_v3 = importlib.import_module(
    "prepare_tusz_convnext1d_streaming_fallback_v3"
)
sampling_v3 = importlib.import_module(
    "optimized_pipeline.convnext1d_end_to_end_sampling_v3"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _record(code=0, windows=12):
    return {
        "record_code": code,
        "patient_code": code,
        "patient_id": f"p{code}",
        "record_id": f"r{code}",
        "windows": windows,
        "duration_seconds": float(windows),
        "row_start": 0,
        "row_stop": windows,
    }


def _write_trusted_store(root: Path, signal: np.ndarray, *, edf_sha="a" * 64):
    root.mkdir(parents=True)
    raw = root / "record-00000.f32"
    np.asarray(signal, dtype="<f4").tofile(raw)
    row = {
        "record_code": 0,
        "patient_code": 0,
        "patient_id": "p0",
        "record_id": "r0",
        "samples": signal.shape[1],
        "lead_mask": [1] * 8,
        "edf_sha256": edf_sha,
        "signal_sha256": hashlib.sha256(
            np.asarray(signal, dtype=np.float32).tobytes(order="C")
        ).hexdigest(),
        "cache_bundle_sha256": "c" * 64,
        "raw_path": raw.name,
        "raw_sha256": _sha(raw),
        "raw_bytes": raw.stat().st_size,
    }
    manifest = {
        "schema_version": "convnext1d_streaming_fallback_manifest_v3",
        "source_split": "train",
        "scope": "synthetic_test",
        "promotable": False,
        "sample_rate_hz": 50,
        "channels": 8,
        "source_snapshot": {"kind": "unit_test"},
        "records": [row],
    }
    manifest_path = root / "trusted_manifest.json"
    manifest_path.write_bytes(_canonical(manifest))
    return manifest_path, _sha(manifest_path)


def _small_model(seed=9):
    torch.manual_seed(seed)
    return CausalConvNeXt1DEndToEnd(
        EndToEndConvNeXtConfig(
            width=4,
            depths=(1,),
            kernel_size=3,
            expansion=2,
            chunk_seconds=4,
        )
    )


def test_trusted_streaming_source_binds_manifest_raw_and_identity(tmp_path):
    signal = np.arange(8 * 600, dtype=np.float32).reshape(8, 600)
    manifest_path, manifest_sha = _write_trusted_store(tmp_path / "trusted", signal)
    source = source_v3.TrustedFallbackRawSourceV3(
        manifest_path,
        expected_manifest_sha256=manifest_sha,
        expected_record_codes={0},
    )
    try:
        values, mask, edf_sha = source.read_slice(_record(windows=12), 73, 211)
        np.testing.assert_array_equal(values, signal[:, 73:211])
        np.testing.assert_array_equal(mask, np.ones(8, dtype=np.float32))
        assert edf_sha == "a" * 64
        assert source.max_slice_samples == 138
        assert source.snapshot()["authenticated_record_reads"] == 1
    finally:
        source.close()

    raw = manifest_path.parent / "record-00000.f32"
    raw.write_bytes(raw.read_bytes()[:-4] + b"xxxx")
    with pytest.raises(ValueError, match="raw fingerprint mismatch"):
        source_v3.TrustedFallbackRawSourceV3(
            manifest_path,
            expected_manifest_sha256=manifest_sha,
            expected_record_codes={0},
        )


def test_trusted_streaming_source_rejects_manifest_drift(tmp_path):
    signal = np.zeros((8, 100), dtype=np.float32)
    manifest_path, manifest_sha = _write_trusted_store(tmp_path / "trusted", signal)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["records"][0]["lead_mask"][7] = 0
    manifest_path.write_bytes(_canonical(payload))
    with pytest.raises(ValueError, match="manifest fingerprint mismatch"):
        source_v3.TrustedFallbackRawSourceV3(
            manifest_path,
            expected_manifest_sha256=manifest_sha,
            expected_record_codes={0},
        )


def test_preparer_rereads_edf_and_publishes_bit_exact_raw(tmp_path):
    record = _record(windows=2)
    signal = np.linspace(-1, 1, 8 * 100, dtype=np.float32).reshape(8, 100)
    edf = tmp_path / "source.edf"
    edf.write_bytes(b"frozen-edf-payload")
    edf_sha = _sha(edf)
    cache = tmp_path / "record-00000.npz"
    signal_sha = hashlib.sha256(signal.tobytes(order="C")).hexdigest()
    with cache.open("wb") as handle:
        np.savez(
            handle,
            signal=signal,
            lead_mask=np.ones(8, dtype=np.uint8),
            edf_sha256=np.asarray(edf_sha.encode("ascii"), dtype="S64"),
            signal_sha256=np.asarray(signal_sha.encode("ascii"), dtype="S64"),
            patient_id=np.asarray("p0"),
            record_id=np.asarray("r0"),
            record_code=np.asarray(0, dtype="<i8"),
            samples=np.asarray(100, dtype="<i8"),
        )

    calls = []

    def reader(path, **_kwargs):
        calls.append(Path(path))
        return signal.copy(), {"lead_mask": [1] * 8, "edf_sha256": edf_sha}

    raw = tmp_path / "published" / "record-00000.f32"
    entry = preparer_v3.verify_and_publish_fallback_record_v3(
        record,
        cache_path=cache,
        edf_path=edf,
        raw_path=raw,
        authenticated_reader=reader,
    )
    assert calls == [edf]
    assert entry["edf_sha256"] == edf_sha
    assert entry["cache_bundle_sha256"] == _sha(cache)
    assert entry["raw_sha256"] == _sha(raw)
    np.testing.assert_array_equal(
        np.memmap(raw, dtype="<f4", mode="r", shape=(8, 100)), signal
    )

    def changed_reader(path, **_kwargs):
        changed = signal.copy()
        changed[0, 0] += 1
        return changed, {"lead_mask": [1] * 8, "edf_sha256": edf_sha}

    with pytest.raises(ValueError, match="resampled signal disagrees"):
        preparer_v3.verify_and_publish_fallback_record_v3(
            record,
            cache_path=cache,
            edf_path=edf,
            raw_path=tmp_path / "changed.f32",
            authenticated_reader=changed_reader,
        )


def test_dense_streaming_matches_full_record_without_read_record():
    model = _small_model()
    windows = 17
    rng = np.random.default_rng(44)
    signal = rng.normal(size=(8, windows * 50)).astype(np.float32)
    record = _record(windows=windows)
    store = SimpleNamespace(
        records=(record,),
        record_codes=np.zeros(windows, dtype=np.uint16),
        patient_codes=np.zeros(windows, dtype=np.uint16),
    )

    class FullSource:
        def read_record(self, _record):
            return signal.copy(), np.ones(8, dtype=np.float32), "b" * 64

    class SliceOnlySource:
        def __init__(self):
            self.calls = []

        def read_record(self, _record):
            raise AssertionError("streaming scorer must not call read_record")

        def read_slice(self, _record, start, stop):
            self.calls.append((start, stop))
            return signal[:, start:stop].copy(), np.ones(8, dtype=np.float32), "b" * 64

    expected = score_records_dense(
        model, store, {0}, FullSource(), chunk_seconds=4
    )
    source = SliceOnlySource()
    actual = fold_v3.score_records_dense_streaming(
        model, store, {0}, source, chunk_seconds=4
    )
    np.testing.assert_array_equal(actual.row_indices, expected.row_indices)
    np.testing.assert_allclose(actual.probabilities, expected.probabilities, rtol=1e-6, atol=1e-7)
    assert actual.source_sha256 == expected.source_sha256
    assert actual.future_dependency_samples == 0
    assert all(0 <= start < stop <= windows * 50 for start, stop in source.calls)
    assert max(stop - start for start, stop in source.calls) <= 4 * 50 + model.required_left_context_samples


def test_dense_streaming_future_perturbation_cannot_change_past_decisions():
    model = _small_model(seed=31)
    windows = 18
    rng = np.random.default_rng(55)
    signal = rng.normal(size=(8, windows * 50)).astype(np.float32)
    changed = signal.copy()
    perturbation_start = 8 * 50
    changed[:, perturbation_start:] += rng.normal(
        loc=100.0, scale=20.0, size=changed[:, perturbation_start:].shape
    ).astype(np.float32)
    record = _record(windows=windows)
    store = SimpleNamespace(records=(record,))

    class Source:
        def __init__(self, values):
            self.values = values

        def read_slice(self, _record, start, stop):
            return (
                self.values[:, start:stop].copy(),
                np.ones(8, dtype=np.float32),
                "d" * 64,
            )

    before = fold_v3.score_records_dense_streaming(
        model, store, {0}, Source(signal), chunk_seconds=3
    )
    after = fold_v3.score_records_dense_streaming(
        model, store, {0}, Source(changed), chunk_seconds=3
    )
    past_decisions = perturbation_start // 50
    np.testing.assert_array_equal(
        before.probabilities[:past_decisions],
        after.probabilities[:past_decisions],
    )


def test_failure_evidence_keeps_start_hashes_and_reports_later_drift(tmp_path):
    code = tmp_path / "code.py"
    source = tmp_path / "source.json"
    cache_manifest = tmp_path / "cache_manifest.json"
    code.write_text("VALUE = 1\n", encoding="utf-8")
    source.write_text('{"source":1}\n', encoding="utf-8")
    cache_manifest.write_text('{"cache":1}\n', encoding="utf-8")
    frozen = evidence_v3.freeze_run_provenance_v3(
        code_paths={"runner": code},
        source_paths={"timeline": source},
        trusted_cache_manifest_path=cache_manifest,
        expected_cache_manifest_sha256=_sha(cache_manifest),
    )
    original_code_sha = frozen.code_sha256_at_start["runner"]
    code.write_text("VALUE = 2\n", encoding="utf-8")
    failure = evidence_v3.build_failure_evidence_v3(
        frozen,
        RuntimeError("injected"),
        code_paths={"runner": code},
        source_paths={"timeline": source},
        resource={"passed": True},
        elapsed_seconds=1.25,
    )
    assert failure["code_sha256_at_start"]["runner"] == original_code_sha
    assert failure["code_sha256_at_failure"]["runner"] != original_code_sha
    assert failure["code_source_drift_detected"] is True
    assert failure["trusted_cache_manifest_sha256"] == _sha(cache_manifest)
    assert failure["error_type"] == "RuntimeError"


def test_buffered_training_is_deterministic_bounded_and_uses_every_plan_row():
    windows = 8
    records = []
    signals = {}
    labels = []
    starts = []
    record_codes = []
    cursor = 0
    rng = np.random.default_rng(123)
    for code in range(2):
        record = _record(code=code, windows=windows)
        record["row_start"] = cursor
        record["row_stop"] = cursor + windows
        records.append(record)
        signals[code] = rng.normal(size=(8, windows * 50)).astype(np.float32)
        labels.extend(([0, 1] * 4) if code == 0 else ([1, 0] * 4))
        starts.extend(range(windows))
        record_codes.extend([code] * windows)
        cursor += windows
    store = SimpleNamespace(
        records=tuple(records),
        labels=np.asarray(labels, dtype=np.int8),
        starts=np.asarray(starts, dtype=np.float64),
        record_codes=np.asarray(record_codes, dtype=np.uint16),
    )
    rows = np.asarray([0, 1, 2, 4, 5, 8, 9, 11, 14, 15], dtype=np.int64)
    plan = TrainingSamplePlan(
        row_indices=rows,
        sample_weights=np.ones(rows.size, dtype=np.float32),
        provenance=("unit_test_full_plan",),
    )

    class Source:
        def __init__(self):
            self.calls = []

        def read_slice(self, record, start, stop):
            self.calls.append((int(record["record_code"]), start, stop))
            return (
                signals[int(record["record_code"])][:, start:stop].copy(),
                np.ones(8, dtype=np.float32),
                f"{int(record['record_code']) + 1:064x}",
            )

    first_model = _small_model(seed=77)
    first_source = Source()
    first = fold_v3.train_model_from_sample_plan_buffered_v3(
        first_model,
        store,
        plan,
        first_source,
        seed=91,
        epochs=2,
        batch_size=4,
        shuffle_buffer_rows=6,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )
    second_model = _small_model(seed=77)
    second_source = Source()
    second = fold_v3.train_model_from_sample_plan_buffered_v3(
        second_model,
        store,
        plan,
        second_source,
        seed=91,
        epochs=2,
        batch_size=4,
        shuffle_buffer_rows=6,
        learning_rate=1e-3,
        weight_decay=1e-4,
    )
    assert first["final_model_sha256"] == second["final_model_sha256"]
    assert first["batch_order_sha256"] == second["batch_order_sha256"]
    assert first["sampled_rows"] == rows.size
    assert first["sample_presentations"] == rows.size * 2
    assert first["optimizer_steps"] == 6
    assert first["future_samples_read"] == 0
    assert first["shuffle_buffer_rows"] == 6
    assert first_source.calls == second_source.calls
    assert len(first_source.calls) == rows.size * 2


def test_event_balanced_sampling_covers_every_positive_run_without_patient_leakage():
    labels = np.asarray(
        [0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0] + [0, 1, 1, 0],
        dtype=np.int8,
    )
    patient = np.asarray([0] * 12 + [1] * 4, dtype=np.uint16)
    record = np.asarray([0] * 12 + [1] * 4, dtype=np.uint16)
    outer = np.asarray([0] * 12 + [1] * 4, dtype=np.int8)
    config = sampling_v3.EventBalancedSamplingConfigV3(
        seed=17,
        positive_samples_per_run=3,
        max_negative_per_record=8,
        background_negative_per_record=1,
        negative_to_positive_ratio=1.0,
        short_event_weight=2.0,
        medium_event_weight=1.5,
    )
    first = sampling_v3.build_event_balanced_sample_plan_v3(
        labels,
        patient,
        record,
        outer,
        train_patient_codes={0},
        held_patient_codes={1},
        config=config,
    )
    second = sampling_v3.build_event_balanced_sample_plan_v3(
        labels,
        patient,
        record,
        outer,
        train_patient_codes={0},
        held_patient_codes={1},
        config=config,
    )
    np.testing.assert_array_equal(first.row_indices, second.row_indices)
    np.testing.assert_array_equal(first.sample_weights, second.sample_weights)
    assert np.all(patient[first.row_indices] == 0)
    selected_positive = set(
        int(row) for row in first.row_indices if labels[int(row)] == 1
    )
    positive_runs = ({1}, {3, 4}, {6, 7, 8, 9})
    assert all(run & selected_positive for run in positive_runs)
    assert len(selected_positive & positive_runs[0]) == 1
    assert len(selected_positive & positive_runs[1]) == 2
    assert len(selected_positive & positive_runs[2]) == 3
    assert first.provenance[-1] == "positive_run_coverage_100_percent_v3"
