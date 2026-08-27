"""TDD contracts for interruption-safe train-only Transformer scoring."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_transformer_resumable_scoring_v1 import (  # noqa: E402
    score_patients_resumable_v1,
)


SHA_A = "a" * 64
SHA_B = "b" * 64


def _store():
    # Patient records are deliberately interleaved in the global row axis.
    return SimpleNamespace(
        records=(
            {"record_code": 0, "patient_code": 10, "row_start": 0, "row_stop": 2},
            {"record_code": 1, "patient_code": 12, "row_start": 2, "row_stop": 4},
            {"record_code": 2, "patient_code": 11, "row_start": 4, "row_stop": 6},
            {"record_code": 3, "patient_code": 13, "row_start": 6, "row_stop": 8},
        )
    )


class _FakeScorer:
    def __init__(self, *, fail_on_call: int | None = None):
        self.fail_on_call = fail_on_call
        self.calls: list[tuple[int, ...]] = []

    def __call__(self, _model, store, patient_codes, _source, *, endpoint_batch_size):
        assert endpoint_batch_size == 16
        codes = tuple(sorted(int(value) for value in patient_codes))
        self.calls.append(codes)
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("injected group interruption")
        records = [
            record
            for record in store.records
            if int(record["patient_code"]) in patient_codes
        ]
        rows = np.concatenate(
            [
                np.arange(int(record["row_start"]), int(record["row_stop"]), dtype=np.int64)
                for record in records
            ]
        )
        probabilities = (0.1 + rows.astype(np.float32) / 100.0).astype(np.float32)
        return SimpleNamespace(
            row_indices=rows,
            probabilities=probabilities,
            record_codes=tuple(int(record["record_code"]) for record in records),
            patient_codes=codes,
            source_sha256=(f"{sum(codes):064x}"),
            future_dependency_samples=0,
        )


def test_resumable_scoring_recovers_without_repeating_authenticated_groups(tmp_path):
    interrupted = _FakeScorer(fail_on_call=2)
    with pytest.raises(RuntimeError, match="injected"):
        score_patients_resumable_v1(
            object(),
            _store(),
            {10, 11, 12, 13},
            object(),
            work_dir=tmp_path / "resume",
            model_sha256=SHA_A,
            route_sha256=SHA_B,
            endpoint_batch_size=16,
            checkpoint_patient_group_size=2,
            scorer=interrupted,
        )
    assert interrupted.calls == [(10, 11), (12, 13)]

    resumed = _FakeScorer()
    result = score_patients_resumable_v1(
        object(),
        _store(),
        {10, 11, 12, 13},
        object(),
        work_dir=tmp_path / "resume",
        model_sha256=SHA_A,
        route_sha256=SHA_B,
        endpoint_batch_size=16,
        checkpoint_patient_group_size=2,
        scorer=resumed,
    )
    assert resumed.calls == [(12, 13)]
    np.testing.assert_array_equal(result.row_indices, np.arange(8, dtype=np.int64))
    np.testing.assert_allclose(
        result.probabilities,
        0.1 + np.arange(8, dtype=np.float32) / 100.0,
        rtol=0,
        atol=0,
    )
    assert result.record_codes == (0, 1, 2, 3)
    assert result.patient_codes == (10, 11, 12, 13)
    assert result.future_dependency_samples == 0
    assert result.resumed_groups == 1
    assert result.scored_groups == 1


def test_resumable_scoring_rejects_partial_probability_tamper(tmp_path):
    scorer = _FakeScorer(fail_on_call=2)
    work = tmp_path / "resume"
    with pytest.raises(RuntimeError, match="injected"):
        score_patients_resumable_v1(
            object(),
            _store(),
            {10, 11, 12, 13},
            object(),
            work_dir=work,
            model_sha256=SHA_A,
            route_sha256=SHA_B,
            endpoint_batch_size=16,
            checkpoint_patient_group_size=2,
            scorer=scorer,
        )
    raw = work / "probabilities.f32.raw"
    with raw.open("r+b") as handle:
        handle.seek(0)
        handle.write(np.asarray([0.99], dtype="<f4").tobytes())
        handle.flush()
    with pytest.raises(ValueError, match="checkpoint probability|tamper"):
        score_patients_resumable_v1(
            object(),
            _store(),
            {10, 11, 12, 13},
            object(),
            work_dir=work,
            model_sha256=SHA_A,
            route_sha256=SHA_B,
            endpoint_batch_size=16,
            checkpoint_patient_group_size=2,
            scorer=_FakeScorer(),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_sha256", "c" * 64, "model"),
        ("route_sha256", "d" * 64, "route"),
        ("endpoint_batch_size", 10, "batch"),
    ],
)
def test_resumable_scoring_rejects_resume_contract_drift(tmp_path, field, value, message):
    work = tmp_path / "resume"
    scorer = _FakeScorer(fail_on_call=2)
    kwargs = {
        "work_dir": work,
        "model_sha256": SHA_A,
        "route_sha256": SHA_B,
        "endpoint_batch_size": 16,
        "checkpoint_patient_group_size": 2,
        "scorer": scorer,
    }
    with pytest.raises(RuntimeError, match="injected"):
        score_patients_resumable_v1(
            object(), _store(), {10, 11, 12, 13}, object(), **kwargs
        )
    kwargs[field] = value
    kwargs["scorer"] = _FakeScorer()
    with pytest.raises(ValueError, match=message):
        score_patients_resumable_v1(
            object(), _store(), {10, 11, 12, 13}, object(), **kwargs
        )
