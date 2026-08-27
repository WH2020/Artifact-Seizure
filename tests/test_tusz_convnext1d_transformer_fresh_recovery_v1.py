"""TDD contracts for authenticating a completed fresh-inner failed payload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Seizure_Detection.optimized_pipeline.convnext1d_transformer_fresh_recovery_v1 import (  # noqa: E402
    authenticate_completed_failed_payload_v1,
    authenticate_failed_run_context_v1,
    authenticate_relocated_fold_manifest_v1,
)


MODEL_SHA = "a" * 64
ROUTE_SHA = "b" * 64


def _sha_bytes(value: np.ndarray, dtype: str) -> str:
    return hashlib.sha256(np.asarray(value, dtype=dtype).tobytes(order="C")).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")), "utf-8")


def _payload(tmp_path: Path) -> tuple[Path, Path, np.ndarray, np.ndarray, np.ndarray]:
    failed = tmp_path / "run.FAILED-test"
    resume = tmp_path / "run.resume-v1" / "transformer_scoring"
    failed.mkdir(parents=True)
    resume.mkdir(parents=True)
    rows = np.arange(8, dtype="<i8")
    transformer = np.asarray([0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5], dtype="<f4")
    convnext = np.asarray([0.2, 0.3, 0.9, 0.1, 0.4, 0.2, 0.8, 0.1], dtype="<f4")
    fused = np.maximum(transformer, convnext).astype("<f4", copy=False)
    np.save(failed / "row_indices.i64.npy", rows, allow_pickle=False)
    np.save(failed / "transformer_probabilities.f32.npy", transformer, allow_pickle=False)
    np.save(failed / "convnext_probabilities.f32.npy", convnext, allow_pickle=False)
    np.save(failed / "fused_probabilities.f32.npy", fused, allow_pickle=False)
    (failed / "transformer_model_state.pt").write_bytes(b"transformer")
    (failed / "convnext_model_state.pt").write_bytes(b"convnext")
    (resume / "probabilities.f32.raw").write_bytes(transformer.tobytes(order="C"))
    groups = [[10, 11], [12, 13]]
    _write_json(
        resume / "contract.json",
        {
            "schema_version": "cnn_transformer_resumable_scoring_contract_v1",
            "model_sha256": MODEL_SHA,
            "route_sha256": ROUTE_SHA,
            "endpoint_batch_size": 16,
            "checkpoint_patient_group_size": 2,
            "rows": 8,
            "row_axis_sha256": _sha_bytes(rows, "<i8"),
            "patient_codes": [10, 11, 12, 13],
            "record_codes": [20, 21, 22, 23],
            "groups": groups,
        },
    )
    completed = []
    for group_index, (start, stop) in enumerate(((0, 4), (4, 8))):
        completed.append(
            {
                "group_index": group_index,
                "patient_codes": groups[group_index],
                "record_codes": [20 + 2 * group_index, 21 + 2 * group_index],
                "rows": stop - start,
                "row_axis_sha256": _sha_bytes(rows[start:stop], "<i8"),
                "probability_sha256": _sha_bytes(transformer[start:stop], "<f4"),
                "source_sha256": f"{group_index + 1:064x}",
            }
        )
    _write_json(
        resume / "checkpoint.json",
        {
            "schema_version": "cnn_transformer_resumable_scoring_checkpoint_v1",
            "completed_groups": completed,
        },
    )
    return failed, resume, rows, transformer, fused


def test_relocated_fold_manifest_requires_exact_start_hash_and_missing_original(tmp_path):
    original = tmp_path / "original" / "patient_fold_manifest.json"
    relocated = tmp_path / "archive" / "patient_fold_manifest.json"
    relocated.parent.mkdir(parents=True)
    relocated.write_bytes(b'{"fold":2}\n')
    expected = hashlib.sha256(relocated.read_bytes()).hexdigest()

    evidence = authenticate_relocated_fold_manifest_v1(
        original_path=original,
        relocated_path=relocated,
        expected_sha256=expected,
    )
    assert evidence["original_missing"] is True
    assert evidence["byte_identical_to_run_start"] is True
    assert evidence["sha256"] == expected

    relocated.write_bytes(b'{"fold":3}\n')
    with pytest.raises(ValueError, match="fingerprint"):
        authenticate_relocated_fold_manifest_v1(
            original_path=original,
            relocated_path=relocated,
            expected_sha256=expected,
        )


def test_failed_context_accepts_windows_repr_escaped_missing_path(tmp_path):
    failed = tmp_path / "run.FAILED-test"
    failed.mkdir()
    original = tmp_path / "missing" / "patient_fold_manifest.json"
    relocated_sha = "c" * 64
    escaped_path = str(original.resolve()).replace("\\", "\\\\")
    _write_json(
        failed / "failure.json",
        {
            "schema_version": "cnn_transformer_fresh_inner_confirmation_failure_v1",
            "decision": "controlled_stop_no_outer_access",
            "promotable": False,
            "error_type": "FileNotFoundError",
            "error_message": f"[Errno 2] missing: '{escaped_path}'",
            "small_source_sha256_at_start": {"fold_manifest": relocated_sha},
            "code_sha256_at_start": {"runner": "d" * 64},
            "resource": {"sampled_peak_rss_delta_bytes": 1},
            "elapsed_seconds": 2.0,
        },
    )
    evidence = authenticate_failed_run_context_v1(
        failed_dir=failed,
        expected_original_fold_path=original,
        relocated_fold_evidence={"sha256": relocated_sha},
    )
    assert evidence["late_failure_only"] is True
    assert evidence["outer_held_accessed"] is False


def test_completed_payload_authenticates_resume_axis_probabilities_and_fusion(tmp_path):
    failed, resume, rows, transformer, fused = _payload(tmp_path)
    evidence = authenticate_completed_failed_payload_v1(
        failed_dir=failed,
        transformer_resume_dir=resume,
        expected_rows=8,
        expected_record_spans=((0, 2), (2, 4), (4, 6), (6, 8)),
        expected_model_sha256=MODEL_SHA,
        expected_route_sha256=ROUTE_SHA,
        expected_endpoint_batch_size=16,
        expected_checkpoint_patient_group_size=2,
    )
    assert evidence["rows"] == 8
    assert evidence["completed_groups"] == 2
    assert evidence["fusion_operator"] == "maximum"
    assert evidence["row_sha256"] == _sha_bytes(rows, "<i8")
    assert evidence["transformer_probability_sha256"] == _sha_bytes(transformer, "<f4")
    assert evidence["fused_probability_sha256"] == _sha_bytes(fused, "<f4")
    assert evidence["future_dependency_samples"] == 0


@pytest.mark.parametrize("target", ["raw", "fused", "rows"])
def test_completed_payload_rejects_tamper_or_axis_drift(tmp_path, target):
    failed, resume, rows, transformer, fused = _payload(tmp_path)
    if target == "raw":
        raw = resume / "probabilities.f32.raw"
        changed = transformer.copy()
        changed[0] = 0.99
        raw.write_bytes(changed.tobytes(order="C"))
    elif target == "fused":
        changed = fused.copy()
        changed[3] = 0.99
        np.save(failed / "fused_probabilities.f32.npy", changed, allow_pickle=False)
    else:
        changed = rows.copy()
        changed[2], changed[3] = changed[3], changed[2]
        np.save(failed / "row_indices.i64.npy", changed, allow_pickle=False)

    with pytest.raises(ValueError, match="tamper|axis|fusion|fingerprint"):
        authenticate_completed_failed_payload_v1(
            failed_dir=failed,
            transformer_resume_dir=resume,
            expected_rows=8,
            expected_record_spans=((0, 2), (2, 4), (4, 6), (6, 8)),
            expected_model_sha256=MODEL_SHA,
            expected_route_sha256=ROUTE_SHA,
            expected_endpoint_batch_size=16,
            expected_checkpoint_patient_group_size=2,
        )
