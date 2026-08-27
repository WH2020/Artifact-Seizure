"""Authenticate completed fresh-inner payloads after a late source-path failure.

This module does not train or score a model.  It accepts recovery only when the
failed staging payload, the completed Transformer resume journal, the exact row
axis, and the frozen maximum fusion all agree byte-for-byte.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

import numpy as np


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_ROWS = 1 << 20


def sha256_file_v1(path: Path) -> str:
    """Return a streaming SHA-256 for one regular file."""

    candidate = Path(path)
    if not candidate.is_file():
        raise ValueError(f"required recovery file is missing: {candidate}")
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: object, label: str) -> str:
    normalized = str(value).lower()
    if _SHA256.fullmatch(normalized) is None:
        raise ValueError(f"{label} is not a full SHA-256")
    return normalized


def _load_mapping(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(Path(path).read_text("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is missing or invalid") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _array_sha256(value: np.ndarray, dtype: str) -> str:
    digest = hashlib.sha256()
    rows = int(value.shape[0])
    for start in range(0, rows, _CHUNK_ROWS):
        stop = min(rows, start + _CHUNK_ROWS)
        digest.update(
            np.asarray(value[start:stop], dtype=dtype).tobytes(order="C")
        )
    return digest.hexdigest()


def _open_exact_vector(path: Path, *, dtype: str, rows: int, label: str) -> np.ndarray:
    try:
        value = np.load(Path(path), mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError(f"{label} payload is missing or invalid") from error
    if value.ndim != 1 or value.shape != (rows,) or value.dtype != np.dtype(dtype):
        _close_memmap(value)
        raise ValueError(f"{label} shape or dtype drift")
    return value


def _close_memmap(value: object) -> None:
    mmap = getattr(value, "_mmap", None)
    if mmap is not None:
        mmap.close()


def authenticate_relocated_fold_manifest_v1(
    *,
    original_path: Path,
    relocated_path: Path,
    expected_sha256: str,
) -> dict[str, object]:
    """Prove that a missing fold manifest has a byte-identical relocated copy."""

    original = Path(original_path).resolve()
    relocated = Path(relocated_path).resolve()
    expected = _require_sha256(expected_sha256, "run-start fold manifest fingerprint")
    if original.exists():
        raise ValueError("recovery requires the original fold manifest path to remain missing")
    observed = sha256_file_v1(relocated)
    if observed != expected:
        raise ValueError("relocated fold manifest fingerprint differs from run start")
    return {
        "schema_version": "relocated_fold_manifest_authentication_v1",
        "original_path": str(original),
        "relocated_path": str(relocated),
        "original_missing": True,
        "sha256": observed,
        "byte_identical_to_run_start": True,
    }


def authenticate_failed_run_context_v1(
    *,
    failed_dir: Path,
    expected_original_fold_path: Path,
    relocated_fold_evidence: Mapping[str, object],
) -> dict[str, object]:
    """Authenticate that the run stopped only on the known late missing path."""

    root = Path(failed_dir).resolve()
    failure = _load_mapping(root / "failure.json", "fresh-inner failure evidence")
    expected_path = str(Path(expected_original_fold_path).resolve())
    normalized_error_message = str(failure.get("error_message", "")).replace(
        "\\\\", "\\"
    )
    relocated_sha = _require_sha256(
        relocated_fold_evidence.get("sha256"), "relocated fold manifest fingerprint"
    )
    start_sources = failure.get("small_source_sha256_at_start")
    if not isinstance(start_sources, dict):
        raise ValueError("failure evidence lacks run-start source fingerprints")
    if (
        failure.get("schema_version")
        != "cnn_transformer_fresh_inner_confirmation_failure_v1"
        or failure.get("decision") != "controlled_stop_no_outer_access"
        or failure.get("promotable") is not False
        or failure.get("error_type") != "FileNotFoundError"
        or expected_path.casefold() not in normalized_error_message.casefold()
        or str(start_sources.get("fold_manifest", "")) != relocated_sha
    ):
        raise ValueError("failed run context is not the approved late fold-path failure")
    code_sha = failure.get("code_sha256_at_start")
    if not isinstance(code_sha, dict) or not code_sha:
        raise ValueError("failure evidence lacks run-start code fingerprints")
    for name, value in code_sha.items():
        _require_sha256(value, f"run-start code fingerprint {name}")
    return {
        "schema_version": "fresh_inner_failed_run_context_authentication_v1",
        "failed_dir": str(root),
        "failure_file_sha256": sha256_file_v1(root / "failure.json"),
        "late_failure_only": True,
        "outer_held_accessed": False,
        "run_start_code_sha256": dict(code_sha),
        "run_start_small_source_sha256": dict(start_sources),
        "resource": failure.get("resource"),
        "original_elapsed_seconds": float(failure.get("elapsed_seconds", 0.0)),
    }


def _validate_record_axis(
    rows: np.ndarray,
    expected_record_spans: Iterable[tuple[int, int]],
) -> None:
    cursor = 0
    for raw_start, raw_stop in expected_record_spans:
        start = int(raw_start)
        stop = int(raw_stop)
        if start < 0 or stop <= start:
            raise ValueError("expected record axis contains an invalid boundary")
        size = stop - start
        if cursor + size > rows.shape[0]:
            raise ValueError("recovered row axis ends inside a record")
        for offset in range(0, size, _CHUNK_ROWS):
            length = min(_CHUNK_ROWS, size - offset)
            observed = np.asarray(rows[cursor + offset : cursor + offset + length])
            expected = np.arange(start + offset, start + offset + length, dtype="<i8")
            if not np.array_equal(observed, expected):
                raise ValueError("recovered row axis differs from exact record boundaries")
        cursor += size
    if cursor != rows.shape[0]:
        raise ValueError("recovered row axis has trailing rows")


def _as_int_list(value: object, label: str) -> list[int]:
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise ValueError(f"{label} must be an integer list")
    return [int(item) for item in value]


def authenticate_completed_failed_payload_v1(
    *,
    failed_dir: Path,
    transformer_resume_dir: Path,
    expected_rows: int,
    expected_record_spans: Sequence[tuple[int, int]],
    expected_model_sha256: str,
    expected_route_sha256: str,
    expected_endpoint_batch_size: int,
    expected_checkpoint_patient_group_size: int,
) -> dict[str, object]:
    """Authenticate all reusable scoring payloads without running inference again."""

    root = Path(failed_dir).resolve()
    resume = Path(transformer_resume_dir).resolve()
    total_rows = int(expected_rows)
    if total_rows <= 0:
        raise ValueError("expected recovery rows must be positive")
    model_sha = _require_sha256(expected_model_sha256, "expected model fingerprint")
    route_sha = _require_sha256(expected_route_sha256, "expected route fingerprint")
    contract = _load_mapping(resume / "contract.json", "Transformer resume contract")
    checkpoint = _load_mapping(resume / "checkpoint.json", "Transformer resume checkpoint")
    if (
        contract.get("schema_version")
        != "cnn_transformer_resumable_scoring_contract_v1"
        or int(contract.get("rows", -1)) != total_rows
        or str(contract.get("model_sha256", "")) != model_sha
        or str(contract.get("route_sha256", "")) != route_sha
        or int(contract.get("endpoint_batch_size", -1))
        != int(expected_endpoint_batch_size)
        or int(contract.get("checkpoint_patient_group_size", -1))
        != int(expected_checkpoint_patient_group_size)
    ):
        raise ValueError("Transformer resume contract fingerprint or configuration drift")
    if (
        checkpoint.get("schema_version")
        != "cnn_transformer_resumable_scoring_checkpoint_v1"
    ):
        raise ValueError("Transformer resume checkpoint schema drift")

    rows = _open_exact_vector(
        root / "row_indices.i64.npy", dtype="<i8", rows=total_rows, label="row axis"
    )
    transformer = _open_exact_vector(
        root / "transformer_probabilities.f32.npy",
        dtype="<f4",
        rows=total_rows,
        label="Transformer probability",
    )
    convnext = _open_exact_vector(
        root / "convnext_probabilities.f32.npy",
        dtype="<f4",
        rows=total_rows,
        label="ConvNeXt probability",
    )
    fused = _open_exact_vector(
        root / "fused_probabilities.f32.npy",
        dtype="<f4",
        rows=total_rows,
        label="fused probability",
    )
    raw_path = resume / "probabilities.f32.raw"
    try:
        if raw_path.stat().st_size != total_rows * np.dtype("<f4").itemsize:
            raise ValueError("Transformer raw probability payload size drift")
        raw = np.memmap(raw_path, mode="r", dtype="<f4", shape=(total_rows,))
    except OSError as error:
        for value in (rows, transformer, convnext, fused):
            _close_memmap(value)
        raise ValueError("Transformer raw probability payload is missing") from error

    try:
        _validate_record_axis(rows, expected_record_spans)
        row_sha = _array_sha256(rows, "<i8")
        if row_sha != _require_sha256(contract.get("row_axis_sha256"), "row axis fingerprint"):
            raise ValueError("recovered row axis fingerprint differs from resume contract")

        groups_raw = contract.get("groups")
        completed_raw = checkpoint.get("completed_groups")
        if not isinstance(groups_raw, list) or not isinstance(completed_raw, list):
            raise ValueError("resume groups are invalid")
        if not groups_raw or len(completed_raw) != len(groups_raw):
            raise ValueError("Transformer resume checkpoint is not complete")
        contract_patients = _as_int_list(contract.get("patient_codes"), "contract patients")
        contract_records = _as_int_list(contract.get("record_codes"), "contract records")
        flattened_patients: list[int] = []
        flattened_records: list[int] = []
        cursor = 0
        source_digests: list[str] = []
        for group_index, (group_raw, entry_raw) in enumerate(zip(groups_raw, completed_raw)):
            patients = _as_int_list(group_raw, f"contract group {group_index}")
            if not isinstance(entry_raw, dict):
                raise ValueError("resume checkpoint group is invalid")
            entry_patients = _as_int_list(
                entry_raw.get("patient_codes"), f"checkpoint group {group_index} patients"
            )
            records = _as_int_list(
                entry_raw.get("record_codes"), f"checkpoint group {group_index} records"
            )
            group_rows = int(entry_raw.get("rows", -1))
            if (
                int(entry_raw.get("group_index", -1)) != group_index
                or patients != entry_patients
                or group_rows <= 0
                or cursor + group_rows > total_rows
            ):
                raise ValueError("resume checkpoint group order or size drift")
            stop = cursor + group_rows
            if _array_sha256(rows[cursor:stop], "<i8") != _require_sha256(
                entry_raw.get("row_axis_sha256"), "checkpoint row axis fingerprint"
            ):
                raise ValueError("checkpoint row axis tamper detected")
            if _array_sha256(raw[cursor:stop], "<f4") != _require_sha256(
                entry_raw.get("probability_sha256"), "checkpoint probability fingerprint"
            ):
                raise ValueError("checkpoint probability tamper detected")
            source_digests.append(
                _require_sha256(entry_raw.get("source_sha256"), "checkpoint source fingerprint")
            )
            flattened_patients.extend(patients)
            flattened_records.extend(records)
            cursor = stop
        if cursor != total_rows:
            raise ValueError("Transformer resume checkpoint has trailing unverified rows")
        if (
            flattened_patients != contract_patients
            or len(flattened_patients) != len(set(flattened_patients))
            or flattened_records != contract_records
            or len(flattened_records) != len(set(flattened_records))
        ):
            raise ValueError("resume patient or record axis drift")

        transformer_digest = hashlib.sha256()
        convnext_digest = hashlib.sha256()
        fused_digest = hashlib.sha256()
        for start in range(0, total_rows, _CHUNK_ROWS):
            stop = min(total_rows, start + _CHUNK_ROWS)
            transformer_chunk = np.asarray(transformer[start:stop], dtype="<f4")
            raw_chunk = np.asarray(raw[start:stop], dtype="<f4")
            convnext_chunk = np.asarray(convnext[start:stop], dtype="<f4")
            fused_chunk = np.asarray(fused[start:stop], dtype="<f4")
            if (
                not np.isfinite(transformer_chunk).all()
                or not np.isfinite(convnext_chunk).all()
                or not np.isfinite(fused_chunk).all()
                or np.any((transformer_chunk < 0) | (transformer_chunk > 1))
                or np.any((convnext_chunk < 0) | (convnext_chunk > 1))
                or np.any((fused_chunk < 0) | (fused_chunk > 1))
            ):
                raise ValueError("recovered probabilities contain invalid values")
            if not np.array_equal(transformer_chunk, raw_chunk):
                raise ValueError("staged Transformer probability tamper detected")
            if not np.array_equal(fused_chunk, np.maximum(transformer_chunk, convnext_chunk)):
                raise ValueError("recovered maximum fusion payload is invalid")
            transformer_digest.update(transformer_chunk.tobytes(order="C"))
            convnext_digest.update(convnext_chunk.tobytes(order="C"))
            fused_digest.update(fused_chunk.tobytes(order="C"))

        required_models = (
            root / "transformer_model_state.pt",
            root / "convnext_model_state.pt",
        )
        file_sha256 = {
            path.name: sha256_file_v1(path)
            for path in (
                root / "row_indices.i64.npy",
                root / "transformer_probabilities.f32.npy",
                root / "convnext_probabilities.f32.npy",
                root / "fused_probabilities.f32.npy",
                *required_models,
                resume / "contract.json",
                resume / "checkpoint.json",
                raw_path,
            )
        }
        return {
            "schema_version": "completed_fresh_inner_failed_payload_authentication_v1",
            "rows": total_rows,
            "records": len(contract_records),
            "patients": len(contract_patients),
            "completed_groups": len(completed_raw),
            "row_sha256": row_sha,
            "transformer_probability_sha256": transformer_digest.hexdigest(),
            "convnext_probability_sha256": convnext_digest.hexdigest(),
            "fused_probability_sha256": fused_digest.hexdigest(),
            "fusion_operator": "maximum",
            "fusion_recomputed_chunkwise": True,
            "transformer_staged_matches_authenticated_resume_raw": True,
            "source_group_sha256": source_digests,
            "model_sha256": model_sha,
            "route_sha256": route_sha,
            "endpoint_batch_size": int(expected_endpoint_batch_size),
            "checkpoint_patient_group_size": int(
                expected_checkpoint_patient_group_size
            ),
            "future_dependency_samples": 0,
            "artifacts_sha256": file_sha256,
        }
    finally:
        _close_memmap(raw)
        for value in (rows, transformer, convnext, fused):
            _close_memmap(value)
