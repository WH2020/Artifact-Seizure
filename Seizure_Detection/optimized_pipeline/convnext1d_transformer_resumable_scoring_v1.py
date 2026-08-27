"""Interruption-safe grouped scoring for the causal CNN Transformer.

The underlying scorer remains the authoritative one-second causal scorer.
This module only partitions the already-frozen patient set into deterministic
groups, writes completed probabilities to a bounded raw file, and authenticates
each completed group before it may be reused after an external interruption.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Mapping, Sequence
import uuid

import numpy as np

from .convnext1d_transformer_end_to_end import (
    score_records_dense_cnn_transformer_streaming,
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _full_sha256(value: object, label: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a complete SHA-256")
    return digest


def _write_json_atomic(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _load_json(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is missing or invalid") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _close_memmap(value: np.ndarray | None) -> None:
    if value is None:
        return
    mmap = getattr(value, "_mmap", None)
    if mmap is not None and not mmap.closed:
        mmap.close()


def _readonly(value: np.ndarray) -> np.ndarray:
    value.setflags(write=False)
    return value


@dataclass(frozen=True)
class ResumableDenseScoreV1:
    row_indices: np.ndarray
    probabilities: np.ndarray
    record_codes: tuple[int, ...]
    patient_codes: tuple[int, ...]
    source_sha256: str
    future_dependency_samples: int
    resumed_groups: int
    scored_groups: int
    total_groups: int
    checkpoint_path: str


def _selected_records(store: object, patient_codes: frozenset[int]) -> list[Mapping[str, object]]:
    records: list[Mapping[str, object]] = []
    observed: set[int] = set()
    seen_record_codes: set[int] = set()
    previous_row_stop = -1
    for raw in store.records:
        patient = int(raw["patient_code"])
        if patient not in patient_codes:
            continue
        record_code = int(raw["record_code"])
        row_start = int(raw["row_start"])
        row_stop = int(raw["row_stop"])
        if (
            record_code < 0
            or record_code in seen_record_codes
            or row_start < 0
            or row_stop <= row_start
            or row_start < previous_row_stop
        ):
            raise ValueError("resumable scoring record metadata is invalid")
        records.append(raw)
        observed.add(patient)
        seen_record_codes.add(record_code)
        previous_row_stop = row_stop
    if observed != set(patient_codes) or not records:
        raise ValueError("resumable scoring must cover the exact patient set")
    return records


def _row_axis(records: Sequence[Mapping[str, object]]) -> np.ndarray:
    rows = np.concatenate(
        [
            np.arange(
                int(record["row_start"]),
                int(record["row_stop"]),
                dtype=np.int64,
            )
            for record in records
        ]
    )
    if rows.size == 0 or np.any(np.diff(rows) <= 0):
        raise ValueError("resumable scoring row axis is invalid")
    return rows


def _groups(patient_codes: frozenset[int], size: int) -> tuple[tuple[int, ...], ...]:
    ordered = tuple(sorted(patient_codes))
    return tuple(ordered[offset : offset + size] for offset in range(0, len(ordered), size))


def _group_layout(
    records: Sequence[Mapping[str, object]],
    offsets: Mapping[int, tuple[int, int]],
    group: Sequence[int],
) -> tuple[list[Mapping[str, object]], np.ndarray, tuple[tuple[int, int], ...]]:
    selected = [record for record in records if int(record["patient_code"]) in set(group)]
    rows = _row_axis(selected)
    segments = tuple(offsets[int(record["record_code"])] for record in selected)
    return selected, rows, segments


def _probability_bytes(raw: np.memmap, segments: Sequence[tuple[int, int]]) -> bytes:
    return b"".join(
        np.asarray(raw[offset : offset + size], dtype="<f4").tobytes(order="C")
        for offset, size in segments
    )


def _validate_contract(observed: Mapping[str, object], expected: Mapping[str, object]) -> None:
    for key, value in expected.items():
        if observed.get(key) != value:
            label = key.replace("_sha256", "").replace("endpoint_", "")
            raise ValueError(f"resume {label} drift")
    if set(observed) != set(expected):
        raise ValueError("resume contract field drift")


def score_patients_resumable_v1(
    model: object,
    store: object,
    patient_codes: set[int] | frozenset[int],
    source: object,
    *,
    work_dir: str | Path,
    model_sha256: str,
    route_sha256: str,
    endpoint_batch_size: int,
    checkpoint_patient_group_size: int,
    scorer: Callable[..., object] = score_records_dense_cnn_transformer_streaming,
    progress: Callable[[Mapping[str, object]], None] | None = None,
) -> ResumableDenseScoreV1:
    """Score exact patients and reuse only authenticated completed groups."""

    patients = frozenset(int(value) for value in patient_codes)
    if not patients or any(value < 0 for value in patients):
        raise ValueError("resumable scoring patient codes must be nonempty and nonnegative")
    integer_values = (endpoint_batch_size, checkpoint_patient_group_size)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in integer_values
    ):
        raise ValueError("resumable scoring batch sizes must be positive integers")
    model_digest = _full_sha256(model_sha256, "model fingerprint")
    route_digest = _full_sha256(route_sha256, "route fingerprint")
    records = _selected_records(store, patients)
    rows = _row_axis(records)
    patient_groups = _groups(patients, checkpoint_patient_group_size)
    offsets: dict[int, tuple[int, int]] = {}
    cursor = 0
    for record in records:
        size = int(record["row_stop"]) - int(record["row_start"])
        offsets[int(record["record_code"])] = (cursor, size)
        cursor += size
    if cursor != rows.size:
        raise RuntimeError("resumable scoring output layout is incomplete")
    contract = {
        "schema_version": "cnn_transformer_resumable_scoring_contract_v1",
        "model_sha256": model_digest,
        "route_sha256": route_digest,
        "endpoint_batch_size": endpoint_batch_size,
        "checkpoint_patient_group_size": checkpoint_patient_group_size,
        "patient_codes": list(sorted(patients)),
        "record_codes": [int(record["record_code"]) for record in records],
        "rows": int(rows.size),
        "row_axis_sha256": _sha256_bytes(
            np.asarray(rows, dtype="<i8").tobytes(order="C")
        ),
        "groups": [list(group) for group in patient_groups],
    }
    root = Path(work_dir).resolve()
    contract_path = root / "contract.json"
    checkpoint_path = root / "checkpoint.json"
    raw_path = root / "probabilities.f32.raw"
    raw: np.memmap | None = None
    if root.exists():
        if not root.is_dir():
            raise ValueError("resume work path is not a directory")
        observed_contract = _load_json(contract_path, "resume contract")
        _validate_contract(observed_contract, contract)
        checkpoint = _load_json(checkpoint_path, "resume checkpoint")
        if not raw_path.is_file() or raw_path.stat().st_size != rows.size * 4:
            raise ValueError("resume probability file size drift")
        raw = np.memmap(raw_path, dtype="<f4", mode="r+", shape=(rows.size,))
    else:
        root.mkdir(parents=True, exist_ok=False)
        _write_json_atomic(contract_path, contract)
        with raw_path.open("xb") as handle:
            handle.truncate(rows.size * 4)
            handle.flush()
            os.fsync(handle.fileno())
        raw = np.memmap(raw_path, dtype="<f4", mode="r+", shape=(rows.size,))
        raw[:] = np.nan
        raw.flush()
        checkpoint = {
            "schema_version": "cnn_transformer_resumable_scoring_checkpoint_v1",
            "completed_groups": [],
        }
        _write_json_atomic(checkpoint_path, checkpoint)
    try:
        completed_raw = checkpoint.get("completed_groups")
        if (
            checkpoint.get("schema_version")
            != "cnn_transformer_resumable_scoring_checkpoint_v1"
            or not isinstance(completed_raw, list)
            or len(completed_raw) > len(patient_groups)
        ):
            raise ValueError("resume checkpoint schema is invalid")
        completed: list[dict[str, object]] = []
        for index, entry_raw in enumerate(completed_raw):
            if not isinstance(entry_raw, dict):
                raise ValueError("resume checkpoint group is invalid")
            entry = dict(entry_raw)
            group = patient_groups[index]
            group_records, group_rows, segments = _group_layout(records, offsets, group)
            expected_probability_sha = _sha256_bytes(_probability_bytes(raw, segments))
            expected_row_sha = _sha256_bytes(
                np.asarray(group_rows, dtype="<i8").tobytes(order="C")
            )
            if (
                entry.get("group_index") != index
                or entry.get("patient_codes") != list(group)
                or entry.get("record_codes")
                != [int(record["record_code"]) for record in group_records]
                or entry.get("rows") != int(group_rows.size)
                or entry.get("row_axis_sha256") != expected_row_sha
                or entry.get("probability_sha256") != expected_probability_sha
            ):
                raise ValueError("checkpoint probability tamper or group drift detected")
            _full_sha256(entry.get("source_sha256"), "checkpoint source fingerprint")
            completed.append(entry)
        resumed_groups = len(completed)
        scored_groups = 0
        for index in range(resumed_groups, len(patient_groups)):
            group = patient_groups[index]
            group_records, group_rows, segments = _group_layout(records, offsets, group)
            scored = scorer(
                model,
                store,
                set(group),
                source,
                endpoint_batch_size=endpoint_batch_size,
            )
            observed_rows = np.asarray(scored.row_indices, dtype=np.int64)
            probabilities = np.asarray(scored.probabilities, dtype=np.float32)
            expected_record_codes = tuple(
                int(record["record_code"]) for record in group_records
            )
            if (
                not np.array_equal(observed_rows, group_rows)
                or probabilities.shape != group_rows.shape
                or tuple(int(value) for value in scored.record_codes)
                != expected_record_codes
                or set(int(value) for value in scored.patient_codes) != set(group)
                or int(getattr(scored, "future_dependency_samples", -1)) != 0
                or not np.isfinite(probabilities).all()
                or np.any((probabilities < 0.0) | (probabilities > 1.0))
            ):
                raise RuntimeError("resumable scorer returned an invalid group axis")
            probability_cursor = 0
            for offset, size in segments:
                raw[offset : offset + size] = probabilities[
                    probability_cursor : probability_cursor + size
                ]
                probability_cursor += size
            if probability_cursor != probabilities.size:
                raise RuntimeError("resumable scorer probability layout is incomplete")
            raw.flush()
            source_sha = _full_sha256(
                getattr(scored, "source_sha256", ""),
                "group source fingerprint",
            )
            entry = {
                "group_index": index,
                "patient_codes": list(group),
                "record_codes": list(expected_record_codes),
                "rows": int(group_rows.size),
                "row_axis_sha256": _sha256_bytes(
                    np.asarray(group_rows, dtype="<i8").tobytes(order="C")
                ),
                "probability_sha256": _sha256_bytes(
                    np.asarray(probabilities, dtype="<f4").tobytes(order="C")
                ),
                "source_sha256": source_sha,
            }
            completed.append(entry)
            _write_json_atomic(
                checkpoint_path,
                {
                    "schema_version": "cnn_transformer_resumable_scoring_checkpoint_v1",
                    "completed_groups": completed,
                },
            )
            scored_groups += 1
            if progress is not None:
                progress(
                    {
                        "group_index": index,
                        "completed_groups": len(completed),
                        "total_groups": len(patient_groups),
                        "group_patients": len(group),
                        "group_rows": int(group_rows.size),
                    }
                )
        if len(completed) != len(patient_groups):
            raise RuntimeError("resumable scoring did not complete every group")
        probabilities_output = np.asarray(raw, dtype=np.float32).copy()
        if (
            probabilities_output.shape != rows.shape
            or not np.isfinite(probabilities_output).all()
            or np.any((probabilities_output < 0.0) | (probabilities_output > 1.0))
        ):
            raise RuntimeError("resumable scoring final probability axis is incomplete")
        source_sha = _sha256_bytes(
            _canonical([entry["source_sha256"] for entry in completed])
        )
        return ResumableDenseScoreV1(
            row_indices=_readonly(rows),
            probabilities=_readonly(probabilities_output),
            record_codes=tuple(int(record["record_code"]) for record in records),
            patient_codes=tuple(sorted(patients)),
            source_sha256=source_sha,
            future_dependency_samples=0,
            resumed_groups=resumed_groups,
            scored_groups=scored_groups,
            total_groups=len(patient_groups),
            checkpoint_path=str(checkpoint_path),
        )
    finally:
        _close_memmap(raw)


__all__ = ["ResumableDenseScoreV1", "score_patients_resumable_v1"]
