"""Immutable packed-source compatibility loader for montage-wave diagnostics.

The packed signal manifest binds the exact builder source hashes used when its
4,282 records were created.  Later source edits must not silently make that
immutable data unreadable, so this loader passes those manifest-bound hashes to
the existing packed verifier explicitly.  It does not weaken shard, index,
offset, finite-value, identity, or fallback-union validation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from .convnext1d_confirmation import load_packed_signal_source
from .convnext1d_end_to_end_signal_source_v3 import (
    StreamingHybridSignalSourceV3,
    TrustedFallbackRawSourceV3,
)


FROZEN_PACKED_BUILDER_CODE_SHA256_V1 = {
    "core": "cf3d0b38f0dd6da279f41eaeec20c9c48b4aa1568b9c3f106e0252b622e04b71",
    "nested_loader": "ca1941b443da7cf7ebaa15b0bc862b7fc0f8c150cbd9daac1d8e7f0be943bd5b",
    "preparer": "f24f0e87521013d117c444171d31a865dc6d1f2d17cf952f586c97e1ccb42856",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def _safe_relative(root: Path, relative: object) -> Path:
    value = Path(str(relative))
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("packed source index path is unsafe")
    path = (root / value).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("packed source index escapes its root") from error
    if not path.is_file():
        raise ValueError("packed source index is missing")
    return path


def load_montage_wave_signal_source_v1(
    store: object,
    *,
    packed_manifest_path: str | Path,
    expected_packed_manifest_sha256: str,
    fallback_manifest_path: str | Path,
    expected_fallback_manifest_sha256: str,
    expected_patient_codes: Mapping[str, int],
) -> tuple[StreamingHybridSignalSourceV3, dict[str, object]]:
    """Bind the authenticated 4,282 packed + 775 fallback train records."""

    packed_path = Path(packed_manifest_path).resolve()
    packed_expected = _full_sha256(
        expected_packed_manifest_sha256, "packed manifest fingerprint"
    )
    if not packed_path.is_file() or _sha256(packed_path) != packed_expected:
        raise ValueError("packed manifest fingerprint mismatch")
    try:
        packed_payload = json.loads(packed_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("packed manifest JSON is invalid") from error
    snapshot = packed_payload.get("source_snapshot")
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("code_sha256") != FROZEN_PACKED_BUILDER_CODE_SHA256_V1
    ):
        raise ValueError("packed builder snapshot does not match the frozen compatibility set")
    descriptor = packed_payload.get("source_index")
    if not isinstance(descriptor, dict):
        raise ValueError("packed source index descriptor is missing")
    source_index_path = _safe_relative(packed_path.parent, descriptor.get("path", ""))
    source_index_sha = _full_sha256(
        descriptor.get("sha256", ""), "packed source index fingerprint"
    )
    if _sha256(source_index_path) != source_index_sha:
        raise ValueError("packed source index fingerprint mismatch")
    try:
        source_rows = json.loads(source_index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("packed source index JSON is invalid") from error
    if (
        not isinstance(source_rows, list)
        or len(source_rows) != int(descriptor.get("records", -1))
    ):
        raise ValueError("packed source index is incomplete")
    base_codes = {int(row["record_code"]) for row in source_rows}
    base_edf_sha = {
        int(row["record_code"]): _full_sha256(
            row["edf_sha256"], "packed EDF fingerprint"
        )
        for row in source_rows
    }
    if len(base_codes) != len(source_rows) or set(base_edf_sha) != base_codes:
        raise ValueError("packed source record codes are duplicated")

    fallback_path = Path(fallback_manifest_path).resolve()
    fallback_expected = _full_sha256(
        expected_fallback_manifest_sha256, "fallback manifest fingerprint"
    )
    if not fallback_path.is_file() or _sha256(fallback_path) != fallback_expected:
        raise ValueError("fallback manifest fingerprint mismatch")
    try:
        fallback_payload = json.loads(fallback_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("fallback manifest JSON is invalid") from error
    fallback_rows = fallback_payload.get("records")
    if not isinstance(fallback_rows, list):
        raise ValueError("fallback manifest record list is invalid")
    fallback_codes = {int(row["record_code"]) for row in fallback_rows}
    if len(fallback_codes) != len(fallback_rows):
        raise ValueError("fallback manifest record codes are duplicated")
    records = tuple(store.records)
    all_codes = set(range(len(records)))
    if (
        base_codes & fallback_codes
        or base_codes | fallback_codes != all_codes
        or len(base_codes) != 4_282
        or len(fallback_codes) != 775
        or len(records) != 5_057
    ):
        raise ValueError("packed/fallback union does not cover the official timeline")
    by_code = {int(record["record_code"]): record for record in records}
    for row in fallback_rows:
        code = int(row["record_code"])
        expected = by_code[code]
        if (
            int(row["patient_code"]) != int(expected["patient_code"])
            or str(row["patient_id"]) != str(expected["patient_id"])
            or str(row["record_id"]) != str(expected["record_id"])
            or int(row["samples"]) != int(expected["windows"]) * 50
        ):
            raise ValueError("fallback manifest identity disagrees with timeline")
    identities = [
        (str(record["patient_id"]), str(record["record_id"])) for record in records
    ]
    durations = {
        str(record["record_id"]): float(record["duration_seconds"])
        for record in records
    }
    base_source = load_packed_signal_source(
        packed_path,
        expected_manifest_sha256=packed_expected,
        record_identities=identities,
        record_durations_seconds=durations,
        expected_record_indices=base_codes,
        expected_patient_codes=expected_patient_codes,
        max_open_mmaps=1,
        scope_mode="complete_official",
        expected_builder_code_sha256=FROZEN_PACKED_BUILDER_CODE_SHA256_V1,
    )
    try:
        fallback_source = TrustedFallbackRawSourceV3(
            fallback_path,
            expected_manifest_sha256=fallback_expected,
            expected_record_codes=fallback_codes,
            expected_scope="complete_official_train_fallback",
            expected_promotable=True,
        )
        hybrid = StreamingHybridSignalSourceV3(
            base_source,
            base_record_codes=base_codes,
            base_edf_sha256=base_edf_sha,
            fallback_source=fallback_source,
        )
    except BaseException:
        base_source.close()
        raise
    return hybrid, {
        "schema_version": "convnext1d_montage_wave_train_signal_source_v1",
        "source_split": "train",
        "complete_timeline_records": len(records),
        "packed_records": len(base_codes),
        "trusted_fallback_records": len(fallback_codes),
        "packed_manifest_sha256": packed_expected,
        "packed_source_index_sha256": source_index_sha,
        "trusted_fallback_manifest_sha256": fallback_expected,
        "packed_builder_code_sha256": dict(FROZEN_PACKED_BUILDER_CODE_SHA256_V1),
        "builder_hash_compatibility_override": True,
        "shard_index_offset_finite_identity_checks_retained": True,
        "whole_record_reads_allowed": False,
        "candidate_gate_used": False,
        "xgboost_record_filter_used": False,
    }


__all__ = [
    "FROZEN_PACKED_BUILDER_CODE_SHA256_V1",
    "load_montage_wave_signal_source_v1",
]
