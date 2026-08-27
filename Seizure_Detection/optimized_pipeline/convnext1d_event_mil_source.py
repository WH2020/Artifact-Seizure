"""Historical-code-bound waveform source for the event-MIL experiment.

The packed artifact predates later reader edits.  Its authenticated manifest
contains the exact builder hashes, so this loader supplies those hashes through
the packed reader's explicit provenance-override parameter instead of requiring
the current source files to equal the historical builder byte-for-byte.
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{context} must be a complete SHA-256")
    return digest


def _relative_file(root: Path, value: object) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("event-MIL source index path is unsafe")
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("event-MIL source index escapes its root") from error
    if not path.is_file():
        raise ValueError("event-MIL source index is missing")
    return path


def load_event_mil_historical_hybrid_source(
    store: object,
    *,
    packed_manifest_path: str | Path,
    expected_packed_manifest_sha256: str,
    fallback_manifest_path: str | Path,
    expected_fallback_manifest_sha256: str,
    expected_patient_codes: Mapping[str, int],
) -> tuple[StreamingHybridSignalSourceV3, dict[str, object]]:
    packed_path = Path(packed_manifest_path).resolve()
    packed_sha = _full_sha256(
        expected_packed_manifest_sha256, "event-MIL packed manifest fingerprint"
    )
    if not packed_path.is_file() or _sha256(packed_path) != packed_sha:
        raise ValueError("event-MIL packed manifest fingerprint mismatch")
    packed = json.loads(packed_path.read_text(encoding="utf-8"))
    descriptor = packed.get("source_index")
    snapshot = packed.get("source_snapshot")
    if not isinstance(descriptor, dict) or not isinstance(snapshot, dict):
        raise ValueError("event-MIL packed source descriptors are missing")
    historical_code = snapshot.get("code_sha256")
    if not isinstance(historical_code, dict) or set(historical_code) != {
        "preparer",
        "core",
        "nested_loader",
    }:
        raise ValueError("event-MIL historical builder provenance is invalid")
    historical_code = {
        name: _full_sha256(value, f"event-MIL historical {name} hash")
        for name, value in historical_code.items()
    }
    source_index_path = _relative_file(packed_path.parent, descriptor.get("path"))
    source_index_sha = _full_sha256(
        descriptor.get("sha256"), "event-MIL packed source index fingerprint"
    )
    if _sha256(source_index_path) != source_index_sha:
        raise ValueError("event-MIL packed source index fingerprint mismatch")
    source_rows = json.loads(source_index_path.read_text(encoding="utf-8"))
    if (
        not isinstance(source_rows, list)
        or len(source_rows) != int(descriptor.get("records", -1))
        or len(source_rows) != 4_282
    ):
        raise ValueError("event-MIL packed source index is incomplete")
    base_codes = {int(row["record_code"]) for row in source_rows}
    base_edf_sha = {
        int(row["record_code"]): _full_sha256(
            row["edf_sha256"], "event-MIL packed EDF fingerprint"
        )
        for row in source_rows
    }
    if len(base_codes) != len(source_rows) or set(base_edf_sha) != base_codes:
        raise ValueError("event-MIL packed record codes are duplicated")

    fallback_path = Path(fallback_manifest_path).resolve()
    fallback_sha = _full_sha256(
        expected_fallback_manifest_sha256,
        "event-MIL fallback manifest fingerprint",
    )
    if not fallback_path.is_file() or _sha256(fallback_path) != fallback_sha:
        raise ValueError("event-MIL fallback manifest fingerprint mismatch")
    fallback = json.loads(fallback_path.read_text(encoding="utf-8"))
    fallback_rows = fallback.get("records")
    if not isinstance(fallback_rows, list) or len(fallback_rows) != 775:
        raise ValueError("event-MIL fallback source is incomplete")
    fallback_codes = {int(row["record_code"]) for row in fallback_rows}
    records = tuple(store.records)
    all_codes = set(range(len(records)))
    if (
        len(fallback_codes) != len(fallback_rows)
        or base_codes & fallback_codes
        or base_codes | fallback_codes != all_codes
        or len(records) != 5_057
    ):
        raise ValueError("event-MIL packed/fallback union is not the full timeline")
    records_by_code = {int(record["record_code"]): record for record in records}
    for row in fallback_rows:
        record = records_by_code[int(row["record_code"])]
        if (
            int(row["patient_code"]) != int(record["patient_code"])
            or str(row["patient_id"]) != str(record["patient_id"])
            or str(row["record_id"]) != str(record["record_id"])
            or int(row["samples"]) != int(record["windows"]) * 50
        ):
            raise ValueError("event-MIL fallback identity disagrees with timeline")

    identities = [
        (str(record["patient_id"]), str(record["record_id"])) for record in records
    ]
    durations = {
        str(record["record_id"]): float(record["duration_seconds"])
        for record in records
    }
    base_source = load_packed_signal_source(
        packed_path,
        expected_manifest_sha256=packed_sha,
        record_identities=identities,
        record_durations_seconds=durations,
        expected_record_indices=base_codes,
        expected_patient_codes=expected_patient_codes,
        max_open_mmaps=1,
        scope_mode="complete_official",
        expected_builder_code_sha256=historical_code,
    )
    try:
        fallback_source = TrustedFallbackRawSourceV3(
            fallback_path,
            expected_manifest_sha256=fallback_sha,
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
        "schema_version": "convnext1d_event_mil_historical_hybrid_source_v1",
        "source_split": "train",
        "complete_timeline_records": len(records),
        "packed_records": len(base_codes),
        "fallback_records": len(fallback_codes),
        "packed_manifest_sha256": packed_sha,
        "packed_source_index_sha256": source_index_sha,
        "fallback_manifest_sha256": fallback_sha,
        "historical_builder_code_sha256": historical_code,
        "historical_builder_override_used": True,
        "data_fingerprint_validation_relaxed": False,
        "candidate_gate_used": False,
        "xgboost_scores_accessed": False,
    }


__all__ = ["load_event_mil_historical_hybrid_source"]
