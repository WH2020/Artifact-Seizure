"""Prepare trusted mmap-sliceable TUSZ-train fallback waveforms for v3.

Each v2 cache bundle is treated only as a value to verify.  The original EDF
is reread through the authenticated train-only reader, the causal 50 Hz result
must agree bit-for-bit with the bundle, and only then is a canonical raw file
published.  A separate canonical manifest binds EDF, cache bundle, signal and
raw file fingerprints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import sys
import time
import uuid
from typing import Callable, Mapping, Sequence

import numpy as np


_BUNDLE_KEYS = {
    "signal",
    "lead_mask",
    "edf_sha256",
    "signal_sha256",
    "patient_id",
    "record_id",
    "record_code",
    "samples",
}


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _file_sha256(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def _scalar_text(value: np.ndarray, context: str) -> str:
    raw = np.asarray(value).item()
    if isinstance(raw, bytes):
        try:
            return raw.decode("ascii")
        except UnicodeDecodeError as error:
            raise ValueError(f"{context} is not ASCII") from error
    return str(raw)


def _record_contract(record: Mapping[str, object]) -> tuple[int, int, str, str, int]:
    try:
        code = int(record["record_code"])
        patient_code = int(record["patient_code"])
        patient = str(record["patient_id"])
        record_id = str(record["record_id"])
        windows = int(record["windows"])
        duration = float(record["duration_seconds"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("fallback v3 record contract is invalid") from error
    if (
        code < 0
        or patient_code < 0
        or not patient
        or not record_id
        or windows <= 0
        or duration != float(windows)
    ):
        raise ValueError("fallback v3 record contract is invalid")
    return code, patient_code, patient, record_id, windows * 50


def _validate_signal(
    signal: object, lead_mask: object, expected_samples: int, context: str
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(signal)
    mask = np.asarray(lead_mask)
    if values.dtype != np.dtype("float32") or values.shape != (8, expected_samples):
        raise ValueError(f"{context} signal shape or dtype is invalid")
    if (
        mask.shape != (8,)
        or not np.isin(mask, (0, 1)).all()
        or not bool(mask.any())
    ):
        raise ValueError(f"{context} lead mask is invalid")
    if not np.isfinite(values[mask.astype(bool)]).all():
        raise ValueError(f"{context} active signal contains nonfinite values")
    return np.ascontiguousarray(values, dtype="<f4"), np.asarray(mask, dtype=np.uint8)


def _load_cache_bundle(
    path: Path,
    *,
    code: int,
    patient: str,
    record_id: str,
    expected_samples: int,
) -> tuple[np.ndarray, np.ndarray, str, str, str]:
    if not path.is_file():
        raise ValueError("fallback v2 cache bundle is missing")
    state_before = (path.stat().st_size, path.stat().st_mtime_ns)
    bundle_sha = _file_sha256(path)
    try:
        with np.load(path, allow_pickle=False) as bundle:
            if set(bundle.files) != _BUNDLE_KEYS:
                raise ValueError("fallback v2 cache bundle schema is invalid")
            signal, mask = _validate_signal(
                bundle["signal"], bundle["lead_mask"], expected_samples, "cached"
            )
            observed_code = int(np.asarray(bundle["record_code"]).item())
            observed_samples = int(np.asarray(bundle["samples"]).item())
            observed_patient = str(np.asarray(bundle["patient_id"]).item())
            observed_record = str(np.asarray(bundle["record_id"]).item())
            edf_sha = _full_sha256(
                _scalar_text(bundle["edf_sha256"], "cached EDF fingerprint"),
                "cached EDF fingerprint",
            )
            signal_sha = _full_sha256(
                _scalar_text(bundle["signal_sha256"], "cached signal fingerprint"),
                "cached signal fingerprint",
            )
    except ValueError as error:
        if "fallback" in str(error) or "cached" in str(error):
            raise
        raise ValueError("fallback v2 cache bundle is corrupt") from error
    except (OSError, EOFError, KeyError) as error:
        raise ValueError("fallback v2 cache bundle is corrupt") from error
    state_after = (path.stat().st_size, path.stat().st_mtime_ns)
    if state_before != state_after or _file_sha256(path) != bundle_sha:
        raise RuntimeError("fallback v2 cache bundle changed during validation")
    if (
        observed_code != code
        or observed_samples != expected_samples
        or observed_patient != patient
        or observed_record != record_id
    ):
        raise ValueError("fallback v2 cache identity disagrees")
    observed_signal_sha = hashlib.sha256(signal.tobytes(order="C")).hexdigest()
    if observed_signal_sha != signal_sha:
        raise ValueError("fallback v2 cached signal fingerprint mismatch")
    return signal, mask, edf_sha, signal_sha, bundle_sha


def verify_and_publish_fallback_record_v3(
    record: Mapping[str, object],
    *,
    cache_path: str | Path,
    edf_path: str | Path,
    raw_path: str | Path,
    authenticated_reader: Callable[..., tuple[np.ndarray, Mapping[str, object]]],
) -> dict[str, object]:
    """Reread one EDF, compare with v2 cache, and atomically publish raw data."""

    if not callable(authenticated_reader):
        raise ValueError("authenticated EDF reader must be callable")
    code, patient_code, patient, record_id, expected_samples = _record_contract(record)
    cache = Path(cache_path).resolve()
    edf = Path(edf_path).resolve()
    raw = Path(raw_path).resolve()
    if not edf.is_file():
        raise ValueError("fallback source EDF is missing")
    if raw.exists():
        raise FileExistsError(f"refusing to overwrite trusted raw waveform: {raw}")
    cached, cached_mask, cached_edf_sha, cached_signal_sha, bundle_sha = _load_cache_bundle(
        cache,
        code=code,
        patient=patient,
        record_id=record_id,
        expected_samples=expected_samples,
    )
    edf_state_before = (
        edf.stat().st_size,
        edf.stat().st_mtime_ns,
        edf.stat().st_ctime_ns,
    )
    observed_edf_sha = _file_sha256(edf)
    if observed_edf_sha != cached_edf_sha:
        raise ValueError("original EDF fingerprint disagrees with cached bundle")
    reread_raw, metadata = authenticated_reader(edf)
    if not isinstance(metadata, Mapping):
        raise ValueError("authenticated EDF reader metadata is invalid")
    reread, reread_mask = _validate_signal(
        reread_raw, metadata.get("lead_mask"), expected_samples, "reread"
    )
    metadata_edf_sha = _full_sha256(
        metadata.get("edf_sha256", ""), "reread EDF fingerprint"
    )
    edf_state_after = (
        edf.stat().st_size,
        edf.stat().st_mtime_ns,
        edf.stat().st_ctime_ns,
    )
    if edf_state_after != edf_state_before or metadata_edf_sha != observed_edf_sha:
        raise RuntimeError("original EDF changed during authenticated reread")
    if not np.array_equal(reread_mask, cached_mask):
        raise ValueError("reread lead mask disagrees with cached bundle")
    if not np.array_equal(reread, cached):
        raise ValueError("resampled signal disagrees with cached bundle")
    reread_sha = hashlib.sha256(reread.tobytes(order="C")).hexdigest()
    if reread_sha != cached_signal_sha:
        raise ValueError("reread signal fingerprint disagrees with cached bundle")

    raw.parent.mkdir(parents=True, exist_ok=True)
    temporary = raw.with_name(raw.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as handle:
        reread.tofile(handle)
        handle.flush()
        os.fsync(handle.fileno())
    raw_sha = _file_sha256(temporary)
    raw_bytes = temporary.stat().st_size
    if raw_sha != reread_sha or raw_bytes != 8 * expected_samples * 4:
        raise RuntimeError("temporary trusted raw waveform verification failed")
    if raw.exists():
        raise RuntimeError("trusted raw waveform appeared during atomic publish")
    temporary.replace(raw)
    if _file_sha256(raw) != raw_sha or raw.stat().st_size != raw_bytes:
        raise RuntimeError("published trusted raw waveform verification failed")
    return {
        "record_code": code,
        "patient_code": patient_code,
        "patient_id": patient,
        "record_id": record_id,
        "samples": expected_samples,
        "lead_mask": reread_mask.astype(int).tolist(),
        "edf_sha256": observed_edf_sha,
        "signal_sha256": reread_sha,
        "cache_bundle_sha256": bundle_sha,
        "raw_path": raw.name,
        "raw_sha256": raw_sha,
        "raw_bytes": raw_bytes,
    }


def publish_fallback_manifest_v3(
    manifest_path: str | Path,
    records: Sequence[Mapping[str, object]],
    *,
    scope: str,
    promotable: bool,
    source_snapshot: Mapping[str, object],
) -> str:
    """Atomically publish the ordered train-only trusted manifest."""

    path = Path(manifest_path).resolve()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite fallback manifest: {path}")
    normalized = [dict(row) for row in records]
    if not normalized or [int(row["record_code"]) for row in normalized] != sorted(
        int(row["record_code"]) for row in normalized
    ):
        raise ValueError("fallback manifest records must be nonempty and ordered")
    if not isinstance(scope, str) or not scope or not isinstance(promotable, bool):
        raise ValueError("fallback manifest scope is invalid")
    if not isinstance(source_snapshot, Mapping) or not source_snapshot:
        raise ValueError("fallback manifest source snapshot is invalid")
    payload = {
        "schema_version": "convnext1d_streaming_fallback_manifest_v3",
        "source_split": "train",
        "scope": scope,
        "promotable": promotable,
        "sample_rate_hz": 50,
        "channels": 8,
        "source_snapshot": dict(source_snapshot),
        "records": normalized,
    }
    raw = _canonical_json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return _file_sha256(path)


__all__ = [
    "build_trusted_fallback_store_v3",
    "publish_fallback_manifest_v3",
    "verify_and_publish_fallback_record_v3",
]


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_streaming_fallback_v3_seed42"
)
DEFAULT_CACHE = (
    REPO_ROOT
    / "output"
    / "convnext1d_end_to_end"
    / "train_edf_fallback_cache_v2_seed42"
)


def _load_official_build_inputs():
    """Load only authenticated train metadata needed by the fallback build."""

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import run_tusz_convnext1d_end_to_end_single_fold as v1_runner
    from optimized_pipeline.convnext1d_end_to_end import load_train_timeline_store

    store = load_train_timeline_store(
        v1_runner.DEFAULT_TIMELINE_STORE,
        expected_schema_sha256=v1_runner.TIMELINE_SCHEMA_SHA256,
    )
    try:
        audit_rows, edf_root, _events = v1_runner._load_bound_train_sources(
            store,
            v1_runner.DEFAULT_TRAIN_AUDIT,
            v1_runner.DEFAULT_TRAIN_DURATIONS,
            v1_runner.DEFAULT_TRAIN_EVENTS,
        )
        packed_manifest = v1_runner._load_json(
            v1_runner.DEFAULT_PACKED_MANIFEST,
            v1_runner.PACKED_MANIFEST_SHA256,
            "packed train waveform manifest",
        )
        source_descriptor = packed_manifest.get("source_index")
        if not isinstance(source_descriptor, dict):
            raise ValueError("packed source index descriptor is missing")
        source_index_path = (
            v1_runner.DEFAULT_PACKED_MANIFEST.parent
            / str(source_descriptor.get("path", ""))
        )
        source_rows = v1_runner._load_json(
            source_index_path,
            str(source_descriptor.get("sha256", "")),
            "packed train waveform source index",
        )
        if (
            not isinstance(source_rows, list)
            or len(source_rows) != int(source_descriptor.get("records", -1))
        ):
            raise ValueError("packed source index is incomplete")
        base_codes = {int(row["record_code"]) for row in source_rows}
        if len(base_codes) != len(source_rows):
            raise ValueError("packed source index record codes are duplicated")
        fallback_records = [
            dict(record)
            for record in store.records
            if int(record["record_code"]) not in base_codes
        ]
        if (
            len(store.records) != 5_057
            or len(base_codes) != 4_282
            or len(fallback_records) != 775
        ):
            raise ValueError("official packed/fallback record universe changed")
        return (
            fallback_records,
            dict(audit_rows),
            Path(edf_root),
            {
                "timeline_schema_sha256": v1_runner.TIMELINE_SCHEMA_SHA256,
                "packed_manifest_sha256": v1_runner.PACKED_MANIFEST_SHA256,
                "packed_source_index_sha256": str(source_descriptor["sha256"]),
                "train_audit_sha256": v1_runner.FROZEN_SOURCE_SHA256["train_audit"],
                "train_durations_sha256": v1_runner.FROZEN_TRAIN_DURATIONS_SHA256,
                "train_events_sha256": v1_runner.FROZEN_TRAIN_EVENTS_SHA256,
                "complete_timeline_records": len(store.records),
                "packed_records": len(base_codes),
                "fallback_records": len(fallback_records),
                "edf_root": str(Path(edf_root)),
            },
            v1_runner,
        )
    finally:
        store.close()


def build_trusted_fallback_store_v3(
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    cache_dir: str | Path = DEFAULT_CACHE,
    limit_records: int | None = None,
) -> dict[str, object]:
    """Build either the complete 775-record store or a prefix smoke artifact."""

    output = Path(output_dir).resolve()
    cache_root = Path(cache_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite fallback store: {output}")
    if limit_records is not None and (
        isinstance(limit_records, bool)
        or not isinstance(limit_records, int)
        or limit_records <= 0
    ):
        raise ValueError("limit_records must be a positive integer")
    fallback_records, audit_rows, edf_root, snapshot, v1_runner = (
        _load_official_build_inputs()
    )
    if limit_records is not None:
        if limit_records > len(fallback_records):
            raise ValueError("limit_records exceeds official fallback universe")
        selected = fallback_records[:limit_records]
        scope = "official_train_fallback_prefix_smoke"
        promotable = False
    else:
        selected = fallback_records
        scope = "complete_official_train_fallback"
        promotable = True
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    code_paths = {
        "preparer_v3": Path(__file__).resolve(),
        "official_edf_reader": SCRIPT_DIR / "prepare_tusz_convnext1d_nested_store.py",
        "timeline_and_source_binding": (
            SCRIPT_DIR / "run_tusz_convnext1d_end_to_end_single_fold.py"
        ),
        "trusted_source_v3": (
            SCRIPT_DIR
            / "optimized_pipeline"
            / "convnext1d_end_to_end_signal_source_v3.py"
        ),
        "cache_contract_v2": (
            SCRIPT_DIR
            / "optimized_pipeline"
            / "convnext1d_end_to_end_signal_cache_v2.py"
        ),
    }
    code_sha_at_start = {name: _file_sha256(path) for name, path in code_paths.items()}
    entries: list[dict[str, object]] = []
    try:
        for ordinal, record in enumerate(selected, start=1):
            code = int(record["record_code"])
            identity = (str(record["patient_id"]), str(record["record_id"]))
            audit_row = audit_rows[identity]
            relative = PurePosixPath(str(audit_row["edf_relative_path"]))
            edf_path = edf_root.joinpath(*relative.parts)
            cache_path = cache_root / "records" / f"record-{code:05d}.npz"
            raw_path = staging / "records" / f"record-{code:05d}.f32"

            def reader(path: Path, *, _row=audit_row):
                return v1_runner._read_ceribell8_edf_50hz_with_transient_retry(
                    path,
                    train_audit=v1_runner.DEFAULT_TRAIN_AUDIT,
                    expected_audit_sha256=v1_runner.FROZEN_SOURCE_SHA256["train_audit"],
                    allow_missing_leads=True,
                    max_source_samples=2_000_000,
                    _authenticated_audit_row=_row,
                    _authenticated_edf_root=edf_root,
                    _single_pass_integrity=True,
                    _attempts=3,
                    _delay_seconds=1.0,
                )

            entry = verify_and_publish_fallback_record_v3(
                record,
                cache_path=cache_path,
                edf_path=edf_path,
                raw_path=raw_path,
                authenticated_reader=reader,
            )
            entry["raw_path"] = str(raw_path.relative_to(staging)).replace("\\", "/")
            entries.append(entry)
            if ordinal == 1 or ordinal % 10 == 0 or ordinal == len(selected):
                print(
                    _canonical_json_bytes(
                        {
                            "phase": "trusted_fallback_record_completed",
                            "completed": ordinal,
                            "total": len(selected),
                            "record_code": code,
                            "elapsed_seconds": time.perf_counter() - started,
                        }
                    ).decode("utf-8"),
                    flush=True,
                )
        source_snapshot = {
            **snapshot,
            "selected_records": len(selected),
            "build_scope": scope,
            "code_sha256_at_start": code_sha_at_start,
        }
        manifest_path = staging / "trusted_manifest.json"
        manifest_sha = publish_fallback_manifest_v3(
            manifest_path,
            entries,
            scope=scope,
            promotable=promotable,
            source_snapshot=source_snapshot,
        )
        code_sha_at_end = {name: _file_sha256(path) for name, path in code_paths.items()}
        if code_sha_at_end != code_sha_at_start:
            raise RuntimeError("fallback v3 implementation changed during build")
        output_state = {
            "schema_version": "convnext1d_streaming_fallback_build_v3",
            "scope": scope,
            "promotable": promotable,
            "records": len(entries),
            "raw_bytes": int(sum(int(row["raw_bytes"]) for row in entries)),
            "manifest_sha256": manifest_sha,
            "elapsed_seconds": time.perf_counter() - started,
            "code_sha256_at_start": code_sha_at_start,
            "code_sha256_at_end": code_sha_at_end,
        }
        state_path = staging / "build_evidence.json"
        state_path.write_bytes(_canonical_json_bytes(output_state))
        if output.exists():
            raise RuntimeError("fallback output appeared during atomic publish")
        staging.replace(output)
        print(
            _canonical_json_bytes(
                {"phase": "trusted_fallback_published", **output_state}
            ).decode("utf-8"),
            flush=True,
        )
        return output_state
    except BaseException as error:
        failure = {
            "schema_version": "convnext1d_streaming_fallback_failure_v3",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "elapsed_seconds": time.perf_counter() - started,
            "completed_records": len(entries),
            "code_sha256_at_start": code_sha_at_start,
            "code_sha256_at_failure": {
                name: _file_sha256(path) for name, path in code_paths.items()
            },
        }
        (staging / "FAILED.json").write_bytes(_canonical_json_bytes(failure))
        raise


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--limit-records", type=int)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    build_trusted_fallback_store_v3(
        args.output_dir,
        cache_dir=args.cache_dir,
        limit_records=args.limit_records,
    )


if __name__ == "__main__":
    main()
