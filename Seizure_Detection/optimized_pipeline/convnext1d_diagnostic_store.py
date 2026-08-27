"""Authenticated reference-only store for non-promotable ConvNeXt1D diagnostics.

The builder consumes the real columnar train schema, all held and nested-OOF
candidate axes, and the official packed-signal backend.  It never reads
``features.f32`` and it refuses held-only packed signal bundles before creating
any staging directory.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable, Mapping
import uuid

import numpy as np


DIAGNOSTIC_SCOPE = "non_promotable_constraint_diagnostic_v1"
PACKED_SCOPE = "non_promotable_diagnostic_packed_signals_v1"
PACKED_FORMAT = "packed_signal_shards_v1"
STORE_FORMAT = "tusz_convnext1d_diagnostic_store_v1"
RESULT_FORMAT = "unified_confirmation_result_v1"
MANIFEST_NAME = "diagnostic_store_manifest_v1.json"
FROZEN_CANDIDATE_MANIFEST_SHA256 = (
    "dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702"
)


class DiagnosticStoreError(RuntimeError):
    """A source or output violates the diagnostic contract."""


class DiagnosticStoreGapError(DiagnosticStoreError):
    """The authenticated packed union cannot serve the nested candidate axes."""

    def __init__(self, evidence: Mapping[str, object]):
        self.gap_evidence = dict(evidence)
        super().__init__(
            "packed signal union is incomplete for held+nested-OOF candidates: "
            + json.dumps(self.gap_evidence, sort_keys=True, separators=(",", ":"))
        )


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    with path.open("wb") as handle:
        handle.write(_canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def _read_json(path: Path) -> Any:
    try:
        with path.open("rb") as handle:
            return json.load(handle)
    except (OSError, ValueError, TypeError) as exc:
        raise DiagnosticStoreError(f"invalid JSON {path}: {exc}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise DiagnosticStoreError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _state(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
    except OSError as exc:
        raise DiagnosticStoreError(f"cannot stat {path}: {exc}") from exc
    if not path.is_file():
        raise DiagnosticStoreError(f"not a regular file: {path}")
    return int(stat.st_size), int(stat.st_mtime_ns)


def _digest(value: object) -> str:
    if isinstance(value, str):
        result = value
    elif isinstance(value, Mapping):
        result = value.get("sha256")
    else:
        result = None
    if not isinstance(result, str) or len(result) != 64:
        raise DiagnosticStoreError("SHA-256 must be a 64-character string")
    try:
        int(result, 16)
    except ValueError as exc:
        raise DiagnosticStoreError("SHA-256 must be hexadecimal") from exc
    return result.lower()


def _safe(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise DiagnosticStoreError(f"invalid relative artifact path: {relative!r}")
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise DiagnosticStoreError(f"artifact escapes source root: {relative!r}")
    path = root.joinpath(*rel.parts)
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise DiagnosticStoreError(f"artifact escapes source root: {relative!r}") from exc
    return path


def _snapshot_file(path: Path) -> dict[str, object]:
    size, mtime_ns = _state(path)
    return {
        "path": str(path.resolve()),
        "bytes": size,
        "mtime_ns": mtime_ns,
        "sha256": _sha256(path),
    }


def _snapshot_hashed(
    prefix: str, root: Path, hashes: Mapping[str, object], *, exclude: set[str] | None = None
) -> dict[str, dict[str, object]]:
    result = {}
    excluded = exclude or set()
    for relative, expected_value in hashes.items():
        if relative in excluded:
            continue
        path = _safe(root, relative)
        expected = _digest(expected_value)
        entry = _snapshot_file(path)
        if entry["sha256"] != expected:
            raise DiagnosticStoreError(f"source artifact hash mismatch: {prefix}:{relative}")
        result[f"{prefix}:{relative}"] = entry
    return result


def _revalidate(snapshot: Mapping[str, Mapping[str, object]]) -> None:
    for key, entry in snapshot.items():
        path = Path(str(entry["path"]))
        if _state(path) != (int(entry["bytes"]), int(entry["mtime_ns"])):
            raise DiagnosticStoreError(f"source drift detected for {key}")
        if _sha256(path) != entry["sha256"]:
            raise DiagnosticStoreError(f"source drift detected for {key}")


def _map_flat(path: Path, dtype: str, count: int) -> np.memmap:
    expected = np.dtype(dtype).itemsize * count
    if _state(path)[0] != expected:
        raise DiagnosticStoreError(f"flat array byte count mismatch: {path.name}")
    return np.memmap(path, mode="r", dtype=np.dtype(dtype), shape=(count,))


def _close_array(value: object) -> None:
    mmap = getattr(value, "_mmap", None)
    if mmap is not None:
        mmap.close()


def _validate_25_stages(candidate: Mapping[str, object]) -> list[str]:
    source = candidate.get("source_snapshot")
    if not isinstance(source, Mapping):
        raise DiagnosticStoreError("candidate source_snapshot is missing")
    nested = source.get("nested_verification")
    if not isinstance(nested, Mapping) or (
        nested.get("stages") != 25
        or nested.get("passed") is not True
        or nested.get("promotable") is not True
        or nested.get("scope") != "formal_frozen_nested_stages_v1"
    ):
        raise DiagnosticStoreError("candidate 25-stage provenance is not verified")
    _digest(nested.get("nested_stage_manifest_sha256"))
    files = source.get("files")
    folds = candidate.get("outer_folds")
    if not isinstance(files, Mapping) or not isinstance(folds, list) or len(folds) != 5:
        raise DiagnosticStoreError("candidate 25-stage source map is incomplete")
    tokens = []
    for outer, entry in enumerate(folds):
        if not isinstance(entry, Mapping) or entry.get("outer_fold") != outer:
            raise DiagnosticStoreError("candidate outer folds must be ordered 0..4")
        inner = entry.get("inner_audit_tokens")
        if not isinstance(inner, Mapping) or set(inner) != {"0", "1", "2", "3"}:
            raise DiagnosticStoreError("each outer must bind four inner audit hashes")
        for fold in range(4):
            token = _digest(inner[str(fold)])
            key = f"nested_artifact:outer{outer}_inner{fold}/training_audit.json"
            if key not in files or _digest(files[key]) != token:
                raise DiagnosticStoreError("inner audit provenance hash mismatch")
            tokens.append(token)
        token = _digest(entry.get("outer_final_audit_token"))
        key = f"nested_artifact:outer{outer}_outer_final/training_audit.json"
        if key not in files or _digest(files[key]) != token:
            raise DiagnosticStoreError("outer-final audit provenance hash mismatch")
        tokens.append(token)
    if len(tokens) != 25:
        raise DiagnosticStoreError("exactly 25 stage audit hashes are required")
    return tokens


def _read_records(path: Path, expected_records: int, rows: int) -> list[dict[str, object]]:
    records = []
    cursor = 0
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise DiagnosticStoreError("columnar record entry must be an object")
                code = len(records)
                if value.get("record_code") != code:
                    raise DiagnosticStoreError("columnar record codes must be contiguous")
                if value.get("row_start") != cursor:
                    raise DiagnosticStoreError("columnar record row ranges must be contiguous")
                stop = value.get("row_stop")
                duration = value.get("duration_seconds")
                outer = value.get("outer_fold")
                if (
                    not isinstance(stop, int)
                    or stop <= cursor
                    or not isinstance(duration, (int, float))
                    or not np.isfinite(duration)
                    or duration <= 0
                    or not isinstance(outer, int)
                    or isinstance(outer, bool)
                    or not 0 <= outer < 5
                ):
                    raise DiagnosticStoreError("invalid columnar record metadata")
                if value.get("windows") != stop - cursor:
                    raise DiagnosticStoreError("columnar record window count mismatch")
                cursor = stop
                records.append(value)
    except (OSError, ValueError) as exc:
        if isinstance(exc, DiagnosticStoreError):
            raise
        raise DiagnosticStoreError(f"cannot parse columnar records: {exc}") from exc
    if len(records) != expected_records or cursor != rows:
        raise DiagnosticStoreError("columnar record universe does not cover all rows")
    return records


def _official_packed_loader(
    manifest_path: Path,
    expected_sha256: str,
    records: list[dict[str, object]],
    candidate_record_indices: set[int],
) -> object:
    """Late-bind the official loader; synthetic tests inject an authenticated double."""

    module = importlib.import_module(
        "Seizure_Detection.optimized_pipeline.convnext1d_nested_store"
    )
    function = getattr(module, "load_packed_signal_backend", None)
    if function is None:
        function = getattr(module, "load_packed_signal_source", None)
    if function is None:
        raise DiagnosticStoreError("official packed signal loader is unavailable")
    return function(
        manifest_path,
        expected_manifest_sha256=expected_sha256,
        records=records,
        candidate_record_indices=candidate_record_indices,
        max_open_mmaps=1,
        scope_mode="complete_official",
    )


def _close_backend(backend: object) -> None:
    close = getattr(backend, "close", None)
    if callable(close):
        close()


def _read_packed_index(
    packed_dir: Path,
    manifest: Mapping[str, object],
    records: list[dict[str, object]],
) -> tuple[set[int], dict[int, list[int]], list[np.ndarray]]:
    descriptors = manifest.get("index_columns")
    if not isinstance(descriptors, Mapping) or set(descriptors) != {
        "patient_code", "record_code", "shard_id", "byte_offset", "samples", "lead_mask"
    }:
        raise DiagnosticStoreError("packed index_columns are not the exact six-column schema")
    arrays: dict[str, np.ndarray] = {}
    opened: list[np.ndarray] = []
    expected_dtypes = {
        "patient_code": "<u2",
        "record_code": "<u2",
        "shard_id": "<u2",
        "byte_offset": "<u8",
        "samples": "<u4",
        "lead_mask": "|u1",
    }
    try:
        for name, descriptor in descriptors.items():
            if not isinstance(descriptor, Mapping):
                raise DiagnosticStoreError(f"packed index descriptor is invalid: {name}")
            relative = descriptor.get("path")
            if not isinstance(relative, str):
                raise DiagnosticStoreError(f"packed index path is invalid: {name}")
            path = _safe(packed_dir, relative)
            if _sha256(path) != _digest(descriptor.get("sha256")):
                raise DiagnosticStoreError(f"packed index hash mismatch: {name}")
            if descriptor.get("size_bytes") != _state(path)[0]:
                raise DiagnosticStoreError(f"packed index size mismatch: {name}")
            try:
                value = np.load(path, mmap_mode="r", allow_pickle=False)
            except (OSError, ValueError) as exc:
                raise DiagnosticStoreError(f"cannot mmap packed index {name}: {exc}") from exc
            opened.append(value)
            if value.dtype.str != descriptor.get("dtype") or list(value.shape) != descriptor.get("shape"):
                raise DiagnosticStoreError(f"packed index dtype/shape mismatch: {name}")
            if value.dtype.str != expected_dtypes[name]:
                raise DiagnosticStoreError(f"packed index has wrong canonical dtype: {name}")
            arrays[name] = value
        codes = arrays["record_code"]
        patients = arrays["patient_code"]
        lead_mask = arrays["lead_mask"]
        for name in ("shard_id", "byte_offset", "samples"):
            value = arrays[name]
            if value.ndim != 1 or value.shape[0] != codes.shape[0]:
                raise DiagnosticStoreError(f"packed {name} axis length mismatch")
        if codes.ndim != 1 or patients.ndim != 1 or patients.shape != codes.shape:
            raise DiagnosticStoreError("packed record/patient code axes are invalid")
        if lead_mask.shape != (codes.shape[0], 8):
            raise DiagnosticStoreError("packed lead_mask must have shape (records,8)")
        if manifest.get("record_count") != int(codes.shape[0]):
            raise DiagnosticStoreError("packed record_count does not match the index")
        if np.any((lead_mask != 0) & (lead_mask != 1)) or np.any(np.sum(lead_mask, axis=1) == 0):
            raise DiagnosticStoreError("packed lead_mask must be binary with a valid lead")
        numeric_codes = np.asarray(codes, dtype=np.int64)
        if numeric_codes.size and np.any(np.diff(numeric_codes) <= 0):
            raise DiagnosticStoreError("packed record_code axis must be unique and ordered")
        if np.any(numeric_codes < 0) or np.any(numeric_codes >= len(records)):
            raise DiagnosticStoreError("packed record_code is outside the columnar universe")
        masks = {}
        for index, code_value in enumerate(numeric_codes):
            code = int(code_value)
            if int(patients[index]) != int(records[code]["patient_code"]):
                raise DiagnosticStoreError("packed patient/record identity mismatch")
            masks[code] = np.asarray(lead_mask[index], dtype=np.uint8).astype(int).tolist()
        return set(numeric_codes.astype(int).tolist()), masks, opened
    except BaseException:
        for value in reversed(opened):
            _close_array(value)
        raise


def _candidate_end_samples(
    rows: np.ndarray,
    starts: np.ndarray,
    record_codes: np.ndarray,
    duration_samples: np.ndarray,
) -> np.ndarray:
    starts_value = np.asarray(starts[rows], dtype=np.float64)
    end_float = (starts_value + 1.0) * 50.0
    end = np.rint(end_float).astype("<i8")
    if (
        np.any(~np.isfinite(starts_value))
        or np.any(starts_value < 0)
        or np.any(np.abs(end_float - end) > 1e-6)
    ):
        raise DiagnosticStoreError("candidate time is not an exact 50 Hz sample")
    codes = np.asarray(record_codes[rows], dtype=np.int64)
    if np.any(end <= 0) or np.any(end > duration_samples[codes]):
        raise DiagnosticStoreError("candidate end_sample is not strictly record-bounded")
    return end


def _default_rss() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception as exc:
        raise DiagnosticStoreError(f"RSS measurement is unavailable: {exc}") from exc


class _PeakRssSampler:
    def __init__(self, probe: Callable[[], int] | None, interval_seconds: float = 0.01):
        self._probe = probe or _default_rss
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._error: Exception | None = None
        baseline = self._read()
        if baseline is None:
            raise DiagnosticStoreError("RSS probe produced no baseline sample")
        self.baseline = baseline
        self.peak = self.baseline
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _read(self) -> int | None:
        try:
            return int(self._probe())
        except StopIteration:
            return None
        except Exception as exc:
            self._error = exc
            return None

    def sample(self) -> int:
        if self._error is not None:
            raise DiagnosticStoreError(f"RSS probe failed: {self._error}") from self._error
        value = self._read()
        if self._error is not None:
            raise DiagnosticStoreError(f"RSS probe failed: {self._error}") from self._error
        if value is None:
            return self.peak
        with self._lock:
            self.peak = max(self.peak, value)
        return value

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.sample()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        if self._stop.is_set():
            if self._thread.is_alive():
                raise DiagnosticStoreError("RSS sampler thread did not stop")
            if self._error is not None:
                raise DiagnosticStoreError(f"RSS probe failed: {self._error}") from self._error
            return
        self.sample()
        self._stop.set()
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            raise DiagnosticStoreError("RSS sampler thread did not stop")
        if self._error is not None:
            raise DiagnosticStoreError(f"RSS probe failed: {self._error}") from self._error


def _copy(path: Path, value: np.ndarray) -> dict[str, object]:
    np.asarray(value).tofile(path)
    return {
        "sha256": _sha256(path),
        "size_bytes": _state(path)[0],
        "dtype": np.asarray(value).dtype.str,
        "shape": list(np.asarray(value).shape),
    }


def _build_diagnostic_store_impl(
    candidate_plan_dir: str | os.PathLike[str],
    packed_signal_dir: str | os.PathLike[str],
    columnar_store_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    expected_packed_manifest_sha256: str,
    expected_candidate_manifest_sha256: str = FROZEN_CANDIDATE_MANIFEST_SHA256,
    packed_loader: Callable[[Path, str, list[dict[str, object]], set[int]], object] | None = None,
    max_rss_delta_bytes: int = 512 * 1024 * 1024,
    before_publish_hook: Callable[[], None] | None = None,
    after_final_manifest_write_hook: Callable[[Path], None] | None = None,
    rss_probe: Callable[[], int] | None = None,
    request_promotable: bool = False,
    _rss_sampler: _PeakRssSampler,
) -> dict[str, object]:
    """Build a small candidate-reference store after proving full nested coverage."""

    if request_promotable:
        raise DiagnosticStoreError("formal promotion is forbidden for diagnostic v3")
    _digest(expected_packed_manifest_sha256)
    _digest(expected_candidate_manifest_sha256)
    if not isinstance(max_rss_delta_bytes, int) or max_rss_delta_bytes <= 0:
        raise DiagnosticStoreError("resource gate must be positive")
    probe = _rss_sampler.sample
    rss_start = _rss_sampler.baseline
    candidate_dir = Path(candidate_plan_dir)
    packed_dir = Path(packed_signal_dir)
    columnar_dir = Path(columnar_store_dir)
    target = Path(output_dir)
    if target.exists():
        raise DiagnosticStoreError(f"output target already exists: {target}")
    candidate_path = candidate_dir / "candidate_plan_manifest_v1.json"
    packed_path = packed_dir / "packed_signal_manifest.json"
    schema_path = columnar_dir / "schema.json"
    if _sha256(candidate_path) != expected_candidate_manifest_sha256:
        raise DiagnosticStoreError("candidate manifest SHA mismatch")
    if _sha256(packed_path) != expected_packed_manifest_sha256:
        raise DiagnosticStoreError("packed manifest SHA mismatch")
    candidate = _read_json(candidate_path)
    packed_manifest = _read_json(packed_path)
    schema = _read_json(schema_path)
    if not all(isinstance(value, Mapping) for value in (candidate, packed_manifest, schema)):
        raise DiagnosticStoreError("all source manifests must be objects")
    if candidate.get("format_id") != "tusz_xgb_candidate_plan_v1":
        raise DiagnosticStoreError("wrong candidate format")
    if candidate.get("scope") != DIAGNOSTIC_SCOPE or candidate.get("promotable") is not False:
        raise DiagnosticStoreError("candidate plan must be explicitly non-promotable diagnostic")
    if candidate.get("candidate_rule") != "current_window_xgb_score_gte_outer_frozen_alarm_threshold":
        raise DiagnosticStoreError("candidate threshold rule is not frozen as >=")
    if (
        packed_manifest.get("schema_version") != PACKED_FORMAT
        or packed_manifest.get("scope") != PACKED_SCOPE
        or packed_manifest.get("promotable") is not False
    ):
        raise DiagnosticStoreError("packed source is not the non-promotable packed_signal_shards_v1")
    if packed_manifest.get("channels") != 8 or packed_manifest.get("sample_rate_hz") != 50:
        raise DiagnosticStoreError("packed source must be 8-channel 50 Hz")
    if schema.get("scope") != "complete_official_train" or schema.get("promotable") is not True:
        raise DiagnosticStoreError("columnar source must be complete official train")
    if schema.get("feature_dim") != 80 or schema.get("window_seconds") != 1.0:
        raise DiagnosticStoreError("columnar 80-D one-second schema mismatch")
    stage_tokens = _validate_25_stages(candidate)
    source = candidate["source_snapshot"]
    rows = source.get("rows")
    records_count = schema.get("records")
    if (
        not isinstance(rows, int)
        or rows <= 0
        or schema.get("rows") != rows
        or not isinstance(records_count, int)
        or records_count <= 0
    ):
        raise DiagnosticStoreError("candidate/columnar row universe mismatch")
    output_hashes = schema.get("output_sha256")
    if not isinstance(output_hashes, Mapping):
        raise DiagnosticStoreError("columnar output hashes are missing")
    required_columnar = {
        name: output_hashes[name]
        for name in (
            "labels.i8",
            "outer_fold.i8",
            "patient_code.u16",
            "record_code.u16",
            "records.jsonl",
            "starts.f64",
        )
        if name in output_hashes
    }
    if len(required_columnar) != 6:
        raise DiagnosticStoreError("columnar identity columns are incomplete")
    source_files = source.get("files")
    if not isinstance(source_files, Mapping):
        raise DiagnosticStoreError("candidate source file bindings are missing")
    expected_source_bindings = {
        "schema.json": _sha256(schema_path),
        **{name: _digest(value) for name, value in required_columnar.items()},
    }
    for name, expected in expected_source_bindings.items():
        if name not in source_files or _digest(source_files[name]) != expected:
            raise DiagnosticStoreError(
                f"candidate source_snapshot does not bind columnar {name}"
            )
    event_truth_binding = {}
    for name in ("train_durations", "train_events"):
        if name not in source_files:
            raise DiagnosticStoreError(f"candidate event truth binding is missing: {name}")
        event_truth_binding[name] = _digest(source_files[name])
    candidate_hashes = candidate.get("artifacts_sha256")
    if not isinstance(candidate_hashes, Mapping):
        raise DiagnosticStoreError("candidate artifact hashes are missing")
    snapshot = _snapshot_hashed("candidate", candidate_dir, candidate_hashes)
    snapshot.update(_snapshot_hashed("columnar", columnar_dir, required_columnar))
    snapshot["candidate:manifest"] = _snapshot_file(candidate_path)
    snapshot["packed:manifest"] = _snapshot_file(packed_path)
    snapshot["columnar:schema"] = _snapshot_file(schema_path)

    records = _read_records(columnar_dir / "records.jsonl", records_count, rows)
    record_codes = _map_flat(columnar_dir / "record_code.u16", "<u2", rows)
    patient_codes = _map_flat(columnar_dir / "patient_code.u16", "<u2", rows)
    outer_fold = _map_flat(columnar_dir / "outer_fold.i8", "i1", rows)
    starts = _map_flat(columnar_dir / "starts.f64", "<f8", rows)
    labels = _map_flat(columnar_dir / "labels.i8", "i1", rows)
    held_scores = _map_flat(candidate_dir / "held_scores.f32", "<f4", rows)
    held_thresholds = _map_flat(candidate_dir / "held_thresholds.f32", "<f4", rows)
    held_bitmap = _map_flat(candidate_dir / "held_candidate_bitmap.u8", "u1", rows)
    mapped: list[object] = [
        record_codes, patient_codes, outer_fold, starts, labels,
        held_scores, held_thresholds, held_bitmap,
    ]
    duration_samples = np.asarray(
        [round(float(record["duration_seconds"]) * 50.0) for record in records], dtype="<i8"
    )
    try:
        if np.any((outer_fold < 0) | (outer_fold > 4)):
            raise DiagnosticStoreError("columnar outer fold axis is invalid")
        if np.any((held_bitmap != 0) & (held_bitmap != 1)):
            raise DiagnosticStoreError("held candidate bitmap must be binary")
        if np.any(~np.isfinite(held_scores)) or np.any(~np.isfinite(held_thresholds)):
            raise DiagnosticStoreError("held scores/thresholds must be finite")
        patient_outer: dict[tuple[int, str], int] = {}
        for record in records:
            start, stop, code = int(record["row_start"]), int(record["row_stop"]), int(record["record_code"])
            patient_key = (int(record["patient_code"]), str(record.get("patient_id", "")))
            if not patient_key[1]:
                raise DiagnosticStoreError("columnar patient identity is missing")
            observed_outer = int(record["outer_fold"])
            previous_outer = patient_outer.setdefault(patient_key, observed_outer)
            if previous_outer != observed_outer:
                raise DiagnosticStoreError("one patient appears in multiple outer folds")
            if (
                np.any(record_codes[start:stop] != code)
                or np.any(patient_codes[start:stop] != int(record["patient_code"]))
                or np.any(outer_fold[start:stop] != int(record["outer_fold"]))
            ):
                raise DiagnosticStoreError("columnar record range identity mismatch")

        folds = candidate["outer_folds"]
        outer_payloads = []
        held_union: set[int] = set()
        oof_union: set[int] = set()
        per_outer_sets = []
        for outer, entry in enumerate(folds):
            assert isinstance(entry, Mapping)
            if entry.get("path") != f"outer{outer}":
                raise DiagnosticStoreError("outer path must be canonical")
            directory = candidate_dir / f"outer{outer}"
            held_count = entry.get("timeline_rows")
            candidate_count = entry.get("candidates")
            oof_count = entry.get("oof_rows")
            if not all(isinstance(value, int) for value in (held_count, candidate_count, oof_count)):
                raise DiagnosticStoreError("outer row counts are invalid")
            held_axis = _map_flat(directory / "timeline_source_row_index.i64", "<i8", held_count)
            local_scores = _map_flat(directory / "scores.f32", "<f4", held_count)
            local_labels = _map_flat(directory / "labels.i8", "i1", held_count)
            local_bitmap = _map_flat(directory / "candidate_bitmap.u8", "u1", held_count)
            candidate_axis = _map_flat(
                directory / "candidate_source_row_index.i64", "<i8", candidate_count
            )
            oof_axis = _map_flat(directory / "oof_source_row_index.i64", "<i8", oof_count)
            oof_scores = _map_flat(directory / "oof_scores.f32", "<f4", oof_count)
            oof_inner = _map_flat(directory / "oof_inner_fold.i8", "i1", oof_count)
            mapped.extend(
                [
                    held_axis, local_scores, local_labels, local_bitmap, candidate_axis,
                    oof_axis, oof_scores, oof_inner,
                ]
            )
            expected_held_count = int(np.count_nonzero(outer_fold == outer))
            expected_oof_count = rows - expected_held_count
            if (
                held_count != expected_held_count
                or held_count == 0
                or np.any(np.diff(held_axis) <= 0)
                or np.any(held_axis < 0)
                or np.any(held_axis >= rows)
                or np.any(outer_fold[held_axis] != outer)
            ):
                raise DiagnosticStoreError("held axis has a gap, overlap, or record leakage")
            if not np.array_equal(local_scores, held_scores[held_axis]):
                raise DiagnosticStoreError("held score scatter mismatch")
            if not np.array_equal(local_labels, labels[held_axis]):
                raise DiagnosticStoreError("held label scatter mismatch")
            alarm = entry.get("alarm_config")
            threshold = alarm.get("seizure_threshold") if isinstance(alarm, Mapping) else None
            if not isinstance(threshold, (int, float)) or not np.isfinite(threshold):
                raise DiagnosticStoreError("outer alarm threshold is invalid")
            if np.any(held_thresholds[held_axis] != np.float32(threshold)):
                raise DiagnosticStoreError("held threshold is not the outer frozen alarm threshold")
            expected_bitmap = local_scores >= np.float32(threshold)
            if not np.array_equal(local_bitmap, held_bitmap[held_axis]):
                raise DiagnosticStoreError(
                    "global held bitmap does not match five local scatters"
                )
            if not np.array_equal(local_bitmap.astype(bool), expected_bitmap):
                raise DiagnosticStoreError("held candidate bitmap violates threshold >=")
            expected_candidate_axis = np.asarray(held_axis[expected_bitmap], dtype="<i8")
            if not np.array_equal(candidate_axis, expected_candidate_axis):
                raise DiagnosticStoreError("candidate axis is not bidirectional with held timeline")
            if (
                oof_count != expected_oof_count
                or oof_count == 0
                or np.any(np.diff(oof_axis) <= 0)
                or np.any(oof_axis < 0)
                or np.any(oof_axis >= rows)
                or np.any(outer_fold[oof_axis] == outer)
            ):
                raise DiagnosticStoreError("OOF axis has a gap, overlap, or held leakage")
            if np.any(~np.isfinite(oof_scores)):
                raise DiagnosticStoreError("OOF scores must be finite")
            if set(np.unique(oof_inner).astype(int).tolist()) != {0, 1, 2, 3}:
                raise DiagnosticStoreError("OOF inner fold axis must contain exactly 0..3")
            selected = np.asarray(oof_axis[oof_scores >= np.float32(threshold)], dtype="<i8")
            selected_position = np.flatnonzero(oof_scores >= np.float32(threshold))
            held_codes = set(np.asarray(record_codes[candidate_axis], dtype=int).tolist())
            oof_codes = set(np.asarray(record_codes[selected], dtype=int).tolist())
            held_union.update(held_codes)
            oof_union.update(oof_codes)
            per_outer_sets.append((held_codes, oof_codes))
            outer_payloads.append(
                {
                    "outer_fold": outer,
                    "threshold": float(threshold),
                    "held_rows": np.asarray(candidate_axis, dtype="<i8"),
                    "held_scores": np.asarray(local_scores[expected_bitmap], dtype="<f4"),
                    "held_labels": np.asarray(local_labels[expected_bitmap], dtype="i1"),
                    "held_codes": np.asarray(record_codes[candidate_axis], dtype="<u2"),
                    "held_end": _candidate_end_samples(
                        candidate_axis, starts, record_codes, duration_samples
                    ),
                    "train_rows": selected,
                    "train_scores": np.asarray(oof_scores[selected_position], dtype="<f4"),
                    "train_labels": np.asarray(labels[selected], dtype="i1"),
                    "train_inner": np.asarray(oof_inner[selected_position], dtype="i1"),
                    "train_codes": np.asarray(record_codes[selected], dtype="<u2"),
                    "train_end": _candidate_end_samples(
                        selected, starts, record_codes, duration_samples
                    ),
                }
            )

        combined = held_union | oof_union
        loader = packed_loader or _official_packed_loader
        packed_codes, lead_masks, packed_arrays = _read_packed_index(
            packed_dir, packed_manifest, records
        )
        backend = loader(
            packed_path, expected_packed_manifest_sha256, records, packed_codes
        )
        try:
            pass
        finally:
            _close_backend(backend)
            for value in reversed(packed_arrays):
                _close_array(value)
        per_outer_evidence = []
        for outer, (held_codes, oof_codes) in enumerate(per_outer_sets):
            per_outer_evidence.append(
                {
                    "outer_fold": outer,
                    "held_candidate_records": len(held_codes),
                    "oof_candidate_records": len(oof_codes),
                    "missing_held_record_codes": sorted(held_codes - packed_codes),
                    "missing_oof_record_codes": sorted(oof_codes - packed_codes),
                }
            )
        gap_evidence = {
            "scope": "non_promotable_nested_candidate_packed_gap_v1",
            "candidate_manifest_sha256": expected_candidate_manifest_sha256,
            "packed_manifest_sha256": expected_packed_manifest_sha256,
            "held_record_count": len(held_union),
            "oof_record_count": len(oof_union),
            "combined_record_count": len(combined),
            "packed_record_count": len(packed_codes),
            "missing_combined_record_codes": sorted(combined - packed_codes),
            "unexpected_packed_record_codes": sorted(packed_codes - combined),
            "per_outer": per_outer_evidence,
            "acceptance_conclusion": "controlled_reject",
            "promotable": False,
        }
        if packed_codes != combined:
            raise DiagnosticStoreGapError(gap_evidence)

        for code, record in enumerate(records):
            record["has_combined_candidate"] = code in combined
            record["lead_mask"] = lead_masks.get(code)

        attempt = uuid.uuid4().hex
        staging = target.with_name(f"{target.name}.building-{attempt}")
        failed = target.with_name(f"{target.name}.FAILED-{attempt}")
        staging.parent.mkdir(parents=True, exist_ok=True)
        staging.mkdir()
        started = time.perf_counter()
        try:
            artifacts = {}
            record_path = staging / "records.jsonl"
            with record_path.open("wb") as handle:
                for record in records:
                    handle.write(_canonical(record) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            artifacts[record_path.name] = {
                "sha256": _sha256(record_path),
                "size_bytes": _state(record_path)[0],
                "dtype": "jsonl",
                "shape": [len(records)],
            }
            summaries = []
            names = {
                "held_rows": "held_candidate_source_row_index.i64",
                "held_scores": "held_candidate_score.f32",
                "held_labels": "held_candidate_label.i8",
                "held_codes": "held_candidate_record_code.u16",
                "held_end": "held_candidate_end_sample.i64",
                "train_rows": "train_candidate_source_row_index.i64",
                "train_scores": "train_candidate_score.f32",
                "train_labels": "train_candidate_label.i8",
                "train_inner": "train_candidate_inner_fold.i8",
                "train_codes": "train_candidate_record_code.u16",
                "train_end": "train_candidate_end_sample.i64",
            }
            for payload in outer_payloads:
                outer = int(payload["outer_fold"])
                directory = staging / f"outer{outer}"
                directory.mkdir()
                local = {}
                for key, name in names.items():
                    digest = _copy(directory / name, payload[key])
                    local[name] = digest
                    artifacts[f"outer{outer}/{name}"] = digest
                summaries.append(
                    {
                        "outer_fold": outer,
                        "path": f"outer{outer}",
                        "alarm_threshold": payload["threshold"],
                        "held_candidates": int(payload["held_rows"].size),
                        "train_oof_candidates": int(payload["train_rows"].size),
                        "artifacts_sha256": local,
                    }
                )
            candidate_axis_sha256 = hashlib.sha256(
                _canonical(
                    [
                        {
                            "outer_fold": row["outer_fold"],
                            "held": row["artifacts_sha256"][
                                "held_candidate_source_row_index.i64"
                            ]["sha256"],
                            "train": row["artifacts_sha256"][
                                "train_candidate_source_row_index.i64"
                            ]["sha256"],
                        }
                        for row in summaries
                    ]
                )
            ).hexdigest()
            rss_end = int(probe())
            sampled_peak = _rss_sampler.peak
            delta = max(0, sampled_peak - rss_start)
            if delta > max_rss_delta_bytes:
                raise DiagnosticStoreError(
                    f"resource gate exceeded: {delta} > {max_rss_delta_bytes} bytes"
                )
            manifest: dict[str, object] = {
                "format_id": STORE_FORMAT,
                "format_version": 1,
                "scope": DIAGNOSTIC_SCOPE,
                "promotable": False,
                "training_authorized": False,
                "acceptance_conclusion": "controlled_reject",
                "records": len(records),
                "patients": len({record["patient_code"] for record in records}),
                "source_rows": rows,
                "held_record_union_count": len(held_union),
                "oof_record_union_count": len(oof_union),
                "combined_record_union_count": len(combined),
                "zero_combined_candidate_records": len(records) - len(combined),
                "sample_rate_hz": 50,
                "channels": 8,
                "candidate_end_sample_rule": "round_exact((starts_seconds+1.0)*50)",
                "candidate_axis_sha256": candidate_axis_sha256,
                "outer_folds": summaries,
                "stage_provenance": {
                    "stages": 25,
                    "audit_hashes": stage_tokens,
                    "nested_stage_manifest_sha256": candidate["source_snapshot"][
                        "nested_verification"
                    ]["nested_stage_manifest_sha256"],
                },
                "source_snapshot": snapshot,
                "columnar_source_binding": expected_source_bindings,
                "event_truth_binding": event_truth_binding,
                "packed_coverage_evidence": gap_evidence,
                "artifacts_sha256": artifacts,
                "resource": {
                    "measurement": "psutil_sampled_process_rss_10ms_reference_store_build",
                    "rss_start_bytes": rss_start,
                    "rss_end_bytes": rss_end,
                    "sampled_peak_rss_bytes": sampled_peak,
                    "sampled_peak_rss_delta_bytes": delta,
                    "rss_delta_bytes": delta,
                    "max_rss_delta_bytes": max_rss_delta_bytes,
                    "passed": True,
                },
                "elapsed_seconds": time.perf_counter() - started,
            }
            _write_json(staging / MANIFEST_NAME, manifest)
            if before_publish_hook is not None:
                before_publish_hook()
            _revalidate(snapshot)
            second_codes, _, second_arrays = _read_packed_index(
                packed_dir, packed_manifest, records
            )
            second_backend = loader(
                packed_path, expected_packed_manifest_sha256, records, second_codes
            )
            try:
                if second_codes != combined:
                    raise DiagnosticStoreError("packed source drift changed the combined union")
            finally:
                _close_backend(second_backend)
                for value in reversed(second_arrays):
                    _close_array(value)
            rss_final = int(probe())
            sampled_peak = _rss_sampler.peak
            final_delta = max(0, sampled_peak - rss_start)
            if final_delta > max_rss_delta_bytes:
                raise DiagnosticStoreError(
                    f"resource gate exceeded: {final_delta} > {max_rss_delta_bytes} bytes"
                )
            manifest["resource"] = {
                "measurement": "psutil_sampled_process_rss_10ms_build_plus_final_source_reverification",
                "rss_start_bytes": rss_start,
                "rss_end_bytes": rss_final,
                "sampled_peak_rss_bytes": sampled_peak,
                "sampled_peak_rss_delta_bytes": final_delta,
                "rss_delta_bytes": final_delta,
                "max_rss_delta_bytes": max_rss_delta_bytes,
                "passed": True,
            }
            manifest["elapsed_seconds"] = time.perf_counter() - started
            _write_json(staging / MANIFEST_NAME, manifest)
            _revalidate(snapshot)
            for relative, expected in artifacts.items():
                if _sha256(_safe(staging, relative)) != _digest(expected):
                    raise DiagnosticStoreError(f"staged artifact hash drift: {relative}")
            rss_publish = int(probe())
            _rss_sampler.stop()
            sampled_peak = _rss_sampler.peak
            publish_delta = max(0, sampled_peak - rss_start)
            if publish_delta > max_rss_delta_bytes:
                raise DiagnosticStoreError(
                    f"resource gate exceeded: {publish_delta} > {max_rss_delta_bytes} bytes"
                )
            manifest["resource"] = {
                "measurement": "psutil_sampled_process_rss_10ms_through_pre_final_artifact_verification",
                "rss_start_bytes": rss_start,
                "rss_end_bytes": rss_publish,
                "sampled_peak_rss_bytes": sampled_peak,
                "sampled_peak_rss_delta_bytes": publish_delta,
                "rss_delta_bytes": publish_delta,
                "max_rss_delta_bytes": max_rss_delta_bytes,
                "passed": True,
            }
            manifest["elapsed_seconds"] = time.perf_counter() - started
            _write_json(staging / MANIFEST_NAME, manifest)
            if after_final_manifest_write_hook is not None:
                after_final_manifest_write_hook(staging)
            _revalidate(snapshot)
            for relative, expected in artifacts.items():
                path = _safe(staging, relative)
                if (
                    _sha256(path) != _digest(expected)
                    or _state(path)[0] != expected["size_bytes"]
                ):
                    raise DiagnosticStoreError(f"final artifact descriptor drift: {relative}")
            if _read_json(staging / MANIFEST_NAME) != manifest:
                raise DiagnosticStoreError("staged manifest drift")
            if target.exists():
                raise DiagnosticStoreError(
                    "concurrent publisher created the target; refusing replacement"
                )
            os.rename(staging, target)
            published = dict(manifest)
            published["published_manifest_sha256"] = _sha256(target / MANIFEST_NAME)
            return published
        except BaseException as exc:
            if staging.exists():
                try:
                    _write_json(
                        staging / "FAILED.json",
                        {
                            "status": "failed",
                            "attempt_id": attempt,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    os.rename(staging, failed)
                except BaseException:
                    pass
            raise
    finally:
        for value in reversed(mapped):
            _close_array(value)


def build_diagnostic_store(
    candidate_plan_dir: str | os.PathLike[str],
    packed_signal_dir: str | os.PathLike[str],
    columnar_store_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    expected_packed_manifest_sha256: str,
    expected_candidate_manifest_sha256: str = FROZEN_CANDIDATE_MANIFEST_SHA256,
    packed_loader: Callable[[Path, str, list[dict[str, object]], set[int]], object] | None = None,
    max_rss_delta_bytes: int = 512 * 1024 * 1024,
    before_publish_hook: Callable[[], None] | None = None,
    after_final_manifest_write_hook: Callable[[Path], None] | None = None,
    rss_probe: Callable[[], int] | None = None,
    request_promotable: bool = False,
) -> dict[str, object]:
    sampler = _PeakRssSampler(rss_probe)
    sampler.start()
    try:
        return _build_diagnostic_store_impl(
            candidate_plan_dir,
            packed_signal_dir,
            columnar_store_dir,
            output_dir,
            expected_packed_manifest_sha256=expected_packed_manifest_sha256,
            expected_candidate_manifest_sha256=expected_candidate_manifest_sha256,
            packed_loader=packed_loader,
            max_rss_delta_bytes=max_rss_delta_bytes,
            before_publish_hook=before_publish_hook,
            after_final_manifest_write_hook=after_final_manifest_write_hook,
            rss_probe=rss_probe,
            request_promotable=request_promotable,
            _rss_sampler=sampler,
        )
    finally:
        sampler.stop()


@dataclass(frozen=True)
class OuterDiagnosticView:
    outer_fold: int
    held_candidate_source_rows: np.ndarray
    held_candidate_scores: np.ndarray
    held_candidate_labels: np.ndarray
    held_candidate_record_codes: np.ndarray
    held_candidate_end_samples: np.ndarray
    train_candidate_source_rows: np.ndarray
    train_candidate_scores: np.ndarray
    train_candidate_labels: np.ndarray
    train_candidate_inner_folds: np.ndarray
    train_candidate_record_codes: np.ndarray
    train_candidate_end_samples: np.ndarray


_OUTER_STORE_SPECS = {
    "held_candidate_source_row_index.i64": ("<i8", "held_candidates"),
    "held_candidate_score.f32": ("<f4", "held_candidates"),
    "held_candidate_label.i8": ("|i1", "held_candidates"),
    "held_candidate_record_code.u16": ("<u2", "held_candidates"),
    "held_candidate_end_sample.i64": ("<i8", "held_candidates"),
    "train_candidate_source_row_index.i64": ("<i8", "train_oof_candidates"),
    "train_candidate_score.f32": ("<f4", "train_oof_candidates"),
    "train_candidate_label.i8": ("|i1", "train_oof_candidates"),
    "train_candidate_inner_fold.i8": ("|i1", "train_oof_candidates"),
    "train_candidate_record_code.u16": ("<u2", "train_oof_candidates"),
    "train_candidate_end_sample.i64": ("<i8", "train_oof_candidates"),
}


class DiagnosticStore:
    def __init__(
        self,
        root: Path,
        manifest: dict[str, object],
        expected_outer: int | None,
        source_snapshot: Mapping[str, Mapping[str, object]],
        manifest_sha256: str,
    ):
        self.root = root
        self.manifest = manifest
        self.manifest_sha256 = manifest_sha256
        self.expected_outer = expected_outer
        self._source_snapshot = source_snapshot
        self.records = []
        with (root / "records.jsonl").open("rb") as handle:
            for line in handle:
                if line.strip():
                    self.records.append(json.loads(line))
        self._arrays: list[np.memmap] = []
        self._outer_cache: dict[int, OuterDiagnosticView] = {}

    def _map(self, path: Path, dtype: str, count: int) -> np.memmap:
        if count == 0:
            value = np.asarray([], dtype=dtype)
            value.setflags(write=False)
            return value  # type: ignore[return-value]
        value = np.memmap(path, mode="r", dtype=dtype, shape=(count,))
        self._arrays.append(value)
        return value

    def outer(self, outer_fold: int) -> OuterDiagnosticView:
        if not isinstance(outer_fold, int) or isinstance(outer_fold, bool) or not 0 <= outer_fold < 5:
            raise DiagnosticStoreError("outer_fold must be in 0..4")
        if self.expected_outer is not None and outer_fold != self.expected_outer:
            raise DiagnosticStoreError("store handle is restricted to one outer fold")
        if outer_fold in self._outer_cache:
            return self._outer_cache[outer_fold]
        _revalidate(self._source_snapshot)
        entry = self.manifest["outer_folds"][outer_fold]  # type: ignore[index]
        held = int(entry["held_candidates"])
        train = int(entry["train_oof_candidates"])
        root = self.root / f"outer{outer_fold}"
        view = OuterDiagnosticView(
            outer_fold=outer_fold,
            held_candidate_source_rows=self._map(root / "held_candidate_source_row_index.i64", "<i8", held),
            held_candidate_scores=self._map(root / "held_candidate_score.f32", "<f4", held),
            held_candidate_labels=self._map(root / "held_candidate_label.i8", "i1", held),
            held_candidate_record_codes=self._map(root / "held_candidate_record_code.u16", "<u2", held),
            held_candidate_end_samples=self._map(root / "held_candidate_end_sample.i64", "<i8", held),
            train_candidate_source_rows=self._map(root / "train_candidate_source_row_index.i64", "<i8", train),
            train_candidate_scores=self._map(root / "train_candidate_score.f32", "<f4", train),
            train_candidate_labels=self._map(root / "train_candidate_label.i8", "i1", train),
            train_candidate_inner_folds=self._map(root / "train_candidate_inner_fold.i8", "i1", train),
            train_candidate_record_codes=self._map(root / "train_candidate_record_code.u16", "<u2", train),
            train_candidate_end_samples=self._map(root / "train_candidate_end_sample.i64", "<i8", train),
        )
        _revalidate(self._source_snapshot)
        self._outer_cache[outer_fold] = view
        return view

    def close(self) -> None:
        self._outer_cache.clear()
        while self._arrays:
            _close_array(self._arrays.pop())

    def __enter__(self) -> "DiagnosticStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load_diagnostic_store(
    store_dir: str | os.PathLike[str], *, expected_manifest_sha256: str,
    expected_outer: int | None = None,
) -> DiagnosticStore:
    root = Path(store_dir)
    manifest_path = root / MANIFEST_NAME
    expected_manifest_sha256 = _digest(expected_manifest_sha256)
    if _sha256(manifest_path) != expected_manifest_sha256:
        raise DiagnosticStoreError("diagnostic store manifest SHA mismatch")
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict) or (
        manifest.get("format_id") != STORE_FORMAT
        or manifest.get("scope") != DIAGNOSTIC_SCOPE
        or manifest.get("promotable") is not False
        or manifest.get("training_authorized") is not False
        or manifest.get("acceptance_conclusion") != "controlled_reject"
    ):
        raise DiagnosticStoreError("invalid non-promotable diagnostic store manifest")
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise DiagnosticStoreError("store artifact hashes are missing")
    outer_folds = manifest.get("outer_folds")
    if not isinstance(outer_folds, list) or len(outer_folds) != 5:
        raise DiagnosticStoreError("store must contain exactly five outer folds")
    expected_keys = {"records.jsonl"}
    for outer, entry in enumerate(outer_folds):
        if not isinstance(entry, Mapping) or (
            entry.get("outer_fold") != outer or entry.get("path") != f"outer{outer}"
        ):
            raise DiagnosticStoreError("store outer folds must be canonical 0..4")
        local = entry.get("artifacts_sha256")
        if not isinstance(local, Mapping) or set(local) != set(_OUTER_STORE_SPECS):
            raise DiagnosticStoreError("store outer artifact keys are not exact")
        for name in _OUTER_STORE_SPECS:
            relative = f"outer{outer}/{name}"
            expected_keys.add(relative)
            if relative not in artifacts:
                raise DiagnosticStoreError("store artifact key is missing")
            if artifacts[relative] != local[name]:
                raise DiagnosticStoreError("top/local store artifact descriptors differ")
    if set(artifacts) != expected_keys:
        raise DiagnosticStoreError("store artifact keys are not exact")
    snapshot: dict[str, dict[str, object]] = {
        "store:manifest": _snapshot_file(manifest_path)
    }
    records_count = manifest.get("records")
    if not isinstance(records_count, int) or records_count <= 0:
        raise DiagnosticStoreError("store record count is invalid")
    for relative, descriptor in artifacts.items():
        if not isinstance(descriptor, Mapping) or set(descriptor) != {
            "sha256", "size_bytes", "dtype", "shape"
        }:
            raise DiagnosticStoreError(f"artifact descriptor is not exact: {relative}")
        path = _safe(root, relative)
        entry = _snapshot_file(path)
        if entry["sha256"] != _digest(descriptor["sha256"]):
            raise DiagnosticStoreError(f"artifact hash mismatch: {relative}")
        if entry["bytes"] != descriptor["size_bytes"]:
            raise DiagnosticStoreError(f"artifact size mismatch: {relative}")
        if relative == "records.jsonl":
            expected_dtype, expected_shape = "jsonl", [records_count]
        else:
            outer = int(relative.split("/", 1)[0].removeprefix("outer"))
            name = relative.split("/", 1)[1]
            expected_dtype, count_key = _OUTER_STORE_SPECS[name]
            expected_shape = [int(outer_folds[outer][count_key])]
        if descriptor["dtype"] != expected_dtype or descriptor["shape"] != expected_shape:
            raise DiagnosticStoreError(f"artifact dtype/shape mismatch: {relative}")
        snapshot[f"store:{relative}"] = entry
    if expected_outer is not None and (
        not isinstance(expected_outer, int) or isinstance(expected_outer, bool) or not 0 <= expected_outer < 5
    ):
        raise DiagnosticStoreError("expected_outer must be in 0..4")
    _revalidate(snapshot)
    store = DiagnosticStore(
        root, manifest, expected_outer, snapshot, expected_manifest_sha256
    )
    if len(store.records) != records_count:
        store.close()
        raise DiagnosticStoreError("records.jsonl count does not match manifest")
    _revalidate(snapshot)
    return store


_EXTERNAL_METRICS = {
    "model_name", "event_sensitivity", "false_alarms_per_hour", "duty_cycle",
    "latency_seconds", "window_metrics", "patient_metrics", "duration_metrics",
    "threshold", "fold_manifest_sha256", "event_merge_semantics", "alarm_config",
    "outer_fold", "held_candidate_axis_sha256", "train_candidate_axis_sha256",
}
_DURATION_STRATA = {"le_10s", "10_30s", "30_60s", "gt_60s"}
_PREFLIGHT_HASH_FIELDS = {
    "model_sha256", "config_sha256", "candidate_manifest_sha256",
    "packed_manifest_sha256", "store_manifest_sha256", "prediction_sha256",
    "candidate_axis_sha256", "model_audit_sha256", "prediction_audit_sha256",
    "candidate_audit_sha256", "mmap_audit_sha256",
    "held_candidate_axis_sha256", "train_candidate_axis_sha256",
}
_PREFLIGHT_FIELDS = _PREFLIGHT_HASH_FIELDS | {
    "passed", "parameters", "max_parameters", "activation_peak_bytes",
    "max_activation_peak_bytes", "rss_start_bytes", "sampled_peak_rss_bytes",
    "sampled_peak_rss_delta_bytes", "max_sampled_peak_rss_delta_bytes",
    "candidates_per_second", "outer_fold",
}


def _official_comparison_builder(**kwargs: object) -> dict[str, object]:
    module = importlib.import_module(
        "Seizure_Detection.optimized_pipeline.convnext1d_confirmation"
    )
    function = getattr(module, "make_comparison_result", None)
    if function is None:
        raise DiagnosticStoreError("official make_comparison_result is unavailable")
    return function(**kwargs)


def _validate_external_preflight(
    preflight: Mapping[str, object],
    store: DiagnosticStore,
    outer_fold: int,
) -> dict[str, object]:
    missing = _PREFLIGHT_FIELDS - set(preflight)
    if missing:
        raise DiagnosticStoreError(
            "external normalization preflight is incomplete: " + ",".join(sorted(missing))
        )
    for name in _PREFLIGHT_HASH_FIELDS:
        _digest(preflight[name])
    coverage = store.manifest.get("packed_coverage_evidence")
    if not isinstance(coverage, Mapping):
        raise DiagnosticStoreError("store packed coverage provenance is missing")
    outer_folds = store.manifest.get("outer_folds")
    if not isinstance(outer_folds, list) or len(outer_folds) != 5:
        raise DiagnosticStoreError("store outer fold provenance is missing")
    outer_entry = outer_folds[outer_fold]
    if not isinstance(outer_entry, Mapping):
        raise DiagnosticStoreError("store outer fold provenance is invalid")
    outer_artifacts = outer_entry.get("artifacts_sha256")
    if not isinstance(outer_artifacts, Mapping):
        raise DiagnosticStoreError("store outer axis provenance is missing")
    expected_hashes = {
        "candidate_manifest_sha256": coverage.get("candidate_manifest_sha256"),
        "packed_manifest_sha256": coverage.get("packed_manifest_sha256"),
        "store_manifest_sha256": store.manifest_sha256,
        "candidate_axis_sha256": store.manifest.get("candidate_axis_sha256"),
        "held_candidate_axis_sha256": _digest(
            outer_artifacts["held_candidate_source_row_index.i64"]
        ),
        "train_candidate_axis_sha256": _digest(
            outer_artifacts["train_candidate_source_row_index.i64"]
        ),
    }
    if preflight.get("outer_fold") != outer_fold:
        raise DiagnosticStoreError("external preflight outer_fold does not match the requested outer_fold")
    for name, expected in expected_hashes.items():
        if preflight.get(name) != expected:
            raise DiagnosticStoreError(f"external preflight {name} does not match the store")
    numeric = {
        name: preflight[name]
        for name in (
            "parameters", "max_parameters", "activation_peak_bytes",
            "max_activation_peak_bytes", "rss_start_bytes", "sampled_peak_rss_bytes",
            "sampled_peak_rss_delta_bytes", "max_sampled_peak_rss_delta_bytes",
            "candidates_per_second",
        )
    }
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not np.isfinite(value)
        or value < 0
        for value in numeric.values()
    ):
        raise DiagnosticStoreError("external resource preflight values must be finite non-negative")
    integral_fields = (
        "parameters", "max_parameters", "activation_peak_bytes",
        "max_activation_peak_bytes", "rss_start_bytes", "sampled_peak_rss_bytes",
        "sampled_peak_rss_delta_bytes", "max_sampled_peak_rss_delta_bytes",
    )
    if any(
        isinstance(numeric[name], bool)
        or not isinstance(numeric[name], (int, np.integer))
        for name in integral_fields
    ):
        raise DiagnosticStoreError("external resource count/byte evidence must be integral")
    expected_rss_delta = max(
        0,
        int(numeric["sampled_peak_rss_bytes"]) - int(numeric["rss_start_bytes"]),
    )
    if int(numeric["sampled_peak_rss_delta_bytes"]) != expected_rss_delta:
        raise DiagnosticStoreError("external sampled peak RSS delta is arithmetically inconsistent")
    if (
        preflight.get("passed") is not True
        or int(numeric["max_parameters"]) <= 0
        or int(numeric["max_activation_peak_bytes"]) <= 0
        or int(numeric["max_sampled_peak_rss_delta_bytes"]) <= 0
        or int(numeric["parameters"]) > int(numeric["max_parameters"])
        or int(numeric["activation_peak_bytes"]) > int(numeric["max_activation_peak_bytes"])
        or int(numeric["sampled_peak_rss_delta_bytes"])
        > int(numeric["max_sampled_peak_rss_delta_bytes"])
        or int(numeric["sampled_peak_rss_bytes"]) < int(numeric["rss_start_bytes"])
        or float(numeric["candidates_per_second"]) <= 0
    ):
        raise DiagnosticStoreError("external resource preflight failed")
    return dict(preflight)


def normalize_external_diagnostic_metrics(
    store_dir: str | os.PathLike[str],
    *,
    expected_store_manifest_sha256: str,
    outer_fold: int,
    resource_preflight: Mapping[str, object],
    external_metrics: Mapping[str, object],
    comparison_builder: Callable[..., dict[str, object]] | None = None,
) -> dict[str, object]:
    if not isinstance(outer_fold, int) or isinstance(outer_fold, bool) or not 0 <= outer_fold < 5:
        raise DiagnosticStoreError("outer_fold must be one integer in 0..4")
    if not isinstance(resource_preflight, Mapping) or not isinstance(external_metrics, Mapping):
        raise DiagnosticStoreError("external preflight and metrics must be objects")
    with load_diagnostic_store(
        store_dir,
        expected_manifest_sha256=expected_store_manifest_sha256,
        expected_outer=outer_fold,
    ) as store:
        preflight = _validate_external_preflight(resource_preflight, store, outer_fold)
        missing = _EXTERNAL_METRICS - set(external_metrics)
        if missing:
            raise DiagnosticStoreError(
                "external metric schema is missing: " + ",".join(sorted(missing))
            )
        if external_metrics.get("outer_fold") != outer_fold:
            raise DiagnosticStoreError("external metrics outer_fold does not match the requested outer_fold")
        for name in ("held_candidate_axis_sha256", "train_candidate_axis_sha256"):
            value = _digest(external_metrics[name])
            if value != preflight[name]:
                raise DiagnosticStoreError(f"external metrics {name} does not match preflight")
        strata = external_metrics.get("duration_metrics")
        if not isinstance(strata, Mapping) or set(strata) != _DURATION_STRATA:
            raise DiagnosticStoreError("duration_metrics must contain the comparison_v1 bins")
        for key in (
            "event_sensitivity", "false_alarms_per_hour", "duty_cycle", "latency_seconds",
        ):
            value = external_metrics[key]
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                raise DiagnosticStoreError(f"metric {key} must be finite")
        if not 0 <= float(external_metrics["event_sensitivity"]) <= 1:
            raise DiagnosticStoreError("event_sensitivity must be in [0,1]")
        if not 0 <= float(external_metrics["duty_cycle"]) <= 1:
            raise DiagnosticStoreError("duty_cycle must be in [0,1]")
        if float(external_metrics["false_alarms_per_hour"]) < 0:
            raise DiagnosticStoreError("false_alarms_per_hour must be non-negative")
        builder = comparison_builder or _official_comparison_builder
        try:
            result = builder(
                model_name=external_metrics["model_name"],
                fold_id=outer_fold,
                event_sensitivity=external_metrics["event_sensitivity"],
                false_alarms_per_hour=external_metrics["false_alarms_per_hour"],
                duty_cycle=external_metrics["duty_cycle"],
                latency_seconds=external_metrics["latency_seconds"],
                window_metrics=external_metrics["window_metrics"],
                patient_metrics=external_metrics["patient_metrics"],
                duration_metrics=external_metrics["duration_metrics"],
                threshold=external_metrics["threshold"],
                manifest_sha256=_digest(external_metrics["fold_manifest_sha256"]),
                event_merge_semantics=external_metrics["event_merge_semantics"],
                alarm_config=external_metrics["alarm_config"],
                resource_report=preflight,
                acceptance={
                    "decision": "controlled_reject",
                    "reason": "external_metrics_normalization_only_no_execution_audit",
                },
            )
        except (TypeError, ValueError) as exc:
            raise DiagnosticStoreError(f"make_comparison_result rejected metrics: {exc}") from exc
        if not isinstance(result, dict) or result.get("schema_version") != "candidate_confirmation_comparison_v1":
            raise DiagnosticStoreError("comparison builder returned the wrong schema")
        acceptance = result.get("acceptance")
        if not isinstance(acceptance, Mapping) or acceptance.get("decision") != "controlled_reject":
            raise DiagnosticStoreError("comparison result must remain controlled_reject")
        result["diagnostic_provenance"] = {
            "normalization_kind": "external_diagnostic_metrics_only",
            "model_executed": False,
            "eeg_read": False,
            "predictions_computed": False,
            "prediction_audit_performed": False,
            "outer_fold": outer_fold,
            "hash_bindings": {name: preflight[name] for name in sorted(_PREFLIGHT_HASH_FIELDS)},
            "external_metrics_axis_bindings": {
                "held_candidate_axis_sha256": external_metrics["held_candidate_axis_sha256"],
                "train_candidate_axis_sha256": external_metrics["train_candidate_axis_sha256"],
            },
            "store_scope": DIAGNOSTIC_SCOPE,
            "promotable": False,
            "acceptance_conclusion": "controlled_reject",
        }
        return result


__all__ = [
    "DiagnosticStore", "DiagnosticStoreError", "DiagnosticStoreGapError",
    "OuterDiagnosticView", "build_diagnostic_store", "load_diagnostic_store",
    "normalize_external_diagnostic_metrics",
]
