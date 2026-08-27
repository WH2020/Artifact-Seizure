"""Trusted, bounded-memory waveform sources for pure ConvNeXt1D v3.

The v2 fallback cache authenticated each NPZ bundle only against fields stored
inside that same bundle.  This module instead consumes a separately frozen
manifest whose digest is supplied by the caller.  Every raw waveform is hashed
before the source becomes usable, and each scoring read copies only the
requested causal slice from a read-only mmap.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
from typing import Mapping

import numpy as np


_MANIFEST_KEYS = {
    "schema_version",
    "source_split",
    "scope",
    "promotable",
    "sample_rate_hz",
    "channels",
    "source_snapshot",
    "records",
}
_RECORD_KEYS = {
    "record_code",
    "patient_code",
    "patient_id",
    "record_id",
    "samples",
    "lead_mask",
    "edf_sha256",
    "signal_sha256",
    "cache_bundle_sha256",
    "raw_path",
    "raw_sha256",
    "raw_bytes",
}


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _full_sha256(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def _file_sha256(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_state(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
        int(getattr(stat, "st_ino", 0)),
    )


def _safe_raw_path(root: Path, relative: object) -> Path:
    value = Path(str(relative))
    if value.is_absolute() or ".." in value.parts or value.suffix.lower() != ".f32":
        raise ValueError("trusted raw path must be a safe relative .f32 path")
    path = (root / value).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("trusted raw path escapes the manifest directory") from error
    if not path.is_file():
        raise ValueError("trusted raw waveform is missing")
    return path


class TrustedFallbackRawSourceV3:
    """Read authenticated fallback records through bounded mmap slices.

    Validation hashes each raw file once at construction.  Subsequent reads
    enforce the frozen file state before and after copying a slice, preventing a
    silently replaced file from being accepted without another validation run.
    No persistent mmap is retained, which also makes close/rename deterministic
    on Windows.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        expected_manifest_sha256: str,
        expected_record_codes: set[int],
        expected_scope: str | None = None,
        expected_promotable: bool | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        expected_digest = _full_sha256(
            expected_manifest_sha256, "trusted fallback manifest fingerprint"
        )
        if not self.manifest_path.is_file():
            raise ValueError("trusted fallback manifest is missing")
        raw = self.manifest_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_digest:
            raise ValueError("manifest fingerprint mismatch")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("trusted fallback manifest is invalid JSON") from error
        if not isinstance(payload, dict) or set(payload) != _MANIFEST_KEYS:
            raise ValueError("trusted fallback manifest schema is invalid")
        if _canonical_json_bytes(payload) != raw:
            raise ValueError("trusted fallback manifest must be canonical JSON")
        if (
            payload.get("schema_version")
            != "convnext1d_streaming_fallback_manifest_v3"
            or payload.get("source_split") != "train"
            or payload.get("sample_rate_hz") != 50
            or payload.get("channels") != 8
            or not isinstance(payload.get("scope"), str)
            or not payload.get("scope")
            or not isinstance(payload.get("promotable"), bool)
            or not isinstance(payload.get("source_snapshot"), dict)
            or not payload.get("source_snapshot")
        ):
            raise ValueError("trusted fallback manifest scope is invalid")
        if expected_scope is not None and payload["scope"] != expected_scope:
            raise ValueError("trusted fallback manifest scope disagrees with caller")
        if (
            expected_promotable is not None
            and payload["promotable"] is not expected_promotable
        ):
            raise ValueError("trusted fallback promotion scope disagrees with caller")
        expected_codes = {int(value) for value in expected_record_codes}
        if not expected_codes or any(value < 0 for value in expected_codes):
            raise ValueError("trusted fallback expected record universe is invalid")
        rows = payload.get("records")
        if not isinstance(rows, list) or len(rows) != len(expected_codes):
            raise ValueError("trusted fallback record universe is incomplete")

        self.manifest_sha256 = expected_digest
        self.scope = str(payload["scope"])
        self.promotable = bool(payload["promotable"])
        self.source_snapshot = dict(payload["source_snapshot"])
        self._entries: dict[int, dict[str, object]] = {}
        previous_code = -1
        for row in rows:
            if not isinstance(row, dict) or set(row) != _RECORD_KEYS:
                raise ValueError("trusted fallback record schema is invalid")
            try:
                code = int(row["record_code"])
                patient_code = int(row["patient_code"])
                patient = str(row["patient_id"])
                record_id = str(row["record_id"])
                samples = int(row["samples"])
                raw_bytes = int(row["raw_bytes"])
            except (TypeError, ValueError) as error:
                raise ValueError("trusted fallback record identity is invalid") from error
            if (
                isinstance(row["record_code"], bool)
                or isinstance(row["patient_code"], bool)
                or code <= previous_code
                or code not in expected_codes
                or patient_code < 0
                or not patient
                or not record_id
                or samples <= 0
                or raw_bytes != 8 * samples * 4
            ):
                raise ValueError("trusted fallback record identity is invalid")
            previous_code = code
            mask = np.asarray(row["lead_mask"])
            if (
                mask.shape != (8,)
                or not np.isin(mask, (0, 1)).all()
                or not bool(mask.any())
            ):
                raise ValueError("trusted fallback lead mask is invalid")
            edf_sha = _full_sha256(row["edf_sha256"], "trusted fallback EDF fingerprint")
            signal_sha = _full_sha256(
                row["signal_sha256"], "trusted fallback signal fingerprint"
            )
            cache_sha = _full_sha256(
                row["cache_bundle_sha256"], "trusted fallback cache fingerprint"
            )
            raw_sha = _full_sha256(row["raw_sha256"], "trusted raw fingerprint")
            path = _safe_raw_path(self.manifest_path.parent, row["raw_path"])
            state_before = _file_state(path)
            observed_sha = _file_sha256(path)
            state_after = _file_state(path)
            if state_before != state_after:
                raise RuntimeError("trusted raw waveform changed during validation")
            if state_after[0] != raw_bytes or observed_sha != raw_sha:
                raise ValueError("raw fingerprint mismatch")
            # Raw files are canonical little-endian float32 C-order records, so
            # their content digest is also the signal digest from the reread.
            if raw_sha != signal_sha:
                raise ValueError("trusted raw and signal fingerprints disagree")
            self._entries[code] = {
                "record_code": code,
                "patient_code": patient_code,
                "patient_id": patient,
                "record_id": record_id,
                "samples": samples,
                "lead_mask": np.asarray(mask, dtype=np.float32),
                "edf_sha256": edf_sha,
                "signal_sha256": signal_sha,
                "cache_bundle_sha256": cache_sha,
                "path": path,
                "state": state_after,
            }
        if set(self._entries) != expected_codes:
            raise ValueError("trusted fallback record universe is incomplete")
        self.record_codes = frozenset(expected_codes)
        self.authenticated_record_reads = 0
        self.max_slice_samples = 0
        self.bytes_copied = 0
        self._closed = False
        self._lock = threading.RLock()

    @staticmethod
    def _record_identity(record: Mapping[str, object]) -> tuple[int, int, str, str, int]:
        try:
            code = int(record["record_code"])
            patient_code = int(record["patient_code"])
            patient = str(record["patient_id"])
            record_id = str(record["record_id"])
            windows = int(record["windows"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("trusted fallback requested record is invalid") from error
        if code < 0 or patient_code < 0 or not patient or not record_id or windows <= 0:
            raise ValueError("trusted fallback requested record is invalid")
        return code, patient_code, patient, record_id, windows * 50

    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]:
        with self._lock:
            if self._closed:
                raise RuntimeError("trusted fallback source is closed")
            code, patient_code, patient, record_id, expected_samples = self._record_identity(record)
            try:
                entry = self._entries[code]
            except KeyError:
                raise KeyError(f"trusted fallback record not found for code {code}") from None
            if (
                patient_code != entry["patient_code"]
                or patient != entry["patient_id"]
                or record_id != entry["record_id"]
                or expected_samples != entry["samples"]
            ):
                raise ValueError("trusted fallback requested identity disagrees with manifest")
            if (
                isinstance(start, bool)
                or isinstance(stop, bool)
                or not 0 <= int(start) < int(stop) <= expected_samples
            ):
                raise ValueError("trusted fallback slice is outside its record")
            path = entry["path"]
            assert isinstance(path, Path)
            try:
                if _file_state(path) != entry["state"]:
                    raise RuntimeError("trusted raw waveform changed after validation")
                mmap = np.memmap(
                    path,
                    dtype="<f4",
                    mode="r",
                    shape=(8, expected_samples),
                    order="C",
                )
                try:
                    values = np.array(
                        mmap[:, int(start) : int(stop)], dtype=np.float32, copy=True
                    )
                finally:
                    owner = getattr(mmap, "_mmap", None)
                    if owner is not None and not owner.closed:
                        owner.close()
                    del mmap
                if _file_state(path) != entry["state"]:
                    raise RuntimeError("trusted raw waveform changed during slice read")
            except OSError as error:
                raise RuntimeError("trusted raw waveform changed after validation") from error
            mask = np.asarray(entry["lead_mask"], dtype=np.float32)
            if not np.isfinite(values[mask.astype(bool)]).all():
                raise ValueError("trusted fallback active signal contains nonfinite values")
            copied = int(stop) - int(start)
            self.authenticated_record_reads += 1
            self.max_slice_samples = max(self.max_slice_samples, copied)
            self.bytes_copied += 8 * copied * 4
            return values, mask.copy(), str(entry["edf_sha256"])

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "schema_version": "convnext1d_streaming_fallback_source_v3",
                "manifest_sha256": self.manifest_sha256,
                "scope": self.scope,
                "promotable": self.promotable,
                "records": len(self._entries),
                "authenticated_record_reads": int(self.authenticated_record_reads),
                "max_slice_samples": int(self.max_slice_samples),
                "bytes_copied": int(self.bytes_copied),
                "open_mmaps": 0,
                "closed": bool(self._closed),
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def __enter__(self) -> "TrustedFallbackRawSourceV3":
        if self._closed:
            raise RuntimeError("trusted fallback source is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class StreamingHybridSignalSourceV3:
    """Dispatch packed records and trusted fallback records without full copies."""

    def __init__(
        self,
        base_source: object,
        *,
        base_record_codes: set[int],
        base_edf_sha256: Mapping[int, str],
        fallback_source: TrustedFallbackRawSourceV3,
    ) -> None:
        base_codes = {int(value) for value in base_record_codes}
        if (
            not base_codes
            or set(int(value) for value in base_edf_sha256) != base_codes
            or base_codes & set(fallback_source.record_codes)
        ):
            raise ValueError("streaming hybrid source record universes are invalid")
        self.base_source = base_source
        self.base_record_codes = frozenset(base_codes)
        self.base_edf_sha256 = {
            int(code): _full_sha256(value, "packed EDF fingerprint")
            for code, value in base_edf_sha256.items()
        }
        self.fallback_source = fallback_source
        self.base_slice_reads = 0
        self.max_slice_samples = 0
        self._closed = False

    def read_slice(
        self, record: Mapping[str, object], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, str]:
        if self._closed:
            raise RuntimeError("streaming hybrid source is closed")
        code = int(record["record_code"])
        if code not in self.base_record_codes:
            values, mask, digest = self.fallback_source.read_slice(record, start, stop)
        else:
            key = (str(record["patient_id"]), str(record["record_id"]))
            values = self.base_source.read_slice(key, int(start), int(stop))
            try:
                mask = np.asarray(self.base_source.lead_masks[key], dtype=np.float32)
            except KeyError:
                raise ValueError("packed lead mask is missing") from None
            digest = self.base_edf_sha256[code]
            self.base_slice_reads += 1
        copied = int(stop) - int(start)
        self.max_slice_samples = max(self.max_slice_samples, copied)
        return np.asarray(values, dtype=np.float32), np.asarray(mask, dtype=np.float32).copy(), digest

    def read_record(self, _record: Mapping[str, object]):
        raise RuntimeError("v3 streaming source forbids whole-record reads")

    def snapshot(self) -> dict[str, object]:
        return {
            "schema_version": "convnext1d_streaming_hybrid_source_v3",
            "base_records": len(self.base_record_codes),
            "fallback_records": len(self.fallback_source.record_codes),
            "base_slice_reads": int(self.base_slice_reads),
            "max_slice_samples": int(self.max_slice_samples),
            "fallback": self.fallback_source.snapshot(),
        }

    def close(self) -> None:
        if not self._closed:
            close = getattr(self.base_source, "close", None)
            if callable(close):
                close()
            self.fallback_source.close()
            self._closed = True

    def __enter__(self) -> "StreamingHybridSignalSourceV3":
        if self._closed:
            raise RuntimeError("streaming hybrid source is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["StreamingHybridSignalSourceV3", "TrustedFallbackRawSourceV3"]
