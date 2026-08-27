"""Atomic authenticated EDF fallback cache for the pure ConvNeXt v2 runner."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading
import uuid
from typing import Callable, Mapping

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


def _sha256_text(value: object, context: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{context} must be a complete SHA-256 digest")
    return digest


def _signal_sha256(signal: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(signal, dtype=np.float32).tobytes(order="C")
    ).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class AuthenticatedEDFFallbackCache:
    """Cache one complete causal 50 Hz EDF conversion per missing record.

    Each record is one atomic NPZ bundle.  Identity, shape, signal content,
    lead mask and the original EDF fingerprint are validated on every reuse.
    An existing invalid bundle is rejected and never silently overwritten.
    """

    def __init__(
        self,
        root: str | Path,
        fallback_reader: Callable[[Mapping[str, object]], tuple[np.ndarray, Mapping[str, object]]],
    ) -> None:
        self.root = Path(root).resolve()
        self.records_root = self.root / "records"
        self.records_root.mkdir(parents=True, exist_ok=True)
        if not callable(fallback_reader):
            raise ValueError("fallback cache reader must be callable")
        self.fallback_reader = fallback_reader
        self.cache_hits = 0
        self.cache_misses = 0
        self.bytes_read = 0
        self.bytes_written = 0
        self._bundle_sha256: dict[int, str] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _record_contract(record: Mapping[str, object]) -> tuple[int, str, str, int]:
        try:
            code = int(record["record_code"])
            patient = str(record["patient_id"])
            record_id = str(record["record_id"])
            windows = int(record["windows"])
            duration = float(record["duration_seconds"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("fallback cache record contract is invalid") from error
        if (
            code < 0
            or not patient
            or not record_id
            or windows <= 0
            or duration != float(windows)
        ):
            raise ValueError("fallback cache record contract is invalid")
        return code, patient, record_id, windows * 50

    def _path(self, code: int) -> Path:
        return self.records_root / f"record-{code:05d}.npz"

    @staticmethod
    def _validated_signal(
        signal: object,
        lead_mask: object,
        expected_samples: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(signal)
        mask = np.asarray(lead_mask)
        if values.dtype != np.dtype("float32") or values.shape != (8, expected_samples):
            raise ValueError("fallback cache signal shape or dtype is invalid")
        if (
            mask.shape != (8,)
            or not np.isin(mask, (0, 1)).all()
            or not bool(mask.any())
        ):
            raise ValueError("fallback cache lead mask is invalid")
        active = mask.astype(bool)
        if not np.isfinite(values[active]).all():
            raise ValueError("fallback cache active signal contains nonfinite values")
        output = np.ascontiguousarray(values, dtype=np.float32)
        output.flags.writeable = False
        return output, np.asarray(mask, dtype=np.uint8)

    def _load(
        self,
        path: Path,
        *,
        code: int,
        patient: str,
        record_id: str,
        expected_samples: int,
    ) -> tuple[np.ndarray, dict[str, object]]:
        try:
            with np.load(path, allow_pickle=False) as bundle:
                if set(bundle.files) != _BUNDLE_KEYS:
                    raise ValueError("fallback cache bundle schema is invalid")
                signal, mask = self._validated_signal(
                    bundle["signal"], bundle["lead_mask"], expected_samples
                )
                observed_code = int(np.asarray(bundle["record_code"]).item())
                observed_samples = int(np.asarray(bundle["samples"]).item())
                observed_patient = str(np.asarray(bundle["patient_id"]).item())
                observed_record = str(np.asarray(bundle["record_id"]).item())
                edf_sha = _sha256_text(
                    np.asarray(bundle["edf_sha256"]).item().decode("ascii"),
                    "fallback cache EDF fingerprint",
                )
                signal_sha = _sha256_text(
                    np.asarray(bundle["signal_sha256"]).item().decode("ascii"),
                    "fallback cache signal fingerprint",
                )
        except ValueError as error:
            if "fallback cache" in str(error):
                raise
            raise ValueError("fallback cache bundle is invalid or corrupt") from error
        except (OSError, EOFError, KeyError, UnicodeError) as error:
            raise ValueError("fallback cache bundle is invalid or corrupt") from error
        if (
            observed_code != code
            or observed_samples != expected_samples
            or observed_patient != patient
            or observed_record != record_id
        ):
            raise ValueError("fallback cache identity or sample contract disagrees")
        if _signal_sha256(signal) != signal_sha:
            raise ValueError("fallback cache signal fingerprint mismatch")
        bundle_sha = _file_sha256(path)
        self._bundle_sha256[code] = bundle_sha
        self.bytes_read += path.stat().st_size
        return np.array(signal, copy=True), {
            "lead_mask": mask.astype(int).tolist(),
            "edf_sha256": edf_sha,
            "cache_bundle_sha256": bundle_sha,
        }

    def read(
        self, record: Mapping[str, object]
    ) -> tuple[np.ndarray, dict[str, object]]:
        code, patient, record_id, expected_samples = self._record_contract(record)
        path = self._path(code)
        with self._lock:
            if path.exists():
                result = self._load(
                    path,
                    code=code,
                    patient=patient,
                    record_id=record_id,
                    expected_samples=expected_samples,
                )
                self.cache_hits += 1
                return result
            signal_raw, metadata = self.fallback_reader(record)
            signal, mask = self._validated_signal(
                signal_raw, metadata.get("lead_mask"), expected_samples
            )
            edf_sha = _sha256_text(
                metadata.get("edf_sha256", ""), "fallback EDF fingerprint"
            )
            signal_sha = _signal_sha256(signal)
            temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
            try:
                with temporary.open("xb") as handle:
                    np.savez(
                        handle,
                        signal=np.asarray(signal, dtype=np.float32),
                        lead_mask=np.asarray(mask, dtype=np.uint8),
                        edf_sha256=np.asarray(edf_sha.encode("ascii"), dtype="S64"),
                        signal_sha256=np.asarray(signal_sha.encode("ascii"), dtype="S64"),
                        patient_id=np.asarray(patient),
                        record_id=np.asarray(record_id),
                        record_code=np.asarray(code, dtype="<i8"),
                        samples=np.asarray(expected_samples, dtype="<i8"),
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                if path.exists():
                    raise RuntimeError("fallback cache record appeared during atomic publish")
                temporary.replace(path)
            finally:
                # A failed temporary write is deliberately left with a unique
                # suffix as forensic evidence; it is never mistaken for a bundle.
                pass
            self.cache_misses += 1
            self.bytes_written += path.stat().st_size
            return self._load(
                path,
                code=code,
                patient=patient,
                record_id=record_id,
                expected_samples=expected_samples,
            )

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            bundles = sorted(self.records_root.glob("record-*.npz"))
            return {
                "schema_version": "convnext1d_end_to_end_edf_fallback_cache_v2",
                "root": str(self.root),
                "bundles": len(bundles),
                "total_bytes": int(sum(path.stat().st_size for path in bundles)),
                "cache_hits": int(self.cache_hits),
                "cache_misses": int(self.cache_misses),
                "bytes_read": int(self.bytes_read),
                "bytes_written": int(self.bytes_written),
                "accessed_bundle_sha256": {
                    str(code): digest for code, digest in sorted(self._bundle_sha256.items())
                },
            }


__all__ = ["AuthenticatedEDFFallbackCache"]
