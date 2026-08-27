"""Contemporaneous provenance capture for ConvNeXt1D v3 runs.

The snapshot is taken before model training or scoring.  Failure evidence keeps
those start-time digests and independently records the state observed while the
failure artifact is being assembled, making later source drift explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Mapping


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


def _normalize_paths(
    paths: Mapping[str, str | Path], context: str
) -> dict[str, Path]:
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError(f"{context} paths must be a nonempty mapping")
    result: dict[str, Path] = {}
    resolved: set[Path] = set()
    for raw_name, raw_path in sorted(paths.items()):
        name = str(raw_name)
        path = Path(raw_path).resolve()
        if not name or name in result or not path.is_file() or path in resolved:
            raise ValueError(f"{context} paths are invalid or aliased")
        result[name] = path
        resolved.add(path)
    return result


def _hash_paths(paths: Mapping[str, Path]) -> dict[str, str]:
    return {name: _file_sha256(path) for name, path in sorted(paths.items())}


@dataclass(frozen=True)
class FrozenRunProvenanceV3:
    code_paths: Mapping[str, str]
    source_paths: Mapping[str, str]
    code_sha256_at_start: Mapping[str, str]
    source_sha256_at_start: Mapping[str, str]
    trusted_cache_manifest_path: str
    trusted_cache_manifest_sha256: str


def freeze_run_provenance_v3(
    *,
    code_paths: Mapping[str, str | Path],
    source_paths: Mapping[str, str | Path],
    trusted_cache_manifest_path: str | Path,
    expected_cache_manifest_sha256: str,
) -> FrozenRunProvenanceV3:
    """Hash all declared dependencies before computation starts."""

    normalized_code = _normalize_paths(code_paths, "code")
    normalized_source = _normalize_paths(source_paths, "source")
    if set(normalized_code.values()) & set(normalized_source.values()):
        raise ValueError("code and source provenance paths must not alias")
    cache_path = Path(trusted_cache_manifest_path).resolve()
    if not cache_path.is_file():
        raise ValueError("trusted cache manifest is missing")
    expected = _full_sha256(
        expected_cache_manifest_sha256, "trusted cache manifest fingerprint"
    )
    observed = _file_sha256(cache_path)
    if observed != expected:
        raise ValueError("trusted cache manifest fingerprint mismatch")
    return FrozenRunProvenanceV3(
        code_paths={name: str(path) for name, path in normalized_code.items()},
        source_paths={name: str(path) for name, path in normalized_source.items()},
        code_sha256_at_start=_hash_paths(normalized_code),
        source_sha256_at_start=_hash_paths(normalized_source),
        trusted_cache_manifest_path=str(cache_path),
        trusted_cache_manifest_sha256=expected,
    )


def _assert_same_declared_paths(
    declared: Mapping[str, str],
    observed: Mapping[str, str | Path],
    context: str,
) -> dict[str, Path]:
    normalized = _normalize_paths(observed, context)
    expected = {name: str(Path(path).resolve()) for name, path in declared.items()}
    actual = {name: str(path) for name, path in normalized.items()}
    if actual != expected:
        raise ValueError(f"{context} provenance path set changed after start")
    return normalized


def build_failure_evidence_v3(
    frozen: FrozenRunProvenanceV3,
    error: BaseException,
    *,
    code_paths: Mapping[str, str | Path],
    source_paths: Mapping[str, str | Path],
    resource: Mapping[str, object] | None,
    elapsed_seconds: float,
) -> dict[str, object]:
    """Return JSON-safe failure evidence without replacing start-time hashes."""

    if not isinstance(frozen, FrozenRunProvenanceV3):
        raise TypeError("failure evidence requires a frozen v3 provenance snapshot")
    if not isinstance(error, BaseException):
        raise TypeError("failure evidence requires the triggering exception")
    elapsed = float(elapsed_seconds)
    if elapsed < 0 or elapsed != elapsed or elapsed in (float("inf"), float("-inf")):
        raise ValueError("failure elapsed time must be finite and nonnegative")
    normalized_code = _assert_same_declared_paths(
        frozen.code_paths, code_paths, "code"
    )
    normalized_source = _assert_same_declared_paths(
        frozen.source_paths, source_paths, "source"
    )
    code_at_failure = _hash_paths(normalized_code)
    source_at_failure = _hash_paths(normalized_source)
    cache_path = Path(frozen.trusted_cache_manifest_path)
    try:
        cache_at_failure = _file_sha256(cache_path)
    except OSError:
        cache_at_failure = None
    drift = (
        code_at_failure != dict(frozen.code_sha256_at_start)
        or source_at_failure != dict(frozen.source_sha256_at_start)
        or cache_at_failure != frozen.trusted_cache_manifest_sha256
    )
    return {
        "schema_version": "convnext1d_end_to_end_failure_evidence_v3",
        "error_type": type(error).__name__,
        "error_message": str(error),
        "elapsed_seconds": elapsed,
        "code_paths": dict(frozen.code_paths),
        "source_paths": dict(frozen.source_paths),
        "code_sha256_at_start": dict(frozen.code_sha256_at_start),
        "source_sha256_at_start": dict(frozen.source_sha256_at_start),
        "trusted_cache_manifest_path": frozen.trusted_cache_manifest_path,
        "trusted_cache_manifest_sha256": frozen.trusted_cache_manifest_sha256,
        "code_sha256_at_failure": code_at_failure,
        "source_sha256_at_failure": source_at_failure,
        "trusted_cache_manifest_sha256_at_failure": cache_at_failure,
        "code_source_drift_detected": bool(drift),
        "resource": None if resource is None else dict(resource),
    }


__all__ = [
    "FrozenRunProvenanceV3",
    "build_failure_evidence_v3",
    "freeze_run_provenance_v3",
]
