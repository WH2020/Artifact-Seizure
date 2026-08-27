"""Low-RAM train-only storage preparation for ConvNeXt1D confirmation.

Phase one deliberately stops before XGBoost fitting.  It converts the compressed
80-D train archive into bounded-memory column files and provides a strictly
causal 50 Hz Ceribell8 resampler/EDF smoke interface.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import hashlib
import io
import json
import math
import os
import shutil
import signal
import subprocess
import struct
import sys
import threading
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator, Mapping, Sequence

import numpy as np
from scipy.signal import firwin, lfilter

from optimized_pipeline.postprocessing import (
    AlarmConfig,
    Interval,
    _merge_intervals,
    _positive_runs,
    build_alarm_intervals,
    causal_vote,
)
from optimized_pipeline.metrics import event_metrics, probability_metrics, window_metrics
from optimized_pipeline.selection import _choose_candidate


CERIBELL8_CHANNELS = (
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
)
CERIBELL8_ELECTRODE_PAIRS = (
    ("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
    ("FP2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
)
STORE_FORMAT_VERSION = 1
FROZEN_TRAIN_ROWS = 3_278_444
MAX_NPY_HEADER_BYTES = 64 * 1024
MAX_NPY_DTYPE_ITEMSIZE = 256
MAX_NPY_PAYLOAD_BYTES = 4 * 1024 * 1024 * 1024
FROZEN_SOURCE_SHA256 = {
    "train_npz": "afa0f8dff987ca6d8aa9b9ccb6c6042082b7ef10c97652e8da20d39d522abe28",
    "train_audit": "1e4a1062fc137953e8274cab6915eca7462db553b8945d58af943ca00a9aa1c8",
    "fold_manifest": "313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083",
}
FROZEN_TRAIN_EVENTS_SHA256 = (
    "658c74269e23ba72be3459c7bec8d3befc1d7d4550c60b0bc45f2be1ecd67795"
)
FROZEN_NESTED_STAGE_MANIFEST_SHA256 = (
    "1301edffc17418b589c36b2fa06c7549ce6e3ae36a67daf03d633f526d02a0e2"
)
FROZEN_TRAIN_DURATIONS_SHA256 = (
    "f41ea429ae61c01e499973fe7eada72af48c5e535fff50125f1701e87c89cc53"
)
FROZEN_DIAGNOSTIC_CANDIDATE_PLAN_SHA256 = (
    "dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702"
)
TRAIN_EVENT_COLUMNS = (
    "split",
    "patient_token",
    "patient_id",
    "record_id",
    "event_ordinal",
    "start_seconds",
    "stop_seconds",
    "duration_seconds",
    "record_coverage",
    "event_class",
)


def _sha256(path: str | Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _normalized_absolute_path_text(path: str | Path) -> str:
    """Normalize a path without touching a possibly offline UNC share."""

    return os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(path))))


def _read_exact(stream, size: int) -> bytes:
    parts = bytearray(size)
    view = memoryview(parts)
    offset = 0
    while offset < size:
        count = stream.readinto(view[offset:])
        if not count:
            raise ValueError("compressed NPY member ended before its declared payload")
        offset += count
    return bytes(parts)


class NpyZipMemberReader:
    """Read C-order NPY rows directly from one compressed NPZ member."""

    def __init__(self, archive_path: str | Path, member_name: str) -> None:
        self.archive_path = Path(archive_path)
        self.member_name = str(member_name)
        self._archive = None
        self._stream = None
        self.shape: tuple[int, ...] = ()
        self.dtype = np.dtype("u1")
        self.fortran_order = False
        self._payload_bytes = 0

    def __enter__(self) -> "NpyZipMemberReader":
        try:
            self._archive = zipfile.ZipFile(self.archive_path, "r")
            info = self._archive.getinfo(self.member_name)
            self._stream = self._archive.open(info, "r")
            if _read_exact(self._stream, 6) != b"\x93NUMPY":
                raise ValueError(f"invalid NPY magic for {self.member_name}")
            major, _minor = _read_exact(self._stream, 2)
            if major == 1:
                header_length = struct.unpack("<H", _read_exact(self._stream, 2))[0]
            elif major in (2, 3):
                header_length = struct.unpack("<I", _read_exact(self._stream, 4))[0]
            else:
                raise ValueError(f"unsupported NPY version for {self.member_name}")
            if header_length <= 0 or header_length > MAX_NPY_HEADER_BYTES:
                raise ValueError(f"unsafe NPY header size for {self.member_name}")
            encoding = "utf-8" if major == 3 else "latin1"
            header = ast.literal_eval(
                _read_exact(self._stream, header_length).decode(encoding).strip()
            )
            if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
                raise ValueError(f"unexpected NPY header for {self.member_name}")
            self.dtype = np.dtype(header["descr"])
            if not isinstance(header["shape"], tuple) or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in header["shape"]
            ):
                raise ValueError(f"unsafe shape for {self.member_name}")
            self.shape = tuple(header["shape"])
            self.fortran_order = bool(header["fortran_order"])
            if (
                self.dtype.hasobject
                or self.dtype.itemsize > MAX_NPY_DTYPE_ITEMSIZE
                or self.fortran_order
                or any(value < 0 for value in self.shape)
            ):
                raise ValueError(f"unsafe dtype/order/shape for {self.member_name}")
            elements = math.prod(self.shape) if self.shape else 1
            self._payload_bytes = elements * self.dtype.itemsize
            if self._payload_bytes > MAX_NPY_PAYLOAD_BYTES:
                raise ValueError(f"NPY member payload exceeds safety limit: {self.member_name}")
            return self
        except KeyError as error:
            self.__exit__(None, None, None)
            raise ValueError(f"NPZ member is missing: {self.member_name}") from error
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._stream is not None:
            self._stream.close()
        if self._archive is not None:
            self._archive.close()

    def iter_rows(self, block_rows: int, limit_rows: int | None = None) -> Iterator[np.ndarray]:
        if self._stream is None or not self.shape:
            raise ValueError("iter_rows requires an open non-scalar NPY member")
        if block_rows <= 0:
            raise ValueError("block_rows must be positive")
        rows = self.shape[0] if limit_rows is None else min(self.shape[0], int(limit_rows))
        if rows < 0:
            raise ValueError("limit_rows cannot be negative")
        trailing = self.shape[1:]
        row_elements = int(np.prod(trailing, dtype=np.int64)) if trailing else 1
        row_bytes = row_elements * self.dtype.itemsize
        consumed = 0
        while consumed < rows:
            count = min(block_rows, rows - consumed)
            payload = _read_exact(self._stream, count * row_bytes)
            array = np.frombuffer(payload, dtype=self.dtype, count=count * row_elements)
            yield array.reshape((count, *trailing))
            consumed += count
        if limit_rows is None and self._stream.read(1) != b"":
            raise ValueError(f"NPY member has trailing payload: {self.member_name}")

    def read_scalar(self):
        if self._stream is None or self.shape != ():
            raise ValueError("read_scalar requires an open scalar NPY member")
        if self._payload_bytes > 4096:
            raise ValueError("scalar member exceeds safety limit")
        value = np.frombuffer(_read_exact(self._stream, self._payload_bytes), dtype=self.dtype)[0]
        if self._stream.read(1) != b"":
            raise ValueError(f"scalar NPY member has trailing payload: {self.member_name}")
        return value.item() if hasattr(value, "item") else value


class _PeakRSSMonitor:
    def __init__(self, interval_seconds: float = 0.01) -> None:
        try:
            import psutil
        except ImportError as error:
            raise RuntimeError("psutil is required for sampled peak RSS reporting") from error
        self._process = psutil.Process(os.getpid())
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self.start_rss = int(self._process.memory_info().rss)
        self.peak_rss = self.start_rss
        self._running = False

    def _sample(self) -> None:
        while not self._stop.wait(self._interval):
            self.peak_rss = max(self.peak_rss, int(self._process.memory_info().rss))

    def __enter__(self):
        if self._running:
            raise RuntimeError("RSS monitor is already running")
        self._running = True
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if not self._running:
            return
        self.peak_rss = max(self.peak_rss, int(self._process.memory_info().rss))
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.end_rss = int(self._process.memory_info().rss)
        self.peak_rss = max(self.peak_rss, self.end_rss)
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def report(self) -> dict[str, int | str]:
        return {
            "rss_start_bytes": self.start_rss,
            "rss_end_bytes": self.end_rss,
            "sampled_peak_rss_bytes": self.peak_rss,
            "sampled_peak_rss_delta_bytes": max(0, self.peak_rss - self.start_rss),
            "rss_measurement": "psutil_sampled_process_rss_10ms",
        }


@dataclass(frozen=True)
class PackedSignalBuildConfig:
    sample_rate_hz: int = 50
    channels: int = 8
    max_shard_bytes: int = 256 * 1024 * 1024
    max_sampled_peak_rss_delta_bytes: int = 512 * 1024 * 1024
    max_open_mmaps: int = 32
    min_free_margin_bytes: int = 512 * 1024 * 1024

    def __post_init__(self) -> None:
        for name in (
            "sample_rate_hz", "channels", "max_shard_bytes",
            "max_sampled_peak_rss_delta_bytes", "max_open_mmaps",
            "min_free_margin_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.sample_rate_hz != 50 or self.channels != 8:
            raise ValueError("packed signals require exactly 8 channels at 50 Hz")
        if not 0 < self.max_shard_bytes <= 256 * 1024 * 1024:
            raise ValueError("packed shard bytes must be in (0, 256 MiB]")
        if self.max_sampled_peak_rss_delta_bytes <= 0 or self.max_open_mmaps <= 0:
            raise ValueError("packed resource limits must be positive")


_OFFICIAL_PACKED_SCOPE_TOKEN = object()


def _write_fsync_bytes(path: Path, payload: bytes) -> None:
    with path.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _copy_file_fsync(source: Path, target: Path, chunk_bytes: int = 4 * 1024 * 1024) -> None:
    """Copy one artifact without materializing it and durably flush the target."""

    with source.open("rb") as input_stream, target.open("xb") as output_stream:
        while True:
            block = input_stream.read(chunk_bytes)
            if not block:
                break
            output_stream.write(block)
        output_stream.flush()
        os.fsync(output_stream.fileno())


def _packed_union_sha256(records: Sequence[Mapping[str, object]]) -> str:
    identities = [
        f"{str(row['patient_id'])}\0{str(row['record_id'])}"
        for row in sorted(records, key=lambda value: int(value["record_code"]))
    ]
    return hashlib.sha256(_canonical_json_bytes(identities)).hexdigest()


def _build_packed_signal_shards_from_records(
    records: Sequence[Mapping[str, object]],
    output_dir: str | Path,
    *,
    reader: Callable[[Mapping[str, object]], tuple[np.ndarray, Mapping[str, object]]],
    source_snapshot: Mapping[str, object],
    config: PackedSignalBuildConfig = PackedSignalBuildConfig(),
    final_source_validator: Callable[[], None] | None = None,
    _artifact_scope: str,
    _staging_dir: Path | None = None,
    _official_scope_token: object | None = None,
    _parent_resource_monitor: _PeakRSSMonitor | None = None,
) -> dict[str, object]:
    """Atomically pack complete candidate-bearing records into bounded raw shards.

    This low-level primitive deliberately accepts an injected reader so synthetic
    tests exercise the exact writer.  The official wrapper is responsible for
    authenticating the candidate union and binding every row to the train audit.
    """

    allowed_private_scopes = {
        "non_promotable_diagnostic_packed_signals_v1",
        "non_promotable_diagnostic_packed_signals_prefix_smoke_v1",
        "synthetic_packed_signals_test_fixture_v1",
    }
    if _artifact_scope not in allowed_private_scopes:
        raise ValueError("packed signal artifact scope is invalid")
    if (
        _artifact_scope != "synthetic_packed_signals_test_fixture_v1"
        and _official_scope_token is not _OFFICIAL_PACKED_SCOPE_TOKEN
    ):
        raise ValueError("official packed scope requires the private official builder")
    artifact_scope = _artifact_scope
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError("packed signal output already exists")
    if not records:
        raise ValueError("packed signal record union must be nonempty")
    normalized = [dict(row) for row in records]
    actual_codes = [int(row.get("record_code", -1)) for row in normalized]
    if (
        any(code < 0 or code > np.iinfo(np.uint16).max for code in actual_codes)
        or any(right <= left for left, right in zip(actual_codes, actual_codes[1:]))
    ):
        raise ValueError("packed records must use a unique increasing record-code union")
    patient_ids: dict[int, str] = {}
    record_ids: set[str] = set()
    estimated_bytes = 0
    for row in normalized:
        patient_code = row.get("patient_code")
        if isinstance(patient_code, bool) or not isinstance(patient_code, int) or patient_code < 0:
            raise ValueError("packed patient code is invalid")
        patient_id = str(row.get("patient_id", ""))
        record_id = str(row.get("record_id", ""))
        duration = float(row.get("duration_seconds", float("nan")))
        if (
            not patient_id or not record_id or record_id in record_ids
            or not np.isfinite(duration) or duration <= 0
            or duration * config.sample_rate_hz != round(duration * config.sample_rate_hz)
        ):
            raise ValueError("packed record identity or duration is invalid")
        if patient_code in patient_ids and patient_ids[patient_code] != patient_id:
            raise ValueError("packed patient code aliases multiple identities")
        patient_ids[patient_code] = patient_id
        record_ids.add(record_id)
        record_bytes = int(round(duration * config.sample_rate_hz)) * config.channels * 4
        if record_bytes > config.max_shard_bytes:
            raise ValueError("one packed record exceeds the shard size limit")
        estimated_bytes += record_bytes
    if any(code > np.iinfo(np.uint16).max for code in patient_ids):
        raise ValueError("packed patient codes exceed uint16")
    output.parent.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(output.parent)
    required_free = estimated_bytes + int(config.min_free_margin_bytes)
    if disk.free < required_free:
        raise ValueError("packed signal disk preflight failed")

    staging = (
        output.parent / f"{output.name}.partial-{uuid.uuid4().hex}"
        if _staging_dir is None else Path(_staging_dir)
    )
    failed = Path(str(staging) + ".FAILED")
    if _staging_dir is None:
        staging.mkdir()
    elif (
        not staging.is_dir()
        or staging.parent.resolve() != output.parent.resolve()
        or any(staging.iterdir())
    ):
        raise ValueError("official packed staging is invalid or not empty")
    started = time.perf_counter()
    resource: dict[str, object] | None = None
    active_stream = None
    monitor: _PeakRSSMonitor | None = None
    monitor_running = False
    try:
        packed = staging / "packed"
        packed.mkdir()
        patient_code = np.empty(len(normalized), dtype="<u2")
        record_code = np.empty(len(normalized), dtype="<u2")
        shard_id = np.empty(len(normalized), dtype="<u2")
        byte_offset = np.empty(len(normalized), dtype="<u8")
        samples = np.empty(len(normalized), dtype="<u4")
        lead_mask = np.empty((len(normalized), config.channels), dtype="u1")
        shards: list[dict[str, object]] = []
        source_rows: list[dict[str, object]] = []
        current_id = -1
        current_bytes = 0
        current_records = 0
        current_path: Path | None = None

        def close_shard() -> None:
            nonlocal active_stream, current_records
            if active_stream is None or current_path is None:
                return
            active_stream.flush()
            os.fsync(active_stream.fileno())
            active_stream.close()
            active_stream = None
            shards.append({
                "shard_id": current_id,
                "path": current_path.relative_to(staging).as_posix(),
                "sha256": _sha256(current_path),
                "size_bytes": current_path.stat().st_size,
                "records": current_records,
            })

        monitor = _PeakRSSMonitor()
        monitor.__enter__()
        monitor_running = True
        for index, row in enumerate(normalized):
                    signal, metadata = reader(row)
                    signal = np.asarray(signal)
                    expected_samples = int(round(float(row["duration_seconds"]) * config.sample_rate_hz))
                    if signal.dtype != np.dtype("float32") or signal.shape != (
                        config.channels, expected_samples
                    ) or not signal.flags.c_contiguous:
                        raise ValueError("packed reader signal must be contiguous float32 (8, samples)")
                    if not np.isfinite(signal).all():
                        raise ValueError("packed reader signal contains nonfinite values")
                    mask = np.asarray(metadata.get("lead_mask"), dtype=np.uint8)
                    if mask.shape != (config.channels,) or not np.isin(mask, (0, 1)).all() or not mask.any():
                        raise ValueError("packed reader lead mask is invalid")
                    digest = str(metadata.get("edf_sha256", "")).lower()
                    if len(digest) != 64 or any(value not in "0123456789abcdef" for value in digest):
                        raise ValueError("packed reader EDF SHA-256 is invalid")
                    record_bytes = int(signal.nbytes)
                    if active_stream is None or current_bytes + record_bytes > config.max_shard_bytes:
                        close_shard()
                        current_id += 1
                        current_bytes = 0
                        current_records = 0
                        current_path = packed / f"signals-{current_id:03d}.raw"
                        active_stream = current_path.open("wb")
                    assert active_stream is not None
                    offset = current_bytes
                    active_stream.write(memoryview(signal).cast("B"))
                    current_bytes += record_bytes
                    current_records += 1
                    patient_code[index] = int(row["patient_code"])
                    record_code[index] = int(row["record_code"])
                    shard_id[index] = current_id
                    byte_offset[index] = offset
                    samples[index] = expected_samples
                    lead_mask[index] = mask
                    source_rows.append({
                        "patient_code": int(row["patient_code"]),
                        "record_code": int(row["record_code"]),
                        "patient_id": str(row["patient_id"]),
                        "record_id": str(row["record_id"]),
                        "edf_sha256": digest,
                        "samples": expected_samples,
                        "lead_mask": mask.tolist(),
                        "shard_id": current_id,
                        "byte_offset": offset,
                    })
        close_shard()
        artifacts: dict[str, str] = {}
        descriptors: dict[str, dict[str, object]] = {}
        for name, array in (
            ("patient_code", patient_code), ("record_code", record_code),
            ("shard_id", shard_id), ("byte_offset", byte_offset),
            ("samples", samples), ("lead_mask", lead_mask),
        ):
            target = staging / f"{name}.npy"
            np.save(target, array, allow_pickle=False)
            with target.open("rb+") as stream:
                stream.flush()
                os.fsync(stream.fileno())
            digest = _sha256(target)
            relative = target.relative_to(staging).as_posix()
            artifacts[relative] = digest
            descriptors[name] = {
                "path": relative, "sha256": digest,
                "size_bytes": target.stat().st_size,
                "dtype": array.dtype.str,
                "shape": list(array.shape),
            }
        source_index_path = staging / "source_index.json"
        _write_fsync_bytes(source_index_path, _canonical_json_bytes(source_rows))
        artifacts[source_index_path.name] = _sha256(source_index_path)
        for shard in shards:
            artifacts[str(shard["path"])] = str(shard["sha256"])
        for relative, digest in artifacts.items():
            if _sha256(staging / relative) != digest:
                raise RuntimeError("packed signal artifact changed before publication")
        if final_source_validator is not None:
            final_source_validator()
        monitor.__exit__(None, None, None)
        monitor_running = False
        resource = dict(monitor.report())
        resource.update({
            "max_sampled_peak_rss_delta_bytes": config.max_sampled_peak_rss_delta_bytes,
            "passed": int(resource["sampled_peak_rss_delta_bytes"])
            <= config.max_sampled_peak_rss_delta_bytes,
        })
        if resource["passed"] is not True:
            raise RuntimeError("packed signal resource gate failed")
        elapsed = time.perf_counter() - started
        manifest = {
            "schema_version": "packed_signal_shards_v1",
            "scope": artifact_scope,
            "promotable": False,
            "source_split": "train",
            "sample_rate_hz": config.sample_rate_hz,
            "channels": config.channels,
            "max_shard_bytes": config.max_shard_bytes,
            "record_count": len(normalized),
            "record_union_sha256": _packed_union_sha256(normalized),
            "index_columns": descriptors,
            "shards": shards,
            "source_index": {
                "path": source_index_path.name,
                "sha256": artifacts[source_index_path.name],
                "records": len(source_rows),
            },
            "source_snapshot": dict(source_snapshot),
            "config": asdict(config),
            "artifacts_sha256": artifacts,
            "disk_preflight": {
                "estimated_signal_bytes": estimated_bytes,
                "required_free_bytes": required_free,
                "observed_free_bytes": int(disk.free),
                "passed": True,
            },
            "resource": resource,
            "elapsed_seconds": elapsed,
        }
        manifest_path = staging / "packed_signal_manifest.json"
        _write_fsync_bytes(manifest_path, _canonical_json_bytes(manifest))
        provisional_manifest_sha = _sha256(manifest_path)
        final_monitor = _PeakRSSMonitor()
        try:
            with final_monitor:
                for relative, digest in artifacts.items():
                    if _sha256(staging / relative) != digest:
                        raise RuntimeError("packed signal artifact changed before publication")
                if _sha256(manifest_path) != provisional_manifest_sha:
                    raise RuntimeError("packed signal manifest changed before publication")
                if final_source_validator is not None:
                    final_source_validator()
        finally:
            final_resource = final_monitor.report()
            resource["rss_end_bytes"] = int(final_resource["rss_end_bytes"])
            resource["sampled_peak_rss_bytes"] = max(
                int(resource["sampled_peak_rss_bytes"]),
                int(final_resource["sampled_peak_rss_bytes"]),
            )
            resource["sampled_peak_rss_delta_bytes"] = max(
                0,
                int(resource["sampled_peak_rss_bytes"])
                - int(resource["rss_start_bytes"]),
            )
            resource["rss_measurement"] = "psutil_sampled_process_rss_10ms_two_phase"
            resource["passed"] = (
                int(resource["sampled_peak_rss_delta_bytes"])
                <= config.max_sampled_peak_rss_delta_bytes
            )
        if resource["passed"] is not True:
            raise RuntimeError("packed signal final verification resource gate failed")
        if _parent_resource_monitor is not None:
            if not _parent_resource_monitor.is_running:
                raise RuntimeError("official packed parent RSS monitor stopped early")
            _parent_resource_monitor.__exit__(None, None, None)
            parent_resource = _parent_resource_monitor.report()
            resource["rss_start_bytes"] = int(parent_resource["rss_start_bytes"])
            resource["rss_end_bytes"] = int(parent_resource["rss_end_bytes"])
            resource["sampled_peak_rss_bytes"] = max(
                int(resource["sampled_peak_rss_bytes"]),
                int(parent_resource["sampled_peak_rss_bytes"]),
            )
            resource["sampled_peak_rss_delta_bytes"] = max(
                0,
                int(resource["sampled_peak_rss_bytes"])
                - int(resource["rss_start_bytes"]),
            )
            resource["rss_measurement"] = (
                "psutil_sampled_process_rss_10ms_official_parent_plus_two_phase"
            )
            resource["passed"] = (
                int(resource["sampled_peak_rss_delta_bytes"])
                <= config.max_sampled_peak_rss_delta_bytes
            )
            if resource["passed"] is not True:
                raise RuntimeError("official packed parent resource gate failed")
        manifest["resource"] = resource
        manifest["elapsed_seconds"] = time.perf_counter() - started
        _write_fsync_bytes(manifest_path, _canonical_json_bytes(manifest))
        manifest_sha = _sha256(manifest_path)
        os.replace(staging, output)
        return {
            "passed": True,
            "scope": manifest["scope"],
            "promotable": False,
            "records": len(normalized),
            "shards": len(shards),
            "signal_bytes": estimated_bytes,
            "packed_signal_manifest_sha256": manifest_sha,
            "resource": resource,
        }
    except Exception as error:
        if monitor is not None and monitor_running:
            monitor.__exit__(type(error), error, error.__traceback__)
            monitor_running = False
            resource = dict(monitor.report())
            resource.update({
                "max_sampled_peak_rss_delta_bytes": config.max_sampled_peak_rss_delta_bytes,
                "passed": int(resource["sampled_peak_rss_delta_bytes"])
                <= config.max_sampled_peak_rss_delta_bytes,
            })
        if active_stream is not None:
            active_stream.close()
        if staging.exists():
            failure = {
                "passed": False,
                "scope": artifact_scope,
                "error_type": type(error).__name__,
                "error": str(error),
                "resource": resource,
            }
            _write_fsync_bytes(staging / "FAILED.json", _canonical_json_bytes(failure))
            os.replace(staging, failed)
        raise


def build_packed_signal_shards_from_records(
    records: Sequence[Mapping[str, object]],
    output_dir: str | Path,
    *,
    reader: Callable[[Mapping[str, object]], tuple[np.ndarray, Mapping[str, object]]],
    source_snapshot: Mapping[str, object],
    config: PackedSignalBuildConfig = PackedSignalBuildConfig(),
    final_source_validator: Callable[[], None] | None = None,
) -> dict[str, object]:
    """Synthetic-only injected writer; it can never claim an official scope."""

    return _build_packed_signal_shards_from_records(
        records, output_dir, reader=reader, source_snapshot=source_snapshot,
        config=config, final_source_validator=final_source_validator,
        _artifact_scope="synthetic_packed_signals_test_fixture_v1",
    )


def _load_json_object(path: str | Path, context: str) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    return value


def candidate_bitmap_from_threshold(
    seizure_probability: Sequence[float] | np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Return the frozen causal v1 candidate rule: current score >= threshold."""

    scores = np.asarray(seizure_probability)
    if scores.ndim != 1 or not np.issubdtype(scores.dtype, np.number):
        raise ValueError("candidate scores must be a one-dimensional numeric array")
    if not np.isfinite(scores).all():
        raise ValueError("candidate scores must be finite")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as error:
        raise ValueError("candidate threshold must be finite and in [0, 1]") from error
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("candidate threshold must be finite and in [0, 1]")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("candidate scores must be probabilities in [0, 1]")
    return np.asarray(scores >= threshold, dtype=np.uint8)


def load_overlap_only_train_events(
    events_csv: str | Path,
    *,
    expected_sha256: str = FROZEN_TRAIN_EVENTS_SHA256,
    allowed_patients: set[str],
    record_durations: Mapping[str, float],
    record_patient_ids: Mapping[str, str] | None = None,
    allow_non_frozen_sources: bool = False,
) -> list[Interval]:
    """Load the frozen raw train event truth and merge overlaps, never positive gaps."""

    path = Path(events_csv)
    if not path.is_file():
        raise ValueError("train event truth CSV is missing")
    if (
        not allow_non_frozen_sources
        and expected_sha256 != FROZEN_TRAIN_EVENTS_SHA256
    ):
        raise ValueError("formal event truth requires the frozen expected fingerprint")
    before = _file_state(path)
    source_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(source_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError("train event truth fingerprint mismatch")
    if not allowed_patients or any(
        not isinstance(patient, str) or not patient for patient in allowed_patients
    ):
        raise ValueError("allowed patient universe must be non-empty")
    durations = _stable_durations(record_durations)
    if not durations or any(
        not math.isfinite(value) or value <= 0.0 for value in durations.values()
    ):
        raise ValueError("record duration universe must be finite and positive")
    record_patients = (
        None
        if record_patient_ids is None
        else {str(key): str(value) for key, value in record_patient_ids.items()}
    )
    if not allow_non_frozen_sources and (
        record_patients is None or set(record_patients) != set(durations)
    ):
        raise ValueError("formal event truth requires complete record/patient binding")
    rows: list[tuple[str, str, int, float, float]] = []
    with io.StringIO(source_bytes.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != TRAIN_EVENT_COLUMNS:
            raise ValueError("train event truth columns are not the frozen schema")
        for line_number, row in enumerate(reader, start=2):
            if row.get("split") != "train":
                raise ValueError("event truth must contain train rows only")
            patient = str(row.get("patient_id", ""))
            record = str(row.get("record_id", ""))
            token = str(row.get("patient_token", ""))
            if (
                patient not in allowed_patients
                or record not in durations
                or (record_patients is not None and record_patients.get(record) != patient)
                or not token
                or patient != f"tusz::{token}"
            ):
                raise ValueError(
                    f"event truth row {line_number} is outside the frozen identity universe"
                )
            try:
                ordinal = int(row["event_ordinal"])
                start = float(row["start_seconds"])
                stop = float(row["stop_seconds"])
                duration = float(row["duration_seconds"])
                coverage = float(row["record_coverage"])
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"event truth row {line_number} is not numeric") from error
            if (
                ordinal < 1
                or not np.isfinite([start, stop, duration, coverage]).all()
                or start < 0.0
                or stop <= start
                or stop > durations[record] + 1e-9
                or abs((stop - start) - duration) > 1e-6
                or coverage < 0.0
                or coverage > 1.0
                or abs(coverage - duration / durations[record]) > 1e-6
                or str(row.get("event_class", ""))
                not in {"regular", "short", "near_full_record"}
            ):
                raise ValueError(f"event truth row {line_number} has an invalid interval")
            rows.append((patient, record, ordinal, start, stop))
    if not rows:
        raise ValueError("train event truth must not be empty")
    if len({(patient, record, ordinal) for patient, record, ordinal, _, _ in rows}) != len(rows):
        raise ValueError("train event truth contains duplicate event ordinals")
    ordinals_by_record: dict[str, list[int]] = {}
    for _patient, record, ordinal, _start, _stop in rows:
        ordinals_by_record.setdefault(record, []).append(ordinal)
    if any(
        sorted(ordinals) != list(range(1, len(ordinals) + 1))
        for ordinals in ordinals_by_record.values()
    ):
        raise ValueError("train event ordinals must be contiguous within each record")
    rows.sort(key=lambda value: (value[1], value[3], value[4], value[2]))
    merged: list[Interval] = []
    for _patient, record, _ordinal, start, stop in rows:
        interval = Interval(record, start, stop)
        if (
            merged
            and merged[-1].record_id == record
            and interval.start_seconds <= merged[-1].end_seconds
        ):
            previous = merged[-1]
            merged[-1] = Interval(
                record,
                previous.start_seconds,
                max(previous.end_seconds, interval.end_seconds),
            )
        else:
            merged.append(interval)
    if _file_state(path) != before or _sha256(path) != actual_sha:
        raise ValueError("train event truth changed during validation")
    return merged


@dataclass(frozen=True)
class CandidatePlanConfig:
    window_seconds: float = 1.0
    minimum_event_sensitivity: float = 0.8
    maximum_alarm_duty_cycle: float = 0.1
    early_detection_tolerance_seconds: float = 30.0
    seizure_thresholds: tuple[float, ...] = (
        0.0005, 0.00075, 0.001, 0.0015, 0.002, 0.003, 0.004,
        0.005, 0.006, 0.008, 0.01, 0.015, 0.02, 0.05, 0.1, 0.2,
        0.3, 0.5,
    )
    vote_options: tuple[tuple[int, int], ...] = ((1, 1), (3, 2), (5, 3))
    minimum_alarm_seconds: tuple[float, ...] = (1.0, 2.0)
    merge_gap_seconds: tuple[float, ...] = (0.0, 5.0)
    refractory_seconds: tuple[float, ...] = (0.0, 30.0, 60.0)
    max_sampled_peak_rss_delta_bytes: int = 512 * 1024 * 1024

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.window_seconds)
            or self.window_seconds <= 0.0
            or not 0.0 <= self.minimum_event_sensitivity <= 1.0
            or not 0.0 <= self.maximum_alarm_duty_cycle <= 1.0
            or not math.isfinite(self.early_detection_tolerance_seconds)
            or self.early_detection_tolerance_seconds < 0.0
        ):
            raise ValueError("candidate plan metric configuration is invalid")
        if not self.seizure_thresholds or any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in self.seizure_thresholds
        ):
            raise ValueError("candidate plan thresholds are invalid")
        for vote_window, votes_required in self.vote_options:
            if vote_window < 1 or not 1 <= votes_required <= vote_window:
                raise ValueError("candidate plan causal vote options are invalid")
        if (
            not self.minimum_alarm_seconds
            or not self.merge_gap_seconds
            or not self.refractory_seconds
            or min(
                *self.minimum_alarm_seconds,
                *self.merge_gap_seconds,
                *self.refractory_seconds,
            ) < 0.0
            or isinstance(self.max_sampled_peak_rss_delta_bytes, bool)
            or not isinstance(
                self.max_sampled_peak_rss_delta_bytes, (int, np.integer)
            )
            or self.max_sampled_peak_rss_delta_bytes < 1
        ):
            raise ValueError("candidate plan duration or resource configuration is invalid")


FROZEN_CANDIDATE_PLAN_CONFIG_V1 = CandidatePlanConfig()


def freeze_xgb_alarm_config(
    *,
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    record_ids: Sequence[str] | np.ndarray,
    starts_seconds: Sequence[float] | np.ndarray,
    record_durations: Mapping[str, float],
    true_events: Sequence[Interval],
    config: CandidatePlanConfig = FROZEN_CANDIDATE_PLAN_CONFIG_V1,
) -> tuple[AlarmConfig, dict[str, object]]:
    """Freeze one outer operating point exclusively from its four inner OOF views."""

    labels_array = np.asarray(labels, dtype=np.int8)
    score_array = np.asarray(scores)
    records_array = np.asarray(record_ids)
    starts_array = np.asarray(starts_seconds, dtype=np.float64)
    if any(
        value.ndim != 1 or value.shape != labels_array.shape
        for value in (score_array, records_array, starts_array)
    ) or labels_array.size == 0:
        raise ValueError("inner OOF arrays must be non-empty, aligned, and one-dimensional")
    if not np.isin(labels_array, (0, 1)).all():
        raise ValueError("inner OOF labels must be binary")
    if not np.isfinite(score_array).all() or np.any(
        (score_array < 0.0) | (score_array > 1.0)
    ):
        raise ValueError("inner OOF scores must be finite probabilities")
    if not np.isfinite(starts_array).all() or np.any(starts_array < 0.0):
        raise ValueError("inner OOF starts must be finite and non-negative")
    durations = _stable_durations(record_durations)
    record_tokens = {
        str(value.item() if isinstance(value, np.generic) else value)
        for value in np.unique(records_array)
    }
    if record_tokens - set(durations):
        raise ValueError("inner OOF record universe is incomplete")
    candidates = _enumerate_seizure_only_alarm_grid(
        labels=labels_array,
        scores=score_array,
        record_ids=records_array,
        starts_seconds=starts_array,
        record_durations=durations,
        true_events=sorted(true_events, key=_interval_sort_key),
        config=config,
    )
    selected, selected_metrics = _choose_candidate(
        candidates,
        config.minimum_event_sensitivity,
        config.maximum_alarm_duty_cycle,
    )
    return selected, {
        "selection_source": "four_inner_oof_only",
        "event_truth_merge": "overlap_only_gap_seconds_0",
        "rows": int(labels_array.size),
        "positive_windows": int(np.sum(labels_array == 1)),
        "negative_windows": int(np.sum(labels_array == 0)),
        "alarm_config": asdict(selected),
        "selection_event_metrics": selected_metrics.to_dict(),
    }


def _diagnostic_config_tuple(config: AlarmConfig) -> tuple[object, ...]:
    return (
        float(config.seizure_threshold),
        int(config.vote_window),
        int(config.votes_required),
        float(config.min_alarm_seconds),
        float(config.merge_gap_seconds),
        float(config.refractory_seconds),
        float(config.artifact_suppression),
        float(config.seizure_override_threshold),
    )


def _prepare_compact_alarm_segments(
    record_ids: np.ndarray,
    starts_seconds: np.ndarray,
    window_seconds: float,
) -> tuple[tuple[str, np.ndarray], ...]:
    """Prepare causal segments without materializing a Unicode record axis."""

    records = np.asarray(record_ids)
    starts = np.asarray(starts_seconds, dtype=np.float64)
    if (
        records.ndim != 1
        or starts.ndim != 1
        or records.shape != starts.shape
        or not math.isfinite(window_seconds)
        or window_seconds <= 0.0
    ):
        raise ValueError("compact record ids and starts must be aligned and valid")
    if records.size == 0:
        return ()
    original_order = np.arange(records.size, dtype=np.int64)
    order = np.lexsort((original_order, starts, records))
    ordered_records = records[order]
    record_boundaries = np.flatnonzero(
        ordered_records[1:] != ordered_records[:-1]
    ) + 1
    tolerance = max(1e-6, window_seconds * 1e-6)
    prepared: list[tuple[str, np.ndarray]] = []
    for record_order in np.split(order, record_boundaries):
        ordered_starts = starts[record_order]
        boundaries = np.flatnonzero(
            ~np.isclose(
                np.diff(ordered_starts), window_seconds, rtol=0.0, atol=tolerance
            )
        ) + 1
        for segment_order in np.split(record_order, boundaries):
            raw_token = records[segment_order[0]]
            token = str(
                raw_token.item() if isinstance(raw_token, np.generic) else raw_token
            )
            prepared.append((token, segment_order))
    return tuple(prepared)


def select_diagnostic_alarm_config_from_candidates(
    candidates: Sequence[tuple[AlarmConfig, object]],
    *,
    formal_selection: tuple[AlarmConfig, object] | None,
    minimum_event_sensitivity: float,
    maximum_alarm_duty_cycle: float,
) -> tuple[AlarmConfig, dict[str, object]]:
    """Select a non-promotable diagnostic point from the unchanged shared grid."""

    if not candidates:
        raise ValueError("diagnostic alarm grid must not be empty")
    rows = list(candidates)
    for alarm_config, metrics in rows:
        values = (
            metrics.event_sensitivity,
            metrics.false_alarms_per_hour,
            metrics.alarm_duty_cycle,
        )
        if not isinstance(alarm_config, AlarmConfig) or not np.isfinite(values).all():
            raise ValueError("diagnostic grid contains invalid config or metrics")
    duty_feasible = [
        item
        for item in rows
        if item[1].alarm_duty_cycle <= maximum_alarm_duty_cycle
    ]
    if not duty_feasible:
        raise ValueError("diagnostic grid has no duty-feasible alarm configuration")
    best_duty = min(
        duty_feasible,
        key=lambda item: (
            -item[1].event_sensitivity,
            item[1].false_alarms_per_hour,
            item[1].alarm_duty_cycle,
            _diagnostic_config_tuple(item[0]),
        ),
    )
    target_feasible = [
        item
        for item in rows
        if item[1].event_sensitivity >= minimum_event_sensitivity
    ]
    minimum_duty = (
        min(
            target_feasible,
            key=lambda item: (
                item[1].alarm_duty_cycle,
                item[1].false_alarms_per_hour,
                -item[1].event_sensitivity,
                _diagnostic_config_tuple(item[0]),
            ),
        )
        if target_feasible
        else None
    )
    if formal_selection is not None:
        selected_config, selected_metrics = formal_selection
        if (
            selected_metrics.event_sensitivity < minimum_event_sensitivity
            or selected_metrics.alarm_duty_cycle > maximum_alarm_duty_cycle
            or not any(
                config == selected_config and metrics is selected_metrics
                for config, metrics in rows
            )
        ):
            raise ValueError("shared formal selection is not a feasible grid member")
        selected_by = "shared_formal_selector"
        formal_feasible = True
    else:
        selected_config, selected_metrics = best_duty
        selected_by = "best_duty_feasible_diagnostic"
        formal_feasible = False
    best_sensitivity = float(best_duty[1].event_sensitivity)
    evidence = {
        "selection_source": "four_inner_oof_only",
        "selection_mode": "non_promotable_constraint_diagnostic_v1",
        "event_truth_merge": "overlap_only_gap_seconds_0",
        "formal_constraints_feasible": formal_feasible,
        "selected_by": selected_by,
        "minimum_event_sensitivity": float(minimum_event_sensitivity),
        "maximum_alarm_duty_cycle": float(maximum_alarm_duty_cycle),
        "best_duty_feasible_sensitivity": best_sensitivity,
        "gap_to_target_sensitivity": max(
            0.0, float(minimum_event_sensitivity) - best_sensitivity
        ),
        "best_duty_feasible": {
            "alarm_config": asdict(best_duty[0]),
            "event_metrics": best_duty[1].to_dict(),
        },
        "minimum_duty_at_target_sensitivity": (
            {
                "alarm_config": asdict(minimum_duty[0]),
                "event_metrics": minimum_duty[1].to_dict(),
            }
            if minimum_duty is not None
            else None
        ),
        "alarm_config": asdict(selected_config),
        "selection_event_metrics": selected_metrics.to_dict(),
        "grid_candidates": len(rows),
    }
    return selected_config, _finite_metric_payload(evidence)


def _enumerate_seizure_only_alarm_grid(
    *,
    labels: np.ndarray,
    scores: np.ndarray,
    record_ids: np.ndarray,
    starts_seconds: np.ndarray,
    record_durations: Mapping[str, float],
    true_events: Sequence[Interval],
    config: CandidatePlanConfig,
) -> list[tuple[AlarmConfig, object]]:
    """Reproduce the shared seizure-only selection grid once for diagnostics."""

    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores)
    record_ids = np.asarray(record_ids)
    starts_seconds = np.asarray(starts_seconds, dtype=np.float64)
    if any(
        value.ndim != 1 or value.shape != labels.shape
        for value in (scores, record_ids, starts_seconds)
    ) or labels.size == 0:
        raise ValueError("diagnostic inner OOF arrays must be non-empty and aligned")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("diagnostic inner OOF labels must be binary")
    if not np.isfinite(scores).all() or np.any((scores < 0.0) | (scores > 1.0)):
        raise ValueError("diagnostic inner OOF scores must be finite probabilities")
    if not np.isfinite(starts_seconds).all() or np.any(starts_seconds < 0.0):
        raise ValueError("diagnostic inner OOF starts must be finite and non-negative")
    durations = _stable_durations(record_durations)
    if any(not math.isfinite(value) or value <= 0.0 for value in durations.values()):
        raise ValueError("diagnostic record durations must be finite and positive")
    record_tokens = {
        str(value.item() if isinstance(value, np.generic) else value)
        for value in np.unique(record_ids)
    }
    if record_tokens - set(durations):
        raise ValueError("diagnostic inner OOF record universe is incomplete")
    prepared = _prepare_compact_alarm_segments(
        record_ids, starts_seconds, config.window_seconds
    )
    candidates: list[tuple[AlarmConfig, object]] = []
    for threshold in config.seizure_thresholds:
        thresholded = scores >= threshold
        for vote_window, votes_required in config.vote_options:
            segment_runs = []
            for record_id, segment_order in prepared:
                voted = causal_vote(
                    thresholded[segment_order], vote_window, votes_required
                )
                segment_runs.append(
                    _positive_runs(
                        record_id,
                        starts_seconds[segment_order],
                        voted,
                        config.window_seconds,
                    )
                )
            merged_by_gap = {
                gap: [_merge_intervals(intervals, gap) for intervals in segment_runs]
                for gap in config.merge_gap_seconds
            }
            for min_alarm in config.minimum_alarm_seconds:
                for merge_gap in config.merge_gap_seconds:
                    duration_filtered = [
                        [
                            interval
                            for interval in intervals
                            if interval.end_seconds - interval.start_seconds >= min_alarm
                        ]
                        for intervals in merged_by_gap[merge_gap]
                    ]
                    for refractory in config.refractory_seconds:
                        alarm_config = replace(
                            AlarmConfig(),
                            seizure_threshold=threshold,
                            artifact_suppression=0.0,
                            vote_window=vote_window,
                            votes_required=votes_required,
                            min_alarm_seconds=min_alarm,
                            merge_gap_seconds=merge_gap,
                            refractory_seconds=refractory,
                        )
                        alarms = []
                        for intervals in duration_filtered:
                            accepted = []
                            for interval in intervals:
                                if accepted:
                                    eligible_start = accepted[-1].end_seconds + refractory
                                    interval = (
                                        replace(
                                            interval,
                                            start_seconds=max(
                                                interval.start_seconds, eligible_start
                                            ),
                                        )
                                        if interval.end_seconds > eligible_start
                                        else None
                                    )
                                if (
                                    interval is not None
                                    and interval.end_seconds - interval.start_seconds
                                    >= min_alarm
                                ):
                                    accepted.append(interval)
                            alarms.extend(accepted)
                        metrics = event_metrics(
                            sorted(true_events, key=_interval_sort_key),
                            sorted(alarms, key=_interval_sort_key),
                            durations,
                            config.early_detection_tolerance_seconds,
                        )
                        candidates.append((alarm_config, metrics))
    return candidates


def freeze_xgb_alarm_config_diagnostic(
    *,
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    record_ids: Sequence[str] | np.ndarray,
    starts_seconds: Sequence[float] | np.ndarray,
    record_durations: Mapping[str, float],
    true_events: Sequence[Interval],
    config: CandidatePlanConfig = FROZEN_CANDIDATE_PLAN_CONFIG_V1,
) -> tuple[AlarmConfig, dict[str, object]]:
    candidates = _enumerate_seizure_only_alarm_grid(
        labels=np.asarray(labels),
        scores=np.asarray(scores),
        record_ids=np.asarray(record_ids),
        starts_seconds=np.asarray(starts_seconds),
        record_durations=record_durations,
        true_events=true_events,
        config=config,
    )
    try:
        formal_selection = _choose_candidate(
            candidates,
            config.minimum_event_sensitivity,
            config.maximum_alarm_duty_cycle,
        )
    except ValueError:
        formal_selection = None
    selected, evidence = select_diagnostic_alarm_config_from_candidates(
        candidates,
        formal_selection=formal_selection,
        minimum_event_sensitivity=config.minimum_event_sensitivity,
        maximum_alarm_duty_cycle=config.maximum_alarm_duty_cycle,
    )
    evidence["rows"] = int(np.asarray(labels).size)
    evidence["positive_windows"] = int(np.sum(np.asarray(labels) == 1))
    evidence["negative_windows"] = int(np.sum(np.asarray(labels) == 0))
    return selected, evidence


def duration_stratified_event_metrics(
    true_events: Sequence[Interval],
    alarms: Sequence[Interval],
    record_durations: Mapping[str, float],
    *,
    early_detection_tolerance_seconds: float,
) -> dict[str, dict[str, object]]:
    """Score one duration stratum while censoring every other seizure event."""

    strata = {
        "le_10": lambda duration: duration <= 10.0,
        "10_30": lambda duration: 10.0 < duration <= 30.0,
        "30_60": lambda duration: 30.0 < duration <= 60.0,
        "gt_60": lambda duration: duration > 60.0,
    }
    events = sorted(true_events, key=_interval_sort_key)
    stable_durations = _stable_durations(record_durations)
    stable_alarms = sorted(alarms, key=_interval_sort_key)
    output: dict[str, dict[str, object]] = {}
    for name, predicate in strata.items():
        target = [
            event
            for event in events
            if predicate(event.end_seconds - event.start_seconds)
        ]
        ignored = [event for event in events if event not in target]
        output[name] = _finite_metric_payload(event_metrics(
            target,
            stable_alarms,
            stable_durations,
            early_detection_tolerance_seconds,
            ignored_events=ignored,
        ).to_dict())
    return output


def _finite_metric_payload(value: object) -> object:
    """Canonicalize undefined metric floats as null, never NaN/Infinity JSON."""

    if isinstance(value, dict):
        return {str(key): _finite_metric_payload(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_metric_payload(nested) for nested in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


CANDIDATE_PLAN_FORMAT_ID = "tusz_xgb_candidate_plan_v1"
CANDIDATE_PLAN_MANIFEST_NAME = "candidate_plan_manifest_v1.json"
FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED = "42"


def _candidate_config_payload(config: CandidatePlanConfig) -> dict[str, object]:
    payload = json.loads(json.dumps(asdict(config), sort_keys=True))
    payload["candidate_child_pythonhashseed"] = (
        FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
    )
    return payload


def _load_candidate_record_universe(
    columnar_store: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, int]]:
    patients = json.loads((columnar_store / "patients.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (columnar_store / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not isinstance(patients, list) or not patients or not records:
        raise ValueError("candidate plan patient/record metadata is empty")
    record_code_by_id = {str(row["record_id"]): int(row["record_code"]) for row in records}
    if len(record_code_by_id) != len(records):
        raise ValueError("candidate plan record identities are duplicated")
    return patients, records, record_code_by_id


def _load_bound_train_durations(
    durations_json: str | Path,
    records: Sequence[Mapping[str, object]],
    *,
    expected_sha256: str = FROZEN_TRAIN_DURATIONS_SHA256,
    allow_non_frozen_sources: bool = False,
) -> dict[str, float]:
    path = Path(durations_json)
    if not path.is_file():
        raise ValueError("train duration JSON is missing")
    if not allow_non_frozen_sources and expected_sha256 != FROZEN_TRAIN_DURATIONS_SHA256:
        raise ValueError("formal durations require the frozen expected fingerprint")
    before = _file_state(path)
    source_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(source_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError("train duration fingerprint mismatch")
    payload = json.loads(source_bytes.decode("utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("train durations must be a JSON object")
    by_record: dict[str, float] = {}
    metadata_duration_by_record = {
        str(row["record_id"]): float(row["duration_seconds"]) for row in records
    }
    expected_full_ids = {
        f"{row['patient_id']}::{row['record_id']}": str(row["record_id"])
        for row in records
    }
    if set(payload) != set(expected_full_ids):
        raise ValueError("train durations do not cover the complete record universe")
    for full_id, record_id in expected_full_ids.items():
        duration = float(payload[full_id])
        metadata_duration = metadata_duration_by_record[record_id]
        if (
            not math.isfinite(duration)
            or duration <= 0.0
            or abs(duration - metadata_duration) > 1e-9
        ):
            raise ValueError("train duration disagrees with columnar record metadata")
        by_record[record_id] = duration
    if _file_state(path) != before or _sha256(path) != actual_sha:
        raise ValueError("train durations changed during validation")
    return by_record


def _record_rows_for_patients(
    records: Sequence[Mapping[str, object]], patients: set[str]
) -> list[Mapping[str, object]]:
    selected = [row for row in records if str(row["patient_id"]) in patients]
    if not selected:
        raise ValueError("candidate plan partition contains no records")
    return sorted(selected, key=lambda row: int(row["record_code"]))


def _record_axis(records: Sequence[Mapping[str, object]]) -> np.ndarray:
    size = sum(int(row["row_stop"]) - int(row["row_start"]) for row in records)
    output = np.empty(size, dtype=np.int64)
    cursor = 0
    for row in records:
        start, stop = int(row["row_start"]), int(row["row_stop"])
        count = stop - start
        output[cursor : cursor + count] = np.arange(start, stop, dtype=np.int64)
        cursor += count
    return output


def _read_verified_stage_scores(
    stage_dir: Path,
    entry: Mapping[str, object],
    expected_axis: np.ndarray,
) -> tuple[np.memmap, np.memmap, str]:
    hashes = entry.get("artifacts_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("candidate stage hash evidence is missing")
    audit_path = stage_dir / "training_audit.json"
    axis_path = stage_dir / "score_source_row_index.i64"
    scores_path = stage_dir / "scores.f32"
    for name, path in (
        ("training_audit.json", audit_path),
        ("score_source_row_index.i64", axis_path),
        ("scores.f32", scores_path),
    ):
        if not path.is_file() or _sha256(path) != hashes.get(name):
            raise ValueError(f"candidate stage artifact fingerprint mismatch: {name}")
    audit_bytes = audit_path.read_bytes()
    audit = json.loads(audit_bytes.decode("utf-8"))
    partition = audit.get("partition", {})
    if (
        not isinstance(audit, dict)
        or audit.get("scope") != "formal_frozen_train_stage_v1"
        or audit.get("promotable") is not True
        or partition.get("outer_fold") != entry.get("outer_fold")
        or partition.get("stage") != entry.get("stage")
        or partition.get("inner_fold") != entry.get("inner_fold")
    ):
        raise ValueError("candidate stage audit coordinate or scope mismatch")
    rows = int(expected_axis.size)
    if axis_path.stat().st_size != rows * 8 or scores_path.stat().st_size != rows * 4:
        raise ValueError("candidate stage score/axis size mismatch")
    axis = np.memmap(axis_path, dtype="<i8", mode="r", shape=(rows,))
    scores = np.memmap(scores_path, dtype="<f4", mode="r", shape=(rows,))
    if not np.array_equal(axis, expected_axis):
        _close_memmap(axis)
        _close_memmap(scores)
        raise ValueError("candidate stage axis differs from manifest partition")
    if not np.isfinite(scores).all() or np.any((scores < 0.0) | (scores > 1.0)):
        _close_memmap(axis)
        _close_memmap(scores)
        raise ValueError("candidate stage scores are not finite probabilities")
    return axis, scores, hashlib.sha256(audit_bytes).hexdigest()


def _code_intervals(
    events: Sequence[Interval], record_code_by_id: Mapping[str, int]
) -> list[Interval]:
    return sorted([
        Interval(
            f"r{record_code_by_id[event.record_id]}",
            event.start_seconds,
            event.end_seconds,
        )
        for event in events
    ], key=_interval_sort_key)


def _interval_sort_key(interval: Interval) -> tuple[str, float, float]:
    return (
        str(interval.record_id),
        float(interval.start_seconds),
        float(interval.end_seconds),
    )


def _stable_durations(durations: Mapping[str, float]) -> dict[str, float]:
    """Bind shared metric summation order to canonical record identity order."""

    return {
        str(key): float(durations[key])
        for key in sorted(durations, key=lambda value: str(value))
    }


def _candidate_summary(
    candidate_count: int,
    durations: Mapping[str, float],
) -> dict[str, object]:
    """Reduce candidate storage evidence once in canonical record order."""

    if isinstance(candidate_count, bool) or int(candidate_count) != candidate_count:
        raise ValueError("candidate count must be an integer")
    candidate_count = int(candidate_count)
    if candidate_count < 0:
        raise ValueError("candidate count must be non-negative")
    stable = _stable_durations(durations)
    total_seconds = sum(stable.values())
    if not math.isfinite(total_seconds) or total_seconds <= 0.0:
        raise ValueError("candidate duration universe must be finite and positive")
    total_hours = total_seconds / 3600.0
    return {
        "candidates": candidate_count,
        "hours": total_hours,
        "candidates_per_hour": candidate_count / total_hours,
        "estimated_record_shard_bytes_8ch_50hz_f32": int(
            total_seconds * 50 * 8 * 4
        ),
        "estimated_naive_duplicated_60s_context_bytes": int(
            candidate_count * 60 * 50 * 8 * 4
        ),
        "storage_strategy": (
            "record_shards_plus_candidate_row_references_no_context_copy"
        ),
    }


def _clip_alarms_to_durations(
    alarms: Sequence[Interval], durations: Mapping[str, float]
) -> list[Interval]:
    output = []
    stable_durations = _stable_durations(durations)
    for alarm in sorted(alarms, key=_interval_sort_key):
        stop = min(alarm.end_seconds, stable_durations[alarm.record_id])
        if stop > alarm.start_seconds:
            output.append(Interval(alarm.record_id, alarm.start_seconds, stop))
    return output


def _metric_bundle(
    labels: np.ndarray,
    scores: np.ndarray,
    bitmap: np.ndarray,
    record_ids: np.ndarray,
    starts: np.ndarray,
    durations: Mapping[str, float],
    events: Sequence[Interval],
    config: AlarmConfig,
    *,
    window_seconds: float,
    early_detection_tolerance_seconds: float,
) -> tuple[dict[str, object], list[Interval]]:
    stable_durations = _stable_durations(durations)
    stable_events = sorted(events, key=_interval_sort_key)
    alarms = build_alarm_intervals(
        scores,
        np.zeros(scores.shape, dtype=np.float32),
        record_ids,
        starts,
        window_seconds,
        config,
    )
    alarms = _clip_alarms_to_durations(alarms, stable_durations)
    return _finite_metric_payload({
        "probability": probability_metrics(
            labels, scores, threshold=config.seizure_threshold
        ).to_dict(),
        "candidate_window": window_metrics(labels, bitmap).to_dict(),
        "event": event_metrics(
            stable_events, alarms, stable_durations, early_detection_tolerance_seconds
        ).to_dict(),
        "duration_strata": duration_stratified_event_metrics(
            stable_events,
            alarms,
            stable_durations,
            early_detection_tolerance_seconds=early_detection_tolerance_seconds,
        ),
    }), alarms


def _outer_metric_bundle_with_patients(
    *,
    held_axis: np.ndarray,
    held_scores: np.ndarray,
    candidate_bitmap: np.ndarray,
    held_patients: set[str],
    patients: Sequence[Mapping[str, object]],
    held_records: Sequence[Mapping[str, object]],
    durations_actual: Mapping[str, float],
    events_actual: Sequence[Interval],
    record_code_by_id: Mapping[str, int],
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    starts: np.ndarray,
    alarm_config: AlarmConfig,
    config: CandidatePlanConfig,
) -> tuple[dict[str, object], list[Interval]]:
    held_record_names = np.asarray(
        [f"r{int(code)}" for code in record_codes[held_axis]]
    )
    held_record_codes = {int(code) for code in np.unique(record_codes[held_axis])}
    held_durations = _stable_durations({
        f"r{int(row['record_code'])}": float(durations_actual[str(row["record_id"])])
        for row in held_records
    })
    held_events = [
        event
        for event in _code_intervals(events_actual, record_code_by_id)
        if int(event.record_id[1:]) in held_record_codes
    ]
    held_labels = np.asarray(labels[held_axis], dtype=np.int8)
    metrics, alarms = _metric_bundle(
        held_labels,
        held_scores,
        candidate_bitmap,
        held_record_names,
        np.asarray(starts[held_axis], dtype=np.float64),
        held_durations,
        held_events,
        alarm_config,
        window_seconds=config.window_seconds,
        early_detection_tolerance_seconds=config.early_detection_tolerance_seconds,
    )
    patient_code_by_id = {
        str(row["patient_id"]): int(row["patient_code"]) for row in patients
    }
    held_patient_code_values = np.asarray(patient_codes[held_axis], dtype=np.uint16)
    per_patient = []
    for patient in sorted(held_patients):
        patient_code = patient_code_by_id[patient]
        mask = held_patient_code_values == patient_code
        patient_axis = held_axis[mask]
        patient_records = sorted([
            row for row in held_records if str(row["patient_id"]) == patient
        ], key=lambda row: int(row["record_code"]))
        patient_record_codes = {int(row["record_code"]) for row in patient_records}
        patient_durations = _stable_durations({
            f"r{int(row['record_code'])}": float(
                durations_actual[str(row["record_id"])]
            )
            for row in patient_records
        })
        patient_events = [
            event
            for event in held_events
            if int(event.record_id[1:]) in patient_record_codes
        ]
        patient_record_names = np.asarray(
            [f"r{int(code)}" for code in record_codes[patient_axis]]
        )
        patient_metrics, patient_alarms = _metric_bundle(
            np.asarray(labels[patient_axis], dtype=np.int8),
            held_scores[mask],
            candidate_bitmap[mask],
            patient_record_names,
            np.asarray(starts[patient_axis], dtype=np.float64),
            patient_durations,
            patient_events,
            alarm_config,
            window_seconds=config.window_seconds,
            early_detection_tolerance_seconds=config.early_detection_tolerance_seconds,
        )
        per_patient.append(
            {
                "patient_id": patient,
                "records": len(patient_records),
                "windows": int(mask.sum()),
                "candidates": int(candidate_bitmap[mask].sum()),
                "metrics": patient_metrics,
                "alarms": len(patient_alarms),
            }
        )
    metrics["per_patient"] = per_patient
    held_axis_record_codes = np.asarray(record_codes[held_axis])
    metrics["record_universe"] = {
        "records": len(held_records),
        "zero_candidate_records": int(
            sum(
                not bool(
                    candidate_bitmap[
                        held_axis_record_codes == int(row["record_code"])
                    ].any()
                )
                for row in held_records
            )
        ),
    }
    return metrics, alarms


def _candidate_plan_source_snapshot(
    columnar_store: Path,
    nested_stages: Path,
    fold_manifest: Path,
    durations_json: Path,
    events_csv: Path,
    *,
    expected_nested_manifest_sha256: str,
    expected_durations_sha256: str,
    expected_events_sha256: str,
    allow_non_frozen_sources: bool,
    nested_verifier: Callable[..., Mapping[str, object]] | None,
) -> dict[str, object]:
    validation = validate_columnar_store(columnar_store)
    schema_path = columnar_store / "schema.json"
    schema_raw = schema_path.read_bytes()
    schema = json.loads(schema_raw.decode("utf-8"))
    if not isinstance(schema, dict):
        raise ValueError("columnar schema must be an object")
    formal = not allow_non_frozen_sources
    if formal and (
        validation.get("rows") != FROZEN_TRAIN_ROWS
        or validation.get("scope") != "complete_official_train"
        or schema.get("promotable") is not True
        or schema.get("source_sha256") != FROZEN_SOURCE_SHA256
    ):
        raise ValueError("candidate plan requires complete official promotable train input")
    if formal and nested_verifier is not None:
        raise ValueError("formal candidate plan forbids verifier injection")
    if "failed" in nested_stages.name.lower():
        raise ValueError("candidate plan rejects FAILED nested stage inputs")
    nested_manifest = nested_stages / NESTED_STAGE_MANIFEST_NAME
    if not nested_manifest.is_file() or _sha256(nested_manifest) != expected_nested_manifest_sha256:
        raise ValueError("candidate plan nested stage fingerprint mismatch")
    if formal and expected_nested_manifest_sha256 != FROZEN_NESTED_STAGE_MANIFEST_SHA256:
        raise ValueError("formal candidate plan requires frozen 25-stage fingerprint")
    verifier = verify_xgb_nested_artifact if nested_verifier is None else nested_verifier
    verification = verifier(
        nested_stages,
        columnar_store,
        fold_manifest,
        require_formal=formal,
    )
    if (
        verification.get("passed") is not True
        or verification.get("stages") != 25
        or (formal and (
            verification.get("scope") != "formal_frozen_nested_stages_v1"
            or verification.get("promotable") is not True
            or verification.get("nested_stage_manifest_sha256")
            != expected_nested_manifest_sha256
        ))
    ):
        raise ValueError("candidate plan nested stage full verification failed")
    patients, records, _ = _load_candidate_record_universe(columnar_store)
    durations = _load_bound_train_durations(
        durations_json,
        records,
        expected_sha256=expected_durations_sha256,
        allow_non_frozen_sources=allow_non_frozen_sources,
    )
    allowed_patients = {str(row["patient_id"]) for row in patients}
    events = load_overlap_only_train_events(
        events_csv,
        expected_sha256=expected_events_sha256,
        allowed_patients=allowed_patients,
        record_durations=durations,
        record_patient_ids={
            str(row["record_id"]): str(row["patient_id"]) for row in records
        },
        allow_non_frozen_sources=allow_non_frozen_sources,
    )
    paths = {
        "schema.json": columnar_store / "schema.json",
        "labels.i8": columnar_store / "labels.i8",
        "patient_code.u16": columnar_store / "patient_code.u16",
        "record_code.u16": columnar_store / "record_code.u16",
        "starts.f64": columnar_store / "starts.f64",
        "outer_fold.i8": columnar_store / "outer_fold.i8",
        "records.jsonl": columnar_store / "records.jsonl",
        "patients.json": columnar_store / "patients.json",
        "fold_manifest": fold_manifest,
        "nested_stage_manifest": nested_manifest,
        "train_durations": durations_json,
        "train_events": events_csv,
    }
    nested_payload = _load_json_object(nested_manifest, "nested stage manifest")
    for entry in _validate_nested_stage_entries(nested_payload.get("stages")):
        for artifact_name in entry["artifacts_sha256"]:
            relative = f"{entry['path']}/{artifact_name}"
            paths[f"nested_artifact:{relative}"] = nested_stages / relative
    return {
        "formal": formal,
        "rows": int(validation["rows"]),
        "files": {
            name: {
                "state": list(_file_state(path)),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in paths.items()
        },
        "verification": dict(verification),
        "durations": durations,
        "events": events,
    }


def _candidate_snapshot_public(snapshot: Mapping[str, object]) -> dict[str, object]:
    return {
        "rows": snapshot["rows"],
        "files": snapshot["files"],
        "nested_verification": snapshot["verification"],
        "candidate_child_pythonhashseed": (
            FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
        ),
    }


def _assert_candidate_sources_unchanged(
    snapshot: Mapping[str, object],
    columnar_store: Path,
    nested_stages: Path,
    fold_manifest: Path,
    durations_json: Path,
    events_csv: Path,
) -> None:
    paths = {
        "schema.json": columnar_store / "schema.json",
        "labels.i8": columnar_store / "labels.i8",
        "patient_code.u16": columnar_store / "patient_code.u16",
        "record_code.u16": columnar_store / "record_code.u16",
        "starts.f64": columnar_store / "starts.f64",
        "outer_fold.i8": columnar_store / "outer_fold.i8",
        "records.jsonl": columnar_store / "records.jsonl",
        "patients.json": columnar_store / "patients.json",
        "fold_manifest": fold_manifest,
        "nested_stage_manifest": nested_stages / NESTED_STAGE_MANIFEST_NAME,
        "train_durations": durations_json,
        "train_events": events_csv,
    }
    nested_payload = _load_json_object(
        nested_stages / NESTED_STAGE_MANIFEST_NAME, "nested stage manifest"
    )
    for entry in _validate_nested_stage_entries(nested_payload.get("stages")):
        for artifact_name in entry["artifacts_sha256"]:
            relative = f"{entry['path']}/{artifact_name}"
            paths[f"nested_artifact:{relative}"] = nested_stages / relative
    files = snapshot.get("files")
    if not isinstance(files, dict) or set(files) != set(paths):
        raise ValueError("candidate source snapshot is incomplete")
    for name, path in paths.items():
        expected = files[name]
        if (
            list(_file_state(path)) != expected.get("state")
            or _sha256(path) != expected.get("sha256")
        ):
            raise ValueError(f"candidate source changed during build: {name}")


def _strict_fold_id(value: object, context: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{context} must be an integer")
    return int(value)


def _validate_sources(
    npz_path: Path,
    audit_path: Path,
    manifest_path: Path,
    expected_source_sha256: Mapping[str, str] = FROZEN_SOURCE_SHA256,
    allow_non_frozen_sources: bool = False,
) -> dict:
    for path in (npz_path, audit_path, manifest_path):
        if not path.is_file():
            raise ValueError(f"required source file is missing: {path}")
    if set(expected_source_sha256) != set(FROZEN_SOURCE_SHA256):
        raise ValueError("expected source fingerprints are incomplete")
    requested_hashes = {
        key: str(value).lower() for key, value in expected_source_sha256.items()
    }
    if requested_hashes != FROZEN_SOURCE_SHA256 and not allow_non_frozen_sources:
        raise ValueError("non-frozen sources require explicit non-promotable test mode")
    source_sha256 = {
        "train_npz": _sha256(npz_path),
        "train_audit": _sha256(audit_path),
        "fold_manifest": _sha256(manifest_path),
    }
    for name, actual in source_sha256.items():
        expected = str(expected_source_sha256[name]).lower()
        if len(expected) != 64 or actual != expected:
            raise ValueError(f"frozen source fingerprint mismatch: {name}")
    source_binding = (
        "frozen_official_train"
        if requested_hashes == FROZEN_SOURCE_SHA256
        else "custom_non_promotable"
    )
    audit = _load_json_object(audit_path, "train audit")
    manifest = _load_json_object(manifest_path, "fold manifest")
    if audit.get("split") != "train":
        raise ValueError("audit must be train-only")
    if audit.get("feature_dim") != 80 or audit.get("feature_schema_id") != "ceribell8_robust80_v1":
        raise ValueError("audit must describe the Ceribell8 robust80 schema")
    if float(audit.get("window_seconds", -1)) != 1.0:
        raise ValueError("train windows must be exactly one second")
    records = audit.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("audit record list is missing")
    normalized_records = []
    patient_order = []
    seen_patients = set()
    seen_records = set()
    cursor = 0
    for row in records:
        if not isinstance(row, dict) or row.get("split") != "train":
            raise ValueError("every audit record must be train-only")
        patient = str(row.get("patient_id", ""))
        record = str(row.get("record_id", ""))
        windows = row.get("windows")
        if not patient or not record or record in seen_records:
            raise ValueError("audit record identity is empty or duplicated")
        if isinstance(windows, bool) or not isinstance(windows, int) or windows <= 0:
            raise ValueError("audit record window count must be a positive integer")
        if patient not in seen_patients:
            patient_order.append(patient)
            seen_patients.add(patient)
        seen_records.add(record)
        relative = PurePosixPath(str(row.get("edf_relative_path", "")))
        duration = float(row.get("duration_seconds", windows))
        source_rate = float(row.get("source_sampling_rate_hz", 0.0))
        if (
            relative.is_absolute()
            or not relative.parts
            or relative.parts[0].lower() != "train"
            or ".." in relative.parts
        ):
            raise ValueError("audit EDF path must be a safe train-relative path")
        if not np.isfinite([duration, source_rate]).all() or duration <= 0 or source_rate <= 0:
            raise ValueError("audit duration and source rate must be finite and positive")
        if windows > duration + 1e-9 or duration >= windows + 1.0 + 1e-9:
            raise ValueError("audit windows and duration are inconsistent")
        normalized_records.append(
            {
                "patient_id": patient,
                "record_id": record,
                "edf_relative_path": relative.as_posix(),
                "duration_seconds": duration,
                "source_sampling_rate_hz": source_rate,
                "windows": windows,
                "row_start": cursor,
                "row_stop": cursor + windows,
            }
        )
        cursor += windows
    retained = audit.get("retained_windows")
    if isinstance(retained, bool) or not isinstance(retained, int) or retained != cursor:
        raise ValueError("audit retained_windows does not equal record ranges")
    if manifest.get("outer_folds_count") != 5 or manifest.get("inner_folds_count") != 4:
        raise ValueError("fold manifest must contain the frozen 5x4 grid")
    assignment = manifest.get("outer_assignment")
    if not isinstance(assignment, dict) or set(assignment) != seen_patients:
        raise ValueError("fold manifest patient universe does not match train audit")
    if set(_strict_fold_id(value, "outer assignment") for value in assignment.values()) != set(range(5)):
        raise ValueError("outer fold assignments must cover IDs 0 through 4")
    outer_folds = manifest.get("outer_folds")
    if not isinstance(outer_folds, list) or len(outer_folds) != 5:
        raise ValueError("outer fold entries are incomplete")
    all_patients = set(patient_order)
    if not all(isinstance(fold, dict) for fold in outer_folds):
        raise ValueError("outer fold entry must be an object")
    outer_ids = [
        _strict_fold_id(fold.get("fold"), "outer fold ID")
        for fold in outer_folds
    ]
    if sorted(outer_ids) != list(range(5)) or len(set(outer_ids)) != 5:
        raise ValueError("outer fold IDs must be unique and exactly 0 through 4")
    for fold in outer_folds:
        fold_id = _strict_fold_id(fold.get("fold"), "outer fold ID")
        held = set(fold.get("held_out_patients", ()))
        training = set(fold.get("training_patients", ()))
        if held | training != all_patients or held & training:
            raise ValueError(f"outer fold {fold_id} patient partition is invalid")
        expected = {
            patient for patient, value in assignment.items()
            if _strict_fold_id(value, "outer assignment") == fold_id
        }
        if held != expected:
            raise ValueError(f"outer fold {fold_id} disagrees with assignment")
        inner_assignment = fold.get("inner_assignment")
        inner_folds = fold.get("inner_folds")
        if not isinstance(inner_assignment, dict) or set(inner_assignment) != training:
            raise ValueError(f"outer fold {fold_id} inner assignment is incomplete")
        if set(
            _strict_fold_id(value, "inner assignment")
            for value in inner_assignment.values()
        ) != set(range(4)):
            raise ValueError(f"outer fold {fold_id} inner assignment IDs are incomplete")
        if not isinstance(inner_folds, list) or len(inner_folds) != 4:
            raise ValueError(f"outer fold {fold_id} inner folds are incomplete")
        inner_ids = []
        for inner in inner_folds:
            if not isinstance(inner, dict):
                raise ValueError(f"outer fold {fold_id} inner fold entry must be an object")
            inner_id = _strict_fold_id(inner.get("fold"), "inner fold ID")
            inner_ids.append(inner_id)
            inner_held = set(inner.get("held_out_patients", ()))
            inner_training = set(inner.get("training_patients", ()))
            expected_inner_held = {
                patient
                for patient, value in inner_assignment.items()
                if _strict_fold_id(value, "inner assignment") == inner_id
            }
            if (
                not inner_held
                or inner_held != expected_inner_held
                or inner_held & inner_training
                or inner_held | inner_training != training
            ):
                raise ValueError(
                    f"outer fold {fold_id} inner fold {inner_id} partition is invalid"
                )
        if sorted(inner_ids) != list(range(4)) or len(set(inner_ids)) != 4:
            raise ValueError(f"outer fold {fold_id} inner fold IDs are invalid")
    return {
        "audit": audit,
        "manifest": manifest,
        "records": normalized_records,
        "patient_order": patient_order,
        "rows": cursor,
        "source_sha256": source_sha256,
        "source_binding": source_binding,
    }


def bind_train_edf_path(
    edf_path: str | Path,
    train_audit: str | Path,
    expected_audit_sha256: str = FROZEN_SOURCE_SHA256["train_audit"],
    *,
    allow_non_frozen_audit: bool = False,
) -> dict[str, object]:
    """Bind an EDF to one exact record in a fingerprinted train-only audit."""

    path = Path(edf_path)
    audit_path = Path(train_audit)
    if not path.is_file() or not audit_path.is_file():
        raise ValueError("EDF or train audit file is missing")
    expected = str(expected_audit_sha256).lower()
    if expected != FROZEN_SOURCE_SHA256["train_audit"] and not allow_non_frozen_audit:
        raise ValueError("non-frozen train audit requires explicit non-promotable test mode")
    audit_bytes = audit_path.read_bytes()
    if len(expected) != 64 or hashlib.sha256(audit_bytes).hexdigest() != expected:
        raise ValueError("train audit fingerprint mismatch")
    audit = json.loads(audit_bytes.decode("utf-8"))
    if not isinstance(audit, dict):
        raise ValueError("train audit must be a JSON object")
    if audit.get("split") != "train":
        raise ValueError("train audit must be train-only")
    data_root_value = audit.get("data_root")
    records = audit.get("records")
    if not isinstance(data_root_value, str) or not data_root_value or not isinstance(records, list):
        raise ValueError("train audit data_root or records are invalid")
    target = os.path.normcase(str(path.resolve()))
    for row in records:
        if not isinstance(row, dict) or row.get("split") != "train":
            raise ValueError("every train audit record must be train-only")
        relative = PurePosixPath(str(row.get("edf_relative_path", "")))
        if (
            relative.is_absolute()
            or not relative.parts
            or relative.parts[0].lower() != "train"
            or ".." in relative.parts
        ):
            raise ValueError("train audit contains an unsafe EDF path")
        candidate = Path(data_root_value).joinpath(*relative.parts).resolve()
        if os.path.normcase(str(candidate)) == target:
            return dict(row)
    raise ValueError("EDF path is not a member of the verified train audit")


def _selected_prefix(records: Sequence[Mapping[str, object]], max_rows: int | None) -> tuple[list[dict], int]:
    if max_rows is None:
        selected = [dict(row) for row in records]
    else:
        if max_rows <= 0:
            raise ValueError("max_rows must be positive")
        selected = []
        for row in records:
            if int(row["row_stop"]) > max_rows:
                break
            selected.append(dict(row))
    if not selected:
        raise ValueError("row limit does not include one complete record")
    return selected, int(selected[-1]["row_stop"])


def _expected_segments(records: Sequence[Mapping[str, object]], start: int, count: int):
    stop = start + count
    for code, row in enumerate(records):
        left = max(start, int(row["row_start"]))
        right = min(stop, int(row["row_stop"]))
        if left < right:
            yield code, row, left - start, right - start, left - int(row["row_start"])


def _stream_array_to_file(
    npz_path: Path,
    member: str,
    destination: Path,
    expected_dtype: np.dtype,
    expected_shape: tuple[int, ...],
    rows: int,
    block_rows: int,
    validator,
) -> str:
    digest = hashlib.sha256()
    with NpyZipMemberReader(npz_path, member) as reader, destination.open("wb") as output:
        if reader.dtype != np.dtype(expected_dtype) or reader.shape != expected_shape:
            raise ValueError(f"{member} dtype/shape mismatch")
        offset = 0
        for block in reader.iter_rows(block_rows, rows):
            validator(block, offset)
            payload = np.ascontiguousarray(block).tobytes(order="C")
            output.write(payload)
            digest.update(payload)
            offset += block.shape[0]
        if offset != rows:
            raise ValueError(f"{member} row count mismatch")
    return digest.hexdigest()


def convert_train_npz_to_columnar(
    train_npz: str | Path,
    train_audit: str | Path,
    fold_manifest: str | Path,
    output_dir: str | Path,
    *,
    block_rows: int = 32768,
    max_rows: int | None = None,
    expected_source_sha256: Mapping[str, str] = FROZEN_SOURCE_SHA256,
    allow_non_frozen_sources: bool = False,
    max_block_bytes: int = 64 * 1024 * 1024,
    max_sampled_peak_rss_delta_bytes: int = 512 * 1024 * 1024,
) -> dict[str, object]:
    """Atomically create a row-aligned prefix or complete train column store."""

    if block_rows <= 0:
        raise ValueError("block_rows must be positive")
    if max_block_bytes <= 0 or block_rows * 320 > max_block_bytes:
        raise ValueError("requested block_rows exceeds max_block_bytes")
    if (
        isinstance(max_sampled_peak_rss_delta_bytes, bool)
        or not isinstance(max_sampled_peak_rss_delta_bytes, int)
        or max_sampled_peak_rss_delta_bytes <= 0
    ):
        raise ValueError("max sampled peak RSS delta must be a positive integer")
    npz_path, audit_path, manifest_path = map(Path, (train_npz, train_audit, fold_manifest))
    output = Path(output_dir)
    if output.exists():
        raise ValueError(f"output directory already exists: {output}")
    sources = _validate_sources(
        npz_path,
        audit_path,
        manifest_path,
        expected_source_sha256,
        allow_non_frozen_sources,
    )
    records, rows = _selected_prefix(sources["records"], max_rows)
    patient_order = sources["patient_order"]
    patient_codes = {patient: index for index, patient in enumerate(patient_order)}
    if len(patient_codes) > np.iinfo(np.uint16).max or len(sources["records"]) > np.iinfo(np.uint16).max:
        raise ValueError("patient or record code exceeds uint16 capacity")
    assignment = sources["manifest"]["outer_assignment"]
    staging = output.with_name(f"{output.name}.partial-{uuid.uuid4().hex}")
    staging.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    output_hashes: dict[str, str] = {}
    try:
        with _PeakRSSMonitor() as monitor:
            with NpyZipMemberReader(npz_path, "feature_schema_id.npy") as reader:
                if str(reader.read_scalar()) != "ceribell8_robust80_v1":
                    raise ValueError("NPZ feature schema does not match audit")
            with NpyZipMemberReader(npz_path, "window_seconds.npy") as reader:
                if float(reader.read_scalar()) != 1.0:
                    raise ValueError("NPZ window duration does not match audit")
            total_rows = int(sources["rows"])
            output_hashes["features.f32"] = _stream_array_to_file(
                npz_path,
                "features.npy",
                staging / "features.f32",
                np.dtype("<f4"),
                (total_rows, 80),
                rows,
                block_rows,
                lambda block, _offset: (
                    None if np.isfinite(block).all() else (_ for _ in ()).throw(ValueError("features contain non-finite values"))
                ),
            )
            output_hashes["labels.i8"] = _stream_array_to_file(
                npz_path,
                "labels.npy",
                staging / "labels.i8",
                np.dtype("i1"),
                (total_rows,),
                rows,
                block_rows,
                lambda block, _offset: (
                    None if np.isin(block, [0, 1]).all() else (_ for _ in ()).throw(ValueError("labels must be binary"))
                ),
            )

            def write_identity(member: str, key: str, filename: str, code_for_row) -> None:
                digest = hashlib.sha256()
                with NpyZipMemberReader(npz_path, member) as reader, (staging / filename).open("wb") as stream:
                    if reader.shape != (total_rows,) or reader.dtype.kind != "U":
                        raise ValueError(f"{member} identity dtype/shape mismatch")
                    if block_rows * reader.dtype.itemsize > max_block_bytes:
                        raise ValueError(f"{member} block exceeds max_block_bytes")
                    offset = 0
                    for block in reader.iter_rows(block_rows, rows):
                        codes = np.empty(block.shape[0], dtype=np.uint16)
                        for record_code, row, left, right, _local in _expected_segments(records, offset, block.shape[0]):
                            expected = str(row[key])
                            if not np.all(block[left:right] == expected):
                                raise ValueError(f"{key} identity mismatch near row {offset + left}")
                            codes[left:right] = code_for_row(record_code, row)
                        payload = codes.astype("<u2", copy=False).tobytes()
                        stream.write(payload)
                        digest.update(payload)
                        offset += block.shape[0]
                output_hashes[filename] = digest.hexdigest()

            write_identity(
                "patient_ids.npy",
                "patient_id",
                "patient_code.u16",
                lambda _record_code, row: patient_codes[str(row["patient_id"])],
            )
            write_identity(
                "record_ids.npy",
                "record_id",
                "record_code.u16",
                lambda record_code, _row: record_code,
            )

            def validate_starts(block: np.ndarray, offset: int) -> None:
                if not np.isfinite(block).all():
                    raise ValueError("starts_seconds contains non-finite values")
                for _code, _row, left, right, local in _expected_segments(records, offset, block.shape[0]):
                    expected = np.arange(local, local + right - left, dtype=np.float64)
                    if not np.array_equal(block[left:right], expected):
                        raise ValueError(f"starts_seconds violates one-second record time contract near row {offset + left}")

            output_hashes["starts.f64"] = _stream_array_to_file(
                npz_path,
                "starts_seconds.npy",
                staging / "starts.f64",
                np.dtype("<f8"),
                (total_rows,),
                rows,
                block_rows,
                validate_starts,
            )
            outer_digest = hashlib.sha256()
            with (staging / "outer_fold.i8").open("wb") as stream:
                for row in records:
                    count = int(row["row_stop"]) - int(row["row_start"])
                    fold = int(assignment[str(row["patient_id"])])
                    payload = np.full(count, fold, dtype=np.int8).tobytes()
                    stream.write(payload)
                    outer_digest.update(payload)
            output_hashes["outer_fold.i8"] = outer_digest.hexdigest()
            with (staging / "records.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for record_code, row in enumerate(records):
                    stream.write(
                        json.dumps(
                            {
                                **row,
                                "record_code": record_code,
                                "patient_code": patient_codes[str(row["patient_id"])],
                                "outer_fold": int(assignment[str(row["patient_id"])]),
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
            (staging / "patients.json").write_text(
                json.dumps(
                    [
                        {
                            "patient_code": patient_codes[patient],
                            "patient_id": patient,
                            "outer_fold": int(assignment[patient]),
                        }
                        for patient in patient_order
                    ],
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            output_hashes["records.jsonl"] = _sha256(staging / "records.jsonl")
            output_hashes["patients.json"] = _sha256(staging / "patients.json")
        resource = monitor.report()
        resource["max_sampled_peak_rss_delta_bytes"] = max_sampled_peak_rss_delta_bytes
        resource["passed"] = (
            int(resource["sampled_peak_rss_delta_bytes"])
            <= max_sampled_peak_rss_delta_bytes
        )
        if not resource["passed"]:
            raise ValueError("sampled peak RSS resource gate failed")
        complete_official = rows == sources["rows"] and sources["source_binding"] == "frozen_official_train"
        schema = {
            "format_version": STORE_FORMAT_VERSION,
            "scope": (
                "complete_official_train"
                if complete_official
                else "non_promotable_train_record_prefix_smoke"
                if sources["source_binding"] == "frozen_official_train"
                else "non_promotable_synthetic_or_custom"
            ),
            "promotable": complete_official,
            "source_binding": sources["source_binding"],
            "rows": rows,
            "source_total_rows": sources["rows"],
            "records": len(records),
            "patients_in_prefix": len({str(row["patient_id"]) for row in records}),
            "feature_dim": 80,
            "feature_schema_id": "ceribell8_robust80_v1",
            "window_seconds": 1.0,
            "columns": {
                "features.f32": {"dtype": "<f4", "shape": [rows, 80]},
                "labels.i8": {"dtype": "|i1", "shape": [rows]},
                "patient_code.u16": {"dtype": "<u2", "shape": [rows]},
                "record_code.u16": {"dtype": "<u2", "shape": [rows]},
                "starts.f64": {"dtype": "<f8", "shape": [rows]},
                "outer_fold.i8": {"dtype": "|i1", "shape": [rows]},
            },
            "source_sha256": sources["source_sha256"],
            "output_sha256": output_hashes,
            "resource": resource,
            "elapsed_seconds": time.perf_counter() - started,
        }
        (staging / "schema.json").write_text(
            json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with _PeakRSSMonitor() as final_monitor:
            validation = validate_columnar_store(staging)
            if validation["rows"] != rows:
                raise ValueError("staged store validation row mismatch")
            final_source_sha256 = {
                "train_npz": _sha256(npz_path),
                "train_audit": _sha256(audit_path),
                "fold_manifest": _sha256(manifest_path),
            }
        if final_source_sha256 != sources["source_sha256"]:
            raise ValueError("source changed during conversion")
        final_phase_resource = final_monitor.report()
        resource["rss_end_bytes"] = final_phase_resource["rss_end_bytes"]
        resource["sampled_peak_rss_bytes"] = max(
            int(resource["sampled_peak_rss_bytes"]),
            int(final_phase_resource["sampled_peak_rss_bytes"]),
        )
        resource["sampled_peak_rss_delta_bytes"] = max(
            0,
            int(resource["sampled_peak_rss_bytes"]) - int(resource["rss_start_bytes"]),
        )
        resource["rss_measurement"] = "psutil_sampled_process_rss_10ms_two_phase"
        resource["passed"] = (
            int(resource["sampled_peak_rss_delta_bytes"])
            <= max_sampled_peak_rss_delta_bytes
        )
        if not resource["passed"]:
            raise ValueError("sampled peak RSS resource gate failed after validation")
        schema["resource"] = resource
        schema["elapsed_seconds"] = time.perf_counter() - started
        (staging / "schema.json").write_text(
            json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(staging, output)
        return {
            "passed": True,
            "output": str(output.resolve()),
            "rows": rows,
            "records": len(records),
            "scope": schema["scope"],
            "promotable": schema["promotable"],
            "elapsed_seconds": schema["elapsed_seconds"],
            "resource": resource,
        }
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def validate_columnar_store(path: str | Path) -> dict[str, object]:
    root = Path(path)
    schema_path = root / "schema.json"
    if not schema_path.is_file():
        raise ValueError("columnar schema.json is missing")
    schema = _load_json_object(schema_path, "columnar schema")
    if schema.get("format_version") != STORE_FORMAT_VERSION:
        raise ValueError("columnar format version mismatch")
    rows = schema.get("rows")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError("columnar row count is invalid")
    source_hashes = schema.get("source_sha256")
    source_binding = schema.get("source_binding")
    scope = schema.get("scope")
    promotable = schema.get("promotable")
    official = source_hashes == FROZEN_SOURCE_SHA256 and source_binding == "frozen_official_train"
    if not isinstance(promotable, bool):
        raise ValueError("columnar promotable flag is invalid")
    if promotable:
        if (
            not official
            or scope != "complete_official_train"
            or rows != FROZEN_TRAIN_ROWS
            or schema.get("source_total_rows") != FROZEN_TRAIN_ROWS
        ):
            raise ValueError("promotable store is not the complete frozen official train set")
    elif scope == "complete_official_train":
        raise ValueError("non-promotable store cannot claim complete official scope")
    resource = schema.get("resource")
    if not isinstance(resource, dict) or resource.get("passed") is not True:
        raise ValueError("columnar resource gate evidence is missing or failed")
    expected_sizes = {
        "features.f32": rows * 80 * 4,
        "labels.i8": rows,
        "patient_code.u16": rows * 2,
        "record_code.u16": rows * 2,
        "starts.f64": rows * 8,
        "outer_fold.i8": rows,
    }
    hashes = schema.get("output_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("output fingerprints are missing")
    for name, expected_size in expected_sizes.items():
        file = root / name
        if not file.is_file() or file.stat().st_size != expected_size:
            raise ValueError(f"column file size mismatch: {name}")
        if hashes.get(name) != _sha256(file):
            raise ValueError(f"column file fingerprint mismatch: {name}")
    for name in ("records.jsonl", "patients.json"):
        file = root / name
        if not file.is_file() or hashes.get(name) != _sha256(file):
            raise ValueError(f"metadata file fingerprint mismatch: {name}")
    patients = json.loads((root / "patients.json").read_text(encoding="utf-8"))
    if not isinstance(patients, list) or not patients:
        raise ValueError("patient metadata is invalid")
    patient_by_code: dict[int, dict] = {}
    patient_ids = set()
    for row in patients:
        if not isinstance(row, dict):
            raise ValueError("patient metadata row is invalid")
        code = row.get("patient_code")
        patient_id = row.get("patient_id")
        fold = row.get("outer_fold")
        if (
            isinstance(code, bool)
            or not isinstance(code, int)
            or not isinstance(patient_id, str)
            or not patient_id
            or patient_id in patient_ids
            or code in patient_by_code
            or _strict_fold_id(fold, "patient outer fold") not in range(5)
        ):
            raise ValueError("patient metadata identity or fold is invalid")
        patient_ids.add(patient_id)
        patient_by_code[code] = row
    if sorted(patient_by_code) != list(range(len(patient_by_code))):
        raise ValueError("patient metadata codes are not contiguous")
    record_rows = []
    with (root / "records.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record_rows.append(json.loads(line))
    if len(record_rows) != schema.get("records") or not record_rows:
        raise ValueError("record metadata count is invalid")
    cursor = 0
    record_ids = set()
    for expected_code, row in enumerate(record_rows):
        if not isinstance(row, dict):
            raise ValueError("record metadata row is invalid")
        code = row.get("record_code")
        patient_code = row.get("patient_code")
        patient_id = row.get("patient_id")
        record_id = row.get("record_id")
        row_start, row_stop = row.get("row_start"), row.get("row_stop")
        windows = row.get("windows")
        relative = PurePosixPath(str(row.get("edf_relative_path", "")))
        if (
            code != expected_code
            or isinstance(patient_code, bool)
            or not isinstance(patient_code, int)
            or patient_code not in patient_by_code
            or patient_id != patient_by_code[patient_code].get("patient_id")
            or not isinstance(record_id, str)
            or not record_id
            or record_id in record_ids
            or isinstance(row_start, bool)
            or isinstance(row_stop, bool)
            or not isinstance(row_start, int)
            or not isinstance(row_stop, int)
            or row_start != cursor
            or row_stop <= row_start
            or isinstance(windows, bool)
            or not isinstance(windows, int)
            or windows != row_stop - row_start
            or relative.is_absolute()
            or not relative.parts
            or relative.parts[0].lower() != "train"
            or ".." in relative.parts
        ):
            raise ValueError("record metadata range or identity is invalid")
        fold = _strict_fold_id(row.get("outer_fold"), "record outer fold")
        if fold != _strict_fold_id(
            patient_by_code[patient_code].get("outer_fold"), "patient outer fold"
        ):
            raise ValueError("record metadata outer fold disagrees with patient")
        record_ids.add(record_id)
        cursor = row_stop
    if cursor != rows:
        raise ValueError("record metadata ranges do not cover all rows")
    patient_codes = np.memmap(root / "patient_code.u16", dtype="<u2", mode="r", shape=(rows,))
    record_codes = np.memmap(root / "record_code.u16", dtype="<u2", mode="r", shape=(rows,))
    starts = np.memmap(root / "starts.f64", dtype="<f8", mode="r", shape=(rows,))
    labels = np.memmap(root / "labels.i8", dtype=np.int8, mode="r", shape=(rows,))
    folds = np.memmap(root / "outer_fold.i8", dtype=np.int8, mode="r", shape=(rows,))
    if not np.isin(folds, np.arange(5)).all():
        raise ValueError("outer fold column contains invalid IDs")
    if not np.isfinite(starts).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("label or start column values are invalid")
    for expected_code, row in enumerate(record_rows):
        left, right = int(row["row_start"]), int(row["row_stop"])
        patient_code = int(row["patient_code"])
        expected_fold = int(row["outer_fold"])
        if (
            not np.all(record_codes[left:right] == expected_code)
            or not np.all(patient_codes[left:right] == patient_code)
            or not np.all(folds[left:right] == expected_fold)
            or not np.array_equal(
                starts[left:right], np.arange(right - left, dtype=np.float64)
            )
        ):
            raise ValueError("record metadata disagrees with column values")
    del patient_codes, record_codes, starts, labels, folds
    return {"passed": True, "rows": rows, "scope": schema.get("scope")}


def output_source_indices(path: str | Path) -> np.ndarray:
    schema = _load_json_object(Path(path) / "schema.json", "columnar schema")
    return np.arange(int(schema["rows"]), dtype=np.int64)


@dataclass(frozen=True)
class XGBStageConfig:
    num_boost_round: int = 10
    max_depth: int = 4
    learning_rate: float = 0.05
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    max_bin: int = 256
    max_rows_per_patient: int = 500
    train_block_rows: int = 4096
    score_block_rows: int = 25000
    nthread: int = 2
    seed: int = 42
    use_extmem: bool = False
    max_sampled_peak_rss_delta_bytes: int = 512 * 1024 * 1024

    def __post_init__(self) -> None:
        integer_fields = (
            "num_boost_round", "max_depth", "max_bin", "max_rows_per_patient",
            "train_block_rows", "score_block_rows", "nthread",
            "max_sampled_peak_rss_delta_bytes",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_rows_per_patient < 2:
            raise ValueError("max_rows_per_patient must be at least 2 for class preservation")
        if self.score_block_rows > 25000:
            raise ValueError("score_block_rows cannot exceed 25000")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.use_extmem, bool):
            raise ValueError("use_extmem must be boolean")
        floats = np.asarray(
            [
                self.learning_rate,
                self.min_child_weight,
                self.reg_lambda,
                self.subsample,
                self.colsample_bytree,
            ],
            dtype=np.float64,
        )
        if (
            not np.isfinite(floats).all()
            or self.learning_rate <= 0
            or self.min_child_weight < 0
            or self.reg_lambda < 0
            or not 0 < self.subsample <= 1
            or not 0 < self.colsample_bytree <= 1
        ):
            raise ValueError("XGBoost numeric parameters are invalid")

    def booster_params(self, *, scale_pos_weight: float = 1.0) -> dict[str, object]:
        if not np.isfinite(scale_pos_weight) or scale_pos_weight <= 0:
            raise ValueError("scale_pos_weight must be finite and positive")
        return {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "max_depth": self.max_depth,
            "eta": self.learning_rate,
            "min_child_weight": self.min_child_weight,
            "lambda": self.reg_lambda,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "max_bin": self.max_bin,
            "nthread": self.nthread,
            "seed": self.seed,
            "scale_pos_weight": float(scale_pos_weight),
        }


FORMAL_XGB_STAGE_CONFIG_V1 = XGBStageConfig(
    num_boost_round=300,
    max_depth=3,
    learning_rate=0.05,
    min_child_weight=5.0,
    reg_lambda=1.0,
    subsample=0.8,
    colsample_bytree=0.8,
    max_bin=256,
    max_rows_per_patient=250,
    train_block_rows=4096,
    score_block_rows=25000,
    nthread=2,
    seed=42,
    use_extmem=False,
    max_sampled_peak_rss_delta_bytes=512 * 1024 * 1024,
)
FORMAL_XGB_STAGE_CONFIG_ID = "tusz_xgb_stage_v1"


def _unique_patient_list(value: object, context: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} must be a non-empty patient list")
    if any(not isinstance(patient, str) or not patient for patient in value):
        raise ValueError(f"{context} contains an invalid patient ID")
    if len(value) != len(set(value)):
        raise ValueError(f"{context} contains duplicate patients")
    return list(value)


def resolve_xgb_stage_partition(
    manifest: Mapping[str, object],
    *,
    outer_fold: int,
    stage: str,
    inner_fold: int | None = None,
) -> dict[str, object]:
    """Resolve one exact manifest stage and reject any non-partitioned fold."""

    outer_fold = _strict_fold_id(outer_fold, "evaluation outer fold")
    if outer_fold not in range(5):
        raise ValueError("evaluation outer fold must be in 0..4")
    if stage not in {"inner_oof", "outer_final"}:
        raise ValueError("stage must be inner_oof or outer_final")
    if stage == "inner_oof":
        inner_fold = _strict_fold_id(inner_fold, "evaluation inner fold")
        if inner_fold not in range(4):
            raise ValueError("evaluation inner fold must be in 0..3")
    elif inner_fold is not None:
        raise ValueError("inner fold is forbidden for outer_final")
    if manifest.get("outer_folds_count") != 5 or manifest.get("inner_folds_count") != 4:
        raise ValueError("manifest must contain the complete 5x4 grid")
    assignment = manifest.get("outer_assignment")
    outer_entries = manifest.get("outer_folds")
    if not isinstance(assignment, dict) or not assignment or not isinstance(outer_entries, list):
        raise ValueError("manifest assignment or outer folds are invalid")
    all_patients = set(assignment)
    if any(not isinstance(patient, str) or not patient for patient in all_patients):
        raise ValueError("manifest contains an invalid patient ID")
    if set(_strict_fold_id(value, "outer assignment") for value in assignment.values()) != set(range(5)):
        raise ValueError("outer assignment does not cover 0..4")
    if len(outer_entries) != 5 or any(not isinstance(row, dict) for row in outer_entries):
        raise ValueError("manifest outer folds are incomplete")
    entry_by_id = {
        _strict_fold_id(row.get("fold"), "outer fold ID"): row for row in outer_entries
    }
    if set(entry_by_id) != set(range(5)) or len(entry_by_id) != len(outer_entries):
        raise ValueError("manifest outer fold IDs are duplicated or incomplete")
    for fold_id, outer in entry_by_id.items():
        held = set(_unique_patient_list(outer.get("held_out_patients"), "outer held patients"))
        training = set(_unique_patient_list(outer.get("training_patients"), "outer training patients"))
        expected_held = {
            patient for patient, value in assignment.items()
            if _strict_fold_id(value, "outer assignment") == fold_id
        }
        if held != expected_held or held & training or held | training != all_patients:
            raise ValueError(f"outer fold {fold_id} patient partition is invalid")
        inner_assignment = outer.get("inner_assignment")
        inner_entries = outer.get("inner_folds")
        if not isinstance(inner_assignment, dict) or set(inner_assignment) != training:
            raise ValueError(f"outer fold {fold_id} inner assignment is invalid")
        if set(_strict_fold_id(value, "inner assignment") for value in inner_assignment.values()) != set(range(4)):
            raise ValueError(f"outer fold {fold_id} inner assignment is incomplete")
        if not isinstance(inner_entries, list) or len(inner_entries) != 4 or any(
            not isinstance(row, dict) for row in inner_entries
        ):
            raise ValueError(f"outer fold {fold_id} inner folds are incomplete")
        inner_by_id = {
            _strict_fold_id(row.get("fold"), "inner fold ID"): row
            for row in inner_entries
        }
        if set(inner_by_id) != set(range(4)) or len(inner_by_id) != len(inner_entries):
            raise ValueError(f"outer fold {fold_id} inner fold IDs are invalid")
        for inner_id, inner in inner_by_id.items():
            inner_held = set(_unique_patient_list(inner.get("held_out_patients"), "inner held patients"))
            inner_training = set(_unique_patient_list(inner.get("training_patients"), "inner training patients"))
            expected_inner = {
                patient for patient, value in inner_assignment.items()
                if _strict_fold_id(value, "inner assignment") == inner_id
            }
            if (
                inner_held != expected_inner
                or inner_held & inner_training
                or inner_held | inner_training != training
            ):
                raise ValueError(f"outer fold {fold_id} inner fold {inner_id} partition is invalid")
    selected = entry_by_id[outer_fold]
    if stage == "outer_final":
        fit = sorted(selected["training_patients"])
        scored = sorted(selected["held_out_patients"])
    else:
        inner = {
            int(row["fold"]): row for row in selected["inner_folds"]
        }[int(inner_fold)]
        fit = sorted(inner["training_patients"])
        scored = sorted(inner["held_out_patients"])
    if not fit or not scored or set(fit) & set(scored):
        raise ValueError("fit/scored patient overlap or empty partition")
    return {
        "outer_fold": outer_fold,
        "stage": stage,
        "inner_fold": inner_fold,
        "fit_patients": fit,
        "scored_patients": scored,
    }


def _stable_patient_seed(seed: int, patient: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{patient}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _sample_fit_axis(
    records_by_patient: Mapping[str, Sequence[Mapping[str, object]]],
    patients: Sequence[str],
    max_rows_per_patient: int,
    seed: int,
    labels: np.ndarray,
) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    selected: list[np.ndarray] = []
    per_patient: dict[str, dict[str, int]] = {}
    for patient in sorted(patients):
        records = sorted(records_by_patient[patient], key=lambda row: int(row["record_code"]))
        counts = np.asarray(
            [int(row["row_stop"]) - int(row["row_start"]) for row in records],
            dtype=np.int64,
        )
        total = int(counts.sum())
        take = min(total, max_rows_per_patient)
        if take == total:
            offsets = np.arange(total, dtype=np.int64)
        else:
            rng = np.random.default_rng(_stable_patient_seed(seed, patient))
            offsets = np.sort(rng.choice(total, size=take, replace=False))
        cumulative = np.cumsum(counts)
        record_indices = np.searchsorted(cumulative, offsets, side="right")
        prior = np.where(record_indices == 0, 0, cumulative[record_indices - 1])
        starts = np.asarray(
            [int(records[index]["row_start"]) for index in record_indices],
            dtype=np.int64,
        )
        source_rows = starts + offsets - prior
        sampled_labels = np.asarray(labels[source_rows], dtype=np.int8)
        if not np.isin(sampled_labels, [0, 1]).all():
            raise ValueError("fit labels must be exactly 0 or 1")
        present = set(int(value) for value in sampled_labels)
        if len(present) == 1:
            missing = 1 - next(iter(present))
            replacement = -1
            seen = 0
            for row in records:
                row_start, row_stop = int(row["row_start"]), int(row["row_stop"])
                for block_start in range(row_start, row_stop, 25000):
                    block_stop = min(block_start + 25000, row_stop)
                    hits = np.flatnonzero(
                        np.asarray(labels[block_start:block_stop], dtype=np.int8) == missing
                    )
                    for hit in hits:
                        seen += 1
                        if int(rng.integers(seen)) == 0:
                            replacement = block_start + int(hit)
            if replacement >= 0:
                source_rows[-1] = replacement
                source_rows.sort()
                sampled_labels = np.asarray(labels[source_rows], dtype=np.int8)
        zeros = int(np.count_nonzero(sampled_labels == 0))
        ones = int(np.count_nonzero(sampled_labels == 1))
        per_patient[patient] = {"total": int(source_rows.size), "negative": zeros, "positive": ones}
        selected.append(source_rows)
    return np.concatenate(selected).astype("<i8", copy=False), per_patient


def _write_score_axis(
    destination: Path,
    records: Sequence[Mapping[str, object]],
) -> tuple[int, str]:
    count = sum(int(row["row_stop"]) - int(row["row_start"]) for row in records)
    axis = np.memmap(destination, dtype="<i8", mode="w+", shape=(count,))
    cursor = 0
    for row in sorted(records, key=lambda item: int(item["record_code"])):
        start, stop = int(row["row_start"]), int(row["row_stop"])
        size = stop - start
        axis[cursor:cursor + size] = np.arange(start, stop, dtype=np.int64)
        cursor += size
    axis.flush()
    del axis
    return count, _sha256(destination)


def _read_feature_rows(
    stream,
    indices: np.ndarray,
    *,
    feature_dim: int = 80,
) -> np.ndarray:
    """Read sorted source rows without faulting the full feature memmap into RSS."""

    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or indices.size == 0 or np.any(indices < 0):
        raise ValueError("feature row indices must be a non-empty non-negative vector")
    if indices.size > 1 and np.any(indices[1:] <= indices[:-1]):
        raise ValueError("feature row indices must be strictly increasing")
    result = np.empty((indices.size, feature_dim), dtype=np.float32)
    row_bytes = feature_dim * np.dtype("<f4").itemsize
    run_start = 0
    boundaries = np.flatnonzero(np.diff(indices) != 1) + 1
    for run_stop in np.append(boundaries, indices.size):
        source_start = int(indices[run_start])
        count = int(run_stop - run_start)
        stream.seek(source_start * row_bytes)
        payload = _read_exact(stream, count * row_bytes)
        result[run_start:run_stop] = np.frombuffer(
            payload, dtype="<f4", count=count * feature_dim
        ).reshape(count, feature_dim)
        run_start = int(run_stop)
    return result


def _axis_identity_digest(
    axis: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    labels: np.ndarray,
    block_rows: int = 25000,
) -> tuple[str, str, str, dict[str, int]]:
    digest = hashlib.sha256()
    identity_digest = hashlib.sha256()
    label_digest = hashlib.sha256()
    label_counts = {"0": 0, "1": 0}
    for start in range(0, axis.shape[0], block_rows):
        indices = np.asarray(axis[start:start + block_rows], dtype=np.int64)
        block_labels = np.asarray(labels[indices], dtype=np.int8)
        if not np.isin(block_labels, [0, 1]).all():
            raise ValueError("stage labels must be exactly 0 or 1")
        identity_payload = b"".join(
            (
                indices.astype("<i8", copy=False).tobytes(),
                np.asarray(patient_codes[indices], dtype="<u2").tobytes(),
                np.asarray(record_codes[indices], dtype="<u2").tobytes(),
            )
        )
        digest.update(identity_payload)
        digest.update(block_labels.tobytes())
        identity_digest.update(identity_payload)
        label_digest.update(block_labels.tobytes())
        label_counts["0"] += int(np.count_nonzero(block_labels == 0))
        label_counts["1"] += int(np.count_nonzero(block_labels == 1))
    return (
        digest.hexdigest(),
        identity_digest.hexdigest(),
        label_digest.hexdigest(),
        label_counts,
    )


def _file_state(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        getattr(stat, "st_ino", 0),
    )


def _close_memmap(value: object) -> None:
    mapping = getattr(value, "_mmap", None)
    if mapping is not None:
        mapping.close()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def run_xgb_stage(
    columnar_store: str | Path,
    fold_manifest: str | Path,
    output_dir: str | Path,
    *,
    outer_fold: int,
    stage: str,
    inner_fold: int | None = None,
    config: XGBStageConfig = XGBStageConfig(),
    expected_manifest_sha256: str = FROZEN_SOURCE_SHA256["fold_manifest"],
    allow_non_frozen_sources: bool = False,
    build_mode: str = "smoke",
) -> dict[str, object]:
    """Train and score exactly one manifest-defined XGBoost stage."""

    try:
        import xgboost as xgb
    except ImportError as error:
        raise RuntimeError("xgboost is required for xgb-stage-smoke") from error
    store, manifest_path, output = map(Path, (columnar_store, fold_manifest, output_dir))
    if build_mode not in {"smoke", "formal_v1"}:
        raise ValueError("build_mode must be smoke or formal_v1")
    formal = build_mode == "formal_v1"
    if formal and asdict(config) != asdict(FORMAL_XGB_STAGE_CONFIG_V1):
        raise ValueError("XGBoost stage build does not match frozen formal config v1")
    if output.exists():
        raise ValueError(f"output directory already exists: {output}")
    expected_manifest_sha256 = str(expected_manifest_sha256).lower()
    if (
        not formal
        and
        expected_manifest_sha256 != FROZEN_SOURCE_SHA256["fold_manifest"]
        and not allow_non_frozen_sources
    ):
        raise ValueError("non-frozen manifest requires explicit non-promotable test mode")
    if config.max_sampled_peak_rss_delta_bytes < max(
        config.train_block_rows, config.score_block_rows
    ) * 80 * 4:
        raise ValueError("XGBoost stage resource budget is below one configured feature block")
    staging = output.with_name(f"{output.name}.partial-{uuid.uuid4().hex}")
    started = time.perf_counter()
    features = labels = patient_codes = record_codes = None
    fit_axis = score_axis = scores = None
    iterator = dtrain = booster = None
    try:
        with _PeakRSSMonitor() as monitor:
            schema_path = store / "schema.json"
            schema_state = _file_state(schema_path)
            schema_bytes = schema_path.read_bytes()
            schema_hash = hashlib.sha256(schema_bytes).hexdigest()
            schema = json.loads(schema_bytes.decode("utf-8"))
            if not isinstance(schema, dict):
                raise ValueError("columnar schema must be a JSON object")
            validation = validate_columnar_store(store)
            if _file_state(schema_path) != schema_state or _sha256(schema_path) != schema_hash:
                raise ValueError("columnar schema changed during initial validation")
            if formal:
                if (
                    schema.get("promotable") is not True
                    or schema.get("scope") != "complete_official_train"
                    or schema.get("source_binding") != "frozen_official_train"
                    or schema.get("source_sha256") != FROZEN_SOURCE_SHA256
                ):
                    raise ValueError(
                        "formal build requires complete official promotable frozen train store"
                    )
                if allow_non_frozen_sources:
                    raise ValueError("formal build forbids non-frozen source overrides")
                if expected_manifest_sha256 != FROZEN_SOURCE_SHA256["fold_manifest"]:
                    raise ValueError("formal build requires the frozen manifest fingerprint")
            elif schema.get("promotable") is not True and not allow_non_frozen_sources:
                raise ValueError("formal XGBoost stages require a promotable frozen train store")
            manifest_bytes = manifest_path.read_bytes()
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            if manifest_sha != expected_manifest_sha256:
                raise ValueError("stage manifest fingerprint mismatch")
            if manifest_sha != schema.get("source_sha256", {}).get("fold_manifest"):
                raise ValueError("stage manifest does not match columnar source provenance")
            source_files = {
                "schema.json": schema_path,
                "features.f32": store / "features.f32",
                "labels.i8": store / "labels.i8",
                "patient_code.u16": store / "patient_code.u16",
                "record_code.u16": store / "record_code.u16",
                "records.jsonl": store / "records.jsonl",
                "patients.json": store / "patients.json",
                "fold_manifest": manifest_path,
            }
            source_states = {name: _file_state(path) for name, path in source_files.items()}
            expected_hashes = {
                "schema.json": schema_hash,
                "features.f32": schema["output_sha256"]["features.f32"],
                "labels.i8": schema["output_sha256"]["labels.i8"],
                "patient_code.u16": schema["output_sha256"]["patient_code.u16"],
                "record_code.u16": schema["output_sha256"]["record_code.u16"],
                "records.jsonl": schema["output_sha256"]["records.jsonl"],
                "patients.json": schema["output_sha256"]["patients.json"],
                "fold_manifest": manifest_sha,
            }
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("stage manifest must be a JSON object")
            partition = resolve_xgb_stage_partition(
                manifest,
                outer_fold=outer_fold,
                stage=stage,
                inner_fold=inner_fold,
            )
            patients = json.loads((store / "patients.json").read_text(encoding="utf-8"))
            records = [
                json.loads(line)
                for line in (store / "records.jsonl").read_text(encoding="utf-8").splitlines()
                if line
            ]
            store_patients = {str(row["patient_id"]) for row in patients}
            if store_patients != set(manifest["outer_assignment"]):
                raise ValueError("columnar/manifest patient universes differ")
            records_by_patient: dict[str, list[dict]] = {patient: [] for patient in store_patients}
            for row in records:
                records_by_patient[str(row["patient_id"])].append(row)
            fit_records = [
                row for patient in partition["fit_patients"]
                for row in records_by_patient[patient]
            ]
            scored_records = [
                row for patient in partition["scored_patients"]
                for row in records_by_patient[patient]
            ]
            fit_record_ids = {str(row["record_id"]) for row in fit_records}
            scored_record_ids = {str(row["record_id"]) for row in scored_records}
            if not fit_records or not scored_records or fit_record_ids & scored_record_ids:
                raise ValueError("fit/scored record partition is empty or overlapping")
            rows = int(validation["rows"])
            features = np.memmap(store / "features.f32", dtype="<f4", mode="r", shape=(rows, 80))
            labels = np.memmap(store / "labels.i8", dtype=np.int8, mode="r", shape=(rows,))
            patient_codes = np.memmap(store / "patient_code.u16", dtype="<u2", mode="r", shape=(rows,))
            record_codes = np.memmap(store / "record_code.u16", dtype="<u2", mode="r", shape=(rows,))
            staging.mkdir(parents=True, exist_ok=False)
            fit_axis_values, per_patient_sample_counts = _sample_fit_axis(
                records_by_patient,
                partition["fit_patients"],
                config.max_rows_per_patient,
                config.seed,
                labels,
            )
            if fit_axis_values.size == 0 or np.unique(fit_axis_values).size != fit_axis_values.size:
                raise ValueError("fit source axis is empty or duplicated")
            fit_axis_values.astype("<i8", copy=False).tofile(staging / "fit_source_row_index.i64")
            fit_axis = np.memmap(
                staging / "fit_source_row_index.i64", dtype="<i8", mode="r",
                shape=(fit_axis_values.size,),
            )
            del fit_axis_values
            scored_rows, score_axis_sha = _write_score_axis(
                staging / "score_source_row_index.i64", scored_records
            )
            score_axis = np.memmap(
                staging / "score_source_row_index.i64", dtype="<i8", mode="r",
                shape=(scored_rows,),
            )
            fit_ranges = [(int(row["row_start"]), int(row["row_stop"])) for row in fit_records]
            scored_ranges = [(int(row["row_start"]), int(row["row_stop"])) for row in scored_records]
            if any(
                max(fit_start, score_start) < min(fit_stop, score_stop)
                for fit_start, fit_stop in fit_ranges
                for score_start, score_stop in scored_ranges
            ):
                raise ValueError("fit/scored row ranges overlap")
            (
                fit_digest,
                fit_identity_digest,
                fit_label_digest,
                fit_label_counts,
            ) = _axis_identity_digest(
                fit_axis, patient_codes, record_codes, labels
            )
            if fit_label_counts["0"] <= 0 or fit_label_counts["1"] <= 0:
                raise ValueError("fit sample must contain both classes before training")
            if (
                sum(value["total"] for value in per_patient_sample_counts.values())
                != fit_axis.shape[0]
                or sum(value["negative"] for value in per_patient_sample_counts.values())
                != fit_label_counts["0"]
                or sum(value["positive"] for value in per_patient_sample_counts.values())
                != fit_label_counts["1"]
            ):
                raise RuntimeError("per-patient sampling audit does not reconcile globally")
            scale_pos_weight = fit_label_counts["0"] / fit_label_counts["1"]
            booster_params = config.booster_params(
                scale_pos_weight=scale_pos_weight
            )
            model_config = {
                "config_id": FORMAL_XGB_STAGE_CONFIG_ID if formal else "resource_smoke_dynamic",
                "num_boost_round": config.num_boost_round,
                "max_rows_per_patient": config.max_rows_per_patient,
                "train_block_rows": config.train_block_rows,
                "score_block_rows": config.score_block_rows,
                "booster_params": booster_params,
            }
            model_config_sha256 = hashlib.sha256(
                _canonical_json_bytes(model_config)
            ).hexdigest()
            source_bundle_sha256 = hashlib.sha256(
                _canonical_json_bytes(expected_hashes)
            ).hexdigest()
            (
                scored_digest,
                scored_identity_digest,
                scored_label_digest,
                scored_label_counts,
            ) = _axis_identity_digest(
                score_axis, patient_codes, record_codes, labels
            )

            class FitDataIter(xgb.DataIter):
                def __init__(self) -> None:
                    super().__init__(
                        cache_prefix=(
                            str(staging / "xgb_extmem_cache")
                            if config.use_extmem else None
                        ),
                        release_data=True,
                    )
                    self.cursor = 0

                def reset(self) -> None:
                    self.cursor = 0

                def next(self, input_data) -> bool:
                    if self.cursor >= fit_axis.shape[0]:
                        return False
                    end = min(self.cursor + config.train_block_rows, fit_axis.shape[0])
                    indices = np.array(
                        fit_axis[self.cursor:end], dtype=np.int64, copy=True
                    )
                    input_data(
                        data=np.asarray(features[indices], dtype=np.float32),
                        label=np.asarray(labels[indices], dtype=np.float32),
                    )
                    self.cursor = end
                    return True

            iterator = FitDataIter()
            matrix_class = (
                xgb.ExtMemQuantileDMatrix if config.use_extmem else xgb.QuantileDMatrix
            )
            dtrain = matrix_class(
                iterator, max_bin=config.max_bin, nthread=config.nthread
            )
            booster = xgb.train(
                booster_params,
                dtrain,
                num_boost_round=config.num_boost_round,
                verbose_eval=False,
            )
            booster.set_attr(
                convnext_formal_config_id=(
                    FORMAL_XGB_STAGE_CONFIG_ID if formal else "resource_smoke_dynamic"
                ),
                convnext_model_config_sha256=model_config_sha256,
                convnext_model_source_sha256=source_bundle_sha256,
                convnext_fit_identity_sha256=fit_identity_digest,
                convnext_fit_label_sha256=fit_label_digest,
                convnext_scored_identity_sha256=scored_identity_digest,
                convnext_scored_label_sha256=scored_label_digest,
            )
            booster.save_model(staging / "model.json")
            scores = np.memmap(
                staging / "scores.f32", dtype="<f4", mode="w+", shape=(scored_rows,)
            )
            coverage = 0
            with (store / "features.f32").open("rb") as feature_stream:
                for start in range(0, scored_rows, config.score_block_rows):
                    stop = min(start + config.score_block_rows, scored_rows)
                    indices = np.array(
                        score_axis[start:stop], dtype=np.int64, copy=True
                    )
                    score_features = _read_feature_rows(feature_stream, indices)
                    prediction = np.asarray(
                        booster.inplace_predict(score_features), dtype=np.float32
                    )
                    if prediction.shape != (stop - start,) or not np.isfinite(prediction).all():
                        raise ValueError("XGBoost score shape or finiteness gate failed")
                    if np.any(prediction < 0) or np.any(prediction > 1):
                        raise ValueError("XGBoost scores are outside probability range")
                    scores[start:stop] = prediction
                    coverage += prediction.size
            scores.flush()
            _close_memmap(scores)
            scores = None
            dtrain = None
            iterator = None
            gc.collect()
            for cache_file in staging.glob("xgb_extmem_cache*"):
                cache_file.unlink()
            for name, path in source_files.items():
                if _file_state(path) != source_states[name] or _sha256(path) != expected_hashes[name]:
                    raise ValueError(f"stage source changed during use: {name}")
            for mapping in (
                features, labels, patient_codes, record_codes, fit_axis, score_axis
            ):
                _close_memmap(mapping)
            features = labels = patient_codes = record_codes = None
            fit_axis = score_axis = booster = None
            gc.collect()
        resource = monitor.report()
        resource["max_sampled_peak_rss_delta_bytes"] = config.max_sampled_peak_rss_delta_bytes
        resource["passed"] = (
            int(resource["sampled_peak_rss_delta_bytes"])
            <= config.max_sampled_peak_rss_delta_bytes
        )
        if not resource["passed"]:
            raise ValueError(
                "XGBoost stage sampled RSS resource gate failed: "
                f"observed={resource['sampled_peak_rss_delta_bytes']} "
                f"limit={config.max_sampled_peak_rss_delta_bytes}"
            )
        elapsed = time.perf_counter() - started
        artifact_hashes = {
            name: _sha256(staging / name)
            for name in (
                "model.json", "scores.f32", "fit_source_row_index.i64",
                "score_source_row_index.i64",
            )
        }
        audit = {
            "format_version": 1,
            "scope": (
                "formal_frozen_train_stage_v1"
                if formal else "non_promotable_resource_smoke"
            ),
            "promotable": formal,
            "build_mode": build_mode,
            "formal_config_id": FORMAL_XGB_STAGE_CONFIG_ID if formal else None,
            "partition": partition,
            "fit": {
                "patients": len(partition["fit_patients"]),
                "records": len(fit_record_ids),
                "rows": int(os.path.getsize(staging / "fit_source_row_index.i64") // 8),
                "identity_label_sha256": fit_digest,
                "source_identity_sha256": fit_identity_digest,
                "label_sha256": fit_label_digest,
                "label_counts": fit_label_counts,
                "per_patient_sample_counts": per_patient_sample_counts,
            },
            "scored": {
                "patients": len(partition["scored_patients"]),
                "records": len(scored_record_ids),
                "rows": scored_rows,
                "identity_label_sha256": scored_digest,
                "source_identity_sha256": scored_identity_digest,
                "label_sha256": scored_label_digest,
                "label_counts": scored_label_counts,
            },
            "patient_record_row_isolation_passed": True,
            "score_coverage_passed": coverage == scored_rows,
            "score_axis_sha256": score_axis_sha,
            "config": asdict(config),
            "model_config": model_config,
            "scale_pos_weight": scale_pos_weight,
            "config_sha256": model_config_sha256,
            "source_sha256": expected_hashes,
            "model_source_sha256": source_bundle_sha256,
            "artifacts_sha256": artifact_hashes,
            "stage_audit_mapping": {
                "model_artifact_path": "model.json",
                "model_artifact_sha256": artifact_hashes["model.json"],
                "scores_artifact_path": "scores.f32",
                "scores_artifact_sha256": artifact_hashes["scores.f32"],
                "fit_axis_artifact_path": "fit_source_row_index.i64",
                "fit_axis_artifact_sha256": artifact_hashes["fit_source_row_index.i64"],
                "score_axis_artifact_path": "score_source_row_index.i64",
                "score_axis_artifact_sha256": artifact_hashes["score_source_row_index.i64"],
                "model_config_sha256": model_config_sha256,
                "model_source_sha256": source_bundle_sha256,
                "fit_source_identity_sha256": fit_identity_digest,
                "fit_label_sha256": fit_label_digest,
                "fit_identity_label_sha256": fit_digest,
                "fit_rows": int(os.path.getsize(staging / "fit_source_row_index.i64") // 8),
                "scored_source_identity_sha256": scored_identity_digest,
                "scored_label_sha256": scored_label_digest,
                "scored_identity_label_sha256": scored_digest,
                "scored_rows": scored_rows,
                "score_axis_sha256": score_axis_sha,
            },
            "xgboost_version": xgb.__version__,
            "elapsed_seconds": elapsed,
            "resource": resource,
        }
        if not audit["score_coverage_passed"]:
            raise ValueError("XGBoost score coverage gate failed")
        (staging / "training_audit.json").write_bytes(_canonical_json_bytes(audit))
        verification = None
        if formal:
            resource["rss_measurement"] = (
                "psutil_sampled_process_rss_10ms_train_and_all_verification"
            )
            audit["resource"] = resource
            (staging / "training_audit.json").write_bytes(
                _canonical_json_bytes(audit)
            )
            for _verification_attempt in range(3):
                with _PeakRSSMonitor() as verification_monitor:
                    verification = verify_xgb_stage_artifact(
                        staging,
                        store,
                        manifest_path,
                        require_formal=True,
                        expected_manifest_sha256=FROZEN_SOURCE_SHA256["fold_manifest"],
                    )
                verification_resource = verification_monitor.report()
                observed_peak = max(
                    int(resource["sampled_peak_rss_bytes"]),
                    int(verification_resource["sampled_peak_rss_bytes"]),
                )
                if observed_peak <= int(resource["sampled_peak_rss_bytes"]):
                    break
                resource["sampled_peak_rss_bytes"] = observed_peak
                resource["sampled_peak_rss_delta_bytes"] = max(
                    0, observed_peak - int(resource["rss_start_bytes"])
                )
                resource["passed"] = (
                    int(resource["sampled_peak_rss_delta_bytes"])
                    <= config.max_sampled_peak_rss_delta_bytes
                )
                if not resource["passed"]:
                    raise ValueError(
                        "formal artifact verification resource gate failed: "
                        f"observed={resource['sampled_peak_rss_delta_bytes']} "
                        f"limit={config.max_sampled_peak_rss_delta_bytes}"
                    )
                audit["resource"] = resource
                (staging / "training_audit.json").write_bytes(
                    _canonical_json_bytes(audit)
                )
            else:
                raise ValueError("formal verification RSS did not stabilize")
        os.replace(staging, output)
        return {
            "passed": True,
            "output": str(output.resolve()),
            "scope": audit["scope"],
            "promotable": formal,
            "outer_fold": outer_fold,
            "stage": stage,
            "inner_fold": inner_fold,
            "fit_rows": audit["fit"]["rows"],
            "scored_rows": scored_rows,
            "elapsed_seconds": time.perf_counter() - started,
            "resource": resource,
            "training_audit_sha256": (
                verification["training_audit_sha256"]
                if verification is not None
                else _sha256(output / "training_audit.json")
            ),
        }
    except Exception as error:
        for mapping in (
            scores, features, labels, patient_codes, record_codes, fit_axis, score_axis
        ):
            try:
                _close_memmap(mapping)
            except Exception:
                pass
        scores = features = labels = patient_codes = record_codes = None
        fit_axis = score_axis = iterator = dtrain = booster = None
        gc.collect()
        if staging.exists():
            try:
                for cache_file in staging.glob("xgb_extmem_cache*"):
                    cache_file.unlink(missing_ok=True)
                shutil.rmtree(staging)
            except Exception as cleanup_error:
                error.add_note(f"staging cleanup also failed: {cleanup_error}")
        raise


def verify_xgb_stage_artifact(
    stage_dir: str | Path,
    columnar_store: str | Path,
    fold_manifest: str | Path,
    *,
    require_formal: bool = True,
    expected_manifest_sha256: str = FROZEN_SOURCE_SHA256["fold_manifest"],
    allow_non_frozen_sources: bool = False,
) -> dict[str, object]:
    """Independently verify one published or staged XGBoost artifact bundle."""

    try:
        import xgboost as xgb
    except ImportError as error:
        raise RuntimeError("xgboost is required for stage artifact verification") from error

    stage_root, store, manifest_path = map(
        Path, (stage_dir, columnar_store, fold_manifest)
    )
    expected_files = {
        "model.json",
        "scores.f32",
        "fit_source_row_index.i64",
        "score_source_row_index.i64",
        "training_audit.json",
    }
    if not stage_root.is_dir() or {
        path.name for path in stage_root.iterdir() if path.is_file()
    } != expected_files:
        raise ValueError("stage artifact file set is missing or unexpected")
    audit_path = stage_root / "training_audit.json"
    audit_bytes = audit_path.read_bytes()
    audit = json.loads(audit_bytes.decode("utf-8"))
    if not isinstance(audit, dict) or audit_bytes != _canonical_json_bytes(audit):
        raise ValueError("training audit is not canonical JSON")
    if require_formal:
        if (
            audit.get("scope") != "formal_frozen_train_stage_v1"
            or audit.get("promotable") is not True
            or audit.get("build_mode") != "formal_v1"
            or audit.get("formal_config_id") != FORMAL_XGB_STAGE_CONFIG_ID
            or audit.get("config") != asdict(FORMAL_XGB_STAGE_CONFIG_V1)
        ):
            raise ValueError("formal stage scope or frozen config is invalid")
        if allow_non_frozen_sources:
            raise ValueError("formal verification forbids non-frozen overrides")
    elif audit.get("scope") != "non_promotable_resource_smoke" or audit.get("promotable") is not False:
        raise ValueError("smoke stage must remain non-promotable")
    expected_manifest_sha256 = str(expected_manifest_sha256).lower()
    if (
        require_formal
        and expected_manifest_sha256 != FROZEN_SOURCE_SHA256["fold_manifest"]
    ):
        raise ValueError("formal verification requires frozen manifest SHA")
    if (
        not require_formal
        and expected_manifest_sha256 != FROZEN_SOURCE_SHA256["fold_manifest"]
        and not allow_non_frozen_sources
    ):
        raise ValueError("custom verification requires non-promotable test mode")
    validation = validate_columnar_store(store)
    schema_path = store / "schema.json"
    schema = _load_json_object(schema_path, "columnar schema")
    if require_formal and (
        schema.get("promotable") is not True
        or schema.get("scope") != "complete_official_train"
        or schema.get("source_sha256") != FROZEN_SOURCE_SHA256
    ):
        raise ValueError("formal verification requires complete official train store")
    source_files = {
        "schema.json": schema_path,
        "features.f32": store / "features.f32",
        "labels.i8": store / "labels.i8",
        "patient_code.u16": store / "patient_code.u16",
        "record_code.u16": store / "record_code.u16",
        "records.jsonl": store / "records.jsonl",
        "patients.json": store / "patients.json",
        "fold_manifest": manifest_path,
    }
    before_states = {name: _file_state(path) for name, path in source_files.items()}
    actual_sources = {name: _sha256(path) for name, path in source_files.items()}
    if actual_sources != audit.get("source_sha256"):
        raise ValueError("stage source hash bundle drifted")
    if actual_sources["fold_manifest"] != expected_manifest_sha256:
        raise ValueError("stage manifest hash drifted")
    if hashlib.sha256(_canonical_json_bytes(actual_sources)).hexdigest() != audit.get(
        "model_source_sha256"
    ):
        raise ValueError("model source bundle hash drifted")
    manifest = _load_json_object(manifest_path, "fold manifest")
    recorded_partition = audit.get("partition")
    if not isinstance(recorded_partition, dict):
        raise ValueError("stage partition audit is missing")
    resolved_partition = resolve_xgb_stage_partition(
        manifest,
        outer_fold=recorded_partition.get("outer_fold"),
        stage=recorded_partition.get("stage"),
        inner_fold=recorded_partition.get("inner_fold"),
    )
    if resolved_partition != recorded_partition:
        raise ValueError("stage partition differs from frozen manifest")
    model_config = audit.get("model_config")
    if not isinstance(model_config, dict) or hashlib.sha256(
        _canonical_json_bytes(model_config)
    ).hexdigest() != audit.get("config_sha256"):
        raise ValueError("model config hash drifted")
    fit = audit.get("fit")
    scored = audit.get("scored")
    if not isinstance(fit, dict) or not isinstance(scored, dict):
        raise ValueError("fit/scored audit is missing")
    fit_rows, scored_rows = fit.get("rows"), scored.get("rows")
    if (
        isinstance(fit_rows, bool)
        or not isinstance(fit_rows, int)
        or fit_rows <= 0
        or isinstance(scored_rows, bool)
        or not isinstance(scored_rows, int)
        or scored_rows <= 0
    ):
        raise ValueError("fit/scored row counts are invalid")
    artifacts = audit.get("artifacts_sha256")
    if not isinstance(artifacts, dict):
        raise ValueError("artifact hash bundle is missing")
    for name in expected_files - {"training_audit.json"}:
        if artifacts.get(name) != _sha256(stage_root / name):
            raise ValueError(f"stage artifact hash drifted: {name}")
    if (stage_root / "fit_source_row_index.i64").stat().st_size != fit_rows * 8:
        raise ValueError("fit axis size mismatch")
    if (stage_root / "score_source_row_index.i64").stat().st_size != scored_rows * 8:
        raise ValueError("score axis size mismatch")
    if (stage_root / "scores.f32").stat().st_size != scored_rows * 4:
        raise ValueError("score probability size mismatch")
    total_rows = int(validation["rows"])
    fit_axis = np.memmap(
        stage_root / "fit_source_row_index.i64", dtype="<i8", mode="r", shape=(fit_rows,)
    )
    score_axis = np.memmap(
        stage_root / "score_source_row_index.i64", dtype="<i8", mode="r", shape=(scored_rows,)
    )
    labels = np.memmap(store / "labels.i8", dtype=np.int8, mode="r", shape=(total_rows,))
    patient_codes = np.memmap(
        store / "patient_code.u16", dtype="<u2", mode="r", shape=(total_rows,)
    )
    record_codes = np.memmap(
        store / "record_code.u16", dtype="<u2", mode="r", shape=(total_rows,)
    )
    scores = np.memmap(
        stage_root / "scores.f32", dtype="<f4", mode="r", shape=(scored_rows,)
    )
    try:
        if (
            np.any(fit_axis < 0)
            or np.any(fit_axis >= total_rows)
            or np.unique(fit_axis).size != fit_rows
            or np.any(score_axis < 0)
            or np.any(score_axis >= total_rows)
            or (scored_rows > 1 and np.any(score_axis[1:] <= score_axis[:-1]))
        ):
            raise ValueError("fit or score source axis is invalid")
        if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
            raise ValueError("score probabilities are invalid")
        records = [
            json.loads(line)
            for line in (store / "records.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        records_by_patient: dict[str, list[dict]] = {
            patient: [] for patient in manifest["outer_assignment"]
        }
        for row in records:
            records_by_patient[str(row["patient_id"])].append(row)
        expected_fit_axis, expected_per_patient = _sample_fit_axis(
            records_by_patient,
            resolved_partition["fit_patients"],
            XGBStageConfig(**audit["config"]).max_rows_per_patient,
            XGBStageConfig(**audit["config"]).seed,
            labels,
        )
        if not np.array_equal(fit_axis, expected_fit_axis):
            raise ValueError("fit axis differs from deterministic manifest sampling")
        expected_score_records = sorted(
            (
                row
                for patient in resolved_partition["scored_patients"]
                for row in records_by_patient[patient]
            ),
            key=lambda row: int(row["record_code"]),
        )
        expected_scored_rows = sum(
            int(row["row_stop"]) - int(row["row_start"])
            for row in expected_score_records
        )
        if expected_scored_rows != scored_rows:
            raise ValueError("score axis does not cover the full held record set")
        cursor = 0
        for row in expected_score_records:
            row_start, row_stop = int(row["row_start"]), int(row["row_stop"])
            for block_start in range(row_start, row_stop, 25000):
                block_stop = min(block_start + 25000, row_stop)
                count = block_stop - block_start
                if not np.array_equal(
                    score_axis[cursor:cursor + count],
                    np.arange(block_start, block_stop, dtype=np.int64),
                ):
                    raise ValueError("score axis differs from manifest held record rows")
                cursor += count
        expected_fit_records = {
            str(row["record_id"])
            for patient in resolved_partition["fit_patients"]
            for row in records_by_patient[patient]
        }
        if (
            fit.get("patients") != len(resolved_partition["fit_patients"])
            or fit.get("records") != len(expected_fit_records)
            or scored.get("patients") != len(resolved_partition["scored_patients"])
            or scored.get("records") != len(expected_score_records)
            or fit.get("per_patient_sample_counts") != expected_per_patient
            or audit.get("score_coverage_passed") is not True
            or audit.get("patient_record_row_isolation_passed") is not True
        ):
            raise ValueError("fit/scored manifest coverage audit is inconsistent")
        fit_digests = _axis_identity_digest(
            fit_axis, patient_codes, record_codes, labels
        )
        scored_digests = _axis_identity_digest(
            score_axis, patient_codes, record_codes, labels
        )
        for section, digests in ((fit, fit_digests), (scored, scored_digests)):
            combined, identity, label, counts = digests
            if (
                section.get("identity_label_sha256") != combined
                or section.get("source_identity_sha256") != identity
                or section.get("label_sha256") != label
                or section.get("label_counts") != counts
            ):
                raise ValueError("fit/scored identity or label digest drifted")
        if fit["label_counts"]["0"] <= 0 or fit["label_counts"]["1"] <= 0:
            raise ValueError("verified fit sample must contain both classes")
        derived_scale = fit["label_counts"]["0"] / fit["label_counts"]["1"]
        recorded_config = XGBStageConfig(**audit["config"])
        expected_model_config = {
            "config_id": (
                FORMAL_XGB_STAGE_CONFIG_ID
                if require_formal else "resource_smoke_dynamic"
            ),
            "num_boost_round": recorded_config.num_boost_round,
            "max_rows_per_patient": recorded_config.max_rows_per_patient,
            "train_block_rows": recorded_config.train_block_rows,
            "score_block_rows": recorded_config.score_block_rows,
            "booster_params": recorded_config.booster_params(
                scale_pos_weight=derived_scale
            ),
        }
        if (
            audit.get("scale_pos_weight") != derived_scale
            or model_config != expected_model_config
        ):
            raise ValueError("derived scale_pos_weight or model config is inconsistent")
        model = xgb.Booster()
        model.load_model(stage_root / "model.json")
        expected_attributes = {
            "convnext_formal_config_id": (
                FORMAL_XGB_STAGE_CONFIG_ID
                if require_formal else "resource_smoke_dynamic"
            ),
            "convnext_model_config_sha256": audit["config_sha256"],
            "convnext_model_source_sha256": audit["model_source_sha256"],
            "convnext_fit_identity_sha256": fit["source_identity_sha256"],
            "convnext_fit_label_sha256": fit["label_sha256"],
            "convnext_scored_identity_sha256": scored["source_identity_sha256"],
            "convnext_scored_label_sha256": scored["label_sha256"],
        }
        if model.attributes() != expected_attributes:
            raise ValueError("model-embedded provenance attributes drifted")
        if model.num_boosted_rounds() != recorded_config.num_boost_round:
            raise ValueError("model tree count differs from frozen config")
        with (store / "features.f32").open("rb") as feature_stream:
            for start in range(0, scored_rows, recorded_config.score_block_rows):
                stop = min(start + recorded_config.score_block_rows, scored_rows)
                indices = np.asarray(score_axis[start:stop], dtype=np.int64)
                score_features = _read_feature_rows(feature_stream, indices)
                prediction = np.asarray(
                    model.inplace_predict(score_features), dtype=np.float32
                )
                if not np.array_equal(prediction, np.asarray(scores[start:stop])):
                    raise ValueError("stored probabilities do not match model predictions")
        model = None
        patient_metadata = json.loads(
            (store / "patients.json").read_text(encoding="utf-8")
        )
        patient_by_code = {
            int(row["patient_code"]): str(row["patient_id"])
            for row in patient_metadata
        }
        observed_per_patient = {
            patient: {"total": 0, "negative": 0, "positive": 0}
            for patient in resolved_partition["fit_patients"]
        }
        for start in range(0, fit_rows, 25000):
            indices = np.asarray(fit_axis[start:start + 25000], dtype=np.int64)
            block_patients = np.asarray(patient_codes[indices], dtype=np.uint16)
            block_labels = np.asarray(labels[indices], dtype=np.int8)
            for code in np.unique(block_patients):
                patient = patient_by_code[int(code)]
                selected = block_labels[block_patients == code]
                observed_per_patient[patient]["total"] += int(selected.size)
                observed_per_patient[patient]["negative"] += int(
                    np.count_nonzero(selected == 0)
                )
                observed_per_patient[patient]["positive"] += int(
                    np.count_nonzero(selected == 1)
                )
        if observed_per_patient != fit.get("per_patient_sample_counts"):
            raise ValueError("per-patient sampling audit drifted")
        mapping = audit.get("stage_audit_mapping")
        expected_mapping = {
            "model_artifact_path": "model.json",
            "model_artifact_sha256": artifacts["model.json"],
            "scores_artifact_path": "scores.f32",
            "scores_artifact_sha256": artifacts["scores.f32"],
            "fit_axis_artifact_path": "fit_source_row_index.i64",
            "fit_axis_artifact_sha256": artifacts["fit_source_row_index.i64"],
            "score_axis_artifact_path": "score_source_row_index.i64",
            "score_axis_artifact_sha256": artifacts["score_source_row_index.i64"],
            "model_config_sha256": audit["config_sha256"],
            "model_source_sha256": audit["model_source_sha256"],
            "fit_source_identity_sha256": fit["source_identity_sha256"],
            "fit_label_sha256": fit["label_sha256"],
            "fit_identity_label_sha256": fit["identity_label_sha256"],
            "fit_rows": fit_rows,
            "scored_source_identity_sha256": scored["source_identity_sha256"],
            "scored_label_sha256": scored["label_sha256"],
            "scored_identity_label_sha256": scored["identity_label_sha256"],
            "scored_rows": scored_rows,
            "score_axis_sha256": audit["score_axis_sha256"],
        }
        if mapping != expected_mapping:
            raise ValueError("StageAudit mapping is incomplete or inconsistent")
    finally:
        for mapping in (fit_axis, score_axis, labels, patient_codes, record_codes, scores):
            _close_memmap(mapping)
    for name, path in source_files.items():
        if _file_state(path) != before_states[name] or _sha256(path) != actual_sources[name]:
            raise ValueError(f"source changed during artifact verification: {name}")
    return {
        "passed": True,
        "scope": audit["scope"],
        "promotable": audit["promotable"],
        "training_audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "model_sha256": artifacts["model.json"],
        "scores_sha256": artifacts["scores.f32"],
    }


NESTED_STAGE_MANIFEST_NAME = "nested_stage_manifest_v1.json"
NESTED_STAGE_FORMAT_ID = "tusz_xgb_nested_stages_v1"
FORMAL_STAGE_CHILD_TIMEOUT_SECONDS = 600
_STAGE_ARTIFACT_NAMES = (
    "model.json",
    "scores.f32",
    "fit_source_row_index.i64",
    "score_source_row_index.i64",
    "training_audit.json",
)


def _nested_stage_specs() -> list[dict[str, object]]:
    specs: list[dict[str, object]] = []
    for outer_fold in range(5):
        for inner_fold in range(4):
            specs.append(
                {
                    "outer_fold": outer_fold,
                    "stage": "inner_oof",
                    "inner_fold": inner_fold,
                    "path": f"outer{outer_fold}_inner{inner_fold}",
                }
            )
        specs.append(
            {
                "outer_fold": outer_fold,
                "stage": "outer_final",
                "inner_fold": None,
                "path": f"outer{outer_fold}_outer_final",
            }
        )
    return specs


def _terminate_process_tree(process: subprocess.Popen) -> None:
    """Terminate a timed-out child and every descendant, then reap it."""

    targets = []
    try:
        import psutil

        try:
            parent = psutil.Process(process.pid)
            try:
                descendants = parent.children(recursive=True)
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                descendants = []
            targets = list(reversed(descendants)) + [parent]
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            targets = []
        for target in targets:
            try:
                target.terminate()
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue
        try:
            _, alive = psutil.wait_procs(targets, timeout=3.0)
        except Exception:
            alive = targets
        for target in alive:
            try:
                target.kill()
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue
        try:
            psutil.wait_procs(alive, timeout=3.0)
        except Exception:
            pass
    except ImportError:
        pass
    if process.poll() is None:
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                    shell=False,
                )
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except Exception:
            pass
    if process.poll() is None:
        process.kill()
    try:
        process.wait(timeout=5.0)
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5.0)


def _run_formal_stage_subprocess(
    columnar_store: str | Path,
    fold_manifest: str | Path,
    output_dir: str | Path,
    *,
    outer_fold: int,
    stage: str,
    inner_fold: int | None = None,
    config: XGBStageConfig = FORMAL_XGB_STAGE_CONFIG_V1,
    expected_manifest_sha256: str = FROZEN_SOURCE_SHA256["fold_manifest"],
    allow_non_frozen_sources: bool = False,
    build_mode: str = "formal_v1",
) -> dict[str, object]:
    """Run exactly one frozen formal stage in a fresh, sequential child process."""

    if (
        asdict(config) != asdict(FORMAL_XGB_STAGE_CONFIG_V1)
        or expected_manifest_sha256 != FROZEN_SOURCE_SHA256["fold_manifest"]
        or allow_non_frozen_sources
        or build_mode != "formal_v1"
    ):
        raise ValueError("isolated formal child requires the exact frozen stage contract")
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode",
        "xgb-stage-build",
        "--columnar-store",
        str(Path(columnar_store).resolve()),
        "--fold-manifest",
        str(Path(fold_manifest).resolve()),
        "--output-dir",
        str(Path(output_dir).resolve()),
        "--outer-fold",
        str(outer_fold),
        "--stage",
        stage,
    ]
    if inner_fold is not None:
        command.extend(("--inner-fold", str(inner_fold)))
    try:
        child = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="strict",
            shell=False,
            start_new_session=(os.name != "nt"),
            creationflags=(
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            ),
        )
        stdout, stderr = child.communicate(timeout=FORMAL_STAGE_CHILD_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as error:
        _terminate_process_tree(child)
        try:
            child.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            for pipe in (child.stdout, child.stderr):
                if pipe is not None:
                    pipe.close()
            _terminate_process_tree(child)
        raise RuntimeError(
            f"isolated formal stage child timed out after "
            f"{FORMAL_STAGE_CHILD_TIMEOUT_SECONDS}s"
        ) from error
    if child.returncode != 0:
        detail = stderr.strip()[-2000:]
        raise RuntimeError(
            f"isolated formal stage child exit {child.returncode}: {detail}"
        )
    if stderr != "":
        raise ValueError("isolated formal stage child protocol emitted stderr")
    try:
        result = json.loads(stdout)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("isolated formal stage child protocol is not canonical JSON") from error
    if not isinstance(result, dict) or stdout != json.dumps(
        result, indent=2, sort_keys=True
    ) + "\n":
        raise ValueError("isolated formal stage child protocol is invalid")
    expected_output = str(Path(output_dir).resolve())
    if (
        result.get("passed") is not True
        or result.get("scope") != "formal_frozen_train_stage_v1"
        or result.get("promotable") is not True
        or result.get("outer_fold") != outer_fold
        or result.get("stage") != stage
        or result.get("inner_fold") != inner_fold
        or result.get("output") != expected_output
    ):
        raise ValueError("isolated formal stage child protocol evidence mismatch")
    _validate_frozen_resource_evidence(
        result.get("resource"),
        context="isolated child stage",
        measurement="psutil_sampled_process_rss_10ms_train_and_all_verification",
    )
    return result


def _nested_source_paths(
    columnar_store: Path, fold_manifest: Path
) -> dict[str, Path]:
    return {
        "schema.json": columnar_store / "schema.json",
        "features.f32": columnar_store / "features.f32",
        "labels.i8": columnar_store / "labels.i8",
        "patient_code.u16": columnar_store / "patient_code.u16",
        "record_code.u16": columnar_store / "record_code.u16",
        "starts.f64": columnar_store / "starts.f64",
        "outer_fold.i8": columnar_store / "outer_fold.i8",
        "records.jsonl": columnar_store / "records.jsonl",
        "patients.json": columnar_store / "patients.json",
        "fold_manifest": fold_manifest,
    }


def _capture_formal_nested_source_snapshot(
    columnar_store: str | Path, fold_manifest: str | Path
) -> dict[str, object]:
    store, manifest_path = map(Path, (columnar_store, fold_manifest))
    validation = validate_columnar_store(store)
    schema = _load_json_object(store / "schema.json", "columnar schema")
    if (
        validation.get("passed") is not True
        or validation.get("rows") != FROZEN_TRAIN_ROWS
        or validation.get("scope") != "complete_official_train"
        or schema.get("scope") != "complete_official_train"
        or schema.get("promotable") is not True
        or schema.get("source_binding") != "frozen_official_train"
        or schema.get("source_sha256") != FROZEN_SOURCE_SHA256
    ):
        raise ValueError(
            "nested build requires the complete official promotable frozen train store"
        )
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != FROZEN_SOURCE_SHA256["fold_manifest"]:
        raise ValueError("nested build requires the exact frozen fold manifest")
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("nested fold manifest must be a JSON object")
    for spec in _nested_stage_specs():
        resolve_xgb_stage_partition(
            manifest,
            outer_fold=int(spec["outer_fold"]),
            stage=str(spec["stage"]),
            inner_fold=spec["inner_fold"],
        )
    files = {}
    for name, path in _nested_source_paths(store, manifest_path).items():
        state = _file_state(path)
        files[name] = {
            "bytes": state[0],
            "state": list(state),
            "sha256": _sha256(path),
        }
    expected_output_hashes = schema.get("output_sha256")
    if not isinstance(expected_output_hashes, dict):
        raise ValueError("columnar output hashes are missing")
    for name in files:
        expected = (
            FROZEN_SOURCE_SHA256["fold_manifest"]
            if name == "fold_manifest"
            else (
                hashlib.sha256((store / "schema.json").read_bytes()).hexdigest()
                if name == "schema.json"
                else expected_output_hashes.get(name)
            )
        )
        if files[name]["sha256"] != expected:
            raise ValueError(f"nested source fingerprint mismatch: {name}")
    return {
        "columnar_store": str(store.resolve()),
        "fold_manifest": str(manifest_path.resolve()),
        "files": files,
    }


def _assert_nested_sources_unchanged(
    snapshot: Mapping[str, object],
    columnar_store: Path,
    fold_manifest: Path,
    *,
    include_hash: bool,
) -> None:
    recorded = snapshot.get("files")
    if not isinstance(recorded, dict):
        raise ValueError("nested source snapshot is invalid")
    for name, path in _nested_source_paths(columnar_store, fold_manifest).items():
        evidence = recorded.get(name)
        if not isinstance(evidence, dict) or list(_file_state(path)) != evidence.get("state"):
            raise ValueError(f"nested source changed during build: {name}")
        if include_hash and _sha256(path) != evidence.get("sha256"):
            raise ValueError(f"nested source changed during build: {name}")


def _validate_nested_stage_entries(entries: object) -> list[dict[str, object]]:
    if not isinstance(entries, list) or len(entries) != 25:
        raise ValueError("nested stage manifest must contain the complete 25 stages")
    expected = _nested_stage_specs()
    observed_coordinates = []
    observed_paths = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("nested stage entry is invalid")
        observed_coordinates.append(
            (entry.get("outer_fold"), entry.get("stage"), entry.get("inner_fold"))
        )
        observed_paths.append(entry.get("path"))
        artifacts = entry.get("artifacts_sha256")
        if not isinstance(artifacts, dict) or set(artifacts) != set(_STAGE_ARTIFACT_NAMES):
            raise ValueError("nested stage artifact hashes are incomplete")
    expected_coordinates = [
        (row["outer_fold"], row["stage"], row["inner_fold"]) for row in expected
    ]
    expected_paths = [row["path"] for row in expected]
    if (
        observed_coordinates != expected_coordinates
        or observed_paths != expected_paths
        or len(set(observed_coordinates)) != 25
        or len(set(observed_paths)) != 25
    ):
        raise ValueError("nested stages are duplicated, incomplete, or out of order")
    return entries


def _positive_count(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context} must be a positive integer")
    return value


def _validate_frozen_resource_evidence(
    resource: object,
    *,
    context: str,
    measurement: str,
) -> dict[str, object]:
    if not isinstance(resource, dict):
        raise ValueError(f"{context} resource evidence is missing")
    integer_fields = (
        "rss_start_bytes",
        "rss_end_bytes",
        "sampled_peak_rss_bytes",
        "sampled_peak_rss_delta_bytes",
        "max_sampled_peak_rss_delta_bytes",
    )
    values = {}
    for name in integer_fields:
        value = resource.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{context} resource {name} is invalid")
        values[name] = value
    limit = FORMAL_XGB_STAGE_CONFIG_V1.max_sampled_peak_rss_delta_bytes
    expected_delta = max(
        0, values["sampled_peak_rss_bytes"] - values["rss_start_bytes"]
    )
    expected_passed = expected_delta <= limit
    if (
        values["sampled_peak_rss_bytes"] < values["rss_start_bytes"]
        or values["sampled_peak_rss_bytes"] < values["rss_end_bytes"]
        or values["sampled_peak_rss_delta_bytes"] != expected_delta
        or values["max_sampled_peak_rss_delta_bytes"] != limit
        or resource.get("rss_measurement") != measurement
        or not isinstance(resource.get("passed"), bool)
        or resource.get("passed") != expected_passed
        or not expected_passed
    ):
        raise ValueError(f"{context} resource evidence is inconsistent or failed")
    return resource


def _collect_nested_stage_entry(
    stage_dir: Path,
    spec: Mapping[str, object],
    verification: Mapping[str, object],
) -> dict[str, object]:
    if (
        verification.get("passed") is not True
        or verification.get("scope") != "formal_frozen_train_stage_v1"
        or verification.get("promotable") is not True
    ):
        raise ValueError("nested stage formal verification failed")
    actual_files = {path.name for path in stage_dir.iterdir() if path.is_file()}
    if actual_files != set(_STAGE_ARTIFACT_NAMES):
        raise ValueError("nested stage artifact set is incomplete or contains extras")
    audit_path = stage_dir / "training_audit.json"
    audit_bytes = audit_path.read_bytes()
    audit = json.loads(audit_bytes.decode("utf-8"))
    if not isinstance(audit, dict) or _canonical_json_bytes(audit) != audit_bytes:
        raise ValueError("nested stage audit is not canonical")
    partition = audit.get("partition")
    if not isinstance(partition, dict) or (
        partition.get("outer_fold"),
        partition.get("stage"),
        partition.get("inner_fold"),
    ) != (spec["outer_fold"], spec["stage"], spec["inner_fold"]):
        raise ValueError("nested stage audit coordinate mismatch")
    if (
        audit.get("scope") != "formal_frozen_train_stage_v1"
        or audit.get("promotable") is not True
        or audit.get("formal_config_id") != FORMAL_XGB_STAGE_CONFIG_ID
        or audit.get("config") not in (None, asdict(FORMAL_XGB_STAGE_CONFIG_V1))
    ):
        raise ValueError("nested stage audit is not frozen formal evidence")
    fit, scored, resource = audit.get("fit"), audit.get("scored"), audit.get("resource")
    if not isinstance(fit, dict) or not isinstance(scored, dict) or not isinstance(resource, dict):
        raise ValueError("nested stage counts or resource evidence are missing")
    _validate_frozen_resource_evidence(
        resource,
        context="nested stage",
        measurement="psutil_sampled_process_rss_10ms_train_and_all_verification",
    )
    artifacts = {name: _sha256(stage_dir / name) for name in _STAGE_ARTIFACT_NAMES}
    expected_verifier_hashes = {
        "model.json": verification.get("model_sha256"),
        "scores.f32": verification.get("scores_sha256"),
        "training_audit.json": verification.get("training_audit_sha256"),
    }
    if any(artifacts[name] != value for name, value in expected_verifier_hashes.items()):
        raise ValueError("nested stage verifier hash disagrees with artifact")
    return {
        "outer_fold": spec["outer_fold"],
        "stage": spec["stage"],
        "inner_fold": spec["inner_fold"],
        "path": spec["path"],
        "artifacts_sha256": artifacts,
        "fit": {
            name: _positive_count(fit.get(name), f"nested fit {name}")
            for name in ("patients", "records", "rows")
        },
        "scored": {
            name: _positive_count(scored.get(name), f"nested scored {name}")
            for name in ("patients", "records", "rows")
        },
        "resource": resource,
        "elapsed_seconds": float(audit.get("elapsed_seconds", 0.0)),
    }


def _validate_nested_verification_result(
    result: object,
    manifest_path: Path,
    *,
    formal: bool,
) -> Mapping[str, object]:
    expected_scope = (
        "formal_frozen_nested_stages_v1"
        if formal else "non_promotable_nested_orchestrator_test"
    )
    if (
        not isinstance(result, Mapping)
        or result.get("passed") is not True
        or result.get("scope") != expected_scope
        or result.get("promotable") is not formal
        or result.get("stages") != 25
        or result.get("nested_stage_manifest_sha256") != _sha256(manifest_path)
    ):
        raise ValueError(
            "independent nested verifier scope, stage count, or manifest fingerprint failed"
        )
    return result


def _merge_parent_resource_report(
    current: Mapping[str, object] | None,
    report: Mapping[str, object],
) -> dict[str, object]:
    start = int(
        report["rss_start_bytes"]
        if current is None else current["rss_start_bytes"]
    )
    peak = max(
        int(report["sampled_peak_rss_bytes"]),
        0 if current is None else int(current["sampled_peak_rss_bytes"]),
    )
    result = {
        "rss_start_bytes": start,
        "rss_end_bytes": int(report["rss_end_bytes"]),
        "sampled_peak_rss_bytes": peak,
        "sampled_peak_rss_delta_bytes": max(0, peak - start),
        "max_sampled_peak_rss_delta_bytes": (
            FORMAL_XGB_STAGE_CONFIG_V1.max_sampled_peak_rss_delta_bytes
        ),
        "rss_measurement": (
            "psutil_sampled_parent_process_rss_10ms_children_excluded"
        ),
    }
    result["passed"] = (
        int(result["sampled_peak_rss_delta_bytes"])
        <= FORMAL_XGB_STAGE_CONFIG_V1.max_sampled_peak_rss_delta_bytes
    )
    return result


def run_xgb_nested_build(
    columnar_store: str | Path,
    fold_manifest: str | Path,
    output_dir: str | Path,
    *,
    config: XGBStageConfig = FORMAL_XGB_STAGE_CONFIG_V1,
    stage_executor: Callable[..., Mapping[str, object]] | None = None,
    stage_verifier: Callable[..., Mapping[str, object]] | None = None,
    nested_verifier: Callable[..., Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Build the frozen 5x(4 inner + 1 outer-final) XGBoost grid atomically."""

    if asdict(config) != asdict(FORMAL_XGB_STAGE_CONFIG_V1):
        raise ValueError("XGBoost nested build does not match frozen nested config v1")
    injected = (
        stage_executor is not None
        or stage_verifier is not None
        or nested_verifier is not None
    )
    if (stage_executor is None) != (stage_verifier is None):
        raise ValueError("test stage executor and verifier must be injected together")
    executor = _run_formal_stage_subprocess if stage_executor is None else stage_executor
    verifier = verify_xgb_stage_artifact if stage_verifier is None else stage_verifier
    bundle_verifier = (
        verify_xgb_nested_artifact if nested_verifier is None else nested_verifier
    )
    store, manifest_path, output = map(Path, (columnar_store, fold_manifest, output_dir))
    if output.exists():
        raise ValueError(f"nested output directory already exists: {output}")
    staging = output.with_name(f"{output.name}.partial-{uuid.uuid4().hex}")
    failure = output.with_name(f"{output.name}.FAILED-{uuid.uuid4().hex}")
    started = time.perf_counter()
    entries: list[dict[str, object]] = []
    parent_monitor = None
    parent_resource = None
    try:
        with _PeakRSSMonitor() as parent_monitor:
            staging.mkdir(parents=True, exist_ok=False)
            snapshot = _capture_formal_nested_source_snapshot(store, manifest_path)
            for spec in _nested_stage_specs():
                stage_dir = staging / str(spec["path"])
                result = executor(
                    store,
                    manifest_path,
                    stage_dir,
                    outer_fold=int(spec["outer_fold"]),
                    stage=str(spec["stage"]),
                    inner_fold=spec["inner_fold"],
                    config=FORMAL_XGB_STAGE_CONFIG_V1,
                    expected_manifest_sha256=FROZEN_SOURCE_SHA256["fold_manifest"],
                    allow_non_frozen_sources=False,
                    build_mode="formal_v1",
                )
                if (
                    not isinstance(result, Mapping)
                    or result.get("passed") is not True
                    or result.get("scope") != "formal_frozen_train_stage_v1"
                    or result.get("promotable") is not True
                    or (
                        result.get("outer_fold"),
                        result.get("stage"),
                        result.get("inner_fold"),
                    ) != (spec["outer_fold"], spec["stage"], spec["inner_fold"])
                ):
                    raise ValueError("nested stage executor returned invalid formal evidence")
                verification = verifier(
                    stage_dir,
                    store,
                    manifest_path,
                    require_formal=True,
                    expected_manifest_sha256=FROZEN_SOURCE_SHA256["fold_manifest"],
                    allow_non_frozen_sources=False,
                )
                entry = _collect_nested_stage_entry(stage_dir, spec, verification)
                if result.get("resource") != entry["resource"]:
                    raise ValueError(
                        "isolated child stdout resource disagrees with stage audit resource"
                    )
                entries.append(entry)
                _assert_nested_sources_unchanged(
                    snapshot, store, manifest_path, include_hash=False
                )
            _assert_nested_sources_unchanged(
                snapshot, store, manifest_path, include_hash=True
            )
            _validate_nested_stage_entries(entries)
            flattened_hashes = {
                f"{entry['path']}/{name}": digest
                for entry in entries
                for name, digest in entry["artifacts_sha256"].items()
            }
            for relative_path, expected_sha in flattened_hashes.items():
                artifact = staging / relative_path
                if not artifact.is_file() or _sha256(artifact) != expected_sha:
                    raise ValueError(
                        "nested stage artifact fingerprint changed before publish: "
                        f"{relative_path}"
                    )
        parent_resource = _merge_parent_resource_report(
            None, parent_monitor.report()
        )
        parent_resource["passed"] = parent_resource["passed"] and all(
            entry["resource"].get("passed") is True for entry in entries
        )
        if not parent_resource["passed"]:
            raise ValueError(
                "nested parent sampled RSS resource gate failed: "
                f"observed={parent_resource['sampled_peak_rss_delta_bytes']} "
                f"limit={parent_resource['max_sampled_peak_rss_delta_bytes']}"
            )
        _validate_frozen_resource_evidence(
            parent_resource,
            context="nested parent",
            measurement=(
                "psutil_sampled_parent_process_rss_10ms_children_excluded"
            ),
        )
        max_child_peak = max(
            int(entry["resource"]["sampled_peak_rss_bytes"]) for entry in entries
        )
        max_child_delta = max(
            int(entry["resource"]["sampled_peak_rss_delta_bytes"]) for entry in entries
        )
        payload = {
            "format_version": 1,
            "format_id": NESTED_STAGE_FORMAT_ID,
            "scope": (
                "non_promotable_nested_orchestrator_test"
                if injected else "formal_frozen_nested_stages_v1"
            ),
            "promotable": not injected,
            "formal_config_id": FORMAL_XGB_STAGE_CONFIG_ID,
            "config": asdict(FORMAL_XGB_STAGE_CONFIG_V1),
            "stage_execution_backend": (
                "injected_in_process_test"
                if injected else "sequential_isolated_subprocess"
            ),
            "memory_accounting": {
                "parent_process_measurement": parent_resource["rss_measurement"],
                "child_process_measurement": (
                    "psutil_sampled_process_rss_10ms_train_and_all_verification"
                ),
                "stages_concurrent": 1,
                "max_child_sampled_peak_rss_bytes": max_child_peak,
                "max_child_sampled_peak_rss_delta_bytes": max_child_delta,
                "child_rss_limit_bytes": (
                    FORMAL_XGB_STAGE_CONFIG_V1.max_sampled_peak_rss_delta_bytes
                ),
            },
            "source_snapshot": snapshot,
            "stages": entries,
            "all_artifacts_sha256": flattened_hashes,
            "build_elapsed_before_bundle_verification_seconds": (
                time.perf_counter() - started
            ),
            "resource": parent_resource,
        }
        manifest_output = staging / NESTED_STAGE_MANIFEST_NAME
        manifest_output.write_bytes(_canonical_json_bytes(payload))
        gc.collect()
        verification_monitor = None
        try:
            with _PeakRSSMonitor() as verification_monitor:
                nested_verification = bundle_verifier(
                    staging,
                    store,
                    manifest_path,
                    require_formal=not injected,
                    stage_verifier=(verifier if injected else None),
                )
                for relative_path, expected_sha in flattened_hashes.items():
                    artifact = staging / relative_path
                    if not artifact.is_file() or _sha256(artifact) != expected_sha:
                        raise ValueError(
                            "nested stage artifact fingerprint changed in final verify: "
                            f"{relative_path}"
                        )
                _validate_nested_verification_result(
                    nested_verification, manifest_output, formal=not injected
                )
        finally:
            if verification_monitor is not None:
                parent_resource = _merge_parent_resource_report(
                    parent_resource, verification_monitor.report()
                )
        gc.collect()
        _validate_frozen_resource_evidence(
            parent_resource,
            context="nested parent",
            measurement=(
                "psutil_sampled_parent_process_rss_10ms_children_excluded"
            ),
        )
        payload["resource"] = parent_resource
        manifest_output.write_bytes(_canonical_json_bytes(payload))
        final_payload = json.loads(manifest_output.read_text(encoding="utf-8"))
        if _canonical_json_bytes(final_payload) != manifest_output.read_bytes():
            raise ValueError("final nested stage manifest is not canonical")
        _validate_nested_stage_entries(final_payload.get("stages"))
        if not injected:
            gc.collect()
            final_verification_monitor = None
            recorded_peak_before_final = int(
                parent_resource["sampled_peak_rss_bytes"]
            )
            try:
                with _PeakRSSMonitor() as final_verification_monitor:
                    final_verification = verify_xgb_nested_artifact(
                        staging,
                        store,
                        manifest_path,
                        require_formal=True,
                    )
                    for relative_path, expected_sha in flattened_hashes.items():
                        artifact = staging / relative_path
                        if not artifact.is_file() or _sha256(artifact) != expected_sha:
                            raise ValueError(
                                "nested stage artifact fingerprint changed after final manifest: "
                                f"{relative_path}"
                            )
                    _validate_nested_verification_result(
                        final_verification, manifest_output, formal=True
                    )
            finally:
                if final_verification_monitor is not None:
                    parent_resource = _merge_parent_resource_report(
                        parent_resource, final_verification_monitor.report()
                    )
            if int(parent_resource["sampled_peak_rss_bytes"]) > recorded_peak_before_final:
                raise ValueError(
                    "final exact nested verifier exceeded the recorded RSS evidence"
                )
        os.replace(staging, output)
        wall_elapsed = time.perf_counter() - started
        return {
            "passed": True,
            "output": str(output.resolve()),
            "scope": payload["scope"],
            "promotable": payload["promotable"],
            "stages": len(entries),
            "elapsed_seconds": wall_elapsed,
            "build_elapsed_before_bundle_verification_seconds": payload[
                "build_elapsed_before_bundle_verification_seconds"
            ],
            "resource": parent_resource,
            "nested_stage_manifest_sha256": _sha256(
                output / NESTED_STAGE_MANIFEST_NAME
            ),
        }
    except Exception as error:
        if parent_resource is None and parent_monitor is not None:
            parent_resource = _merge_parent_resource_report(
                None, parent_monitor.report()
            )
        if staging.exists():
            try:
                (staging / "FAILED.json").write_bytes(
                    _canonical_json_bytes(
                        {
                            "passed": False,
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "completed_stages": len(entries),
                            "elapsed_seconds": time.perf_counter() - started,
                            "parent_resource": parent_resource,
                        }
                    )
                )
                os.replace(staging, failure)
                error.add_note(f"failed nested staging retained at: {failure}")
            except Exception as retain_error:
                error.add_note(f"failed nested staging retention also failed: {retain_error}")
        raise


def verify_xgb_nested_artifact(
    nested_dir: str | Path,
    columnar_store: str | Path,
    fold_manifest: str | Path,
    *,
    require_formal: bool = True,
    stage_verifier: Callable[..., Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Independently verify the 25-stage manifest, artifacts, and stage evidence."""

    if require_formal and stage_verifier is not None:
        raise ValueError("formal nested verification forbids verifier injection")
    verifier = verify_xgb_stage_artifact if stage_verifier is None else stage_verifier
    root, store, manifest_path = map(Path, (nested_dir, columnar_store, fold_manifest))
    manifest_output = root / NESTED_STAGE_MANIFEST_NAME
    if not root.is_dir() or not manifest_output.is_file():
        raise ValueError("nested stage directory or manifest is missing")
    audit_bytes = manifest_output.read_bytes()
    payload = json.loads(audit_bytes.decode("utf-8"))
    if not isinstance(payload, dict) or _canonical_json_bytes(payload) != audit_bytes:
        raise ValueError("nested stage manifest is not canonical")
    if (
        payload.get("format_version") != 1
        or payload.get("format_id") != NESTED_STAGE_FORMAT_ID
        or payload.get("formal_config_id") != FORMAL_XGB_STAGE_CONFIG_ID
        or payload.get("config") != asdict(FORMAL_XGB_STAGE_CONFIG_V1)
    ):
        raise ValueError("nested stage manifest format or frozen config is invalid")
    if require_formal:
        if (
            payload.get("scope") != "formal_frozen_nested_stages_v1"
            or payload.get("promotable") is not True
        ):
            raise ValueError("formal nested artifact is not promotable formal evidence")
    elif payload.get("promotable") is not False:
        raise ValueError("injected nested test artifact must remain non-promotable")
    snapshot = _capture_formal_nested_source_snapshot(store, manifest_path)
    if payload.get("source_snapshot") != snapshot:
        raise ValueError("nested source snapshot does not match current inputs")
    entries = _validate_nested_stage_entries(payload.get("stages"))
    expected_backend = (
        "sequential_isolated_subprocess"
        if require_formal else "injected_in_process_test"
    )
    memory_accounting = payload.get("memory_accounting")
    expected_memory_accounting = {
        "parent_process_measurement": (
            "psutil_sampled_parent_process_rss_10ms_children_excluded"
        ),
        "child_process_measurement": (
            "psutil_sampled_process_rss_10ms_train_and_all_verification"
        ),
        "stages_concurrent": 1,
        "max_child_sampled_peak_rss_bytes": max(
            int(entry["resource"]["sampled_peak_rss_bytes"]) for entry in entries
        ),
        "max_child_sampled_peak_rss_delta_bytes": max(
            int(entry["resource"]["sampled_peak_rss_delta_bytes"]) for entry in entries
        ),
        "child_rss_limit_bytes": (
            FORMAL_XGB_STAGE_CONFIG_V1.max_sampled_peak_rss_delta_bytes
        ),
    }
    if (
        payload.get("stage_execution_backend") != expected_backend
        or memory_accounting != expected_memory_accounting
    ):
        raise ValueError("nested process isolation or memory accounting evidence is invalid")
    expected_root_names = {str(entry["path"]) for entry in entries} | {
        NESTED_STAGE_MANIFEST_NAME
    }
    if {path.name for path in root.iterdir()} != expected_root_names:
        raise ValueError("nested stage root contains missing or extra artifacts")
    flattened = {}
    for entry in entries:
        stage_dir = root / str(entry["path"])
        if not stage_dir.is_dir():
            raise ValueError("nested stage directory is missing")
        for name, expected_sha in entry["artifacts_sha256"].items():
            path = stage_dir / name
            if not path.is_file() or _sha256(path) != expected_sha:
                raise ValueError("nested stage artifact fingerprint mismatch")
            flattened[f"{entry['path']}/{name}"] = expected_sha
        verification = verifier(
            stage_dir,
            store,
            manifest_path,
            require_formal=True,
            expected_manifest_sha256=FROZEN_SOURCE_SHA256["fold_manifest"],
            allow_non_frozen_sources=False,
        )
        collected = _collect_nested_stage_entry(stage_dir, entry, verification)
        for key in ("fit", "scored", "resource"):
            if collected[key] != entry.get(key):
                raise ValueError(f"nested stage {key} evidence drifted")
    if payload.get("all_artifacts_sha256") != flattened:
        raise ValueError("nested all-artifact fingerprint mapping is incomplete")
    resource = payload.get("resource")
    elapsed = payload.get("build_elapsed_before_bundle_verification_seconds")
    _validate_frozen_resource_evidence(
        resource,
        context="nested parent",
        measurement=(
            "psutil_sampled_parent_process_rss_10ms_children_excluded"
        ),
    )
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(float(elapsed))
        or elapsed <= 0
    ):
        raise ValueError("nested resource or pre-verification elapsed evidence is invalid")
    _assert_nested_sources_unchanged(snapshot, store, manifest_path, include_hash=True)
    return {
        "passed": True,
        "scope": payload["scope"],
        "promotable": payload["promotable"],
        "stages": len(entries),
        "nested_stage_manifest_sha256": hashlib.sha256(audit_bytes).hexdigest(),
    }


_CANDIDATE_OUTER_ARTIFACTS = (
    "timeline_source_row_index.i64",
    "scores.f32",
    "labels.i8",
    "candidate_bitmap.u8",
    "stage_provenance.u8",
    "candidate_source_row_index.i64",
    "oof_source_row_index.i64",
    "oof_scores.f32",
    "oof_inner_fold.i8",
    "alarms.json",
    "outer_metrics.json",
)


def _write_flat_array(path: Path, values: np.ndarray, dtype: str) -> None:
    np.asarray(values, dtype=np.dtype(dtype)).tofile(path)


def _candidate_resource_report(
    report: Mapping[str, object], measurement: str, limit_bytes: int
) -> dict[str, object]:
    start = int(report["rss_start_bytes"])
    peak = int(report["sampled_peak_rss_bytes"])
    result = {
        "rss_start_bytes": start,
        "rss_end_bytes": int(report["rss_end_bytes"]),
        "sampled_peak_rss_bytes": peak,
        "sampled_peak_rss_delta_bytes": max(0, peak - start),
        "max_sampled_peak_rss_delta_bytes": int(limit_bytes),
        "rss_measurement": measurement,
    }
    result["passed"] = (
        result["sampled_peak_rss_delta_bytes"]
        <= result["max_sampled_peak_rss_delta_bytes"]
    )
    return result


def _merge_candidate_resource_reports(
    initial: Mapping[str, object], later: Mapping[str, object], limit_bytes: int,
    *, measurement: str = (
        "psutil_sampled_process_rss_10ms_candidate_build_and_full_verification"
    ),
) -> dict[str, object]:
    start = int(initial["rss_start_bytes"])
    peak = max(
        int(initial["sampled_peak_rss_bytes"]),
        int(later["sampled_peak_rss_bytes"]),
    )
    result = {
        "rss_start_bytes": start,
        "rss_end_bytes": int(later["rss_end_bytes"]),
        "sampled_peak_rss_bytes": peak,
        "sampled_peak_rss_delta_bytes": max(0, peak - start),
        "max_sampled_peak_rss_delta_bytes": int(limit_bytes),
        "rss_measurement": measurement,
    }
    result["passed"] = (
        result["sampled_peak_rss_delta_bytes"]
        <= result["max_sampled_peak_rss_delta_bytes"]
    )
    return result


def _merge_candidate_outer_absolute_peaks(
    top_resource: Mapping[str, object],
    outer_resources: Sequence[Mapping[str, object]],
    limit_bytes: int,
) -> dict[str, object]:
    """Bind every independently sampled outer peak into the process-wide gate."""

    result = dict(top_resource)
    start = int(result["rss_start_bytes"])
    peak = max(
        [int(result["sampled_peak_rss_bytes"])]
        + [
            int(item["resource"]["sampled_peak_rss_bytes"])
            for item in outer_resources
        ]
    )
    result["sampled_peak_rss_bytes"] = peak
    result["sampled_peak_rss_delta_bytes"] = max(0, peak - start)
    result["max_sampled_peak_rss_delta_bytes"] = int(limit_bytes)
    result["passed"] = result["sampled_peak_rss_delta_bytes"] <= int(limit_bytes)
    return result


def _validate_candidate_resource_evidence(
    resource: object,
    *,
    expected_limit_bytes: int,
    measurement: str,
    context: str,
    require_passed: bool = True,
) -> dict[str, object]:
    if not isinstance(resource, dict):
        raise ValueError(f"{context} resource evidence is missing")
    fields = (
        "rss_start_bytes", "rss_end_bytes", "sampled_peak_rss_bytes",
        "sampled_peak_rss_delta_bytes", "max_sampled_peak_rss_delta_bytes",
    )
    values = {}
    for name in fields:
        value = resource.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{context} resource {name} is invalid")
        values[name] = value
    expected_delta = max(
        0, values["sampled_peak_rss_bytes"] - values["rss_start_bytes"]
    )
    expected_passed = expected_delta <= expected_limit_bytes
    if (
        values["sampled_peak_rss_bytes"] < values["rss_start_bytes"]
        or values["sampled_peak_rss_bytes"] < values["rss_end_bytes"]
        or values["sampled_peak_rss_delta_bytes"] != expected_delta
        or values["max_sampled_peak_rss_delta_bytes"] != expected_limit_bytes
        or resource.get("rss_measurement") != measurement
        or resource.get("passed") is not expected_passed
        or (require_passed and not expected_passed)
    ):
        raise ValueError(f"{context} resource evidence is inconsistent or failed")
    return resource


def _candidate_outer_entry(
    *,
    outer_fold: int,
    staging: Path,
    store: Path,
    nested: Path,
    manifest: Mapping[str, object],
    nested_entries: Mapping[tuple[int, str, int | None], Mapping[str, object]],
    patients: Sequence[Mapping[str, object]],
    records: Sequence[Mapping[str, object]],
    record_code_by_id: Mapping[str, int],
    durations_actual: Mapping[str, float],
    events_actual: Sequence[Interval],
    labels: np.memmap,
    patient_codes: np.memmap,
    record_codes: np.memmap,
    starts: np.memmap,
    global_scores: np.memmap | None,
    global_candidates: np.memmap | None,
    global_thresholds: np.memmap | None,
    config: CandidatePlanConfig,
    diagnostic_mode: bool = False,
) -> tuple[dict[str, object], list[Interval]]:
    outer_dir = staging / f"outer{outer_fold}"
    outer_dir.mkdir()
    outer_manifest = manifest["outer_folds"][outer_fold]
    train_patients = set(map(str, outer_manifest["training_patients"]))
    held_patients = set(map(str, outer_manifest["held_out_patients"]))
    oof_records = _record_rows_for_patients(records, train_patients)
    held_records = _record_rows_for_patients(records, held_patients)
    oof_axis = _record_axis(oof_records)
    held_axis = _record_axis(held_records)
    oof_scores = np.memmap(
        outer_dir / "oof_scores.f32",
        dtype="<f4", mode="w+", shape=(oof_axis.size,),
    )
    oof_inner = np.memmap(
        outer_dir / "oof_inner_fold.i8",
        dtype=np.int8, mode="w+", shape=(oof_axis.size,),
    )
    oof_scores[:] = np.nan
    oof_inner[:] = -1
    audit_tokens: dict[str, str] = {}
    try:
        for inner_fold in range(4):
            partition = resolve_xgb_stage_partition(
                dict(manifest),
                outer_fold=outer_fold,
                stage="inner_oof",
                inner_fold=inner_fold,
            )
            expected = _record_axis(
                _record_rows_for_patients(records, set(partition["scored_patients"]))
            )
            entry = nested_entries[(outer_fold, "inner_oof", inner_fold)]
            axis = scores = None
            try:
                axis, scores, audit_token = _read_verified_stage_scores(
                    nested / str(entry["path"]), entry, expected
                )
                positions = np.searchsorted(oof_axis, axis)
                if (
                    np.any(positions >= oof_axis.size)
                    or not np.array_equal(oof_axis[positions], axis)
                    or np.any(oof_inner[positions] != -1)
                ):
                    raise ValueError(
                        "inner OOF stage axis overlaps or escapes outer training axis"
                    )
                oof_scores[positions] = scores
                oof_inner[positions] = inner_fold
                audit_tokens[str(inner_fold)] = audit_token
            finally:
                _close_memmap(axis)
                _close_memmap(scores)
        if (
            not np.isfinite(oof_scores).all()
            or not np.array_equal(
                np.sort(np.unique(oof_inner)), np.arange(4, dtype=np.int8)
            )
            or np.any(oof_inner < 0)
        ):
            raise ValueError("four inner OOF scores do not exactly cover outer training rows")
        # Keep record identity columnar until the shared selector performs its
        # single string normalization.  Building a multi-million-element Python
        # string list here retained enough allocator pages across five folds to
        # violate the 512 MiB process-delta gate.
        oof_record_names = np.asarray(record_codes[oof_axis], dtype=np.uint16)
        oof_record_codes = {int(code) for code in np.unique(record_codes[oof_axis])}
        oof_durations = _stable_durations({
            str(int(row["record_code"])): float(
                durations_actual[str(row["record_id"])]
            )
            for row in oof_records
        })
        oof_events = sorted([
            Interval(
                str(record_code_by_id[event.record_id]),
                event.start_seconds,
                event.end_seconds,
            )
            for event in events_actual
            if record_code_by_id[event.record_id] in oof_record_codes
        ], key=_interval_sort_key)
        selector = (
            freeze_xgb_alarm_config_diagnostic
            if diagnostic_mode
            else freeze_xgb_alarm_config
        )
        alarm_config, selection_evidence = selector(
            labels=labels[oof_axis], scores=oof_scores,
            record_ids=oof_record_names, starts_seconds=starts[oof_axis],
            record_durations=oof_durations, true_events=oof_events, config=config,
        )
        _write_flat_array(outer_dir / "oof_source_row_index.i64", oof_axis, "<i8")
    finally:
        _close_memmap(oof_scores)
        _close_memmap(oof_inner)

    final_partition = resolve_xgb_stage_partition(
        dict(manifest), outer_fold=outer_fold, stage="outer_final", inner_fold=None
    )
    if set(final_partition["scored_patients"]) != held_patients:
        raise ValueError("outer-final scored patients differ from outer held patients")
    final_entry = nested_entries[(outer_fold, "outer_final", None)]
    axis = held_scores = None
    try:
        axis, held_scores, outer_final_token = _read_verified_stage_scores(
            nested / str(final_entry["path"]), final_entry, held_axis
        )
        # Detach the one-dimensional held probability vector before closing the
        # stage memmap.  ``np.asarray`` can retain a view whose backing mapping
        # becomes invalid on Windows as soon as ``_close_memmap`` runs.
        held_score_values = np.array(held_scores, dtype=np.float32, copy=True)
    finally:
        _close_memmap(axis)
        _close_memmap(held_scores)
    held_labels = np.asarray(labels[held_axis], dtype=np.int8)
    candidate_bitmap = candidate_bitmap_from_threshold(
        held_score_values, alarm_config.seizure_threshold
    )
    candidate_axis = held_axis[candidate_bitmap.astype(bool)]
    provenance = np.full(held_axis.size, 4, dtype=np.uint8)
    _write_flat_array(outer_dir / "timeline_source_row_index.i64", held_axis, "<i8")
    _write_flat_array(outer_dir / "scores.f32", held_score_values, "<f4")
    _write_flat_array(outer_dir / "labels.i8", held_labels, "|i1")
    _write_flat_array(outer_dir / "candidate_bitmap.u8", candidate_bitmap, "|u1")
    _write_flat_array(outer_dir / "stage_provenance.u8", provenance, "|u1")
    _write_flat_array(
        outer_dir / "candidate_source_row_index.i64", candidate_axis, "<i8"
    )
    if global_scores is not None:
        global_scores[held_axis] = held_score_values
    if global_candidates is not None:
        global_candidates[held_axis] = candidate_bitmap
    if global_thresholds is not None:
        global_thresholds[held_axis] = alarm_config.seizure_threshold

    metrics, alarms = _outer_metric_bundle_with_patients(
        held_axis=held_axis,
        held_scores=held_score_values,
        candidate_bitmap=candidate_bitmap,
        held_patients=held_patients,
        patients=patients,
        held_records=held_records,
        durations_actual=durations_actual,
        events_actual=events_actual,
        record_code_by_id=record_code_by_id,
        labels=labels,
        patient_codes=patient_codes,
        record_codes=record_codes,
        starts=starts,
        alarm_config=alarm_config,
        config=config,
    )
    (outer_dir / "alarms.json").write_bytes(
        _canonical_json_bytes([asdict(alarm) for alarm in alarms])
    )
    (outer_dir / "outer_metrics.json").write_bytes(_canonical_json_bytes(metrics))
    artifacts = {name: _sha256(outer_dir / name) for name in _CANDIDATE_OUTER_ARTIFACTS}
    hours = sum(
        float(durations_actual[str(row["record_id"])]) for row in held_records
    ) / 3600.0
    candidates = int(candidate_bitmap.sum())
    return {
        "outer_fold": outer_fold,
        "path": outer_dir.name,
        "alarm_config": asdict(alarm_config),
        "selection_evidence": selection_evidence,
        "inner_audit_tokens": audit_tokens,
        "outer_final_audit_token": outer_final_token,
        "timeline_rows": int(held_axis.size),
        "oof_rows": int(oof_axis.size),
        "patients": len(held_patients),
        "records": len(held_records),
        "hours": hours,
        "candidates": candidates,
        "candidates_per_hour": candidates / hours if hours else None,
        "candidate_positive_labels": int(np.sum(held_labels[candidate_bitmap.astype(bool)] == 1)),
        "candidate_negative_labels": int(np.sum(held_labels[candidate_bitmap.astype(bool)] == 0)),
        "timeline_axis_sha256": artifacts["timeline_source_row_index.i64"],
        "candidate_axis_sha256": artifacts["candidate_source_row_index.i64"],
        "artifacts_sha256": artifacts,
    }, alarms


FORMAL_CANDIDATE_CHILD_TIMEOUT_SECONDS = 900
CANDIDATE_CHILD_CONTRACT_NAME = ".candidate_child_contract_v1.json"


def _candidate_child_environment() -> dict[str, str]:
    """Inherit the parent environment while freezing hash iteration in children."""

    environment = dict(os.environ)
    environment["PYTHONHASHSEED"] = FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
    return environment


def _require_candidate_child_hash_seed() -> str:
    """Fail before contract or source I/O if an official child was mis-launched."""

    actual = os.environ.get("PYTHONHASHSEED")
    if actual != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED:
        raise ValueError(
            "candidate child PYTHONHASHSEED must equal frozen protocol value "
            f"{FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED}; observed {actual!r}"
        )
    return actual


def _candidate_child_contract(
    snapshot: Mapping[str, object],
    *,
    store: Path,
    nested: Path,
    manifest_path: Path,
    durations_path: Path,
    events_path: Path,
    staging: Path,
) -> tuple[Path, str]:
    payload = {
        "format_version": 1,
        "scope": "formal_frozen_diagnostic_child_contract_v1",
        "promotable": False,
        "candidate_child_pythonhashseed": (
            FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
        ),
        "config": _candidate_config_payload(FROZEN_CANDIDATE_PLAN_CONFIG_V1),
        "paths": {
            "columnar_store": str(store.resolve()),
            "nested_stages": str(nested.resolve()),
            "fold_manifest": str(manifest_path.resolve()),
            "train_durations": str(durations_path.resolve()),
            "train_events": str(events_path.resolve()),
            "staging": str(staging.resolve()),
        },
        "source_snapshot": _candidate_snapshot_public(snapshot),
        "expected_sha256": {
            "nested_manifest": FROZEN_NESTED_STAGE_MANIFEST_SHA256,
            "durations": FROZEN_TRAIN_DURATIONS_SHA256,
            "events": FROZEN_TRAIN_EVENTS_SHA256,
            "fold_manifest": FROZEN_SOURCE_SHA256["fold_manifest"],
        },
    }
    # Keep the immutable contract outside the mutable artifact root.  The two
    # independent verifier children must be able to authenticate the same
    # bytes after all five outer children have finished, while the published
    # bundle must not contain this orchestration-only capability token.
    path = staging.parent / f"{staging.name}{CANDIDATE_CHILD_CONTRACT_NAME}"
    raw = _canonical_json_bytes(payload)
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _load_candidate_child_contract(
    contract_path: str | Path,
    contract_token: str,
) -> dict[str, object]:
    path = Path(contract_path)
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if (
        _canonical_json_bytes(payload) != raw
        or hashlib.sha256(raw).hexdigest() != str(contract_token).lower()
        or payload.get("format_version") != 1
        or payload.get("scope") != "formal_frozen_diagnostic_child_contract_v1"
        or payload.get("promotable") is not False
        or payload.get("candidate_child_pythonhashseed")
        != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
        or not isinstance(payload.get("source_snapshot"), Mapping)
        or payload["source_snapshot"].get("candidate_child_pythonhashseed")
        != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
        or payload.get("config")
        != _candidate_config_payload(FROZEN_CANDIDATE_PLAN_CONFIG_V1)
    ):
        raise ValueError("candidate child contract is invalid or drifted")
    expected = payload.get("expected_sha256")
    if expected != {
        "nested_manifest": FROZEN_NESTED_STAGE_MANIFEST_SHA256,
        "durations": FROZEN_TRAIN_DURATIONS_SHA256,
        "events": FROZEN_TRAIN_EVENTS_SHA256,
        "fold_manifest": FROZEN_SOURCE_SHA256["fold_manifest"],
    }:
        raise ValueError("candidate child contract frozen fingerprints drifted")
    return payload


def run_candidate_outer_child(
    contract_path: str | Path,
    contract_token: str,
    *,
    outer_fold: int,
) -> dict[str, object]:
    """Build exactly one diagnostic outer in a fresh official child process."""

    child_hash_seed = _require_candidate_child_hash_seed()
    fold = _strict_fold_id(outer_fold, "candidate child outer fold")
    if fold not in range(5):
        raise ValueError("candidate child outer fold must be in 0..4")
    contract = _load_candidate_child_contract(contract_path, contract_token)
    paths = contract.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("candidate child paths are missing")
    store = Path(str(paths["columnar_store"]))
    nested = Path(str(paths["nested_stages"]))
    manifest_path = Path(str(paths["fold_manifest"]))
    durations_path = Path(str(paths["train_durations"]))
    events_path = Path(str(paths["train_events"]))
    staging = Path(str(paths["staging"]))
    failed_path = staging / f"outer{fold}.FAILED.json"
    monitor = _PeakRSSMonitor()
    monitor.__enter__()
    mappings: list[np.memmap] = []
    entry = None
    try:
        public_snapshot = contract["source_snapshot"]
        snapshot_for_check = {"files": public_snapshot["files"]}
        _assert_candidate_sources_unchanged(
            snapshot_for_check,
            store, nested, manifest_path, durations_path, events_path,
        )
        rows = int(public_snapshot["rows"])
        manifest = _load_json_object(manifest_path, "fold manifest")
        nested_payload = _load_json_object(
            nested / NESTED_STAGE_MANIFEST_NAME, "nested stage manifest"
        )
        nested_entries = {
            (int(item["outer_fold"]), str(item["stage"]), item.get("inner_fold")): item
            for item in _validate_nested_stage_entries(nested_payload.get("stages"))
        }
        patients, records, record_code_by_id = _load_candidate_record_universe(store)
        durations = _load_bound_train_durations(
            durations_path,
            records,
            expected_sha256=FROZEN_TRAIN_DURATIONS_SHA256,
            allow_non_frozen_sources=False,
        )
        events = load_overlap_only_train_events(
            events_path,
            expected_sha256=FROZEN_TRAIN_EVENTS_SHA256,
            allowed_patients={str(row["patient_id"]) for row in patients},
            record_durations=durations,
            record_patient_ids={
                str(row["record_id"]): str(row["patient_id"]) for row in records
            },
            allow_non_frozen_sources=False,
        )
        labels = np.memmap(store / "labels.i8", dtype=np.int8, mode="r", shape=(rows,))
        patient_codes = np.memmap(
            store / "patient_code.u16", dtype="<u2", mode="r", shape=(rows,)
        )
        record_codes = np.memmap(
            store / "record_code.u16", dtype="<u2", mode="r", shape=(rows,)
        )
        starts = np.memmap(store / "starts.f64", dtype="<f8", mode="r", shape=(rows,))
        mappings.extend((labels, patient_codes, record_codes, starts))
        entry, _alarms = _candidate_outer_entry(
            outer_fold=fold,
            staging=staging,
            store=store,
            nested=nested,
            manifest=manifest,
            nested_entries=nested_entries,
            patients=patients,
            records=records,
            record_code_by_id=record_code_by_id,
            durations_actual=durations,
            events_actual=events,
            labels=labels,
            patient_codes=patient_codes,
            record_codes=record_codes,
            starts=starts,
            global_scores=None,
            global_candidates=None,
            global_thresholds=None,
            config=FROZEN_CANDIDATE_PLAN_CONFIG_V1,
            diagnostic_mode=True,
        )
        _assert_candidate_sources_unchanged(
            snapshot_for_check,
            store, nested, manifest_path, durations_path, events_path,
        )
    except Exception as error:
        for mapping in mappings:
            _close_memmap(mapping)
        mappings.clear()
        gc.collect()
        monitor.__exit__(type(error), error, error.__traceback__)
        resource = _candidate_resource_report(
            monitor.report(),
            "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child",
            FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes,
        )
        resource["allocator_baseline_before_outer_bytes"] = int(
            resource["rss_start_bytes"]
        )
        resource["allocator_baseline_after_gc_bytes"] = int(
            resource["rss_end_bytes"]
        )
        failed_path.write_bytes(_canonical_json_bytes({
            "passed": False,
            "scope": "non_promotable_constraint_diagnostic_outer_child_v1",
            "outer_fold": fold,
            "contract_token": contract_token,
            "candidate_child_pythonhashseed": child_hash_seed,
            "error_type": type(error).__name__,
            "error": str(error),
            "resource": resource,
        }))
        raise
    for mapping in mappings:
        _close_memmap(mapping)
    mappings.clear()
    gc.collect()
    monitor.__exit__(None, None, None)
    resource = _candidate_resource_report(
        monitor.report(),
        "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child",
        FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes,
    )
    resource["allocator_baseline_before_outer_bytes"] = int(
        resource["rss_start_bytes"]
    )
    resource["allocator_baseline_after_gc_bytes"] = int(
        resource["rss_end_bytes"]
    )
    if not resource["passed"]:
        error = ValueError("isolated candidate outer child resource gate failed")
        failed_path.write_bytes(_canonical_json_bytes({
            "passed": False,
            "scope": "non_promotable_constraint_diagnostic_outer_child_v1",
            "outer_fold": fold,
            "contract_token": contract_token,
            "candidate_child_pythonhashseed": child_hash_seed,
            "error_type": type(error).__name__,
            "error": str(error),
            "resource": resource,
        }))
        raise error
    entry["resource"] = resource
    entry["candidate_child_pythonhashseed"] = child_hash_seed
    return {
        "passed": True,
        "scope": "non_promotable_constraint_diagnostic_outer_child_v1",
        "promotable": False,
        "outer_fold": fold,
        "contract_token": contract_token,
        "candidate_child_pythonhashseed": child_hash_seed,
        "staging": str(staging.resolve()),
        "entry": entry,
        "resource": resource,
    }


def _run_candidate_outer_subprocess(
    contract_path: str | Path,
    contract_token: str,
    *,
    outer_fold: int,
) -> dict[str, object]:
    def failure(
        error: Exception,
        resource_status: str,
        *,
        observed_hash_seed: str | None = None,
        resource: Mapping[str, object] | None = None,
    ) -> Exception:
        error.candidate_outer_attempt = {
            "outer_fold": outer_fold,
            "expected_candidate_child_pythonhashseed": (
                FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
            ),
            "observed_candidate_child_pythonhashseed": observed_hash_seed,
            "resource_status": resource_status,
            "resource": dict(resource) if isinstance(resource, Mapping) else None,
        }
        return error

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode", "xgb-candidate-outer-child",
        "--candidate-contract", str(Path(contract_path).resolve()),
        "--contract-token", contract_token,
        "--outer-fold", str(outer_fold),
    ]
    child = None
    try:
        child = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="strict",
            shell=False,
            env=_candidate_child_environment(),
            start_new_session=(os.name != "nt"),
            creationflags=(
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            ),
        )
        stdout, stderr = child.communicate(
            timeout=FORMAL_CANDIDATE_CHILD_TIMEOUT_SECONDS
        )
    except subprocess.TimeoutExpired as error:
        if child is not None:
            _terminate_process_tree(child)
        raise failure(
            RuntimeError("isolated candidate outer child timed out"),
            "unavailable_due_timeout",
        ) from error
    if child.returncode != 0:
        raise failure(
            RuntimeError(
                f"isolated candidate outer child exit {child.returncode}: "
                f"{stderr.strip()[-2000:]}"
            ),
            "unavailable_due_nonzero_exit",
        )
    if stderr != "":
        raise failure(
            ValueError("isolated candidate outer child emitted stderr"),
            "unavailable_due_protocol_rejection",
        )
    try:
        result = json.loads(stdout)
    except (TypeError, json.JSONDecodeError) as error:
        raise failure(
            ValueError("isolated candidate outer child protocol is not JSON"),
            "unavailable_due_protocol_rejection",
        ) from error
    if not isinstance(result, Mapping):
        raise failure(
            ValueError(
                "isolated candidate outer child protocol is not a JSON object"
            ),
            "unavailable_due_protocol_rejection",
        )
    if stdout != json.dumps(result, indent=2, sort_keys=True) + "\n":
        raise failure(
            ValueError("isolated candidate outer child protocol is not canonical"),
            "returned_unverified",
        )
    if (
        result.get("passed") is not True
        or result.get("scope")
        != "non_promotable_constraint_diagnostic_outer_child_v1"
        or result.get("promotable") is not False
        or result.get("outer_fold") != outer_fold
        or result.get("contract_token") != contract_token
        or result.get("candidate_child_pythonhashseed")
        != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
    ):
        raise failure(
            ValueError("isolated candidate outer child protocol evidence mismatch"),
            "returned_unverified",
        )
    try:
        _validate_candidate_resource_evidence(
            result.get("resource"),
            expected_limit_bytes=(
                FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes
            ),
            measurement="psutil_sampled_process_rss_10ms_candidate_outer_isolated_child",
            context="isolated candidate outer child",
        )
    except Exception as error:
        raise failure(
            error,
            "returned_unverified",
            observed_hash_seed=FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED,
            resource=(
                result.get("resource")
                if isinstance(result.get("resource"), Mapping)
                else None
            ),
        )
    return result


def _candidate_outer_failed_attempt_evidence(
    failed_path: Path,
    contract_token: str,
    outer_fold: int,
) -> tuple[str, dict[str, object] | None, str | None]:
    """Authenticate one exact outer FAILED file without trusting generic staging files."""

    if not failed_path.is_file():
        return "unavailable", None, None
    try:
        raw = failed_path.read_bytes()
        failed = json.loads(raw.decode("utf-8"))
        if (
            not isinstance(failed, Mapping)
            or _canonical_json_bytes(failed) != raw
            or failed.get("passed") is not False
            or failed.get("scope")
            != "non_promotable_constraint_diagnostic_outer_child_v1"
            or failed.get("outer_fold") != outer_fold
            or failed.get("contract_token") != contract_token
            or failed.get("candidate_child_pythonhashseed")
            != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
            or not isinstance(failed.get("resource"), Mapping)
        ):
            raise ValueError("candidate outer FAILED evidence contract drifted")
        _validate_candidate_resource_evidence(
            failed["resource"],
            expected_limit_bytes=(
                FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes
            ),
            measurement="psutil_sampled_process_rss_10ms_candidate_outer_isolated_child",
            context="failed isolated candidate outer child",
            require_passed=False,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return "invalid_failed_child_resource_evidence", None, None
    return (
        "measured_failed_child",
        dict(failed["resource"]),
        FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED,
    )


def _candidate_failed_child_evidence(
    staging: Path, contract_token: str | None
) -> list[dict[str, object]]:
    """Collect only the six exact fail-closed child evidence paths."""

    names = [f"outer{fold}.FAILED.json" for fold in range(5)] + [
        f"verifier_{phase}_outer{fold}.FAILED.json"
        for phase in ("initial", "final")
        for fold in range(5)
    ] + [
        f"verifier_{phase}_pooled.FAILED.json" for phase in ("initial", "final")
    ]
    evidence: list[dict[str, object]] = []
    for name in names:
        path = staging / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        item: dict[str, object] = {
            "path": name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "canonical": False,
        }
        try:
            payload = json.loads(raw.decode("utf-8"))
            canonical = _canonical_json_bytes(payload) == raw
            item.update({
                "canonical": canonical,
                "contract_token_matches": (
                    isinstance(payload, dict)
                    and payload.get("contract_token") == contract_token
                ),
                "payload": payload,
            })
        except (UnicodeDecodeError, json.JSONDecodeError):
            item["contract_token_matches"] = False
        evidence.append(item)
    return evidence


def _iter_candidate_outer_children_sequential(
    contract_path: str | Path,
    contract_token: str,
    *,
    executor: Callable[..., dict[str, object]] | None = None,
):
    """Yield exactly outer0..outer4; the next child cannot start before yield resumes."""

    run = _run_candidate_outer_subprocess if executor is None else executor
    for outer_fold in range(5):
        yield run(contract_path, contract_token, outer_fold=outer_fold)


def _run_candidate_partition_verification_round(
    contract_path: Path,
    contract_token: str,
    candidate_dir: Path,
    *,
    require_verification_resource: bool,
    executor: Callable[..., dict[str, object]] | None = None,
    attempt_records: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Run outer0..4 then pooled, strictly sequential, for one verification round."""

    run = _run_candidate_verifier_subprocess if executor is None else executor
    phase = "final" if require_verification_resource else "initial"
    records = attempt_records if attempt_records is not None else []

    def run_one(verifier_kind: str, outer_fold: int | None, **kwargs):
        attempt = {
            "phase": phase,
            "verifier_kind": verifier_kind,
            "outer_fold": outer_fold,
            "expected_candidate_child_pythonhashseed": (
                FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
            ),
            "observed_candidate_child_pythonhashseed": None,
            "status": "started",
            "resource_status": "unavailable",
            "resource": None,
        }
        records.append(attempt)
        try:
            result = run(
                contract_path,
                contract_token,
                candidate_dir,
                verifier_kind=verifier_kind,
                outer_fold=outer_fold,
                require_verification_resource=require_verification_resource,
                **kwargs,
            )
        except Exception as error:
            attempt["status"] = "failed"
            structured = getattr(error, "candidate_verifier_attempt", None)
            if isinstance(structured, Mapping):
                if isinstance(structured.get("resource"), Mapping):
                    attempt["resource"] = dict(structured["resource"])
                    attempt["resource_status"] = str(
                        structured.get("resource_status", "returned_unverified")
                    )
                elif isinstance(structured.get("resource_status"), str):
                    attempt["resource_status"] = structured["resource_status"]
            failed_name = (
                f"verifier_{phase}_outer{outer_fold}.FAILED.json"
                if verifier_kind == "outer"
                else f"verifier_{phase}_pooled.FAILED.json"
            )
            failed_path = candidate_dir / failed_name
            if failed_path.is_file():
                try:
                    raw = failed_path.read_bytes()
                    failed = json.loads(raw.decode("utf-8"))
                    if (
                        isinstance(failed, Mapping)
                        and _canonical_json_bytes(failed) == raw
                        and failed.get("passed") is False
                        and failed.get("scope")
                        == "non_promotable_constraint_diagnostic_verifier_child_v1"
                        and failed.get("contract_token") == contract_token
                        and failed.get("phase") == phase
                        and failed.get("verifier_kind") == verifier_kind
                        and failed.get("outer_fold") == outer_fold
                        and failed.get("candidate_child_pythonhashseed")
                        == FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                        and isinstance(failed.get("resource"), Mapping)
                    ):
                        try:
                            _validate_candidate_resource_evidence(
                                failed["resource"],
                                expected_limit_bytes=(
                                    FROZEN_CANDIDATE_PLAN_CONFIG_V1
                                    .max_sampled_peak_rss_delta_bytes
                                ),
                                measurement=(
                                    "psutil_sampled_process_rss_10ms_candidate_outer_verification_isolated_child"
                                    if verifier_kind == "outer"
                                    else "psutil_sampled_process_rss_10ms_candidate_pooled_verification_isolated_child"
                                ),
                                context="failed isolated candidate verifier child",
                                require_passed=False,
                            )
                        except (TypeError, ValueError):
                            attempt["resource"] = None
                            attempt["resource_status"] = (
                                "invalid_failed_child_resource_evidence"
                            )
                        else:
                            attempt["resource"] = dict(failed["resource"])
                            attempt["resource_status"] = "measured_failed_child"
                            attempt["observed_candidate_child_pythonhashseed"] = (
                                failed["candidate_child_pythonhashseed"]
                            )
                    else:
                        attempt["resource"] = None
                        attempt["resource_status"] = (
                            "invalid_failed_child_resource_evidence"
                        )
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    attempt["resource"] = None
                    attempt["resource_status"] = (
                        "invalid_failed_child_resource_evidence"
                    )
            raise
        attempt.update({
            "status": "completed",
            "resource_status": "verified",
            "resource": result["resource"],
            "observed_candidate_child_pythonhashseed": result[
                "candidate_child_pythonhashseed"
            ],
        })
        return result

    outer_results = []
    for outer_fold in range(5):
        outer_results.append(run_one("outer", outer_fold))
    evidence_path, evidence_token = _write_candidate_outer_verification_evidence(
        contract_path, contract_token, phase, outer_results
    )
    pooled = run_one(
        "pooled",
        None,
        outer_evidence_path=evidence_path,
        outer_evidence_token=evidence_token,
    )
    evidence_path.unlink()
    return {
        "phase": phase,
        "outer": outer_results,
        "pooled": pooled,
        "outer_evidence_token": evidence_token,
        "resources": [item["resource"] for item in outer_results]
        + [pooled["resource"]],
    }


def build_xgb_candidate_plan(
    columnar_store: str | Path,
    nested_stages: str | Path,
    fold_manifest: str | Path,
    train_durations: str | Path,
    train_events: str | Path,
    output_dir: str | Path,
    *,
    config: CandidatePlanConfig = FROZEN_CANDIDATE_PLAN_CONFIG_V1,
    expected_nested_manifest_sha256: str = FROZEN_NESTED_STAGE_MANIFEST_SHA256,
    expected_durations_sha256: str = FROZEN_TRAIN_DURATIONS_SHA256,
    expected_events_sha256: str = FROZEN_TRAIN_EVENTS_SHA256,
    allow_non_frozen_sources: bool = False,
    nested_verifier: Callable[..., Mapping[str, object]] | None = None,
    diagnostic_mode: bool = False,
    official_process_isolation: bool = False,
    _allow_in_process_diagnostic_test: bool = False,
) -> dict[str, object]:
    """Build five held timelines and an XGB-only train nested OOF baseline atomically."""

    store, nested, manifest_path, durations_path, events_path, output = map(
        Path,
        (columnar_store, nested_stages, fold_manifest, train_durations, train_events, output_dir),
    )
    if output.exists():
        raise ValueError(f"candidate plan output already exists: {output}")
    if not allow_non_frozen_sources and _candidate_config_payload(config) != _candidate_config_payload(
        FROZEN_CANDIDATE_PLAN_CONFIG_V1
    ):
        raise ValueError("formal candidate plan requires frozen config v1")
    if diagnostic_mode and (
        allow_non_frozen_sources
        or nested_verifier is not None
        or _candidate_config_payload(config)
        != _candidate_config_payload(FROZEN_CANDIDATE_PLAN_CONFIG_V1)
    ):
        raise ValueError(
            "diagnostic candidate plan requires frozen formal sources/config and forbids injection"
        )
    if official_process_isolation and not diagnostic_mode:
        raise ValueError("candidate process isolation is reserved for official diagnostic mode")
    if diagnostic_mode and not official_process_isolation and not _allow_in_process_diagnostic_test:
        raise ValueError(
            "diagnostic candidate API requires official isolated subprocess backend"
        )
    if _allow_in_process_diagnostic_test and official_process_isolation:
        raise ValueError("in-process diagnostic test hook cannot be used by official backend")
    staging = output.parent / f"{output.name}.partial-{uuid.uuid4().hex}"
    failure = output.parent / f"{output.name}.FAILED-{uuid.uuid4().hex}"
    started = time.perf_counter()
    monitor = None
    monitor_closed = False
    resource = None
    failure_resource = None
    outer_entries: list[dict[str, object]] = []
    outer_resource_records: list[dict[str, object]] = []
    verifier_resource_records: list[dict[str, object]] = []
    contract_path: Path | None = None
    contract_token: str | None = None
    contract_raw_cache: bytes | None = None
    active_child_phase: str | None = None
    try:
        monitor = _PeakRSSMonitor()
        monitor.__enter__()
        staging.mkdir(parents=True, exist_ok=False)
        snapshot = _candidate_plan_source_snapshot(
            store,
            nested,
            manifest_path,
            durations_path,
            events_path,
            expected_nested_manifest_sha256=expected_nested_manifest_sha256,
            expected_durations_sha256=expected_durations_sha256,
            expected_events_sha256=expected_events_sha256,
            allow_non_frozen_sources=allow_non_frozen_sources,
            nested_verifier=nested_verifier,
        )
        if official_process_isolation:
            contract_path, contract_token = _candidate_child_contract(
                snapshot,
                store=store,
                nested=nested,
                manifest_path=manifest_path,
                durations_path=durations_path,
                events_path=events_path,
                staging=staging,
            )
            contract_raw_cache = contract_path.read_bytes()
            if hashlib.sha256(contract_raw_cache).hexdigest() != contract_token:
                raise ValueError("candidate child contract changed immediately after creation")
        rows = int(snapshot["rows"])
        manifest = _load_json_object(manifest_path, "fold manifest")
        nested_payload = _load_json_object(
            nested / NESTED_STAGE_MANIFEST_NAME, "nested stage manifest"
        )
        nested_entries = {
            (int(entry["outer_fold"]), str(entry["stage"]), entry.get("inner_fold")): entry
            for entry in _validate_nested_stage_entries(nested_payload.get("stages"))
        }
        patients, records, record_code_by_id = _load_candidate_record_universe(store)
        durations = snapshot["durations"]
        events = snapshot["events"]
        labels = np.memmap(store / "labels.i8", dtype=np.int8, mode="r", shape=(rows,))
        patient_codes = np.memmap(store / "patient_code.u16", dtype="<u2", mode="r", shape=(rows,))
        record_codes = np.memmap(store / "record_code.u16", dtype="<u2", mode="r", shape=(rows,))
        starts = np.memmap(store / "starts.f64", dtype="<f8", mode="r", shape=(rows,))
        global_scores = np.memmap(staging / "held_scores.f32", dtype="<f4", mode="w+", shape=(rows,))
        global_candidates = np.memmap(staging / "held_candidate_bitmap.u8", dtype="|u1", mode="w+", shape=(rows,))
        global_thresholds = np.memmap(staging / "held_thresholds.f32", dtype="<f4", mode="w+", shape=(rows,))
        global_scores[:] = np.nan
        global_candidates[:] = 0
        global_thresholds[:] = np.nan
        try:
            isolated_results = (
                iter(_iter_candidate_outer_children_sequential(contract_path, contract_token))
                if official_process_isolation
                else None
            )
            for outer_fold in range(5):
                if official_process_isolation:
                    active_child_phase = f"outer{outer_fold}"
                    outer_attempt = {
                        "outer_fold": outer_fold,
                        "expected_candidate_child_pythonhashseed": (
                            FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                        ),
                        "observed_candidate_child_pythonhashseed": None,
                        "status": "started",
                        "resource_status": "unavailable",
                        "resource": None,
                    }
                    outer_resource_records.append(outer_attempt)
                    try:
                        child_result = next(isolated_results)
                    except Exception as error:
                        outer_attempt["status"] = "failed"
                        structured = getattr(error, "candidate_outer_attempt", None)
                        if isinstance(structured, Mapping):
                            if isinstance(structured.get("resource_status"), str):
                                outer_attempt["resource_status"] = structured[
                                    "resource_status"
                                ]
                            if isinstance(structured.get("resource"), Mapping):
                                outer_attempt["resource"] = dict(structured["resource"])
                            observed = structured.get(
                                "observed_candidate_child_pythonhashseed"
                            )
                            if observed == FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED:
                                outer_attempt[
                                    "observed_candidate_child_pythonhashseed"
                                ] = observed
                        status, failed_resource, observed = (
                            _candidate_outer_failed_attempt_evidence(
                                staging / f"outer{outer_fold}.FAILED.json",
                                contract_token,
                                outer_fold,
                            )
                        )
                        if status != "unavailable":
                            outer_attempt["resource_status"] = status
                            outer_attempt["resource"] = failed_resource
                            outer_attempt[
                                "observed_candidate_child_pythonhashseed"
                            ] = observed
                        raise
                    active_child_phase = None
                    outer_attempt.update({
                        "observed_candidate_child_pythonhashseed": child_result[
                            "candidate_child_pythonhashseed"
                        ],
                        "status": "returned_unverified",
                        "resource_status": "verified",
                        "resource": child_result["resource"],
                    })
                    entry = child_result["entry"]
                    if (
                        not isinstance(entry, dict)
                        or entry.get("outer_fold") != outer_fold
                        or entry.get("path") != f"outer{outer_fold}"
                        or entry.get("resource") != child_result.get("resource")
                        or entry.get("candidate_child_pythonhashseed")
                        != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                    ):
                        raise ValueError("isolated candidate outer entry contract mismatch")
                    outer_dir = staging / f"outer{outer_fold}"
                    hashes = entry.get("artifacts_sha256")
                    if (
                        not outer_dir.is_dir()
                        or not isinstance(hashes, dict)
                        or set(hashes) != set(_CANDIDATE_OUTER_ARTIFACTS)
                        or any(
                            _sha256(outer_dir / name) != digest
                            for name, digest in hashes.items()
                        )
                    ):
                        raise ValueError("isolated candidate outer artifacts drifted")
                    held_axis = np.fromfile(
                        outer_dir / "timeline_source_row_index.i64", dtype="<i8"
                    )
                    held_scores = np.fromfile(outer_dir / "scores.f32", dtype="<f4")
                    held_bitmap = np.fromfile(
                        outer_dir / "candidate_bitmap.u8", dtype="|u1"
                    )
                    threshold = float(entry["alarm_config"]["seizure_threshold"])
                    if (
                        held_axis.size != held_scores.size
                        or held_axis.size != held_bitmap.size
                        or np.any((held_axis < 0) | (held_axis >= rows))
                        or not np.array_equal(
                            held_bitmap,
                            candidate_bitmap_from_threshold(held_scores, threshold),
                        )
                    ):
                        raise ValueError("isolated candidate held timeline is invalid")
                    global_scores[held_axis] = held_scores
                    global_candidates[held_axis] = held_bitmap
                    global_thresholds[held_axis] = threshold
                    outer_entries.append(entry)
                    outer_attempt["status"] = "completed"
                    del held_axis, held_scores, held_bitmap, child_result
                    gc.collect()
                    continue
                outer_monitor = _PeakRSSMonitor()
                outer_monitor.__enter__()
                entry = None
                alarms = None
                try:
                    entry, alarms = _candidate_outer_entry(
                        outer_fold=outer_fold,
                        staging=staging,
                        store=store,
                        nested=nested,
                        manifest=manifest,
                        nested_entries=nested_entries,
                        patients=patients,
                        records=records,
                        record_code_by_id=record_code_by_id,
                        durations_actual=durations,
                        events_actual=events,
                        labels=labels,
                        patient_codes=patient_codes,
                        record_codes=record_codes,
                        starts=starts,
                        global_scores=global_scores,
                        global_candidates=global_candidates,
                        global_thresholds=global_thresholds,
                        config=config,
                        diagnostic_mode=diagnostic_mode,
                    )
                    outer_entries.append(entry)
                finally:
                    alarms = None
                    gc.collect()
                    outer_monitor.__exit__(*sys.exc_info())
                    outer_resource = _candidate_resource_report(
                        outer_monitor.report(),
                        "psutil_sampled_process_rss_10ms_candidate_outer",
                        config.max_sampled_peak_rss_delta_bytes,
                    )
                    outer_resource["allocator_baseline_before_outer_bytes"] = int(
                        outer_resource["rss_start_bytes"]
                    )
                    outer_resource["allocator_baseline_after_gc_bytes"] = int(
                        outer_resource["rss_end_bytes"]
                    )
                    outer_resource_records.append(
                        {
                            "outer_fold": outer_fold,
                            "status": "completed" if entry is not None else "failed",
                            "resource": outer_resource,
                        }
                    )
                    if entry is not None:
                        entry["resource"] = outer_resource
                if not outer_resource["passed"]:
                    raise ValueError(
                        f"candidate outer{outer_fold} sampled RSS resource gate failed"
                    )
            if not np.isfinite(global_scores).all() or not np.isfinite(global_thresholds).all():
                raise ValueError("outer held timelines do not cover every train row exactly once")
            if not np.array_equal(
                global_candidates,
                np.asarray(global_scores >= global_thresholds, dtype=np.uint8),
            ):
                raise ValueError("candidate bitmap differs from frozen threshold rule")
            from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

            all_alarms = sorted([
                Interval(**alarm)
                for entry in outer_entries
                for alarm in json.loads(
                    (staging / str(entry["path"]) / "alarms.json").read_text(
                        encoding="utf-8"
                    )
                )
            ], key=_interval_sort_key)

            pooled_window = window_metrics(labels, global_candidates).to_dict()
            pooled_probability = {
                    "windows": rows,
                    "positive_windows": int(np.sum(labels == 1)),
                    "negative_windows": int(np.sum(labels == 0)),
                    "roc_auc": float(roc_auc_score(labels, global_scores)),
                    "average_precision": float(average_precision_score(labels, global_scores)),
                    "brier_score": float(brier_score_loss(labels, global_scores)),
                    "threshold": "outer_specific_frozen_inner_oof",
                    "threshold_metrics": pooled_window,
            }
            code_durations = _stable_durations({
                    f"r{record_code_by_id[record_id]}": value
                    for record_id, value in durations.items()
            })
            code_events = _code_intervals(events, record_code_by_id)
            pooled = _finite_metric_payload({
                    "schema_id": "convnext1d_confirmation_comparison_v1",
                    "model": "xgboost_80d_train_only_nested_oof",
                    "probability": pooled_probability,
                    "candidate_window": pooled_window,
                    "event": event_metrics(
                        code_events,
                        all_alarms,
                        code_durations,
                        config.early_detection_tolerance_seconds,
                    ).to_dict(),
                    "duration_strata": duration_stratified_event_metrics(
                        code_events,
                        all_alarms,
                        code_durations,
                        early_detection_tolerance_seconds=(
                            config.early_detection_tolerance_seconds
                        ),
                    ),
                    "per_patient": [
                        patient
                        for entry in outer_entries
                        for patient in json.loads(
                            (staging / str(entry["path"]) / "outer_metrics.json").read_text(
                                encoding="utf-8"
                            )
                        )["per_patient"]
                    ],
            })
            (staging / "pooled_xgb_baseline.json").write_bytes(
                _canonical_json_bytes(pooled)
            )
        finally:
            for mapping in (
                labels, patient_codes, record_codes, starts,
                global_scores, global_candidates, global_thresholds,
            ):
                _close_memmap(mapping)
        monitor.__exit__(None, None, None)
        monitor_closed = True
        resource = _candidate_resource_report(
            monitor.report(),
            (
                "psutil_sampled_parent_process_rss_10ms_children_excluded"
                if official_process_isolation
                else "psutil_sampled_process_rss_10ms_candidate_build"
            ),
            config.max_sampled_peak_rss_delta_bytes,
        )
        if not official_process_isolation:
            resource = _merge_candidate_outer_absolute_peaks(
                resource,
                outer_resource_records,
                config.max_sampled_peak_rss_delta_bytes,
            )
        candidate_count = sum(int(entry["candidates"]) for entry in outer_entries)
        candidate_summary = _candidate_summary(candidate_count, durations)
        if not resource["passed"]:
            raise ValueError("candidate plan sampled RSS resource gate failed")
        artifact_hashes = {}
        for entry in outer_entries:
            for name, digest in entry["artifacts_sha256"].items():
                artifact_hashes[f"{entry['path']}/{name}"] = digest
        for name in (
            "held_scores.f32", "held_candidate_bitmap.u8", "held_thresholds.f32",
            "pooled_xgb_baseline.json",
        ):
            artifact_hashes[name] = _sha256(staging / name)
        payload = {
            "format_version": 1,
            "format_id": CANDIDATE_PLAN_FORMAT_ID,
            "candidate_child_pythonhashseed": (
                FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
            ),
            "scope": (
                "non_promotable_constraint_diagnostic_v1"
                if diagnostic_mode
                else (
                    "formal_frozen_xgb_candidate_plan_v1"
                    if not allow_non_frozen_sources
                    else "non_promotable_candidate_plan_test"
                )
            ),
            "promotable": not allow_non_frozen_sources and not diagnostic_mode,
            "outer_execution_backend": (
                "sequential_isolated_subprocess"
                if official_process_isolation
                else "in_process"
            ),
            "memory_accounting": (
                {
                    "parent_process_measurement": (
                        "psutil_sampled_parent_process_rss_10ms_children_excluded"
                    ),
                    "child_process_measurement": (
                        "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child"
                    ),
                    "outer_children_concurrent": 1,
                    "max_child_sampled_peak_rss_bytes": max(
                        int(item["resource"]["sampled_peak_rss_bytes"])
                        for item in outer_resource_records
                    ),
                    "max_child_sampled_peak_rss_delta_bytes": max(
                        int(item["resource"]["sampled_peak_rss_delta_bytes"])
                        for item in outer_resource_records
                    ),
                    "child_rss_limit_bytes": config.max_sampled_peak_rss_delta_bytes,
                }
                if official_process_isolation
                else None
            ),
            "config": _candidate_config_payload(config),
            "event_truth": {
                "source": "raw_train_event_csv",
                "merge_semantics": "overlap_only_gap_seconds_0",
                "events_after_merge": len(events),
                "sha256": expected_events_sha256,
            },
            "candidate_rule": "current_window_xgb_score_gte_outer_frozen_alarm_threshold",
            "selection_policy": (
                "shared_frozen_grid_formal_if_feasible_else_best_duty_feasible"
                if diagnostic_mode
                else "shared_frozen_grid_strict_formal_constraints"
            ),
            "outer_folds": outer_entries,
            "source_snapshot": _candidate_snapshot_public(snapshot),
            "resource": resource,
            "candidate_summary": candidate_summary,
            "artifacts_sha256": artifact_hashes,
            "elapsed_seconds": time.perf_counter() - started,
        }
        (staging / CANDIDATE_PLAN_MANIFEST_NAME).write_bytes(_canonical_json_bytes(payload))
        _assert_candidate_sources_unchanged(
            snapshot, store, nested, manifest_path, durations_path, events_path
        )
        initial_manifest_sha = _sha256(staging / CANDIDATE_PLAN_MANIFEST_NAME)
        verification_monitor = _PeakRSSMonitor()
        verification_monitor.__enter__()
        try:
            if official_process_isolation:
                active_child_phase = "verifier_initial"
                verification_round = _run_candidate_partition_verification_round(
                    contract_path,
                    contract_token,
                    staging,
                    require_verification_resource=False,
                    attempt_records=verifier_resource_records,
                )
                active_child_phase = None
                verification_resources = verification_round["resources"]
                verification_child = verification_round["pooled"]
                verification = {
                    key: verification_child[key]
                    for key in (
                        "passed", "scope", "promotable", "outer_folds",
                        "candidate_plan_manifest_sha256",
                    )
                }
            else:
                verification = verify_xgb_candidate_plan_artifact(
                    staging,
                    store,
                    nested,
                    manifest_path,
                    durations_path,
                    events_path,
                    require_formal=not allow_non_frozen_sources,
                    expected_nested_manifest_sha256=expected_nested_manifest_sha256,
                    expected_durations_sha256=expected_durations_sha256,
                    expected_events_sha256=expected_events_sha256,
                    nested_verifier=nested_verifier,
                    require_verification_resource=False,
                    expected_config=config,
                    verification_mode=("diagnostic" if diagnostic_mode else None),
                    allow_in_process_diagnostic_test=(
                        diagnostic_mode and not official_process_isolation
                    ),
                )
        finally:
            verification_monitor.__exit__(*sys.exc_info())
            parent_verification_resource = _candidate_resource_report(
                verification_monitor.report(),
                (
                    "psutil_sampled_parent_process_rss_10ms_children_excluded"
                    if official_process_isolation
                    else "psutil_sampled_process_rss_10ms_candidate_full_verification"
                ),
                config.max_sampled_peak_rss_delta_bytes,
            )
            if not official_process_isolation:
                verification_resource = parent_verification_resource
            resource = _merge_candidate_resource_reports(
                resource,
                parent_verification_resource,
                config.max_sampled_peak_rss_delta_bytes,
                measurement=(
                    "psutil_sampled_parent_process_rss_10ms_children_excluded"
                    if official_process_isolation
                    else "psutil_sampled_process_rss_10ms_candidate_build_and_full_verification"
                ),
            )
        if (
            (official_process_isolation and not all(
                item["passed"] for item in verification_resources
            ))
            or (not official_process_isolation and not verification_resource["passed"])
            or not resource["passed"]
        ):
            raise ValueError("candidate full verifier sampled RSS resource gate failed")
        expected_initial_verification = {
            "passed": True,
            "scope": payload["scope"],
            "promotable": payload["promotable"],
            "outer_folds": 5,
            "candidate_plan_manifest_sha256": initial_manifest_sha,
        }
        if verification != expected_initial_verification:
            raise ValueError("candidate initial verifier return contract is invalid")
        if official_process_isolation:
            child_resources = [
                item["resource"] for item in outer_resource_records
            ] + list(verification_resources)
            payload["memory_accounting"] = {
                "parent_process_measurement": (
                    "psutil_sampled_parent_process_rss_10ms_children_excluded"
                ),
                "outer_child_process_measurement": (
                    "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child"
                ),
                "verifier_child_process_measurement": (
                    "partitioned_outer_and_pooled_psutil_sampled_process_rss_10ms"
                ),
                "children_concurrent": 1,
                "max_child_sampled_peak_rss_bytes": max(
                    int(item["sampled_peak_rss_bytes"]) for item in child_resources
                ),
                "max_child_sampled_peak_rss_delta_bytes": max(
                    int(item["sampled_peak_rss_delta_bytes"]) for item in child_resources
                ),
                "child_rss_limit_bytes": config.max_sampled_peak_rss_delta_bytes,
            }
        if official_process_isolation:
            payload["initial_verified_manifest_sha256"] = initial_manifest_sha
            payload["verification_evidence"] = {
                "phase": "initial",
                "outer": verification_round["outer"],
                "pooled": verification_round["pooled"],
                "outer_evidence_token": verification_round["outer_evidence_token"],
            }
        else:
            payload["verification_resource"] = verification_resource
        payload["resource"] = resource
        (staging / CANDIDATE_PLAN_MANIFEST_NAME).write_bytes(
            _canonical_json_bytes(payload)
        )
        expected_verification = {
            "passed": True,
            "scope": payload["scope"],
            "promotable": payload["promotable"],
            "outer_folds": 5,
            "candidate_plan_manifest_sha256": _sha256(
                staging / CANDIDATE_PLAN_MANIFEST_NAME
            ),
        }
        exact_monitor = _PeakRSSMonitor()
        exact_monitor.__enter__()
        try:
            if official_process_isolation:
                active_child_phase = "verifier_final"
                exact_round = _run_candidate_partition_verification_round(
                    contract_path,
                    contract_token,
                    staging,
                    require_verification_resource=True,
                    attempt_records=verifier_resource_records,
                )
                active_child_phase = None
                exact_resources = exact_round["resources"]
                exact_child = exact_round["pooled"]
                exact_verification = {
                    key: exact_child[key]
                    for key in (
                        "passed", "scope", "promotable", "outer_folds",
                        "candidate_plan_manifest_sha256",
                    )
                }
            else:
                exact_verification = verify_xgb_candidate_plan_artifact(
                    staging,
                    store,
                    nested,
                    manifest_path,
                    durations_path,
                    events_path,
                    require_formal=not allow_non_frozen_sources,
                    expected_nested_manifest_sha256=expected_nested_manifest_sha256,
                    expected_durations_sha256=expected_durations_sha256,
                    expected_events_sha256=expected_events_sha256,
                    nested_verifier=nested_verifier,
                    require_verification_resource=True,
                    expected_config=config,
                    verification_mode=("diagnostic" if diagnostic_mode else None),
                    allow_in_process_diagnostic_test=(
                        diagnostic_mode and not official_process_isolation
                    ),
                )
        finally:
            exact_monitor.__exit__(*sys.exc_info())
            parent_exact_resource = _candidate_resource_report(
                exact_monitor.report(),
                (
                    "psutil_sampled_parent_process_rss_10ms_children_excluded"
                    if official_process_isolation
                    else "psutil_sampled_process_rss_10ms_candidate_full_verification"
                ),
                config.max_sampled_peak_rss_delta_bytes,
            )
            if not official_process_isolation:
                exact_resource = parent_exact_resource
            failure_resource = _merge_candidate_resource_reports(
                resource,
                parent_exact_resource,
                config.max_sampled_peak_rss_delta_bytes,
                measurement=(
                    "psutil_sampled_parent_process_rss_10ms_children_excluded"
                    if official_process_isolation
                    else "psutil_sampled_process_rss_10ms_candidate_build_and_full_verification"
                ),
            )
        if exact_verification != expected_verification:
            raise ValueError("candidate final verifier return contract is invalid")
        if (
            (official_process_isolation and not all(
                item["passed"] for item in exact_resources
            ))
            or (not official_process_isolation and not exact_resource["passed"])
        ):
            resource = failure_resource
            raise ValueError(
                "candidate exact final verifier exceeded recorded RSS evidence"
            )
        if official_process_isolation:
            accounting = payload["memory_accounting"]
            if (
                max(int(item["sampled_peak_rss_bytes"]) for item in exact_resources)
                > int(accounting["max_child_sampled_peak_rss_bytes"])
                or max(
                    int(item["sampled_peak_rss_delta_bytes"])
                    for item in exact_resources
                ) > int(accounting["max_child_sampled_peak_rss_delta_bytes"])
                or int(parent_exact_resource["sampled_peak_rss_bytes"])
                > int(resource["sampled_peak_rss_bytes"])
            ):
                resource = failure_resource
                raise ValueError(
                    "candidate exact final verifier exceeded recorded isolated RSS evidence"
                )
        elif int(exact_resource["sampled_peak_rss_bytes"]) > int(
            resource["sampled_peak_rss_bytes"]
        ):
            resource = failure_resource
            raise ValueError(
                "candidate exact final verifier exceeded recorded RSS evidence"
            )
        _assert_candidate_sources_unchanged(
            snapshot, store, nested, manifest_path, durations_path, events_path
        )
        for relative_path, expected_sha in artifact_hashes.items():
            if _sha256(staging / relative_path) != expected_sha:
                raise ValueError(
                    f"candidate artifact changed before publish: {relative_path}"
                )
        if _sha256(staging / CANDIDATE_PLAN_MANIFEST_NAME) != expected_verification[
            "candidate_plan_manifest_sha256"
        ]:
            raise ValueError("candidate manifest changed after exact verification")
        output_resolved = str(output.resolve())
        os.replace(staging, output)
        contract_cleanup_passed = True
        if contract_path is not None:
            try:
                contract_path.unlink()
            except OSError:
                # Publishing is already atomic and complete; a sibling capability
                # cleanup failure must not turn a valid published bundle into FAILED.
                contract_cleanup_passed = False
        return {
            "passed": True,
            "output": output_resolved,
            "scope": payload["scope"],
            "promotable": payload["promotable"],
            "candidate_plan_manifest_sha256": expected_verification[
                "candidate_plan_manifest_sha256"
            ],
            "candidates": candidate_count,
            "resource": resource,
            "contract_cleanup_passed": contract_cleanup_passed,
            "candidate_child_pythonhashseed": (
                FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        if monitor is not None and not monitor_closed:
            try:
                monitor.__exit__(type(error), error, error.__traceback__)
                monitor_closed = True
                resource = _candidate_resource_report(
                    monitor.report(),
                    (
                        "psutil_sampled_parent_process_rss_10ms_children_excluded"
                        if official_process_isolation
                        else "psutil_sampled_process_rss_10ms_candidate_build"
                    ),
                    config.max_sampled_peak_rss_delta_bytes,
                )
                if not official_process_isolation:
                    resource = _merge_candidate_outer_absolute_peaks(
                        resource,
                        outer_resource_records,
                        config.max_sampled_peak_rss_delta_bytes,
                    )
            except Exception:
                pass
        if staging.exists():
            try:
                failed_child_evidence = _candidate_failed_child_evidence(
                    staging, contract_token
                )
                retained_contract_sha = None
                retained_outer_evidence = []
                if contract_path is not None:
                    for phase in ("initial", "final"):
                        evidence_path = contract_path.parent / (
                            f"{contract_path.name}.{phase}.outer-evidence.json"
                        )
                        if evidence_path.is_file():
                            evidence_raw = evidence_path.read_bytes()
                            retained_name = f"verifier_{phase}_outer_evidence.json"
                            (staging / retained_name).write_bytes(evidence_raw)
                            retained_outer_evidence.append({
                                "path": retained_name,
                                "sha256": hashlib.sha256(evidence_raw).hexdigest(),
                            })
                            evidence_path.unlink()
                    contract_raw = contract_raw_cache
                    if contract_raw is None and contract_path.is_file():
                        contract_raw = contract_path.read_bytes()
                    if contract_raw is not None:
                        retained_contract_sha = hashlib.sha256(contract_raw).hexdigest()
                        (staging / CANDIDATE_CHILD_CONTRACT_NAME).write_bytes(contract_raw)
                    if contract_path.is_file():
                        contract_path.unlink()
                (staging / "FAILED.json").write_bytes(
                    _canonical_json_bytes(
                        {
                            "passed": False,
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "completed_outer_folds": len(outer_entries),
                            "outer_resources": outer_resource_records,
                            "verifier_resources": verifier_resource_records,
                            "failed_child_evidence": failed_child_evidence,
                            "failed_child_phase": active_child_phase,
                            "contract_token": contract_token,
                            "expected_candidate_child_pythonhashseed": (
                                FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                            ),
                            "observed_candidate_child_pythonhashseed": None,
                            "retained_contract_sha256": retained_contract_sha,
                            "retained_outer_evidence": retained_outer_evidence,
                            "resource": failure_resource or resource,
                            "elapsed_seconds": time.perf_counter() - started,
                        }
                    )
                )
                os.replace(staging, failure)
                error.add_note(f"failed candidate plan staging retained at: {failure}")
            except Exception as retain_error:
                error.add_note(
                    f"failed candidate staging retention also failed: {retain_error}"
                )
        raise


def build_xgb_candidate_plan_diagnostic(
    columnar_store: str | Path,
    nested_stages: str | Path,
    fold_manifest: str | Path,
    train_durations: str | Path,
    train_events: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    """Build the frozen-grid, explicitly non-promotable constraint diagnostic."""

    return build_xgb_candidate_plan(
        columnar_store,
        nested_stages,
        fold_manifest,
        train_durations,
        train_events,
        output_dir,
        config=FROZEN_CANDIDATE_PLAN_CONFIG_V1,
        expected_nested_manifest_sha256=FROZEN_NESTED_STAGE_MANIFEST_SHA256,
        expected_durations_sha256=FROZEN_TRAIN_DURATIONS_SHA256,
        expected_events_sha256=FROZEN_TRAIN_EVENTS_SHA256,
        allow_non_frozen_sources=False,
        nested_verifier=None,
        diagnostic_mode=True,
        official_process_isolation=True,
    )


def verify_xgb_candidate_plan_artifact(
    candidate_dir: str | Path,
    columnar_store: str | Path,
    nested_stages: str | Path,
    fold_manifest: str | Path,
    train_durations: str | Path,
    train_events: str | Path,
    *,
    require_formal: bool = True,
    expected_nested_manifest_sha256: str = FROZEN_NESTED_STAGE_MANIFEST_SHA256,
    expected_durations_sha256: str = FROZEN_TRAIN_DURATIONS_SHA256,
    expected_events_sha256: str = FROZEN_TRAIN_EVENTS_SHA256,
    nested_verifier: Callable[..., Mapping[str, object]] | None = None,
    require_verification_resource: bool = True,
    expected_config: CandidatePlanConfig = FROZEN_CANDIDATE_PLAN_CONFIG_V1,
    verification_mode: str | None = None,
    allow_in_process_diagnostic_test: bool = False,
    verified_source_snapshot: Mapping[str, object] | None = None,
    verification_partition: str = "full",
    verification_outer_fold: int | None = None,
    verified_outer_evidence: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Independently verify axes, provenance, hashes, and the exact candidate rule."""

    mode = verification_mode or ("formal" if require_formal else "synthetic")
    if verification_partition not in {"full", "outer", "pooled"}:
        raise ValueError("candidate verification partition is invalid")
    if verification_partition == "outer":
        verification_outer_fold = _strict_fold_id(
            verification_outer_fold, "candidate verifier outer fold"
        )
        if verification_outer_fold not in range(5) or verified_outer_evidence is not None:
            raise ValueError("outer verifier requires one fold and forbids pooled evidence")
    elif verification_outer_fold is not None:
        raise ValueError("only outer verifier accepts an outer fold")
    if verification_partition == "pooled":
        if not isinstance(verified_outer_evidence, Sequence) or len(verified_outer_evidence) != 5:
            raise ValueError("pooled verifier requires five outer evidence objects")
    elif verified_outer_evidence is not None:
        raise ValueError("outer evidence is pooled-verifier only")
    if mode not in {"formal", "diagnostic", "synthetic"}:
        raise ValueError("candidate verification_mode is invalid")
    if mode == "formal" and not require_formal:
        raise ValueError("formal candidate verification requires require_formal=True")
    if mode == "diagnostic" and (
        not require_formal
        or nested_verifier is not None
        or _candidate_config_payload(expected_config)
        != _candidate_config_payload(FROZEN_CANDIDATE_PLAN_CONFIG_V1)
    ):
        raise ValueError(
            "diagnostic candidate verification requires frozen formal sources/config "
            "and forbids injection"
        )
    root, store, nested, manifest_path, durations_path, events_path = map(
        Path,
        (candidate_dir, columnar_store, nested_stages, fold_manifest, train_durations, train_events),
    )
    manifest_output = root / CANDIDATE_PLAN_MANIFEST_NAME
    if not root.is_dir() or not manifest_output.is_file():
        raise ValueError("candidate plan directory or manifest is missing")
    raw = manifest_output.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if _canonical_json_bytes(payload) != raw:
        raise ValueError("candidate plan manifest is not canonical")
    if (
        payload.get("format_id") != CANDIDATE_PLAN_FORMAT_ID
        or payload.get("format_version") != 1
        or payload.get("candidate_child_pythonhashseed")
        != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
        or payload.get("config") != _candidate_config_payload(expected_config)
    ):
        raise ValueError("candidate plan format or frozen config is invalid")
    if mode in {"formal", "diagnostic"} and _candidate_config_payload(
        expected_config
    ) != _candidate_config_payload(
        FROZEN_CANDIDATE_PLAN_CONFIG_V1
    ):
        raise ValueError("formal/diagnostic candidate verifier requires frozen config v1")
    expected_scope, expected_promotable = {
        "formal": ("formal_frozen_xgb_candidate_plan_v1", True),
        "diagnostic": ("non_promotable_constraint_diagnostic_v1", False),
        "synthetic": ("non_promotable_candidate_plan_test", False),
    }[mode]
    if (
        payload.get("scope") != expected_scope
        or payload.get("promotable") is not expected_promotable
    ):
        raise ValueError(f"{mode} candidate plan scope/promotable contract is invalid")
    isolated_backend = payload.get("outer_execution_backend") == (
        "sequential_isolated_subprocess"
    )
    if mode == "diagnostic":
        if isolated_backend is not (not allow_in_process_diagnostic_test):
            raise ValueError("diagnostic candidate execution backend is invalid")
    elif payload.get("outer_execution_backend") != "in_process":
        raise ValueError("non-diagnostic candidate backend must be in-process")
    if verified_source_snapshot is None:
        snapshot = _candidate_plan_source_snapshot(
            store,
            nested,
            manifest_path,
            durations_path,
            events_path,
            expected_nested_manifest_sha256=expected_nested_manifest_sha256,
            expected_durations_sha256=expected_durations_sha256,
            expected_events_sha256=expected_events_sha256,
            allow_non_frozen_sources=(mode == "synthetic"),
            nested_verifier=nested_verifier,
        )
    else:
        if mode != "diagnostic" or not isolated_backend:
            raise ValueError("verified source snapshot override is official diagnostic-only")
        public = dict(verified_source_snapshot)
        patients_for_source, records_for_source, _ = _load_candidate_record_universe(store)
        durations_for_source = _load_bound_train_durations(
            durations_path, records_for_source,
            expected_sha256=expected_durations_sha256,
            allow_non_frozen_sources=False,
        )
        events_for_source = load_overlap_only_train_events(
            events_path,
            expected_sha256=expected_events_sha256,
            allowed_patients={str(row["patient_id"]) for row in patients_for_source},
            record_durations=durations_for_source,
            record_patient_ids={
                str(row["record_id"]): str(row["patient_id"])
                for row in records_for_source
            },
            allow_non_frozen_sources=False,
        )
        snapshot = {
            "formal": True,
            "rows": public["rows"],
            "files": public["files"],
            "verification": public["nested_verification"],
            "durations": durations_for_source,
            "events": events_for_source,
        }
        _assert_candidate_sources_unchanged(
            snapshot, store, nested, manifest_path, durations_path, events_path
        )
    expected_event_truth = {
        "source": "raw_train_event_csv",
        "merge_semantics": "overlap_only_gap_seconds_0",
        "events_after_merge": len(snapshot["events"]),
        "sha256": expected_events_sha256,
    }
    if (
        payload.get("event_truth") != expected_event_truth
        or payload.get("candidate_rule")
        != "current_window_xgb_score_gte_outer_frozen_alarm_threshold"
    ):
        raise ValueError("candidate event truth or exact threshold rule evidence drifted")
    expected_selection_policy = (
        "shared_frozen_grid_formal_if_feasible_else_best_duty_feasible"
        if mode == "diagnostic"
        else "shared_frozen_grid_strict_formal_constraints"
    )
    if payload.get("selection_policy") != expected_selection_policy:
        raise ValueError("candidate selection policy does not match verifier mode")
    if payload.get("source_snapshot") != _candidate_snapshot_public(snapshot):
        raise ValueError("candidate plan source snapshot mismatch")
    rows = int(snapshot["rows"])
    outer_entries = payload.get("outer_folds")
    if (
        not isinstance(outer_entries, list)
        or len(outer_entries) != 5
    ):
        raise ValueError("candidate plan must contain exact five ordered outer folds")
    try:
        outer_ids = [
            _strict_fold_id(entry.get("outer_fold"), "candidate outer fold")
            for entry in outer_entries
        ]
    except AttributeError as error:
        raise ValueError("candidate outer fold entry must be a JSON object") from error
    if outer_ids != list(range(5)):
        raise ValueError("candidate plan must contain exact five ordered outer folds")
    expected_root = {
        *(f"outer{fold}" for fold in range(5)),
        "held_scores.f32", "held_candidate_bitmap.u8", "held_thresholds.f32",
        "pooled_xgb_baseline.json", CANDIDATE_PLAN_MANIFEST_NAME,
    }
    if {path.name for path in root.iterdir()} != expected_root:
        raise ValueError("candidate plan root artifact set is incomplete or contains extras")
    manifest = _load_json_object(manifest_path, "fold manifest")
    patients, records, record_code_by_id = _load_candidate_record_universe(store)
    nested_payload = _load_json_object(
        nested / NESTED_STAGE_MANIFEST_NAME, "nested stage manifest"
    )
    nested_entries = {
        (int(item["outer_fold"]), str(item["stage"]), item.get("inner_fold")): item
        for item in _validate_nested_stage_entries(nested_payload.get("stages"))
    }
    labels_all = np.memmap(store / "labels.i8", dtype=np.int8, mode="r", shape=(rows,))
    patient_codes_all = np.memmap(
        store / "patient_code.u16", dtype="<u2", mode="r", shape=(rows,)
    )
    record_codes_all = np.memmap(
        store / "record_code.u16", dtype="<u2", mode="r", shape=(rows,)
    )
    starts_all = np.memmap(store / "starts.f64", dtype="<f8", mode="r", shape=(rows,))
    durations_actual = _stable_durations(snapshot["durations"])
    events_actual = sorted(snapshot["events"], key=_interval_sort_key)
    held_coverage = (
        None if verification_partition == "outer" else np.zeros(rows, dtype=np.uint8)
    )
    pooled_per_patient: list[dict[str, object]] = []
    outer_resource_evidence: list[dict[str, object]] = []
    expected_global_scores = (
        None if verification_partition == "outer"
        else np.full(rows, np.nan, dtype=np.float32)
    )
    expected_global_bitmap = (
        None if verification_partition == "outer"
        else np.zeros(rows, dtype=np.uint8)
    )
    expected_global_thresholds = (
        None if verification_partition == "outer"
        else np.full(rows, np.nan, dtype=np.float32)
    )
    fold_entries = (
        [(verification_outer_fold, outer_entries[verification_outer_fold])]
        if verification_partition == "outer"
        else list(enumerate(outer_entries))
    )
    try:
        for outer_fold, entry in fold_entries:
            outer_dir = root / f"outer{outer_fold}"
            if entry.get("path") != f"outer{outer_fold}":
                raise ValueError("candidate outer path does not match its fold coordinate")
            if (
                isolated_backend
                and entry.get("candidate_child_pythonhashseed")
                != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
            ):
                raise ValueError("candidate outer child hash seed evidence drifted")
            if {path.name for path in outer_dir.iterdir()} != set(_CANDIDATE_OUTER_ARTIFACTS):
                raise ValueError("candidate outer artifact set is incomplete or contains extras")
            hashes = entry.get("artifacts_sha256")
            if not isinstance(hashes, dict) or set(hashes) != set(_CANDIDATE_OUTER_ARTIFACTS):
                raise ValueError("candidate outer hashes are incomplete")
            for name, digest in hashes.items():
                if _sha256(outer_dir / name) != digest:
                    raise ValueError("candidate outer artifact fingerprint mismatch")
            if verification_partition == "pooled":
                supplied = verified_outer_evidence[outer_fold]
                manifest_sha = hashlib.sha256(raw).hexdigest()
                if (
                    not isinstance(supplied, Mapping)
                    or supplied.get("passed") is not True
                    or supplied.get("scope") != payload["scope"]
                    or supplied.get("promotable") is not payload["promotable"]
                    or supplied.get("outer_fold") != outer_fold
                    or supplied.get("candidate_child_pythonhashseed")
                    != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                    or supplied.get("candidate_plan_manifest_sha256") != manifest_sha
                    or supplied.get("outer_artifacts_sha256") != hashes
                ):
                    raise ValueError("pooled verifier outer evidence is invalid or drifted")
                held_patients = set(
                    manifest["outer_folds"][outer_fold]["held_out_patients"]
                )
                held_records = _record_rows_for_patients(records, held_patients)
                held_axis = np.fromfile(
                    outer_dir / "timeline_source_row_index.i64", dtype="<i8"
                )
                held_axis_expected = _record_axis(held_records)
                scores = np.fromfile(outer_dir / "scores.f32", dtype="<f4")
                bitmap = np.fromfile(outer_dir / "candidate_bitmap.u8", dtype="|u1")
                candidate_axis = np.fromfile(
                    outer_dir / "candidate_source_row_index.i64", dtype="<i8"
                )
                threshold = float(entry["alarm_config"]["seizure_threshold"])
                if (
                    not np.array_equal(held_axis, held_axis_expected)
                    or scores.shape != held_axis.shape
                    or bitmap.shape != held_axis.shape
                    or not np.array_equal(
                        bitmap, candidate_bitmap_from_threshold(scores, threshold)
                    )
                    or not np.array_equal(candidate_axis, held_axis[bitmap.astype(bool)])
                    or np.any(held_coverage[held_axis] != 0)
                ):
                    raise ValueError("pooled verifier held outer timeline is invalid")
                expected_global_scores[held_axis] = scores
                expected_global_bitmap[held_axis] = bitmap
                expected_global_thresholds[held_axis] = threshold
                held_coverage[held_axis] = 1
                outer_metrics = _load_json_object(
                    outer_dir / "outer_metrics.json", "candidate outer metrics"
                )
                pooled_per_patient.extend(outer_metrics["per_patient"])
                outer_resource_evidence.append(entry["resource"])
                del held_axis, held_axis_expected, scores, bitmap, candidate_axis
                gc.collect()
                continue
            held_patients = set(manifest["outer_folds"][outer_fold]["held_out_patients"])
            train_patients = set(manifest["outer_folds"][outer_fold]["training_patients"])
            held_records = _record_rows_for_patients(records, held_patients)
            oof_records = _record_rows_for_patients(records, train_patients)
            held_axis_expected = _record_axis(held_records)
            oof_axis_expected = _record_axis(oof_records)
            held_axis = np.fromfile(outer_dir / "timeline_source_row_index.i64", dtype="<i8")
            oof_axis = np.fromfile(outer_dir / "oof_source_row_index.i64", dtype="<i8")
            scores = np.fromfile(outer_dir / "scores.f32", dtype="<f4")
            held_labels_file = np.fromfile(outer_dir / "labels.i8", dtype="|i1")
            bitmap = np.fromfile(outer_dir / "candidate_bitmap.u8", dtype="|u1")
            provenance = np.fromfile(outer_dir / "stage_provenance.u8", dtype="|u1")
            candidate_axis = np.fromfile(
                outer_dir / "candidate_source_row_index.i64", dtype="<i8"
            )
            oof_scores = np.fromfile(outer_dir / "oof_scores.f32", dtype="<f4")
            oof_inner = np.fromfile(outer_dir / "oof_inner_fold.i8", dtype="|i1")
            if (
                not np.array_equal(held_axis, held_axis_expected)
                or not np.array_equal(oof_axis, oof_axis_expected)
                or scores.shape != held_axis.shape
                or not np.array_equal(
                    held_labels_file,
                    np.asarray(labels_all[held_axis], dtype=np.int8),
                )
                or bitmap.shape != held_axis.shape
                or provenance.shape != held_axis.shape
                or not np.all(provenance == 4)
                or oof_scores.shape != oof_axis.shape
                or oof_inner.shape != oof_axis.shape
                or set(np.unique(oof_inner)) != set(range(4))
            ):
                raise ValueError("candidate timeline/OOF axes or provenance are invalid")
            expected_oof_scores = np.full(oof_axis.size, np.nan, dtype=np.float32)
            expected_oof_inner = np.full(oof_axis.size, -1, dtype=np.int8)
            expected_tokens = {}
            for inner_fold in range(4):
                partition = resolve_xgb_stage_partition(
                    manifest,
                    outer_fold=outer_fold,
                    stage="inner_oof",
                    inner_fold=inner_fold,
                )
                expected_inner_axis = _record_axis(
                    _record_rows_for_patients(records, set(partition["scored_patients"]))
                )
                stage_entry = nested_entries[(outer_fold, "inner_oof", inner_fold)]
                stage_axis = stage_scores = None
                try:
                    stage_axis, stage_scores, token = _read_verified_stage_scores(
                        nested / str(stage_entry["path"]),
                        stage_entry,
                        expected_inner_axis,
                    )
                    positions = np.searchsorted(oof_axis, stage_axis)
                    if np.any(positions >= oof_axis.size) or not np.array_equal(
                        oof_axis[positions], stage_axis
                    ):
                        raise ValueError("inner OOF stage axis is outside outer training axis")
                    expected_oof_scores[positions] = stage_scores
                    expected_oof_inner[positions] = inner_fold
                    expected_tokens[str(inner_fold)] = token
                finally:
                    _close_memmap(stage_axis)
                    _close_memmap(stage_scores)
            if (
                not np.array_equal(oof_scores, expected_oof_scores)
                or not np.array_equal(oof_inner, expected_oof_inner)
                or entry.get("inner_audit_tokens") != expected_tokens
            ):
                raise ValueError("candidate inner OOF scores, folds, or audit tokens drifted")
            final_entry = nested_entries[(outer_fold, "outer_final", None)]
            final_axis = final_scores = None
            try:
                final_axis, final_scores, final_token = _read_verified_stage_scores(
                    nested / str(final_entry["path"]), final_entry, held_axis_expected
                )
                if not np.array_equal(scores, final_scores):
                    raise ValueError("candidate held scores differ from outer-final stage")
            finally:
                _close_memmap(final_axis)
                _close_memmap(final_scores)
            if entry.get("outer_final_audit_token") != final_token:
                raise ValueError("candidate outer-final audit token drifted")
            oof_record_names = np.asarray(
                record_codes_all[oof_axis], dtype=np.uint16
            )
            oof_record_codes = {int(code) for code in np.unique(record_codes_all[oof_axis])}
            oof_durations = _stable_durations({
                str(int(row["record_code"])): float(
                    durations_actual[str(row["record_id"])]
                )
                for row in oof_records
            })
            oof_events = sorted([
                Interval(
                    str(record_code_by_id[event.record_id]),
                    event.start_seconds,
                    event.end_seconds,
                )
                for event in events_actual
                if record_code_by_id[event.record_id] in oof_record_codes
            ], key=_interval_sort_key)
            selector = (
                freeze_xgb_alarm_config_diagnostic
                if mode == "diagnostic"
                else freeze_xgb_alarm_config
            )
            frozen_config, selection_evidence = selector(
                labels=np.asarray(labels_all[oof_axis], dtype=np.int8),
                scores=oof_scores,
                record_ids=oof_record_names,
                starts_seconds=np.asarray(starts_all[oof_axis], dtype=np.float64),
                record_durations=oof_durations,
                true_events=oof_events,
                config=expected_config,
            )
            if (
                entry.get("alarm_config") != asdict(frozen_config)
                or entry.get("selection_evidence") != selection_evidence
            ):
                raise ValueError("candidate AlarmConfig was not frozen from exact inner OOF")
            threshold = float(frozen_config.seizure_threshold)
            expected_bitmap = candidate_bitmap_from_threshold(scores, threshold)
            if not np.array_equal(bitmap, expected_bitmap):
                raise ValueError("candidate bitmap differs from exact frozen threshold rule")
            if not np.array_equal(candidate_axis, held_axis[bitmap.astype(bool)]):
                raise ValueError("candidate source axis differs from bitmap")
            recomputed_metrics, recomputed_alarms = _outer_metric_bundle_with_patients(
                held_axis=held_axis,
                held_scores=scores,
                candidate_bitmap=bitmap,
                held_patients=held_patients,
                patients=patients,
                held_records=held_records,
                durations_actual=durations_actual,
                events_actual=events_actual,
                record_code_by_id=record_code_by_id,
                labels=labels_all,
                patient_codes=patient_codes_all,
                record_codes=record_codes_all,
                starts=starts_all,
                alarm_config=frozen_config,
                config=expected_config,
            )
            if (outer_dir / "outer_metrics.json").read_bytes() != _canonical_json_bytes(
                recomputed_metrics
            ):
                raise ValueError("candidate outer metrics differ from exact recomputation")
            if (outer_dir / "alarms.json").read_bytes() != _canonical_json_bytes(
                [asdict(alarm) for alarm in recomputed_alarms]
            ):
                raise ValueError("candidate alarms differ from exact causal recomputation")
            hours = sum(
                float(durations_actual[str(row["record_id"])]) for row in held_records
            ) / 3600.0
            candidates = int(bitmap.sum())
            exact_counts = {
                "patients": len(held_patients),
                "records": len(held_records),
                "hours": hours,
                "candidates": candidates,
                "candidates_per_hour": candidates / hours if hours else None,
                "candidate_positive_labels": int(
                    np.sum(held_labels_file[bitmap.astype(bool)] == 1)
                ),
                "candidate_negative_labels": int(
                    np.sum(held_labels_file[bitmap.astype(bool)] == 0)
                ),
            }
            if any(entry.get(name) != value for name, value in exact_counts.items()):
                raise ValueError("candidate outer count/distribution evidence drifted")
            outer_resource = _validate_candidate_resource_evidence(
                entry.get("resource"),
                context=f"candidate outer{outer_fold}",
                expected_limit_bytes=expected_config.max_sampled_peak_rss_delta_bytes,
                measurement=(
                    "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child"
                    if isolated_backend
                    else "psutil_sampled_process_rss_10ms_candidate_outer"
                ),
            )
            if (
                outer_resource.get("allocator_baseline_before_outer_bytes")
                != outer_resource["rss_start_bytes"]
                or outer_resource.get("allocator_baseline_after_gc_bytes")
                != outer_resource["rss_end_bytes"]
            ):
                raise ValueError("candidate outer allocator baseline evidence drifted")
            outer_resource_evidence.append(outer_resource)
            if entry.get("timeline_axis_sha256") != hashes["timeline_source_row_index.i64"]:
                raise ValueError("candidate timeline axis hash evidence mismatch")
            if entry.get("candidate_axis_sha256") != hashes["candidate_source_row_index.i64"]:
                raise ValueError("candidate axis hash evidence mismatch")
            if entry.get("timeline_rows") != held_axis.size or entry.get("oof_rows") != oof_axis.size:
                raise ValueError("candidate row count evidence mismatch")
            if verification_partition == "outer":
                _assert_candidate_sources_unchanged(
                    snapshot, store, nested, manifest_path, durations_path, events_path
                )
                return {
                    "passed": True,
                    "scope": payload["scope"],
                    "promotable": payload["promotable"],
                    "outer_fold": outer_fold,
                    "candidate_plan_manifest_sha256": hashlib.sha256(raw).hexdigest(),
                    "outer_artifacts_sha256": hashes,
                    "timeline_rows": int(held_axis.size),
                    "candidate_rows": int(bitmap.sum()),
                }
            expected_global_scores[held_axis] = scores
            expected_global_bitmap[held_axis] = bitmap
            expected_global_thresholds[held_axis] = threshold
            pooled_per_patient.extend(recomputed_metrics["per_patient"])
            if np.any(held_coverage[held_axis] != 0):
                raise ValueError("candidate held timelines overlap across outer folds")
            held_coverage[held_axis] = 1
            del (
                bitmap, candidate_axis, expected_bitmap, expected_oof_inner,
                expected_inner_axis, expected_oof_scores, held_axis,
                held_axis_expected, held_labels_file, oof_axis,
                oof_axis_expected,
                oof_inner, oof_record_names, oof_scores, provenance,
                positions, recomputed_alarms, recomputed_metrics, scores,
                final_axis, final_scores, stage_axis, stage_scores,
            )
            gc.collect()
    finally:
        _close_memmap(labels_all)
        _close_memmap(patient_codes_all)
        _close_memmap(record_codes_all)
        _close_memmap(starts_all)
    if not np.all(held_coverage == 1):
        raise ValueError("candidate held timelines do not cover every source row exactly once")
    if isolated_backend:
        isolated_children = list(outer_resource_evidence)
        if require_verification_resource:
            stored = payload.get("verification_evidence")
            if (
                not isinstance(stored, dict)
                or stored.get("phase") != "initial"
                or not isinstance(stored.get("outer"), list)
                or len(stored["outer"]) != 5
                or [item.get("outer_fold") for item in stored["outer"]]
                != list(range(5))
                or not isinstance(stored.get("pooled"), dict)
            ):
                raise ValueError("partitioned candidate verification evidence is invalid")
            for index, item in enumerate(stored["outer"]):
                if (
                    item.get("verifier_kind") != "outer"
                    or item.get("phase") != "initial"
                    or item.get("candidate_child_pythonhashseed")
                    != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                    or item.get("candidate_plan_manifest_sha256")
                    != payload.get("initial_verified_manifest_sha256")
                ):
                    raise ValueError("stored outer verifier evidence drifted")
                isolated_children.append(_validate_candidate_resource_evidence(
                    item.get("resource"),
                    context=f"stored outer{index} verifier",
                    expected_limit_bytes=expected_config.max_sampled_peak_rss_delta_bytes,
                    measurement=(
                        "psutil_sampled_process_rss_10ms_candidate_outer_verification_isolated_child"
                    ),
                ))
            pooled_stored = stored["pooled"]
            if (
                pooled_stored.get("verifier_kind") != "pooled"
                or pooled_stored.get("phase") != "initial"
                or pooled_stored.get("candidate_child_pythonhashseed")
                != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
                or pooled_stored.get("candidate_plan_manifest_sha256")
                != payload.get("initial_verified_manifest_sha256")
                or pooled_stored.get("outer_evidence_token")
                != stored.get("outer_evidence_token")
            ):
                raise ValueError("stored pooled verifier evidence drifted")
            isolated_children.append(_validate_candidate_resource_evidence(
                pooled_stored.get("resource"),
                context="stored pooled verifier",
                expected_limit_bytes=expected_config.max_sampled_peak_rss_delta_bytes,
                measurement=(
                    "psutil_sampled_process_rss_10ms_candidate_pooled_verification_isolated_child"
                ),
            ))
            expected_memory = {
                "parent_process_measurement": (
                    "psutil_sampled_parent_process_rss_10ms_children_excluded"
                ),
                "outer_child_process_measurement": (
                    "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child"
                ),
                "verifier_child_process_measurement": (
                    "partitioned_outer_and_pooled_psutil_sampled_process_rss_10ms"
                ),
                "children_concurrent": 1,
                "max_child_sampled_peak_rss_bytes": max(
                    int(item["sampled_peak_rss_bytes"])
                    for item in isolated_children
                ),
                "max_child_sampled_peak_rss_delta_bytes": max(
                    int(item["sampled_peak_rss_delta_bytes"])
                    for item in isolated_children
                ),
                "child_rss_limit_bytes": expected_config.max_sampled_peak_rss_delta_bytes,
            }
        else:
            expected_memory = {
                "parent_process_measurement": (
                    "psutil_sampled_parent_process_rss_10ms_children_excluded"
                ),
                "child_process_measurement": (
                    "psutil_sampled_process_rss_10ms_candidate_outer_isolated_child"
                ),
                "outer_children_concurrent": 1,
                "max_child_sampled_peak_rss_bytes": max(
                    int(item["sampled_peak_rss_bytes"])
                    for item in isolated_children
                ),
                "max_child_sampled_peak_rss_delta_bytes": max(
                    int(item["sampled_peak_rss_delta_bytes"])
                    for item in isolated_children
                ),
                "child_rss_limit_bytes": expected_config.max_sampled_peak_rss_delta_bytes,
            }
        if payload.get("memory_accounting") != expected_memory:
            raise ValueError("candidate isolated process memory accounting drifted")
    elif payload.get("memory_accounting") is not None:
        raise ValueError("in-process candidate must not claim isolated memory accounting")
    global_scores = np.fromfile(root / "held_scores.f32", dtype="<f4")
    global_bitmap = np.fromfile(root / "held_candidate_bitmap.u8", dtype="|u1")
    global_thresholds = np.fromfile(root / "held_thresholds.f32", dtype="<f4")
    if (
        global_scores.shape != (rows,)
        or global_bitmap.shape != (rows,)
        or global_thresholds.shape != (rows,)
        or not np.isfinite(global_scores).all()
        or not np.isfinite(global_thresholds).all()
        or not np.array_equal(
            global_bitmap,
            np.asarray(global_scores >= global_thresholds, dtype=np.uint8),
        )
        or not np.array_equal(global_scores, expected_global_scores)
        or not np.array_equal(global_bitmap, expected_global_bitmap)
        or not np.array_equal(global_thresholds, expected_global_thresholds)
    ):
        raise ValueError("candidate pooled timeline is incomplete or inconsistent")
    labels_for_pooled = np.memmap(
        store / "labels.i8", dtype=np.int8, mode="r", shape=(rows,)
    )
    try:
        from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

        pooled_window = window_metrics(labels_for_pooled, global_bitmap).to_dict()
        pooled_probability = {
            "windows": rows,
            "positive_windows": int(np.sum(labels_for_pooled == 1)),
            "negative_windows": int(np.sum(labels_for_pooled == 0)),
            "roc_auc": float(roc_auc_score(labels_for_pooled, global_scores)),
            "average_precision": float(
                average_precision_score(labels_for_pooled, global_scores)
            ),
            "brier_score": float(brier_score_loss(labels_for_pooled, global_scores)),
            "threshold": "outer_specific_frozen_inner_oof",
            "threshold_metrics": pooled_window,
        }
    finally:
        _close_memmap(labels_for_pooled)
    code_durations = _stable_durations({
        f"r{record_code_by_id[record_id]}": value
        for record_id, value in durations_actual.items()
    })
    code_events = _code_intervals(events_actual, record_code_by_id)
    all_alarms = sorted([
        Interval(**alarm)
        for entry in outer_entries
        for alarm in json.loads(
            (root / str(entry["path"]) / "alarms.json").read_text(
                encoding="utf-8"
            )
        )
        ], key=_interval_sort_key)
    expected_pooled = _finite_metric_payload(
        {
            "schema_id": "convnext1d_confirmation_comparison_v1",
            "model": "xgboost_80d_train_only_nested_oof",
            "probability": pooled_probability,
            "candidate_window": pooled_window,
            "event": event_metrics(
                code_events,
                all_alarms,
                code_durations,
                expected_config.early_detection_tolerance_seconds,
            ).to_dict(),
            "duration_strata": duration_stratified_event_metrics(
                code_events,
                all_alarms,
                code_durations,
                early_detection_tolerance_seconds=(
                    expected_config.early_detection_tolerance_seconds
                ),
            ),
            "per_patient": pooled_per_patient,
        }
    )
    if (root / "pooled_xgb_baseline.json").read_bytes() != _canonical_json_bytes(
        expected_pooled
    ):
        raise ValueError("candidate pooled XGB baseline differs from exact recomputation")
    expected_candidate_count = int(expected_global_bitmap.sum())
    expected_summary = _candidate_summary(
        expected_candidate_count,
        durations_actual,
    )
    if payload.get("candidate_summary") != expected_summary:
        raise ValueError("candidate summary count/hour/storage evidence drifted")
    artifact_hashes = payload.get("artifacts_sha256")
    expected_hashes = {}
    for entry in outer_entries:
        for name, digest in entry["artifacts_sha256"].items():
            expected_hashes[f"{entry['path']}/{name}"] = digest
    for name in (
        "held_scores.f32", "held_candidate_bitmap.u8", "held_thresholds.f32",
        "pooled_xgb_baseline.json",
    ):
        expected_hashes[name] = _sha256(root / name)
    if artifact_hashes != expected_hashes:
        raise ValueError("candidate all-artifact fingerprint mapping is incomplete")
    resource_measurement = (
        "psutil_sampled_parent_process_rss_10ms_children_excluded"
        if isolated_backend
        else (
            "psutil_sampled_process_rss_10ms_candidate_build_and_full_verification"
            if require_verification_resource
            else "psutil_sampled_process_rss_10ms_candidate_build"
        )
    )
    top_resource = _validate_candidate_resource_evidence(
        payload.get("resource"),
        context="candidate plan",
        expected_limit_bytes=expected_config.max_sampled_peak_rss_delta_bytes,
        measurement=resource_measurement,
    )
    if not isolated_backend and int(top_resource["sampled_peak_rss_bytes"]) < max(
        int(item["sampled_peak_rss_bytes"])
        for item in outer_resource_evidence
    ):
        raise ValueError("candidate top resource omits an observed outer absolute peak")
    if require_verification_resource and not isolated_backend:
        _validate_candidate_resource_evidence(
            payload.get("verification_resource"),
            context="candidate full verification",
            expected_limit_bytes=expected_config.max_sampled_peak_rss_delta_bytes,
            measurement=(
                "psutil_sampled_process_rss_10ms_candidate_full_verification_isolated_child"
                if isolated_backend
                else "psutil_sampled_process_rss_10ms_candidate_full_verification"
            ),
        )
    elif not require_verification_resource and (
        "verification_resource" in payload or "verification_evidence" in payload
    ):
        raise ValueError("initial candidate verifier forbids pre-existing verifier evidence")
    _assert_candidate_sources_unchanged(
        snapshot, store, nested, manifest_path, durations_path, events_path
    )
    return {
        "passed": True,
        "scope": payload["scope"],
        "promotable": payload["promotable"],
        "outer_folds": 5,
        "candidate_plan_manifest_sha256": hashlib.sha256(raw).hexdigest(),
    }


def verify_xgb_candidate_plan_diagnostic_artifact(
    candidate_dir: str | Path,
    columnar_store: str | Path,
    nested_stages: str | Path,
    fold_manifest: str | Path,
    train_durations: str | Path,
    train_events: str | Path,
) -> dict[str, object]:
    """Verify the frozen diagnostic bundle without granting promotable status."""

    return verify_xgb_candidate_plan_artifact(
        candidate_dir,
        columnar_store,
        nested_stages,
        fold_manifest,
        train_durations,
        train_events,
        require_formal=True,
        expected_nested_manifest_sha256=FROZEN_NESTED_STAGE_MANIFEST_SHA256,
        expected_durations_sha256=FROZEN_TRAIN_DURATIONS_SHA256,
        expected_events_sha256=FROZEN_TRAIN_EVENTS_SHA256,
        nested_verifier=None,
        require_verification_resource=True,
        expected_config=FROZEN_CANDIDATE_PLAN_CONFIG_V1,
        verification_mode="diagnostic",
    )


def run_candidate_verifier_child(
    contract_path: str | Path,
    contract_token: str,
    candidate_dir: str | Path,
    *,
    require_verification_resource: bool,
) -> dict[str, object]:
    raise ValueError(
        "legacy full candidate verifier child is disabled; use outer/pooled partitions"
    )


def _write_candidate_outer_verification_evidence(
    contract_path: Path,
    contract_token: str,
    phase: str,
    evidence: Sequence[Mapping[str, object]],
) -> tuple[Path, str]:
    if phase not in {"initial", "final"} or len(evidence) != 5:
        raise ValueError("candidate pooled evidence requires one exact five-fold phase")
    payload = {
        "format_version": 1,
        "scope": "candidate_outer_verification_evidence_v1",
        "contract_token": contract_token,
        "candidate_child_pythonhashseed": (
            FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
        ),
        "phase": phase,
        "outer_evidence": list(evidence),
    }
    raw = _canonical_json_bytes(payload)
    path = contract_path.parent / f"{contract_path.name}.{phase}.outer-evidence.json"
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _load_candidate_outer_verification_evidence(
    path: str | Path,
    token: str,
    contract_token: str,
    phase: str,
) -> list[dict[str, object]]:
    raw = Path(path).read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    evidence = payload.get("outer_evidence")
    if (
        _canonical_json_bytes(payload) != raw
        or hashlib.sha256(raw).hexdigest() != token
        or payload.get("format_version") != 1
        or payload.get("scope") != "candidate_outer_verification_evidence_v1"
        or payload.get("contract_token") != contract_token
        or payload.get("candidate_child_pythonhashseed")
        != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
        or payload.get("phase") != phase
        or not isinstance(evidence, list)
        or len(evidence) != 5
        or [item.get("outer_fold") for item in evidence] != list(range(5))
    ):
        raise ValueError("candidate outer verification evidence is invalid or drifted")
    return evidence


def run_candidate_partition_verifier_child(
    contract_path: str | Path,
    contract_token: str,
    candidate_dir: str | Path,
    *,
    verifier_kind: str,
    outer_fold: int | None = None,
    outer_evidence_path: str | Path | None = None,
    outer_evidence_token: str | None = None,
    require_verification_resource: bool,
) -> dict[str, object]:
    child_hash_seed = _require_candidate_child_hash_seed()
    root = Path(candidate_dir)
    phase = "final" if require_verification_resource else "initial"
    if verifier_kind == "outer":
        fold = _strict_fold_id(outer_fold, "candidate outer verifier fold")
        measurement = (
            "psutil_sampled_process_rss_10ms_candidate_outer_verification_isolated_child"
        )
        failed_path = root / f"verifier_{phase}_outer{fold}.FAILED.json"
    elif verifier_kind == "pooled":
        fold = None
        measurement = (
            "psutil_sampled_process_rss_10ms_candidate_pooled_verification_isolated_child"
        )
        failed_path = root / f"verifier_{phase}_pooled.FAILED.json"
    else:
        raise ValueError("legacy/full candidate verifier child is formally disabled")
    monitor = _PeakRSSMonitor()
    monitor.__enter__()
    try:
        contract = _load_candidate_child_contract(contract_path, contract_token)
        paths = contract["paths"]
        if root.resolve() != Path(str(paths["staging"])).resolve():
            raise ValueError("candidate verifier child target differs from contract staging")
        if verifier_kind == "outer":
            if fold not in range(5) or outer_evidence_path is not None:
                raise ValueError("outer verifier child requires one fold only")
            evidence = None
        else:
            if (
                outer_fold is not None
                or outer_evidence_path is None
                or outer_evidence_token is None
            ):
                raise ValueError("pooled verifier child requires bound outer evidence")
            evidence = _load_candidate_outer_verification_evidence(
                outer_evidence_path, outer_evidence_token, contract_token, phase
            )
        verification = verify_xgb_candidate_plan_artifact(
            root,
            paths["columnar_store"],
            paths["nested_stages"],
            paths["fold_manifest"],
            paths["train_durations"],
            paths["train_events"],
            require_formal=True,
            expected_nested_manifest_sha256=FROZEN_NESTED_STAGE_MANIFEST_SHA256,
            expected_durations_sha256=FROZEN_TRAIN_DURATIONS_SHA256,
            expected_events_sha256=FROZEN_TRAIN_EVENTS_SHA256,
            nested_verifier=None,
            require_verification_resource=require_verification_resource,
            expected_config=FROZEN_CANDIDATE_PLAN_CONFIG_V1,
            verification_mode="diagnostic",
            verified_source_snapshot=contract["source_snapshot"],
            verification_partition=verifier_kind,
            verification_outer_fold=fold,
            verified_outer_evidence=evidence,
        )
    except Exception as error:
        monitor.__exit__(type(error), error, error.__traceback__)
        resource = _candidate_resource_report(
            monitor.report(),
            measurement,
            FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes,
        )
        failed_path.write_bytes(_canonical_json_bytes({
            "passed": False,
            "scope": "non_promotable_constraint_diagnostic_verifier_child_v1",
            "phase": phase,
            "verifier_kind": verifier_kind,
            "outer_fold": fold,
            "contract_token": contract_token,
            "candidate_child_pythonhashseed": child_hash_seed,
            "error_type": type(error).__name__,
            "error": str(error),
            "resource": resource,
        }))
        raise
    monitor.__exit__(None, None, None)
    resource = _candidate_resource_report(
        monitor.report(),
        measurement,
        FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes,
    )
    if not resource["passed"]:
        error = ValueError("isolated candidate verifier child resource gate failed")
        failed_path.write_bytes(_canonical_json_bytes({
            "passed": False,
            "scope": "non_promotable_constraint_diagnostic_verifier_child_v1",
            "phase": phase,
            "verifier_kind": verifier_kind,
            "outer_fold": fold,
            "contract_token": contract_token,
            "candidate_child_pythonhashseed": child_hash_seed,
            "error_type": type(error).__name__,
            "error": str(error),
            "resource": resource,
        }))
        raise error
    return {
        **verification,
        "candidate_dir": str(root.resolve()),
        "contract_token": contract_token,
        "candidate_child_pythonhashseed": child_hash_seed,
        "phase": phase,
        "verifier_kind": verifier_kind,
        "outer_evidence_token": outer_evidence_token,
        "resource": resource,
    }


def _run_candidate_verifier_subprocess(
    contract_path: str | Path,
    contract_token: str,
    candidate_dir: str | Path,
    *,
    verifier_kind: str,
    outer_fold: int | None = None,
    outer_evidence_path: str | Path | None = None,
    outer_evidence_token: str | None = None,
    require_verification_resource: bool,
) -> dict[str, object]:
    if verifier_kind not in {"outer", "pooled"}:
        raise ValueError("legacy/full verifier subprocess is formally disabled")
    phase = "final" if require_verification_resource else "initial"

    def failure(
        error: Exception,
        resource_status: str,
        result: Mapping[str, object] | None = None,
    ) -> Exception:
        resource = result.get("resource") if isinstance(result, Mapping) else None
        error.candidate_verifier_attempt = {
            "phase": phase,
            "verifier_kind": verifier_kind,
            "outer_fold": outer_fold,
            "expected_candidate_child_pythonhashseed": (
                FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
            ),
            "observed_candidate_child_pythonhashseed": None,
            "resource_status": resource_status,
            "resource": dict(resource) if isinstance(resource, Mapping) else None,
        }
        return error

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode", "xgb-candidate-verifier-child",
        "--candidate-contract", str(Path(contract_path).resolve()),
        "--contract-token", contract_token,
        "--candidate-dir", str(Path(candidate_dir).resolve()),
        "--candidate-require-verification-resource",
        ("1" if require_verification_resource else "0"),
        "--candidate-verifier-kind", verifier_kind,
    ]
    if verifier_kind == "outer":
        command.extend(("--outer-fold", str(outer_fold)))
    else:
        command.extend((
            "--candidate-outer-evidence", str(Path(outer_evidence_path).resolve()),
            "--candidate-outer-evidence-token", str(outer_evidence_token),
        ))
    child = None
    try:
        child = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="strict",
            shell=False,
            env=_candidate_child_environment(),
            start_new_session=(os.name != "nt"),
            creationflags=(
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            ),
        )
        stdout, stderr = child.communicate(
            timeout=FORMAL_CANDIDATE_CHILD_TIMEOUT_SECONDS
        )
    except subprocess.TimeoutExpired as error:
        if child is not None:
            _terminate_process_tree(child)
        raise failure(
            RuntimeError("isolated candidate verifier child timed out"),
            "unavailable_due_timeout",
        ) from error
    if child.returncode != 0:
        raise failure(
            RuntimeError(
                f"isolated candidate verifier child exit {child.returncode}: "
                f"{stderr.strip()[-2000:]}"
            ),
            "unavailable_due_nonzero_exit",
        )
    if stderr != "":
        raise failure(
            ValueError("isolated candidate verifier child emitted stderr"),
            "unavailable_due_protocol_rejection",
        )
    try:
        result = json.loads(stdout)
    except (TypeError, json.JSONDecodeError) as error:
        raise failure(
            ValueError("isolated candidate verifier child protocol is not JSON"),
            "unavailable_due_protocol_rejection",
        ) from error
    if not isinstance(result, Mapping):
        raise failure(
            ValueError("isolated candidate verifier child protocol is not a JSON object"),
            "unavailable_due_protocol_rejection",
        )
    if stdout != json.dumps(result, indent=2, sort_keys=True) + "\n":
        raise failure(
            ValueError("isolated candidate verifier child protocol is not canonical"),
            "returned_unverified",
            result if isinstance(result, Mapping) else None,
        )
    if (
        result.get("passed") is not True
        or result.get("scope") != "non_promotable_constraint_diagnostic_v1"
        or result.get("promotable") is not False
        or result.get("candidate_dir") != str(Path(candidate_dir).resolve())
        or result.get("contract_token") != contract_token
        or result.get("candidate_child_pythonhashseed")
        != FORMAL_CANDIDATE_CHILD_PYTHONHASHSEED
        or result.get("verifier_kind") != verifier_kind
        or result.get("phase")
        != ("final" if require_verification_resource else "initial")
        or (
            verifier_kind == "outer"
            and result.get("outer_fold") != outer_fold
        )
        or (
            verifier_kind == "pooled"
            and (
                result.get("outer_folds") != 5
                or result.get("outer_evidence_token") != outer_evidence_token
            )
        )
    ):
        raise failure(
            ValueError("isolated candidate verifier child evidence mismatch"),
            "returned_unverified",
            result,
        )
    try:
        _validate_candidate_resource_evidence(
            result.get("resource"),
            expected_limit_bytes=(
                FROZEN_CANDIDATE_PLAN_CONFIG_V1.max_sampled_peak_rss_delta_bytes
            ),
            measurement=(
                "psutil_sampled_process_rss_10ms_candidate_outer_verification_isolated_child"
                if verifier_kind == "outer"
                else "psutil_sampled_process_rss_10ms_candidate_pooled_verification_isolated_child"
            ),
            context="isolated candidate verifier child",
        )
    except Exception as error:
        raise failure(error, "returned_unverified", result)
    return result


@dataclass(frozen=True)
class CausalResampleConfig:
    target_rate_hz: float = 50.0
    cutoff_hz: float = 22.0
    fir_taps: int = 129

    def __post_init__(self) -> None:
        if not np.isfinite([self.target_rate_hz, self.cutoff_hz]).all():
            raise ValueError("resampling rates must be finite")
        if self.target_rate_hz <= 0 or not 0 < self.cutoff_hz < self.target_rate_hz / 2:
            raise ValueError("invalid target rate or anti-alias cutoff")
        if isinstance(self.fir_taps, bool) or not isinstance(self.fir_taps, int) or self.fir_taps < 3 or self.fir_taps % 2 == 0:
            raise ValueError("fir_taps must be an odd integer at least 3")


def causal_resample_ceribell8(
    source_signal: np.ndarray,
    source_rate_hz: float,
    *,
    lead_mask: np.ndarray | None = None,
    config: CausalResampleConfig = CausalResampleConfig(),
) -> tuple[np.ndarray, dict[str, object]]:
    """Causally low-pass and select the latest source sample at each output time.

    No FIR group-delay compensation is applied.  Output ``k`` has timestamp
    ``k / target_rate`` and reads source only through
    ``floor(k * source_rate / target_rate)``.
    """

    signal = np.asarray(source_signal)
    if signal.ndim != 2 or signal.shape[1] != 8 or signal.shape[0] < 1:
        raise ValueError("source_signal must have shape (samples, 8)")
    source_rate_hz = float(source_rate_hz)
    if not np.isfinite(source_rate_hz) or source_rate_hz <= 2 * config.cutoff_hz:
        raise ValueError("source rate must be finite and above the anti-alias Nyquist limit")
    if lead_mask is None:
        mask = np.ones(8, dtype=np.int8)
    else:
        mask = np.asarray(lead_mask)
        if mask.shape != (8,) or not np.isfinite(mask).all() or not np.isin(mask, [0, 1]).all():
            raise ValueError("lead_mask must be a finite binary vector of length 8")
        mask = mask.astype(np.int8, copy=False)
    if not mask.any():
        raise ValueError("at least one Ceribell lead must be available")
    active_columns = np.flatnonzero(mask)
    for column in active_columns:
        if not np.isfinite(signal[:, int(column)]).all():
            raise ValueError("active EEG samples must be finite")
    if signal.dtype == np.dtype("float64") and bool(mask.all()):
        safe = signal
    else:
        safe = np.array(signal, dtype=np.float64, copy=True, order="C")
        safe[:, mask == 0] = 0.0
    taps = firwin(
        config.fir_taps,
        config.cutoff_hz,
        fs=source_rate_hz,
        pass_zero="lowpass",
        scale=True,
    )
    # lfilter begins with zero state on every call, enforcing record reset.
    filtered = lfilter(taps, [1.0], safe, axis=0)
    output_count = int(math.floor(signal.shape[0] * config.target_rate_hz / source_rate_hz))
    timestamps = np.arange(output_count, dtype=np.float64) / config.target_rate_hz
    source_indices = np.floor(timestamps * source_rate_hz).astype(np.int64)
    source_indices = np.minimum(source_indices, signal.shape[0] - 1)
    late = source_indices.astype(np.float64) / source_rate_hz > timestamps
    source_indices[late] -= 1
    if np.any(source_indices < 0) or np.any(
        source_indices.astype(np.float64) / source_rate_hz > timestamps
    ):
        raise RuntimeError("causal output/source timestamp contract failed")
    output = np.ascontiguousarray(filtered[source_indices].T, dtype=np.float32)
    output[mask == 0] = 0.0
    metadata = {
        "source_rate_hz": source_rate_hz,
        "target_rate_hz": config.target_rate_hz,
        "source_samples": int(signal.shape[0]),
        "output_samples": int(output_count),
        "source_indices": source_indices.tolist(),
        "timestamps_seconds": timestamps.tolist(),
        "lead_mask": mask.tolist(),
        "fir_taps": config.fir_taps,
        "cutoff_hz": config.cutoff_hz,
        "nominal_group_delay_source_samples": (config.fir_taps - 1) / 2,
        "filter_warmup_output_samples": int(
            math.ceil(
                ((config.fir_taps - 1) / source_rate_hz)
                * config.target_rate_hz
            )
        ),
        "valid_from_output_sample": int(
            math.ceil(
                ((config.fir_taps - 1) / source_rate_hz)
                * config.target_rate_hz
            )
        ),
        "group_delay_compensated": False,
        "record_filter_state_reset": True,
        "time_contract": "output_k_at_k_over_target_uses_source_through_floor(k_source_over_target)",
    }
    return output, metadata


def _normalize_electrode_label(label: str) -> str:
    value = str(label).strip().upper().replace("EEG ", "")
    for suffix in ("-REF", "-LE", "-AVG"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    value = value.strip()
    return {"T7": "T3", "P7": "T5", "T8": "T4", "P8": "T6"}.get(value, value)


def _validate_prebound_train_audit_row(
    path: str | Path,
    audit_row: Mapping[str, object],
    edf_root: str | Path,
) -> dict[str, object]:
    """Validate one row from an already authenticated train-audit snapshot."""

    row = dict(audit_row)
    relative = PurePosixPath(str(row.get("edf_relative_path", "")))
    if (
        row.get("split") != "train"
        or relative.is_absolute()
        or not relative.parts
        or relative.parts[0].lower() != "train"
        or ".." in relative.parts
    ):
        raise ValueError("prebound train audit row/path is invalid")
    expected_path = Path(edf_root).joinpath(*relative.parts)
    if _normalized_absolute_path_text(path) != _normalized_absolute_path_text(expected_path):
        raise ValueError("prebound EDF path disagrees with authenticated train root")
    return row


def _scale_to_uv(unit: str) -> float:
    normalized = str(unit).strip().lower().replace("µ", "u").replace("μ", "u")
    if normalized in ("uv", "microvolt", "microvolts"):
        return 1.0
    if normalized in ("mv", "millivolt", "millivolts"):
        return 1_000.0
    if normalized in ("v", "volt", "volts"):
        return 1_000_000.0
    raise ValueError(f"unsupported EDF physical unit: {unit!r}")


def _read_ceribell8_source_matrix(
    reader: object,
    *,
    allow_missing_leads: bool,
    max_source_samples: int,
) -> tuple[np.ndarray, list[float], np.ndarray, int]:
    """Read one bipolar lead at a time into one bounded destination matrix."""

    labels = [
        _normalize_electrode_label(value)
        for value in reader.getSignalLabels()
    ]
    if len(labels) != len(set(labels)):
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        raise ValueError(f"EDF has ambiguous duplicate electrode labels: {duplicates}")
    index_by_electrode = {label: index for index, label in enumerate(labels)}
    source_rates: list[float] = []
    lead_mask = np.ones(8, dtype=np.int8)
    sample_count: int | None = None
    source: np.ndarray | None = None
    sample_counts = reader.getNSamples()
    cached_index: int | None = None
    cached_signal: np.ndarray | None = None
    for lead_index, (left, right) in enumerate(CERIBELL8_ELECTRODE_PAIRS):
        if left not in index_by_electrode or right not in index_by_electrode:
            if not allow_missing_leads:
                missing = sorted({
                    name
                    for name in (left, right)
                    if name not in index_by_electrode
                })
                raise ValueError(f"EDF is missing Ceribell electrodes: {missing}")
            lead_mask[lead_index] = 0
            cached_index = None
            cached_signal = None
            continue
        left_index = index_by_electrode[left]
        right_index = index_by_electrode[right]
        left_rate = float(reader.getSampleFrequency(left_index))
        right_rate = float(reader.getSampleFrequency(right_index))
        left_count = int(sample_counts[left_index])
        right_count = int(sample_counts[right_index])
        if left_rate != right_rate or left_count != right_count:
            raise ValueError(
                "paired EDF electrodes have inconsistent rate or sample count"
            )
        if left_count > max_source_samples:
            raise ValueError("EDF record exceeds max_source_samples resource gate")
        if sample_count is None:
            sample_count = left_count
            source = np.zeros((sample_count, 8), dtype=np.float64)
        elif sample_count != left_count:
            raise ValueError("active EDF leads have inconsistent sample counts")
        source_rates.append(left_rate)
        if cached_index == left_index and cached_signal is not None:
            left_signal = cached_signal
        else:
            left_signal = (
                np.asarray(reader.readSignal(left_index), dtype=np.float64)
                * _scale_to_uv(reader.getPhysicalDimension(left_index))
            )
        right_signal = (
            np.asarray(reader.readSignal(right_index), dtype=np.float64)
            * _scale_to_uv(reader.getPhysicalDimension(right_index))
        )
        if left_signal.shape != (left_count,) or right_signal.shape != (right_count,):
            raise ValueError("EDF reader returned an invalid signal shape")
        np.subtract(left_signal, right_signal, out=left_signal)
        assert source is not None
        source[:, lead_index] = left_signal
        cached_index = right_index
        cached_signal = right_signal
    if (
        not source_rates
        or len(set(source_rates)) != 1
        or sample_count is None
        or source is None
    ):
        raise ValueError("EDF has no consistent active Ceribell leads")
    return source, source_rates, lead_mask, sample_count


def read_ceribell8_edf_50hz(
    edf_path: str | Path,
    *,
    train_audit: str | Path,
    expected_audit_sha256: str = FROZEN_SOURCE_SHA256["train_audit"],
    allow_non_frozen_audit: bool = False,
    allow_missing_leads: bool = False,
    config: CausalResampleConfig = CausalResampleConfig(),
    max_source_samples: int = 2_000_000,
    _authenticated_audit_row: Mapping[str, object] | None = None,
    _authenticated_edf_root: str | Path | None = None,
    _single_pass_integrity: bool = False,
) -> tuple[np.ndarray, dict[str, object]]:
    """Read one EDF record and return independently reset causal 50 Hz leads."""

    try:
        import pyedflib
    except ImportError as error:
        raise RuntimeError("pyedflib is required for EDF conversion") from error
    path = Path(edf_path)
    audit_sha = str(expected_audit_sha256).lower()
    if not isinstance(_single_pass_integrity, bool):
        raise ValueError("single-pass EDF integrity mode must be boolean")
    if _authenticated_audit_row is None:
        if _authenticated_edf_root is not None or _single_pass_integrity:
            raise ValueError("fast EDF reader requires a prebound audit row and root")
        audit_record = bind_train_edf_path(
            path,
            train_audit,
            audit_sha,
            allow_non_frozen_audit=allow_non_frozen_audit,
        )
    else:
        if _authenticated_edf_root is None or allow_non_frozen_audit:
            raise ValueError("prebound EDF reader contract is invalid")
        audit_record = _validate_prebound_train_audit_row(
            path, _authenticated_audit_row, _authenticated_edf_root
        )
    if isinstance(max_source_samples, bool) or not isinstance(max_source_samples, int) or max_source_samples <= 0:
        raise ValueError("max_source_samples must be a positive integer")
    before_stat = path.stat()
    before_identity = (
        before_stat.st_size,
        before_stat.st_mtime_ns,
        before_stat.st_ctime_ns,
        getattr(before_stat, "st_ino", 0),
    )
    edf_sha256 = _sha256(path)
    reader = pyedflib.EdfReader(str(path))
    try:
        source, source_rates, lead_mask, sample_count = (
            _read_ceribell8_source_matrix(
                reader,
                allow_missing_leads=allow_missing_leads,
                max_source_samples=max_source_samples,
            )
        )
        duration_seconds = float(reader.getFileDuration())
        if (
            not np.isfinite(duration_seconds)
            or duration_seconds <= 0
            or abs(sample_count / source_rates[0] - duration_seconds)
            > max(1.0 / source_rates[0], 1e-6)
        ):
            raise ValueError("EDF sample count/rate is inconsistent with file duration")
    finally:
        reader.close()
    after_stat = path.stat()
    after_identity = (
        after_stat.st_size,
        after_stat.st_mtime_ns,
        after_stat.st_ctime_ns,
        getattr(after_stat, "st_ino", 0),
    )
    if after_identity != before_identity or (
        not _single_pass_integrity and _sha256(path) != edf_sha256
    ):
        raise ValueError("EDF changed while it was being read")
    output, metadata = causal_resample_ceribell8(
        source, source_rates[0], lead_mask=lead_mask, config=config
    )
    expected_rate = float(audit_record.get("source_sampling_rate_hz", 0.0))
    expected_duration = float(audit_record.get("duration_seconds", 0.0))
    if not np.isclose(source_rates[0], expected_rate, rtol=0.0, atol=1e-6):
        raise ValueError("EDF sampling rate disagrees with train audit")
    duration_tolerance = max(1.0 / source_rates[0], 1e-6)
    if abs(duration_seconds - expected_duration) > duration_tolerance:
        raise ValueError("EDF duration disagrees with train audit")
    metadata.update(
        {
            "edf_path": str(path.resolve()),
            "edf_bytes": before_stat.st_size,
            "edf_sha256": edf_sha256,
            "edf_duration_seconds": duration_seconds,
            "channel_order": list(CERIBELL8_CHANNELS),
            "patient_id": str(audit_record.get("patient_id", "")),
            "record_id": str(audit_record.get("record_id", "")),
            "train_audit_sha256": audit_sha,
            "source_binding": (
                "frozen_official_train"
                if audit_sha == FROZEN_SOURCE_SHA256["train_audit"]
                else "custom_non_promotable"
            ),
            "max_source_samples": max_source_samples,
        }
    )
    return output, metadata


_PACKED_EDF_TRANSIENT_NETWORK_WINERRORS = frozenset({53, 59, 64, 121, 1222, 1231})
_PACKED_EDF_RETRY_ATTEMPTS = 480
_PACKED_EDF_RETRY_DELAY_SECONDS = 30.0
_PACKED_EDF_UNC_EINVAL_RETRY_ATTEMPTS = 3
_PACKED_EDF_UNC_EINVAL_RETRY_DELAY_SECONDS = 1.0


def _packed_edf_retry_policy(
    error: OSError,
    path_text: str,
    *,
    attempts: int,
    delay_seconds: float,
) -> tuple[int, float] | None:
    """Return a bounded retry limit/delay for one recognized I/O failure."""

    winerror = getattr(error, "winerror", None)
    if winerror in _PACKED_EDF_TRANSIENT_NETWORK_WINERRORS:
        return attempts, delay_seconds
    # Windows SMB can surface a short read reset as bare errno.EINVAL rather
    # than an informative WinError.  Restrict this ambiguous case to UNC paths,
    # at most three quick attempts; local EINVAL and persistent source defects
    # still fail immediately/quickly instead of entering the four-hour policy.
    if (
        path_text.startswith(("\\\\", "//"))
        and getattr(error, "errno", None) == 22
        and winerror in (None, 87)
    ):
        return (
            min(attempts, _PACKED_EDF_UNC_EINVAL_RETRY_ATTEMPTS),
            min(delay_seconds, _PACKED_EDF_UNC_EINVAL_RETRY_DELAY_SECONDS),
        )
    return None


def _read_ceribell8_edf_50hz_with_transient_retry(
    edf_path: str | Path,
    *,
    _attempts: int = _PACKED_EDF_RETRY_ATTEMPTS,
    _delay_seconds: float = _PACKED_EDF_RETRY_DELAY_SECONDS,
    _sleep: Callable[[float], object] = time.sleep,
    **reader_kwargs: object,
) -> tuple[np.ndarray, dict[str, object]]:
    """Read one packed EDF with bounded retry for transient Windows network loss.

    Authentication, permission, content and provenance failures are deliberately
    not retried.  The caller receives no signal until one whole authenticated
    record has completed, so a failed attempt cannot append a partial record.
    """

    if (
        isinstance(_attempts, bool)
        or not isinstance(_attempts, int)
        or _attempts <= 0
        or isinstance(_delay_seconds, bool)
        or not isinstance(_delay_seconds, (int, float))
        or not math.isfinite(float(_delay_seconds))
        or float(_delay_seconds) < 0.0
        or not callable(_sleep)
    ):
        raise ValueError("packed EDF retry policy is invalid")
    path_text = str(Path(edf_path))
    for attempt in range(1, _attempts + 1):
        try:
            result = read_ceribell8_edf_50hz(
                edf_path,
                **reader_kwargs,
            )
            if attempt > 1:
                print(json.dumps({
                    "phase": "edf_transient_retry_recovered",
                    "record_path": path_text,
                    "attempt": attempt,
                    "max_attempts": _attempts,
                }, sort_keys=True), flush=True)
            return result
        except OSError as error:
            policy = _packed_edf_retry_policy(
                error, path_text,
                attempts=_attempts,
                delay_seconds=float(_delay_seconds),
            )
            if policy is None or attempt >= policy[0]:
                raise
            retry_delay = policy[1]
            print(json.dumps({
                "phase": "edf_transient_retry",
                "record_path": path_text,
                "attempt": attempt,
                "max_attempts": policy[0],
                "delay_seconds": retry_delay,
                "errno": getattr(error, "errno", None),
                "winerror": getattr(error, "winerror", None),
            }, sort_keys=True), flush=True)
            _sleep(retry_delay)


def _load_candidate_record_union(
    candidate_plan: Path,
    columnar_store: Path,
    *,
    expected_plan_sha256: str,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Authenticate five diagnostic bitmaps and return their record-code union."""

    manifest_path = candidate_plan / "candidate_plan_manifest_v1.json"
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_plan_sha256:
        raise ValueError("diagnostic candidate plan fingerprint mismatch")
    payload = json.loads(raw.decode("utf-8"))
    if _canonical_json_bytes(payload) != raw:
        raise ValueError("diagnostic candidate plan manifest must be canonical JSON")
    if (
        payload.get("format_id") != "tusz_xgb_candidate_plan_v1"
        or payload.get("scope") != "non_promotable_constraint_diagnostic_v1"
        or payload.get("promotable") is not False
        or len(payload.get("outer_folds", ())) != 5
    ):
        raise ValueError("packed input must be the published non-promotable diagnostic plan")
    schema_path = columnar_store / "schema.json"
    schema_raw = schema_path.read_bytes()
    schema = json.loads(schema_raw.decode("utf-8"))
    if not isinstance(schema, dict):
        raise ValueError("columnar schema must be an object")
    source_files = payload.get("source_snapshot", {}).get("files", {})
    if (
        schema.get("scope") != "complete_official_train"
        or schema.get("promotable") is not True
        or int(schema.get("rows", 0)) != FROZEN_TRAIN_ROWS
        or schema.get("source_sha256") != FROZEN_SOURCE_SHA256
        or not isinstance(source_files, dict)
    ):
        raise ValueError("packed signals require the complete official train columnar store")
    tracked_inputs: dict[Path, tuple[tuple[int, int, int, int], str]] = {}
    authenticated_bytes: dict[str, bytes] = {}
    for name in ("schema.json", "records.jsonl", "patients.json", "record_code.u16"):
        descriptor = source_files.get(name)
        path = columnar_store / name
        consumed_bytes = schema_raw if name == "schema.json" else path.read_bytes()
        digest = hashlib.sha256(consumed_bytes).hexdigest()
        if (
            not isinstance(descriptor, dict)
            or not path.is_file()
            or len(consumed_bytes) != int(descriptor.get("bytes", -1))
            or digest != descriptor.get("sha256")
        ):
            raise ValueError("packed columnar identity artifact fingerprint mismatch")
        authenticated_bytes[name] = consumed_bytes
        tracked_inputs[path] = (_file_state(path), digest)
    output_hashes = schema.get("output_sha256")
    if not isinstance(output_hashes, dict) or any(
        output_hashes.get(name) != source_files[name]["sha256"]
        for name in ("records.jsonl", "patients.json", "record_code.u16")
    ):
        raise ValueError("packed columnar schema disagrees with identity artifacts")
    records_path = columnar_store / "records.jsonl"
    records_raw = authenticated_bytes["records.jsonl"]
    records = []
    for expected_code, line in enumerate(records_raw.decode("utf-8").splitlines()):
            row = json.loads(line)
            if row.get("record_code") != expected_code or row.get("edf_relative_path", "").split("/")[0] != "train":
                raise ValueError("columnar record identity/train path is invalid")
            records.append(row)
    if len(records) != int(schema["records"]):
        raise ValueError("columnar record metadata count mismatch")
    rows = int(schema["rows"])
    record_axis = np.frombuffer(authenticated_bytes["record_code.u16"], dtype="<u2")
    if record_axis.shape != (rows,):
        raise ValueError("columnar record-code axis size mismatch")
    selected = np.zeros(len(records), dtype=np.uint8)
    plan_root = candidate_plan.resolve()
    tracked_outer: dict[Path, tuple[tuple[int, int, int, int], str]] = {}
    for expected_outer, entry in enumerate(payload["outer_folds"]):
            if entry.get("outer_fold") != expected_outer or entry.get("path") != f"outer{expected_outer}":
                raise ValueError("diagnostic outer grid/path is invalid")
            outer = (candidate_plan / entry["path"]).resolve()
            try:
                outer.relative_to(plan_root)
            except ValueError as error:
                raise ValueError("diagnostic outer path escapes candidate plan") from error
            hashes = entry.get("artifacts_sha256")
            if not isinstance(hashes, dict):
                raise ValueError("diagnostic outer artifact hashes are missing")
            axis_path = outer / "timeline_source_row_index.i64"
            bitmap_path = outer / "candidate_bitmap.u8"
            axis_raw = axis_path.read_bytes()
            bitmap_raw = bitmap_path.read_bytes()
            axis_digest = hashlib.sha256(axis_raw).hexdigest()
            bitmap_digest = hashlib.sha256(bitmap_raw).hexdigest()
            axis_state = _file_state(axis_path)
            bitmap_state = _file_state(bitmap_path)
            if axis_digest != hashes.get(axis_path.name) or bitmap_digest != hashes.get(bitmap_path.name):
                raise ValueError("diagnostic candidate axis/bitmap fingerprint mismatch")
            count = int(entry["timeline_rows"])
            if len(axis_raw) != count * 8 or len(bitmap_raw) != count:
                raise ValueError("diagnostic candidate axis/bitmap size mismatch")
            axis = np.frombuffer(axis_raw, dtype="<i8")
            bitmap = np.frombuffer(bitmap_raw, dtype="u1")
            candidates = 0
            for start in range(0, count, 65_536):
                stop = min(count, start + 65_536)
                source_rows = axis[start:stop]
                flags = bitmap[start:stop]
                if not np.isin(flags, (0, 1)).all() or (
                    source_rows.size and (int(source_rows.min()) < 0 or int(source_rows.max()) >= rows)
                ):
                    raise ValueError("diagnostic candidate bitmap/source axis is invalid")
                positions = source_rows[flags == 1]
                if positions.size:
                    selected[np.unique(np.asarray(record_axis[positions], dtype=np.int64))] = 1
                candidates += int(np.count_nonzero(flags))
            if candidates != int(entry["candidates"]):
                raise ValueError("diagnostic candidate count disagrees with bitmap")
            tracked_outer[axis_path] = (axis_state, axis_digest)
            tracked_outer[bitmap_path] = (bitmap_state, bitmap_digest)
    for input_path, (state, digest) in tracked_inputs.items():
        if _file_state(input_path) != state or _sha256(input_path) != digest:
            raise RuntimeError("columnar identity artifact changed while deriving union")
    for input_path, (state, digest) in tracked_outer.items():
        if _file_state(input_path) != state or _sha256(input_path) != digest:
            raise RuntimeError("diagnostic candidate artifact changed while deriving union")
    union = [records[index] for index in np.flatnonzero(selected)]
    if not union:
        raise ValueError("diagnostic candidate-bearing record union is empty")
    return union, {
        "candidate_plan_manifest_sha256": expected_plan_sha256,
        "columnar_schema_sha256": tracked_inputs[columnar_store / "schema.json"][1],
        "columnar_records_sha256": tracked_inputs[columnar_store / "records.jsonl"][1],
        "columnar_patients_sha256": tracked_inputs[columnar_store / "patients.json"][1],
        "columnar_record_code_sha256": tracked_inputs[columnar_store / "record_code.u16"][1],
        "record_union_count": len(union),
    }


def _build_packed_signal_shards_official(
    candidate_plan: str | Path,
    columnar_store: str | Path,
    train_audit: str | Path,
    train_durations: str | Path,
    edf_root: str | Path,
    output_dir: str | Path,
    *,
    config: PackedSignalBuildConfig = PackedSignalBuildConfig(),
    max_records: int | None = None,
    _staging_dir: Path,
    _parent_resource_monitor: _PeakRSSMonitor,
) -> dict[str, object]:
    """Build a train-bound packed backend from the frozen diagnostic union."""

    candidate_root = Path(candidate_plan)
    columnar_root = Path(columnar_store)
    audit_path = Path(train_audit)
    duration_path = Path(train_durations)
    root = Path(edf_root)
    audit_raw = audit_path.read_bytes()
    if hashlib.sha256(audit_raw).hexdigest() != FROZEN_SOURCE_SHA256["train_audit"]:
        raise ValueError("packed signals require the frozen official train audit")
    duration_raw = duration_path.read_bytes()
    if hashlib.sha256(duration_raw).hexdigest() != FROZEN_TRAIN_DURATIONS_SHA256:
        raise ValueError("packed signals require the frozen official train durations")
    audit = json.loads(audit_raw.decode("utf-8"))
    if audit.get("split") != "train" or not isinstance(audit.get("records"), list):
        raise ValueError("packed signal audit must be train-only")
    if _normalized_absolute_path_text(str(audit.get("data_root", ""))) != _normalized_absolute_path_text(root):
        raise ValueError("packed EDF root disagrees with frozen train audit")
    durations = json.loads(duration_raw.decode("utf-8"))
    if not isinstance(durations, dict):
        raise ValueError("packed train durations must be an object")
    union, snapshot = _load_candidate_record_union(
        candidate_root, columnar_root,
        expected_plan_sha256=FROZEN_DIAGNOSTIC_CANDIDATE_PLAN_SHA256,
    )
    code_paths = {
        "preparer": Path(__file__).resolve(),
        "core": (Path(__file__).resolve().parent / "optimized_pipeline" / "convnext1d_confirmation.py"),
        "nested_loader": (Path(__file__).resolve().parent / "optimized_pipeline" / "convnext1d_nested_store.py"),
    }
    code_hashes = {name: _sha256(path) for name, path in code_paths.items()}
    audit_by_identity = {
        (str(row.get("patient_id")), str(row.get("record_id"))): row
        for row in audit["records"]
    }
    if len(audit_by_identity) != len(audit["records"]):
        raise ValueError("packed train audit record identities are not unique")
    official_records: list[dict[str, object]] = []
    for row in union:
        key = (str(row["patient_id"]), str(row["record_id"]))
        audit_row = audit_by_identity.get(key)
        duration_key = f"{key[0]}::{key[1]}"
        if audit_row is None or duration_key not in durations:
            raise ValueError("packed candidate record is missing from train provenance")
        if (
            audit_row.get("split") != "train"
            or audit_row.get("edf_relative_path") != row.get("edf_relative_path")
            or float(durations[duration_key]) != float(row["duration_seconds"])
            or float(audit_row["duration_seconds"]) != float(row["duration_seconds"])
        ):
            raise ValueError("packed candidate record provenance/duration mismatch")
        relative = PurePosixPath(str(row["edf_relative_path"]))
        if relative.is_absolute() or not relative.parts or relative.parts[0] != "train" or ".." in relative.parts:
            raise ValueError("packed candidate EDF relative path is unsafe or non-train")
        official_records.append({
            **row,
            "edf_path": str(root.joinpath(*relative.parts)),
        })
    if max_records is not None:
        if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records <= 0:
            raise ValueError("packed smoke max_records must be positive")
        official_records = official_records[:max_records]
    snapshot = _build_official_packed_source_snapshot(
        snapshot,
        edf_root=root,
        full_record_union_count=len(union),
        code_hashes=code_hashes,
        smoke_prefix_records=(len(official_records) if max_records is not None else None),
    )
    full_union_contract = tuple(
        (
            int(row["patient_code"]), int(row["record_code"]),
            str(row["patient_id"]), str(row["record_id"]),
            str(row["edf_relative_path"]), float(row["duration_seconds"]),
        )
        for row in union
    )

    def official_reader(row: Mapping[str, object]):
        return _read_ceribell8_edf_50hz_with_transient_retry(
            row["edf_path"], train_audit=audit_path,
            expected_audit_sha256=FROZEN_SOURCE_SHA256["train_audit"],
            allow_missing_leads=True,
        )

    def final_source_validator() -> None:
        if (
            _sha256(audit_path) != FROZEN_SOURCE_SHA256["train_audit"]
            or _sha256(duration_path) != FROZEN_TRAIN_DURATIONS_SHA256
            or any(_sha256(path) != code_hashes[name] for name, path in code_paths.items())
        ):
            raise RuntimeError("packed signal source/code changed during build")
        final_union, final_snapshot = _load_candidate_record_union(
            candidate_root, columnar_root,
            expected_plan_sha256=FROZEN_DIAGNOSTIC_CANDIDATE_PLAN_SHA256,
        )
        if (
            tuple(
                (
                    int(row["patient_code"]), int(row["record_code"]),
                    str(row["patient_id"]), str(row["record_id"]),
                    str(row["edf_relative_path"]), float(row["duration_seconds"]),
                )
                for row in final_union
            ) != full_union_contract
            or final_snapshot != {
                key: snapshot[key]
                for key in (
                    "candidate_plan_manifest_sha256", "columnar_schema_sha256",
                    "columnar_records_sha256", "columnar_patients_sha256",
                    "columnar_record_code_sha256", "record_union_count",
                )
            }
        ):
            raise RuntimeError("packed signal candidate/identity source changed during build")

    return _build_packed_signal_shards_from_records(
        official_records, output_dir, reader=official_reader,
        source_snapshot=snapshot, config=config,
        final_source_validator=final_source_validator,
        _artifact_scope=(
            "non_promotable_diagnostic_packed_signals_v1"
            if max_records is None
            else "non_promotable_diagnostic_packed_signals_prefix_smoke_v1"
        ),
        _staging_dir=_staging_dir,
        _official_scope_token=_OFFICIAL_PACKED_SCOPE_TOKEN,
        _parent_resource_monitor=_parent_resource_monitor,
    )


def build_packed_signal_shards(
    candidate_plan: str | Path,
    columnar_store: str | Path,
    train_audit: str | Path,
    train_durations: str | Path,
    edf_root: str | Path,
    output_dir: str | Path,
    *,
    config: PackedSignalBuildConfig = PackedSignalBuildConfig(),
    max_records: int | None = None,
) -> dict[str, object]:
    """Create the unique staging before any official source/disk preflight."""

    output = Path(output_dir)
    if output.exists():
        raise FileExistsError("packed signal output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f"{output.name}.partial-{uuid.uuid4().hex}"
    failed = Path(str(staging) + ".FAILED")
    staging.mkdir()
    parent_monitor = _PeakRSSMonitor()
    parent_monitor.__enter__()
    try:
        return _build_packed_signal_shards_official(
            candidate_plan, columnar_store, train_audit, train_durations,
            edf_root, output, config=config, max_records=max_records,
            _staging_dir=staging,
            _parent_resource_monitor=parent_monitor,
        )
    except Exception as error:
        if parent_monitor.is_running:
            parent_monitor.__exit__(type(error), error, error.__traceback__)
        parent_resource = dict(parent_monitor.report())
        parent_resource.update({
            "max_sampled_peak_rss_delta_bytes": config.max_sampled_peak_rss_delta_bytes,
            "passed": int(parent_resource["sampled_peak_rss_delta_bytes"])
            <= config.max_sampled_peak_rss_delta_bytes,
            "rss_measurement": "psutil_sampled_process_rss_10ms_official_parent_failure",
        })
        if staging.exists():
            failure = {
                "passed": False,
                "scope": (
                    "non_promotable_diagnostic_packed_signals_v1"
                    if max_records is None
                    else "non_promotable_diagnostic_packed_signals_prefix_smoke_v1"
                ),
                "error_type": type(error).__name__,
                "error": str(error),
                "resource": parent_resource,
                "failure_phase": "official_source_or_disk_preflight",
            }
            _write_fsync_bytes(staging / "FAILED.json", _canonical_json_bytes(failure))
            os.replace(staging, failed)
        elif failed.is_dir() and (failed / "FAILED.json").is_file():
            failure = json.loads((failed / "FAILED.json").read_text(encoding="utf-8"))
            child_resource = failure.get("resource")
            if isinstance(child_resource, dict):
                parent_resource["sampled_peak_rss_bytes"] = max(
                    int(parent_resource["sampled_peak_rss_bytes"]),
                    int(child_resource.get("sampled_peak_rss_bytes", 0)),
                )
                parent_resource["sampled_peak_rss_delta_bytes"] = max(
                    0,
                    int(parent_resource["sampled_peak_rss_bytes"])
                    - int(parent_resource["rss_start_bytes"]),
                )
                parent_resource["passed"] = (
                    int(parent_resource["sampled_peak_rss_delta_bytes"])
                    <= config.max_sampled_peak_rss_delta_bytes
                )
            failure["resource"] = parent_resource
            _write_fsync_bytes(failed / "FAILED.json", _canonical_json_bytes(failure))
        raise


def _verify_packed_record_bytes(
    shard_path: str | Path,
    *,
    byte_offset: int,
    signal: np.ndarray,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> str:
    """Recompute one record and authenticate its exact closed-shard bytes."""

    path = Path(shard_path)
    array = np.asarray(signal)
    if (
        array.dtype != np.dtype("float32")
        or array.ndim != 2
        or not array.flags.c_contiguous
        or not np.isfinite(array).all()
    ):
        raise ValueError("resume signal must be finite contiguous float32")
    if (
        isinstance(byte_offset, bool)
        or not isinstance(byte_offset, int)
        or byte_offset < 0
        or byte_offset % 4
        or isinstance(chunk_bytes, bool)
        or not isinstance(chunk_bytes, int)
        or chunk_bytes <= 0
    ):
        raise ValueError("resume signal byte range is invalid")
    state = _file_state(path)
    expected_size = int(array.nbytes)
    if byte_offset + expected_size > state[0]:
        raise ValueError("resume signal byte range exceeds closed shard")
    expected = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
    observed_hash = hashlib.sha256()
    remaining = expected_size
    with path.open("rb") as stream:
        stream.seek(byte_offset)
        while remaining:
            block = stream.read(min(remaining, chunk_bytes))
            if not block:
                raise ValueError("resume closed shard ended inside a record")
            observed_hash.update(block)
            remaining -= len(block)
    if _file_state(path) != state:
        raise RuntimeError("resume closed shard changed during record verification")
    if observed_hash.hexdigest() != expected:
        raise ValueError("resume closed shard signal bytes disagree with current causal reader")
    return expected


def _build_official_packed_source_snapshot(
    base_snapshot: Mapping[str, object],
    *,
    edf_root: str | Path,
    full_record_union_count: int,
    code_hashes: Mapping[str, str],
    smoke_prefix_records: int | None = None,
    resume_evidence: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build the exact complete/prefix official source contract used by the loader."""

    snapshot = dict(base_snapshot)
    if (
        isinstance(full_record_union_count, bool)
        or not isinstance(full_record_union_count, int)
        or full_record_union_count <= 0
        or int(snapshot.get("record_union_count", -1)) != full_record_union_count
    ):
        raise ValueError("packed source snapshot union count is invalid")
    if smoke_prefix_records is not None and (
        isinstance(smoke_prefix_records, bool)
        or not isinstance(smoke_prefix_records, int)
        or not 0 < smoke_prefix_records <= full_record_union_count
    ):
        raise ValueError("packed source snapshot smoke prefix is invalid")
    normalized_code_hashes = {str(name): str(digest).lower() for name, digest in code_hashes.items()}
    if set(normalized_code_hashes) != {"preparer", "core", "nested_loader"} or any(
        len(digest) != 64 or any(value not in "0123456789abcdef" for value in digest)
        for digest in normalized_code_hashes.values()
    ):
        raise ValueError("packed source snapshot code hashes are invalid")
    snapshot.update({
        "smoke_prefix_records": smoke_prefix_records,
        "full_record_union_count": full_record_union_count,
        "train_audit_sha256": FROZEN_SOURCE_SHA256["train_audit"],
        "train_durations_sha256": FROZEN_TRAIN_DURATIONS_SHA256,
        "edf_root": _normalized_absolute_path_text(edf_root),
        "source_split": "train",
        "code_sha256": normalized_code_hashes,
    })
    if resume_evidence is not None:
        snapshot["resume"] = dict(resume_evidence)
    return snapshot


def _map_packed_resume_boundaries(
    records: Sequence[Mapping[str, object]],
    shard_sizes: Sequence[int],
    config: PackedSignalBuildConfig,
) -> int:
    """Return the first record not covered by closed shards.

    The final existing shard is deliberately treated as an untrusted active
    shard.  Its bytes are never indexed or copied.  Every preceding shard must
    match the deterministic greedy packing boundary exactly, which prevents a
    truncated record or a forged shard length from being accepted.
    """
    if not records or not shard_sizes:
        raise ValueError("resume requires records and at least one existing shard")
    if any(isinstance(size, bool) or not isinstance(size, int) for size in shard_sizes):
        raise ValueError("resume shard sizes must be integers")
    if shard_sizes[-1] < 0 or shard_sizes[-1] > config.max_shard_bytes:
        raise ValueError("resume active shard size exceeds bounds")
    if any(
        size <= 0 or size > config.max_shard_bytes or size % 4
        for size in shard_sizes[:-1]
    ):
        raise ValueError("resume closed shard size exceeds bounds or is not float32 aligned")
    index = 0
    for shard_no, observed in enumerate(shard_sizes[:-1]):
        expected = 0
        start = index
        while index < len(records):
            duration = float(records[index].get("duration_seconds", float("nan")))
            samples = duration * config.sample_rate_hz
            if not np.isfinite(samples) or samples != round(samples):
                raise ValueError("resume record duration/sample count is invalid")
            record_bytes = int(round(samples)) * config.channels * 4
            if record_bytes > config.max_shard_bytes:
                raise ValueError("resume record exceeds shard limit")
            if expected and expected + record_bytes > config.max_shard_bytes:
                break
            expected += record_bytes
            index += 1
        if index == start or observed != expected:
            raise ValueError(
                f"resume closed shard {shard_no} does not match deterministic record boundary"
            )
    if index >= len(records):
        # A final active shard must represent an interrupted/unfinished pass,
        # never an extra shard after the complete union.
        raise ValueError("resume has no unfinished records")
    return index


def _read_closed_edf_metadata(
    row: Mapping[str, object],
    *,
    train_audit: str | Path,
    edf_root: str | Path,
    _authenticated_audit_row: Mapping[str, object] | None = None,
) -> tuple[str, list[int]]:
    """Authenticate EDF bytes/header once for a previously packed record.

    The official fast-resume caller has already authenticated and parsed the
    frozen train audit once.  Passing that exact row avoids re-reading and
    linearly scanning the same audit for every closed record.  Direct callers
    retain the stricter standalone binding path.
    """
    try:
        import pyedflib
    except ImportError as error:
        raise RuntimeError("pyedflib is required for resume metadata recovery") from error
    path = Path(str(row["edf_path"]))
    if _authenticated_audit_row is None:
        audit_row = bind_train_edf_path(
            path, train_audit, FROZEN_SOURCE_SHA256["train_audit"]
        )
    else:
        audit_row = _validate_prebound_train_audit_row(
            path, _authenticated_audit_row, edf_root
        )
        if (
            str(audit_row.get("patient_id")) != str(row.get("patient_id"))
            or str(audit_row.get("record_id")) != str(row.get("record_id"))
            or str(audit_row.get("edf_relative_path"))
            != str(row.get("edf_relative_path"))
            or float(audit_row.get("duration_seconds", float("nan")))
            != float(row.get("duration_seconds", float("nan")))
        ):
            raise ValueError("authenticated closed EDF audit row disagrees with record")
    before_state = _file_state(path)
    digest = _sha256(path)
    reader = pyedflib.EdfReader(str(path))
    try:
        labels = [_normalize_electrode_label(value) for value in reader.getSignalLabels()]
        if len(labels) != len(set(labels)):
            raise ValueError("EDF has ambiguous duplicate electrode labels")
        index_by_electrode = {label: i for i, label in enumerate(labels)}
        mask = np.ones(8, dtype=np.int8)
        active_rates: list[float] = []
        active_counts: list[int] = []
        nsamples = reader.getNSamples()
        for lead_index, (left, right) in enumerate(CERIBELL8_ELECTRODE_PAIRS):
            if left not in index_by_electrode or right not in index_by_electrode:
                mask[lead_index] = 0
                continue
            li, ri = index_by_electrode[left], index_by_electrode[right]
            left_rate = float(reader.getSampleFrequency(li))
            right_rate = float(reader.getSampleFrequency(ri))
            left_count, right_count = int(nsamples[li]), int(nsamples[ri])
            if left_rate != right_rate or left_count != right_count:
                raise ValueError("paired EDF electrodes have inconsistent metadata")
            active_rates.append(left_rate)
            active_counts.append(left_count)
        duration = float(reader.getFileDuration())
    finally:
        reader.close()
    if _file_state(path) != before_state:
        raise RuntimeError("closed EDF changed while recovering resume metadata")
    if not active_rates or len(set(active_rates)) != 1 or len(set(active_counts)) != 1:
        raise ValueError("closed EDF has no consistent active Ceribell leads")
    expected_rate = float(audit_row.get("source_sampling_rate_hz", 0.0))
    expected_duration = float(audit_row.get("duration_seconds", 0.0))
    if not np.isclose(active_rates[0], expected_rate, rtol=0.0, atol=1e-6):
        raise ValueError("closed EDF sampling rate disagrees with train audit")
    if abs(duration - expected_duration) > max(1.0 / active_rates[0], 1e-6):
        raise ValueError("closed EDF duration disagrees with train audit")
    if not mask.any():
        raise ValueError("closed EDF has no available Ceribell lead")
    return digest, mask.tolist()


def _read_closed_edf_metadata_with_transient_retry(
    row: Mapping[str, object],
    *,
    _attempts: int = _PACKED_EDF_RETRY_ATTEMPTS,
    _delay_seconds: float = _PACKED_EDF_RETRY_DELAY_SECONDS,
    _sleep: Callable[[float], object] = time.sleep,
    **reader_kwargs: object,
) -> tuple[str, list[int]]:
    """Retry only transient Windows network loss during header/hash recovery."""

    if (
        isinstance(_attempts, bool)
        or not isinstance(_attempts, int)
        or _attempts <= 0
        or isinstance(_delay_seconds, bool)
        or not isinstance(_delay_seconds, (int, float))
        or not math.isfinite(float(_delay_seconds))
        or float(_delay_seconds) < 0.0
        or not callable(_sleep)
    ):
        raise ValueError("packed EDF metadata retry policy is invalid")
    path_text = str(Path(str(row["edf_path"])))
    for attempt in range(1, _attempts + 1):
        try:
            result = _read_closed_edf_metadata(row, **reader_kwargs)
            if attempt > 1:
                print(json.dumps({
                    "phase": "edf_metadata_transient_retry_recovered",
                    "record_path": path_text,
                    "attempt": attempt,
                    "max_attempts": _attempts,
                }, sort_keys=True), flush=True)
            return result
        except OSError as error:
            policy = _packed_edf_retry_policy(
                error, path_text,
                attempts=_attempts,
                delay_seconds=float(_delay_seconds),
            )
            if policy is None or attempt >= policy[0]:
                raise
            retry_delay = policy[1]
            print(json.dumps({
                "phase": "edf_metadata_transient_retry",
                "record_path": path_text,
                "attempt": attempt,
                "max_attempts": policy[0],
                "delay_seconds": retry_delay,
                "errno": getattr(error, "errno", None),
                "winerror": getattr(error, "winerror", None),
            }, sort_keys=True), flush=True)
            _sleep(retry_delay)


def _validate_resume_reader_result(
    row: Mapping[str, object],
    signal: object,
    metadata: Mapping[str, object],
    config: PackedSignalBuildConfig,
) -> tuple[np.ndarray, np.ndarray, str, int]:
    array = np.asarray(signal)
    expected_samples = int(
        round(float(row["duration_seconds"]) * config.sample_rate_hz)
    )
    if (
        array.dtype != np.dtype("float32")
        or array.shape != (config.channels, expected_samples)
        or not array.flags.c_contiguous
        or not np.isfinite(array).all()
    ):
        raise ValueError("resume reader signal violates packed shape/finite contract")
    mask = np.asarray(metadata.get("lead_mask"), dtype="u1")
    digest = str(metadata.get("edf_sha256", "")).lower()
    if (
        mask.shape != (config.channels,)
        or not np.isin(mask, (0, 1)).all()
        or not mask.any()
        or len(digest) != 64
        or any(value not in "0123456789abcdef" for value in digest)
    ):
        raise ValueError("resume reader metadata is invalid")
    return array, mask, digest, expected_samples


def _resume_packed_signal_shards_official(
    candidate_plan: str | Path,
    columnar_store: str | Path,
    train_audit: str | Path,
    train_durations: str | Path,
    edf_root: str | Path,
    output_dir: str | Path,
    resume_partial: str | Path,
    *,
    config: PackedSignalBuildConfig = PackedSignalBuildConfig(),
    _fast_resume: bool = False,
    _parent_resource_monitor: _PeakRSSMonitor,
    _staging_dir: Path,
    _attempt_state: dict[str, object],
) -> dict[str, object]:
    """Resume one explicitly named interrupted packed build in place.

    Strict mode recomputes closed records byte-for-byte.  Explicit fast mode
    authenticates deterministic boundaries and each closed shard once, then
    recovers per-record provenance from one EDF hash plus header-only metadata.
    The final existing shard is always an authenticated, unindexed orphan.
    """
    output = Path(output_dir)
    partial = Path(resume_partial)
    staging = Path(_staging_dir)
    if output.exists():
        raise FileExistsError("packed signal target already exists")
    if (
        not staging.is_dir()
        or staging.parent.resolve() != output.parent.resolve()
        or not staging.name.startswith(output.name + ".resume-")
        or any(staging.iterdir())
    ):
        raise ValueError("resume recovery staging ownership is invalid")
    if not partial.is_dir() or partial.parent.resolve() != output.parent.resolve():
        raise ValueError("resume partial must be an existing sibling of output")
    if not partial.name.startswith(output.name + ".partial-"):
        raise ValueError("resume partial name is not bound to the requested output")
    packed = partial / "packed"
    if not packed.is_dir():
        raise ValueError("resume partial packed directory is missing")
    if any((partial / name).exists() for name in (
        "packed_signal_manifest.json", "source_index.json", "patient_code.npy",
        "record_code.npy", "shard_id.npy", "byte_offset.npy", "samples.npy", "lead_mask.npy",
    )):
        raise ValueError("resume partial already contains an index/manifest")
    shard_paths = sorted(packed.glob("signals-*.raw"), key=lambda p: p.name)
    if not shard_paths:
        raise ValueError("resume partial has no signal shards")
    expected_names = [f"signals-{index:03d}.raw" for index in range(len(shard_paths))]
    if [path.name for path in shard_paths] != expected_names:
        raise ValueError("resume signal shard numbering is not contiguous")
    source_orphan = packed / f"orphan_signals-{len(shard_paths)-1:03d}.raw"
    if source_orphan.exists():
        raise ValueError("resume orphan shard already exists")

    started = time.perf_counter()
    # Authenticate the frozen train-only union and materialize only small
    # identity rows; no 460-D/80-D feature matrix is opened here.
    candidate_root = Path(candidate_plan)
    columnar_root = Path(columnar_store)
    union, snapshot = _load_candidate_record_union(
        candidate_root, columnar_root,
        expected_plan_sha256=FROZEN_DIAGNOSTIC_CANDIDATE_PLAN_SHA256,
    )
    audit_path = Path(train_audit)
    duration_path = Path(train_durations)
    root = Path(edf_root)
    audit_raw = audit_path.read_bytes()
    duration_raw = duration_path.read_bytes()
    if hashlib.sha256(audit_raw).hexdigest() != FROZEN_SOURCE_SHA256["train_audit"]:
        raise ValueError("resume requires frozen official train audit")
    if hashlib.sha256(duration_raw).hexdigest() != FROZEN_TRAIN_DURATIONS_SHA256:
        raise ValueError("resume requires frozen official train durations")
    audit = json.loads(audit_raw.decode("utf-8"))
    durations = json.loads(duration_raw.decode("utf-8"))
    if (
        not isinstance(audit, dict)
        or audit.get("split") != "train"
        or not isinstance(audit.get("records"), list)
        or not isinstance(durations, dict)
        or _normalized_absolute_path_text(str(audit.get("data_root", "")))
        != _normalized_absolute_path_text(root)
    ):
        raise ValueError("resume train provenance/root is invalid")
    audit_by_identity = {(str(row["patient_id"]), str(row["record_id"])): row for row in audit["records"]}
    if len(audit_by_identity) != len(audit["records"]):
        raise ValueError("resume train audit identities are not unique")
    records: list[dict[str, object]] = []
    for row in union:
        key = (str(row["patient_id"]), str(row["record_id"]))
        audit_row = audit_by_identity.get(key)
        duration_key = f"{key[0]}::{key[1]}"
        if audit_row is None or duration_key not in durations:
            raise ValueError("resume candidate is absent from frozen train provenance")
        if (
            audit_row.get("split") != "train"
            or audit_row.get("edf_relative_path") != row.get("edf_relative_path")
            or float(durations[duration_key]) != float(row["duration_seconds"])
            or float(audit_row["duration_seconds"]) != float(row["duration_seconds"])
        ):
            raise ValueError("resume candidate provenance/duration mismatch")
        relative = PurePosixPath(str(row["edf_relative_path"]))
        if relative.is_absolute() or not relative.parts or relative.parts[0] != "train" or ".." in relative.parts:
            raise ValueError("resume EDF path is unsafe or not train-only")
        records.append({**row, "edf_path": str(root.joinpath(*relative.parts))})
    code_paths = {
        "preparer": Path(__file__).resolve(),
        "core": Path(__file__).resolve().parent / "optimized_pipeline" / "convnext1d_confirmation.py",
        "nested_loader": Path(__file__).resolve().parent / "optimized_pipeline" / "convnext1d_nested_store.py",
    }
    code_hashes = {name: _sha256(path) for name, path in code_paths.items()}
    full_union_contract = tuple(
        (
            int(row["patient_code"]), int(row["record_code"]),
            str(row["patient_id"]), str(row["record_id"]),
            str(row["edf_relative_path"]), float(row["duration_seconds"]),
        )
        for row in union
    )
    estimated_signal_bytes = sum(
        int(round(float(row["duration_seconds"]) * config.sample_rate_hz))
        * config.channels * 4
        for row in records
    )
    disk = shutil.disk_usage(partial.parent)
    required_free_bytes = estimated_signal_bytes + int(config.min_free_margin_bytes)
    if disk.free < required_free_bytes:
        raise RuntimeError("resume packed signal disk preflight failed")
    closed_sizes = [int(path.stat().st_size) for path in shard_paths]
    if disk.free < required_free_bytes + closed_sizes[-1]:
        raise RuntimeError("resume packed signal disk preflight lacks orphan-copy space")
    completed = _map_packed_resume_boundaries(records, closed_sizes, config)
    closed_paths = list(shard_paths[:-1])
    closed_input_evidence = {
        path: (_file_state(path), _sha256(path)) for path in closed_paths
    }
    active_input = shard_paths[-1]
    active_state = _file_state(active_input)
    active_sha256 = _sha256(active_input)
    source_rows: list[dict[str, object]] = []
    patient_codes = np.empty(len(records), dtype="<u2")
    record_codes = np.empty(len(records), dtype="<u2")
    shard_ids = np.empty(len(records), dtype="<u2")
    byte_offsets = np.empty(len(records), dtype="<u8")
    samples_axis = np.empty(len(records), dtype="<u4")
    masks = np.empty((len(records), config.channels), dtype="u1")
    shards: list[dict[str, object]] = []
    # Strict mode recomputes every closed record.  Explicit fast mode trusts the
    # authenticated checkpoint shard bytes and recovers only the small source
    # index metadata, avoiding thousands of repeated filtering passes.
    cursor = 0
    for shard_id, path in enumerate(closed_paths):
        offset = 0
        shard_record_start = cursor
        path_size = int(closed_input_evidence[path][0][0])
        while cursor < completed:
            duration = float(records[cursor]["duration_seconds"])
            rec_bytes = int(round(duration * config.sample_rate_hz)) * config.channels * 4
            if offset and offset + rec_bytes > path_size:
                break
            if _fast_resume:
                identity = (
                    str(records[cursor]["patient_id"]),
                    str(records[cursor]["record_id"]),
                )
                digest, mask_values = _read_closed_edf_metadata_with_transient_retry(
                    records[cursor],
                    train_audit=audit_path,
                    edf_root=root,
                    _authenticated_audit_row=audit_by_identity[identity],
                )
                mask = np.asarray(mask_values, dtype="u1")
                expected_samples = int(round(duration * config.sample_rate_hz))
                if (
                    mask.shape != (config.channels,)
                    or not np.isin(mask, (0, 1)).all()
                    or not mask.any()
                    or len(digest) != 64
                    or any(value not in "0123456789abcdef" for value in digest)
                ):
                    raise ValueError("fast resume EDF metadata is invalid")
            else:
                signal, metadata = _read_ceribell8_edf_50hz_with_transient_retry(
                    records[cursor]["edf_path"],
                    train_audit=audit_path,
                    expected_audit_sha256=FROZEN_SOURCE_SHA256["train_audit"],
                    allow_missing_leads=True,
                )
                signal, mask, digest, expected_samples = _validate_resume_reader_result(
                    records[cursor], signal, metadata, config
                )
                _verify_packed_record_bytes(
                    path, byte_offset=offset, signal=signal
                )
            patient_codes[cursor] = int(records[cursor]["patient_code"])
            record_codes[cursor] = int(records[cursor]["record_code"])
            shard_ids[cursor] = shard_id
            byte_offsets[cursor] = offset
            samples_axis[cursor] = expected_samples
            masks[cursor] = mask
            source_rows.append({
                "patient_code": int(records[cursor]["patient_code"]), "record_code": int(records[cursor]["record_code"]),
                "patient_id": str(records[cursor]["patient_id"]), "record_id": str(records[cursor]["record_id"]),
                "edf_sha256": digest, "samples": expected_samples,
                "lead_mask": mask.tolist(),
                "shard_id": shard_id, "byte_offset": offset,
            })
            offset += rec_bytes
            cursor += 1
        if offset != path_size:
            raise ValueError("resume closed shard coverage is not dense")
        state, shard_sha = closed_input_evidence[path]
        if _file_state(path) != state or (not _fast_resume and _sha256(path) != shard_sha):
            raise RuntimeError("resume closed shard changed during source reverification")
        shards.append({
            "shard_id": shard_id,
            "path": f"packed/{path.name}",
            "sha256": shard_sha,
            "size_bytes": path_size,
            "records": cursor - shard_record_start,
        })
        print(json.dumps({
            "phase": "closed_metadata_recovery" if _fast_resume else "closed_reverification",
            "closed_shard": shard_id,
            "records_verified": cursor, "records_total": completed,
        }, sort_keys=True), flush=True)

    if _file_state(active_input) != active_state or (
        not _fast_resume and _sha256(active_input) != active_sha256
    ):
        raise RuntimeError("resume active orphan candidate changed during closed verification")
    # Build into a fresh sibling attempt.  The interrupted partial is immutable,
    # so any later exception or process interruption remains safely retryable.
    work_packed = staging / "packed"
    work_packed.mkdir()
    for source_path in closed_paths:
        target_path = work_packed / source_path.name
        _copy_file_fsync(source_path, target_path)
        state, digest = closed_input_evidence[source_path]
        if (
            _file_state(source_path) != state
            or (not _fast_resume and _sha256(source_path) != digest)
            or target_path.stat().st_size != state[0]
            or _sha256(target_path) != digest
        ):
            raise RuntimeError("resume closed shard changed while copying recovery attempt")
    orphan = work_packed / f"orphan_signals-{len(shard_paths)-1:03d}.raw"
    _copy_file_fsync(active_input, orphan)
    if _sha256(orphan) != active_sha256 or orphan.stat().st_size != closed_sizes[-1]:
        raise RuntimeError("resume orphan changed while copying recovery attempt")
    if _file_state(active_input) != active_state or (
        not _fast_resume and _sha256(active_input) != active_sha256
    ):
        raise RuntimeError("resume active source changed while copying recovery attempt")

    current_id = len(closed_paths)
    active_path: Path | None = None
    active_stream = None
    active_bytes = 0
    active_records = 0
    try:
        for index in range(completed, len(records)):
            reader_kwargs: dict[str, object] = {
                "train_audit": audit_path,
                "expected_audit_sha256": FROZEN_SOURCE_SHA256["train_audit"],
                "allow_missing_leads": True,
            }
            if _fast_resume:
                identity = (
                    str(records[index]["patient_id"]),
                    str(records[index]["record_id"]),
                )
                reader_kwargs.update({
                    "_authenticated_audit_row": audit_by_identity[identity],
                    "_authenticated_edf_root": root,
                    "_single_pass_integrity": True,
                })
            signal, metadata = _read_ceribell8_edf_50hz_with_transient_retry(
                records[index]["edf_path"], **reader_kwargs,
            )
            signal, mask, digest, expected_samples = _validate_resume_reader_result(
                records[index], signal, metadata, config
            )
            rec_bytes = int(signal.nbytes)
            if active_stream is None or active_bytes + rec_bytes > config.max_shard_bytes:
                if active_stream is not None:
                    active_stream.flush()
                    os.fsync(active_stream.fileno())
                    active_stream.close()
                    shards.append({
                        "shard_id": current_id,
                        "path": active_path.relative_to(staging).as_posix(),
                        "sha256": _sha256(active_path),
                        "size_bytes": active_path.stat().st_size,
                        "records": active_records,
                    })
                    print(json.dumps({
                        "phase": "continuation", "closed_shard": current_id,
                        "records_processed": index, "records_total": len(records),
                    }, sort_keys=True), flush=True)
                    current_id += 1
                active_path = work_packed / f"signals-{current_id:03d}.raw"
                active_stream = active_path.open("wb")
                active_bytes = 0
                active_records = 0
            assert active_stream is not None and active_path is not None
            offset = active_bytes
            active_stream.write(memoryview(signal).cast("B"))
            active_bytes += rec_bytes
            active_records += 1
            patient_codes[index] = int(records[index]["patient_code"])
            record_codes[index] = int(records[index]["record_code"])
            shard_ids[index] = current_id
            byte_offsets[index] = offset
            samples_axis[index] = expected_samples
            masks[index] = mask
            source_rows.append({
                "patient_code": int(records[index]["patient_code"]),
                "record_code": int(records[index]["record_code"]),
                "patient_id": str(records[index]["patient_id"]),
                "record_id": str(records[index]["record_id"]),
                "edf_sha256": digest,
                "samples": expected_samples,
                "lead_mask": mask.tolist(),
                "shard_id": current_id,
                "byte_offset": offset,
            })
        if active_stream is not None:
            active_stream.flush()
            os.fsync(active_stream.fileno())
            active_stream.close()
            shards.append({
                "shard_id": current_id,
                "path": active_path.relative_to(staging).as_posix(),
                "sha256": _sha256(active_path),
                "size_bytes": active_path.stat().st_size,
                "records": active_records,
            })
    except BaseException:
        if active_stream is not None and not active_stream.closed:
            active_stream.close()
        raise

    artifacts: dict[str, str] = {}
    descriptors: dict[str, dict[str, object]] = {}
    for name, array in (
        ("patient_code", patient_codes), ("record_code", record_codes),
        ("shard_id", shard_ids), ("byte_offset", byte_offsets),
        ("samples", samples_axis), ("lead_mask", masks),
    ):
        target = staging / f"{name}.npy"
        np.save(target, array, allow_pickle=False)
        with target.open("rb+") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        digest = _sha256(target)
        relative = target.relative_to(staging).as_posix()
        artifacts[relative] = digest
        descriptors[name] = {
            "path": relative, "sha256": digest,
            "size_bytes": target.stat().st_size,
            "dtype": array.dtype.str, "shape": list(array.shape),
        }
    source_path = staging / "source_index.json"
    _write_fsync_bytes(source_path, _canonical_json_bytes(source_rows))
    artifacts[source_path.name] = _sha256(source_path)
    for shard in shards:
        artifacts[str(shard["path"])] = str(shard["sha256"])
    orphan_relative = orphan.relative_to(staging).as_posix()
    artifacts[orphan_relative] = active_sha256

    def final_source_validator() -> None:
        if (
            _sha256(audit_path) != FROZEN_SOURCE_SHA256["train_audit"]
            or _sha256(duration_path) != FROZEN_TRAIN_DURATIONS_SHA256
            or any(_sha256(path) != code_hashes[name] for name, path in code_paths.items())
        ):
            raise RuntimeError("resume packed source/code changed during build")
        final_union, final_snapshot = _load_candidate_record_union(
            candidate_root, columnar_root,
            expected_plan_sha256=FROZEN_DIAGNOSTIC_CANDIDATE_PLAN_SHA256,
        )
        final_contract = tuple(
            (
                int(row["patient_code"]), int(row["record_code"]),
                str(row["patient_id"]), str(row["record_id"]),
                str(row["edf_relative_path"]), float(row["duration_seconds"]),
            )
            for row in final_union
        )
        if final_contract != full_union_contract or final_snapshot != snapshot:
            raise RuntimeError("resume packed candidate/identity source changed during build")

    final_artifact_states: dict[str, tuple[int, int, int, int]] = {}
    for relative, digest in artifacts.items():
        artifact_path = staging / relative
        state = _file_state(artifact_path)
        if _sha256(artifact_path) != digest or _file_state(artifact_path) != state:
            raise RuntimeError("resume packed artifact changed before publication")
        final_artifact_states[relative] = state
    final_source_validator()
    if not _parent_resource_monitor.is_running:
        raise RuntimeError("resume packed parent RSS monitor stopped early")
    _parent_resource_monitor.__exit__(None, None, None)
    resource = dict(_parent_resource_monitor.report())
    resource.update({
        "rss_measurement": (
            "psutil_sampled_process_rss_10ms_official_parent_fast_single_pass"
            if _fast_resume
            else "psutil_sampled_process_rss_10ms_official_parent_plus_two_phase"
        ),
        "max_sampled_peak_rss_delta_bytes": config.max_sampled_peak_rss_delta_bytes,
        "passed": int(resource["sampled_peak_rss_delta_bytes"])
        <= config.max_sampled_peak_rss_delta_bytes,
    })
    _attempt_state["resource"] = dict(resource)
    if resource["passed"] is not True:
        raise RuntimeError("resume packed signal resource gate failed")

    resume_evidence = {
        "schema_version": "packed_signal_resume_v1",
        "completed_closed_records": completed,
        "closed_shards": [dict(row) for row in shards[:len(closed_paths)]],
        "orphan_path": orphan_relative,
        "orphan_sha256": active_sha256,
        "orphan_size_bytes": orphan.stat().st_size,
        "closed_signal_content_reverified": not _fast_resume,
        "reverification_method": (
            "checkpoint_shard_sha256_plus_single_pass_edf_header_metadata_v1"
            if _fast_resume
            else "current_causal_edf_reader_sha256_per_record"
        ),
    }
    source_snapshot = _build_official_packed_source_snapshot(
        snapshot,
        edf_root=root,
        full_record_union_count=len(union),
        code_hashes=code_hashes,
        resume_evidence=resume_evidence,
    )
    manifest = {
        "schema_version": "packed_signal_shards_v1",
        "scope": "non_promotable_diagnostic_packed_signals_v1",
        "promotable": False,
        "source_split": "train",
        "sample_rate_hz": config.sample_rate_hz,
        "channels": config.channels,
        "max_shard_bytes": config.max_shard_bytes,
        "record_count": len(records),
        "record_union_sha256": _packed_union_sha256(records),
        "index_columns": descriptors,
        "shards": shards,
        "source_index": {
            "path": source_path.name,
            "sha256": artifacts[source_path.name],
            "records": len(source_rows),
        },
        "source_snapshot": source_snapshot,
        "config": asdict(config),
        "artifacts_sha256": artifacts,
        "disk_preflight": {
            "estimated_signal_bytes": estimated_signal_bytes,
            "required_free_bytes": required_free_bytes,
            "observed_free_bytes": int(disk.free),
            "passed": True,
        },
        "resource": resource,
        "elapsed_seconds": time.perf_counter() - started,
    }
    manifest_path = staging / "packed_signal_manifest.json"
    _write_fsync_bytes(manifest_path, _canonical_json_bytes(manifest))
    provisional_manifest_sha = _sha256(manifest_path)
    if _fast_resume:
        if any(
            _file_state(staging / relative) != state
            for relative, state in final_artifact_states.items()
        ):
            raise RuntimeError("resume packed artifact changed before fast publication")
        if _sha256(manifest_path) != provisional_manifest_sha:
            raise RuntimeError("resume packed manifest changed before fast publication")
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, output)
        return {
            "passed": True,
            "scope": manifest["scope"],
            "promotable": False,
            "records": len(records),
            "shards": len(shards),
            "signal_bytes": estimated_signal_bytes,
            "completed_closed_records": completed,
            "orphan_path": orphan.name,
            "packed_signal_manifest_sha256": provisional_manifest_sha,
            "resource": resource,
        }
    final_monitor = _PeakRSSMonitor()
    try:
        with final_monitor:
            for relative, digest in artifacts.items():
                if _sha256(staging / relative) != digest:
                    raise RuntimeError("resume packed artifact changed in final verification")
            if _sha256(manifest_path) != provisional_manifest_sha:
                raise RuntimeError("resume packed manifest changed in final verification")
            final_source_validator()
    finally:
        final_resource = final_monitor.report()
        resource["rss_end_bytes"] = int(final_resource["rss_end_bytes"])
        resource["sampled_peak_rss_bytes"] = max(
            int(resource["sampled_peak_rss_bytes"]),
            int(final_resource["sampled_peak_rss_bytes"]),
        )
        resource["sampled_peak_rss_delta_bytes"] = max(
            0,
            int(resource["sampled_peak_rss_bytes"])
            - int(resource["rss_start_bytes"]),
        )
        resource["passed"] = (
            int(resource["sampled_peak_rss_delta_bytes"])
            <= config.max_sampled_peak_rss_delta_bytes
        )
        _attempt_state["resource"] = dict(resource)
    if resource["passed"] is not True:
        raise RuntimeError("resume packed final verification resource gate failed")
    manifest["resource"] = resource
    manifest["elapsed_seconds"] = time.perf_counter() - started
    _write_fsync_bytes(manifest_path, _canonical_json_bytes(manifest))
    manifest_sha = _sha256(manifest_path)
    # The final resource/elapsed rewrite changes the exact bytes that will be
    # published.  Re-authenticate every artifact and source after that write so
    # a same-size mutation in the final-write window cannot be atomically promoted.
    for relative, digest in artifacts.items():
        if _sha256(staging / relative) != digest:
            raise RuntimeError(
                "resume packed artifact changed in final publication verification"
            )
    final_source_validator()
    if _sha256(manifest_path) != manifest_sha:
        raise RuntimeError(
            "resume packed manifest changed in final publication verification"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, output)
    return {
        "passed": True,
        "scope": manifest["scope"],
        "promotable": False,
        "records": len(records),
        "shards": len(shards),
        "signal_bytes": estimated_signal_bytes,
        "completed_closed_records": completed,
        "orphan_path": orphan.name,
        "packed_signal_manifest_sha256": manifest_sha,
        "resource": resource,
    }


def resume_packed_signal_shards(
    candidate_plan: str | Path,
    columnar_store: str | Path,
    train_audit: str | Path,
    train_durations: str | Path,
    edf_root: str | Path,
    output_dir: str | Path,
    resume_partial: str | Path,
    *,
    config: PackedSignalBuildConfig = PackedSignalBuildConfig(),
    fast_resume: bool = False,
) -> dict[str, object]:
    """Resource-monitored interrupted-build recovery with explicit fast mode."""

    if not isinstance(fast_resume, bool):
        raise ValueError("fast-resume must be boolean")

    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    attempt = output.parent / f"{output.name}.resume-{uuid.uuid4().hex}"
    attempt.mkdir()
    attempt_state: dict[str, object] = {}
    monitor = _PeakRSSMonitor()
    monitor.__enter__()
    try:
        return _resume_packed_signal_shards_official(
            candidate_plan, columnar_store, train_audit, train_durations,
            edf_root, output_dir, resume_partial,
            config=config, _fast_resume=fast_resume,
            _parent_resource_monitor=monitor,
            _staging_dir=attempt,
            _attempt_state=attempt_state,
        )
    except BaseException as error:
        if monitor.is_running:
            monitor.__exit__(type(error), error, error.__traceback__)
        stored_resource = attempt_state.get("resource")
        if isinstance(stored_resource, dict):
            resource = dict(stored_resource)
        else:
            resource = dict(monitor.report())
            resource.update({
                "rss_measurement": "psutil_sampled_process_rss_10ms_resume_attempt_failure",
                "max_sampled_peak_rss_delta_bytes": config.max_sampled_peak_rss_delta_bytes,
                "passed": int(resource["sampled_peak_rss_delta_bytes"])
                <= config.max_sampled_peak_rss_delta_bytes,
            })
        # This wrapper owns exactly one UUID attempt; never infer ownership by
        # globbing, because another resume process may be writing concurrently.
        if attempt.is_dir():
            try:
                failure = {
                    "passed": False,
                    "scope": "non_promotable_diagnostic_packed_signals_resume_attempt_v1",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "resource": resource,
                    "source_partial": str(Path(resume_partial).resolve()),
                    "target": str(output.resolve()),
                }
                _write_fsync_bytes(
                    attempt / "FAILED.json", _canonical_json_bytes(failure)
                )
                failed = Path(str(attempt) + ".FAILED")
                if failed.exists():
                    failed = Path(str(attempt) + f".{uuid.uuid4().hex}.FAILED")
                os.replace(attempt, failed)
            except Exception:
                # Never replace the original recovery error with best-effort
                # evidence publication failure.
                pass
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "validate", "convert-columnar", "raw-record-smoke",
            "xgb-stage-smoke", "xgb-stage-build", "xgb-nested-build",
            "xgb-candidate-plan-build", "xgb-candidate-plan-diagnostic-build",
            "xgb-candidate-outer-child", "xgb-candidate-verifier-child",
            "build-packed-signals",
        ),
        required=True,
    )
    parser.add_argument("--train-npz", type=Path)
    parser.add_argument("--train-audit", type=Path)
    parser.add_argument("--fold-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--block-rows", type=int, default=32768)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--edf", type=Path)
    parser.add_argument("--allow-missing-leads", action="store_true")
    parser.add_argument("--columnar-store", type=Path)
    parser.add_argument("--nested-stages", type=Path)
    parser.add_argument("--train-durations", type=Path)
    parser.add_argument("--train-events", type=Path)
    parser.add_argument("--candidate-plan", type=Path)
    parser.add_argument("--edf-root", type=Path)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--resume-partial", type=Path)
    parser.add_argument("--fast-resume", action="store_true")
    parser.add_argument("--outer-fold", type=int)
    parser.add_argument("--stage", choices=("inner_oof", "outer_final"))
    parser.add_argument("--inner-fold", type=int)
    parser.add_argument("--num-boost-round", type=int)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--min-child-weight", type=float)
    parser.add_argument("--reg-lambda", type=float)
    parser.add_argument("--subsample", type=float)
    parser.add_argument("--colsample-bytree", type=float)
    parser.add_argument("--max-bin", type=int)
    parser.add_argument("--max-rows-per-patient", type=int)
    parser.add_argument("--train-block-rows", type=int)
    parser.add_argument("--score-block-rows", type=int)
    parser.add_argument("--nthread", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--extmem", action="store_true")
    parser.add_argument("--candidate-contract", type=Path)
    parser.add_argument("--contract-token")
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument(
        "--candidate-require-verification-resource", type=int, choices=(0, 1)
    )
    parser.add_argument("--candidate-verifier-kind", choices=("outer", "pooled"))
    parser.add_argument("--candidate-outer-evidence", type=Path)
    parser.add_argument("--candidate-outer-evidence-token")
    parser.add_argument(
        "--max-stage-rss-delta-bytes",
        dest="max_sampled_peak_rss_delta_bytes",
        type=int,
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.mode == "xgb-candidate-outer-child":
        if (
            args.candidate_contract is None
            or args.contract_token is None
            or args.outer_fold is None
        ):
            raise ValueError(
                "candidate-contract, contract-token, and outer-fold are required"
            )
        result = run_candidate_outer_child(
            args.candidate_contract,
            args.contract_token,
            outer_fold=args.outer_fold,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.mode == "xgb-candidate-verifier-child":
        if (
            args.candidate_contract is None
            or args.contract_token is None
            or args.candidate_dir is None
            or args.candidate_require_verification_resource is None
        ):
            raise ValueError(
                "candidate-contract, contract-token, candidate-dir, and verifier mode are required"
            )
        if args.candidate_verifier_kind is None:
            raise ValueError("partitioned candidate verifier kind is required")
        result = run_candidate_partition_verifier_child(
            args.candidate_contract,
            args.contract_token,
            args.candidate_dir,
            verifier_kind=args.candidate_verifier_kind,
            outer_fold=args.outer_fold,
            outer_evidence_path=args.candidate_outer_evidence,
            outer_evidence_token=args.candidate_outer_evidence_token,
            require_verification_resource=bool(
                args.candidate_require_verification_resource
            ),
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.mode in ("validate", "convert-columnar"):
        if any(value is None for value in (args.train_npz, args.train_audit, args.fold_manifest)):
            raise ValueError("train NPZ, audit, and fold manifest are required")
    if args.mode == "build-packed-signals":
        if any(value is None for value in (
            args.candidate_plan, args.columnar_store, args.train_audit,
            args.train_durations, args.edf_root, args.output_dir,
        )):
            raise ValueError(
                "candidate-plan, columnar-store, train-audit, train-durations, "
                "edf-root, and output-dir are required"
            )
        if args.resume_partial is not None:
            if args.max_records is not None:
                raise ValueError("resume does not accept max-records")
            result = resume_packed_signal_shards(
                args.candidate_plan, args.columnar_store, args.train_audit,
                args.train_durations, args.edf_root, args.output_dir,
                args.resume_partial,
                fast_resume=args.fast_resume,
            )
        else:
            if args.fast_resume:
                raise ValueError("fast-resume requires resume-partial")
            result = build_packed_signal_shards(
                args.candidate_plan, args.columnar_store, args.train_audit,
                args.train_durations, args.edf_root, args.output_dir,
                max_records=args.max_records,
            )
    elif args.mode == "validate":
        sources = _validate_sources(args.train_npz, args.train_audit, args.fold_manifest)
        result = {
            "passed": True,
            "mode": "validate",
            "rows": sources["rows"],
            "records": len(sources["records"]),
            "patients": len(sources["patient_order"]),
        }
    elif args.mode == "convert-columnar":
        if args.output_dir is None:
            raise ValueError("output-dir is required")
        result = convert_train_npz_to_columnar(
            args.train_npz,
            args.train_audit,
            args.fold_manifest,
            args.output_dir,
            block_rows=args.block_rows,
            max_rows=args.max_rows,
        )
    elif args.mode == "raw-record-smoke":
        if args.edf is None or args.train_audit is None:
            raise ValueError("edf and train-audit are required")
        started = time.perf_counter()
        with _PeakRSSMonitor() as monitor:
            signal, metadata = read_ceribell8_edf_50hz(
                args.edf,
                train_audit=args.train_audit,
                allow_missing_leads=args.allow_missing_leads,
            )
        result = {
            "passed": True,
            "mode": "raw_record_smoke",
            "shape": list(signal.shape),
            "finite": bool(np.isfinite(signal).all()),
            "elapsed_seconds": time.perf_counter() - started,
            "resource": monitor.report(),
            "metadata": {key: value for key, value in metadata.items() if key not in {"source_indices", "timestamps_seconds"}},
        }
    elif args.mode == "xgb-nested-build":
        if any(
            value is None
            for value in (args.columnar_store, args.fold_manifest, args.output_dir)
        ):
            raise ValueError("columnar-store, fold-manifest, and output-dir are required")
        override_names = (
            "outer_fold",
            "stage",
            "inner_fold",
            "num_boost_round",
            "max_depth",
            "learning_rate",
            "min_child_weight",
            "reg_lambda",
            "subsample",
            "colsample_bytree",
            "max_bin",
            "max_rows_per_patient",
            "train_block_rows",
            "score_block_rows",
            "nthread",
            "seed",
            "max_sampled_peak_rss_delta_bytes",
        )
        if args.extmem or any(getattr(args, name) is not None for name in override_names):
            raise ValueError(
                "xgb-nested-build does not accept XGBoost parameter overrides"
            )
        result = run_xgb_nested_build(
            args.columnar_store,
            args.fold_manifest,
            args.output_dir,
        )
    elif args.mode in (
        "xgb-candidate-plan-build", "xgb-candidate-plan-diagnostic-build"
    ):
        if any(
            value is None
            for value in (
                args.columnar_store,
                args.nested_stages,
                args.fold_manifest,
                args.train_durations,
                args.train_events,
                args.output_dir,
            )
        ):
            raise ValueError(
                "columnar-store, nested-stages, fold-manifest, train-durations, "
                "train-events, and output-dir are required"
            )
        override_names = (
            "outer_fold", "stage", "inner_fold", "num_boost_round", "max_depth",
            "learning_rate", "min_child_weight", "reg_lambda", "subsample",
            "colsample_bytree", "max_bin", "max_rows_per_patient",
            "train_block_rows", "score_block_rows", "nthread", "seed",
            "max_sampled_peak_rss_delta_bytes",
        )
        if args.extmem or any(getattr(args, name) is not None for name in override_names):
            raise ValueError(
                f"{args.mode} does not accept stage/config overrides"
            )
        builder = (
            build_xgb_candidate_plan_diagnostic
            if args.mode == "xgb-candidate-plan-diagnostic-build"
            else build_xgb_candidate_plan
        )
        result = builder(
            args.columnar_store, args.nested_stages, args.fold_manifest,
            args.train_durations, args.train_events, args.output_dir,
        )
    else:
        if any(
            value is None
            for value in (
                args.columnar_store,
                args.fold_manifest,
                args.output_dir,
                args.outer_fold,
                args.stage,
            )
        ):
            raise ValueError(
                "columnar-store, fold-manifest, output-dir, outer-fold, and stage are required"
            )
        defaults = (
            FORMAL_XGB_STAGE_CONFIG_V1
            if args.mode == "xgb-stage-build"
            else XGBStageConfig()
        )

        def selected(name: str):
            value = getattr(args, name)
            return getattr(defaults, name) if value is None else value

        result = run_xgb_stage(
            args.columnar_store,
            args.fold_manifest,
            args.output_dir,
            outer_fold=args.outer_fold,
            stage=args.stage,
            inner_fold=args.inner_fold,
            config=XGBStageConfig(
                num_boost_round=selected("num_boost_round"),
                max_depth=selected("max_depth"),
                learning_rate=selected("learning_rate"),
                min_child_weight=selected("min_child_weight"),
                reg_lambda=selected("reg_lambda"),
                subsample=selected("subsample"),
                colsample_bytree=selected("colsample_bytree"),
                max_bin=selected("max_bin"),
                max_rows_per_patient=selected("max_rows_per_patient"),
                train_block_rows=selected("train_block_rows"),
                score_block_rows=selected("score_block_rows"),
                nthread=selected("nthread"),
                seed=selected("seed"),
                use_extmem=args.extmem,
                max_sampled_peak_rss_delta_bytes=selected(
                    "max_sampled_peak_rss_delta_bytes"
                ),
            ),
            build_mode=("formal_v1" if args.mode == "xgb-stage-build" else "smoke"),
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
