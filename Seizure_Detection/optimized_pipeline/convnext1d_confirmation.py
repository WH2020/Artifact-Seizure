"""Lightweight strictly-causal 1D ConvNeXt candidate confirmation.

This module is deliberately self-contained.  It consumes candidate-aligned raw
EEG histories and never materialises the legacy 460-dimensional feature matrix.
The last sample of every input is the candidate decision time; all temporal
operators use left padding only.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .nested_validation import (
    PATIENT_FOLD_ASSIGNMENT_RULE,
    assert_patient_record_isolation,
)
from .metrics import event_metrics, probability_metrics, window_metrics
from .postprocessing import AlarmConfig, Interval, build_alarm_intervals


FROZEN_FOLD_MANIFEST_SHA256 = (
    "e5842538162e1080874d48bf95a1081aac29e98a88bdf9e38ec42a908a6358ee"
)


@dataclass(frozen=True)
class ConvNeXt1DConfig:
    channels: int = 8
    sample_rate_hz: int = 50
    history_seconds: int = 30
    local_seconds: tuple[int, int] = (2, 5)
    width: int = 24
    depths: tuple[int, ...] = (2, 2, 2)
    kernel_size: int = 7
    expansion: int = 4
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.channels <= 0 or self.sample_rate_hz <= 0 or self.width <= 0:
            raise ValueError("channels, sample_rate_hz, and width must be positive")
        if not 30 <= self.history_seconds <= 60:
            raise ValueError("history_seconds must be in the causal 30-60 second range")
        if tuple(self.local_seconds) != (2, 5):
            raise ValueError("local_seconds must be the required (2, 5) scales")
        if not self.depths or any(depth <= 0 for depth in self.depths):
            raise ValueError("depths must contain positive block counts")
        if self.kernel_size < 3 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and at least 3")
        if self.expansion <= 0 or not 0.0 <= self.dropout < 1.0:
            raise ValueError("invalid expansion or dropout")

    @property
    def history_samples(self) -> int:
        return self.sample_rate_hz * self.history_seconds


class CausalDepthwiseConv1d(nn.Module):
    """Depthwise convolution with explicit left-only padding."""

    def __init__(self, channels: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.left_padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            groups=channels,
            dilation=dilation,
            padding=0,
            bias=True,
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.conv(F.pad(values, (self.left_padding, 0)))


class CausalConvNeXtBlock(nn.Module):
    """Depthwise temporal mixing and channel-last pointwise expansion."""

    def __init__(
        self,
        width: int,
        kernel_size: int,
        dilation: int,
        expansion: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.depthwise = CausalDepthwiseConv1d(width, kernel_size, dilation)
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, width * expansion)
        self.project = nn.Linear(width * expansion, width)
        self.dropout = nn.Dropout(dropout)
        self.layer_scale = nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, values: Tensor) -> Tensor:
        residual = values
        values = self.depthwise(values).transpose(1, 2)
        values = self.norm(values)
        values = self.expand(values)
        values = F.gelu(values)
        values = self.dropout(self.project(values))
        values = values * self.layer_scale
        return residual + values.transpose(1, 2)


def _causal_masked_mean(values: Tensor, valid_mask: Tensor, samples: int) -> Tensor:
    """Rolling mean ending at each sample, never reading its right side."""

    samples = min(int(samples), values.shape[-1])
    weighted = values * valid_mask[:, None, :]
    numerator = F.avg_pool1d(
        F.pad(weighted, (samples - 1, 0)), samples, stride=1
    ) * samples
    denominator = F.avg_pool1d(
        F.pad(valid_mask[:, None, :], (samples - 1, 0)), samples, stride=1
    ) * samples
    return numerator / denominator.clamp_min(1.0)


class ConvNeXt1DConfirmation(nn.Module):
    """Causal multi-scale network returning a probability at each input time."""

    def __init__(self, config: ConvNeXt1DConfig) -> None:
        super().__init__()
        self.config = config
        self.stem = nn.Conv1d(config.channels, config.width, kernel_size=1, bias=False)
        blocks: list[nn.Module] = []
        for stage, depth in enumerate(config.depths):
            dilation = 2**stage
            blocks.extend(
                CausalConvNeXtBlock(
                    config.width,
                    config.kernel_size,
                    dilation,
                    config.expansion,
                    config.dropout,
                )
                for _ in range(depth)
            )
        self.blocks = nn.Sequential(*blocks)
        fused_width = config.width * 4
        self.head_norm = nn.LayerNorm(fused_width)
        self.head = nn.Linear(fused_width, 1)

    def _validate_inputs(
        self,
        signal: Tensor,
        lead_mask: Tensor | None,
        valid_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if signal.ndim != 3 or signal.shape[1] != self.config.channels:
            raise ValueError(
                f"signal must have shape (batch, {self.config.channels}, samples)"
            )
        if signal.shape[-1] <= 0:
            raise ValueError("signal must contain samples")
        batch, _, samples = signal.shape
        if lead_mask is None:
            lead_mask = signal.new_ones((batch, self.config.channels))
        if lead_mask.shape != (batch, self.config.channels):
            raise ValueError("lead_mask shape does not match signal")
        if valid_mask is None:
            valid_mask = signal.new_ones((batch, samples))
        if valid_mask.shape != (batch, samples):
            raise ValueError("valid_mask shape does not match signal")
        for name, mask in (("lead_mask", lead_mask), ("valid_mask", valid_mask)):
            if not bool(torch.isfinite(mask).all()):
                raise ValueError(f"{name} must be finite")
            if not bool(((mask == 0) | (mask == 1)).all()):
                raise ValueError(f"{name} must be binary")
            if not bool((mask.sum(dim=1) >= 1).all()):
                raise ValueError(f"each candidate must have at least one active {name}")
        return lead_mask.to(signal.dtype), valid_mask.to(signal.dtype)

    def forward_logits_sequence(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        lead_mask, valid_mask = self._validate_inputs(signal, lead_mask, valid_mask)
        effective = (lead_mask[:, :, None] == 1) & (valid_mask[:, None, :] == 1)
        if not bool(torch.isfinite(signal[effective]).all()):
            raise ValueError("effective signal samples must be finite")
        # Multiplication is unsafe because NaN * 0 remains NaN.
        values = torch.where(effective, signal, torch.zeros_like(signal))
        values = self.blocks(self.stem(values))
        # Suppress convolution bias in padded prefix before causal aggregation.
        values = values * valid_mask[:, None, :]
        local_2s = _causal_masked_mean(
            values, valid_mask, 2 * self.config.sample_rate_hz
        )
        local_5s = _causal_masked_mean(
            values, valid_mask, 5 * self.config.sample_rate_hz
        )
        history = _causal_masked_mean(
            values, valid_mask, self.config.history_samples
        )
        fused = torch.cat((values, local_2s, local_5s, history), dim=1)
        logits = self.head(self.head_norm(fused.transpose(1, 2))).squeeze(-1)
        return logits

    def forward_sequence(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        return torch.sigmoid(
            self.forward_logits_sequence(signal, lead_mask, valid_mask)
        )

    def forward(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        probabilities = self.forward_sequence(signal, lead_mask, valid_mask)
        if valid_mask is None:
            return probabilities[:, -1]
        valid = valid_mask > 0
        if not torch.all(valid.any(dim=1)):
            raise ValueError("each candidate must contain at least one valid sample")
        reverse_index = torch.argmax(valid.flip(dims=(1,)).to(torch.int64), dim=1)
        last_index = valid.shape[1] - 1 - reverse_index
        return probabilities.gather(1, last_index[:, None]).squeeze(1)


class CandidateSequenceDataset(Dataset):
    """Candidate-level, record-bounded access to ndarray or memmap recordings.

    ``end_sample`` is exclusive.  A short record prefix is left-padded, ensuring
    the candidate remains at the right edge and no adjacent record is consulted.
    """

    def __init__(
        self,
        recordings: Mapping[tuple[str, str], np.ndarray],
        candidates: Sequence[Mapping[str, object]],
        history_samples: int,
        channels: int = 8,
        lead_masks: Mapping[tuple[str, str], np.ndarray] | None = None,
    ) -> None:
        if history_samples <= 0 or channels <= 0:
            raise ValueError("history_samples and channels must be positive")
        self.recordings = recordings
        # Keep columnar Sequence implementations lazy.  Converting here would
        # recreate one Python dictionary per candidate and defeat the store's
        # bounded-memory contract.
        self.candidates = candidates
        self.history_samples = int(history_samples)
        self.channels = int(channels)
        self.lead_masks = (
            lead_masks
            if lead_masks is not None
            else getattr(recordings, "lead_masks", {})
        )

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(self, index: int) -> dict[str, object]:
        candidate = self.candidates[index]
        patient_id = str(candidate["patient_id"])
        record_id = str(candidate["record_id"])
        key = (patient_id, record_id)
        if key not in self.recordings:
            raise KeyError(f"recording not found for {key!r}")
        end = int(candidate["end_sample"])
        if isinstance(self.recordings, PackedSignalSource):
            total_samples = self.recordings.record_samples(key)
        else:
            recording = self.recordings[key]
            if recording.ndim != 2 or recording.shape[0] != self.channels:
                raise ValueError("recording must have shape (channels, samples)")
            total_samples = int(recording.shape[1])
        if not 0 < end <= total_samples:
            raise ValueError("end_sample must be within its own record")
        start = max(0, end - self.history_samples)
        count = end - start
        # Only a single candidate history is allocated; the source may be memmap.
        signal = np.zeros((self.channels, self.history_samples), dtype=np.float32)
        if isinstance(self.recordings, PackedSignalSource):
            signal[:, -count:] = self.recordings.read_slice(key, start, end)
        else:
            signal[:, -count:] = np.asarray(recording[:, start:end], dtype=np.float32)
        valid_mask = np.zeros(self.history_samples, dtype=np.float32)
        valid_mask[-count:] = 1.0
        lead_mask = np.asarray(
            self.lead_masks.get(key, np.ones(self.channels)), dtype=np.float32
        )
        if lead_mask.shape != (self.channels,):
            raise ValueError("lead mask must have one value per channel")
        return {
            "signal": torch.from_numpy(signal),
            "valid_mask": torch.from_numpy(valid_mask),
            "lead_mask": torch.from_numpy(lead_mask.copy()),
            "label": torch.tensor(float(candidate["label"]), dtype=torch.float32),
            "patient_id": patient_id,
            "record_id": record_id,
            "end_sample": end,
        }


def _full_sha256(value: object, field: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{field} must be a full SHA-256 hex digest")
    return digest


_PACKED_INDEX_DTYPES: Mapping[str, np.dtype] = {
    "patient_code": np.dtype("<u2"),
    "record_code": np.dtype("<u2"),
    "shard_id": np.dtype("<u2"),
    "byte_offset": np.dtype("<u8"),
    "samples": np.dtype("<u4"),
    "lead_mask": np.dtype("u1"),
}


@dataclass(frozen=True)
class _PackedRecordLocation:
    shard_id: int
    byte_offset: int
    samples: int


class PackedSignalSource(Mapping[tuple[str, str], np.ndarray]):
    """Read-only record views over raw shards with at most one open shard mmap."""

    def __init__(
        self,
        locations: Mapping[tuple[str, str], _PackedRecordLocation],
        lead_masks: Mapping[tuple[str, str], np.ndarray],
        shards: Mapping[int, tuple[Path, int, tuple[int, int]]],
        channels: int,
    ) -> None:
        self._locations = dict(locations)
        self.lead_masks = {
            key: np.asarray(mask, dtype=np.float32) for key, mask in lead_masks.items()
        }
        self._shards = dict(shards)
        self.channels = int(channels)
        self._active_shard_id: int | None = None
        self._active_mmap: np.memmap | None = None
        self._closed = False
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._locations)

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter(self._locations)

    def __contains__(self, key: object) -> bool:
        # Membership is metadata-only.  Keeping it stable after close lets a
        # caller reach __getitem__ and receive the explicit lifecycle error
        # instead of a misleading "recording missing" KeyError.
        return key in self._locations

    @property
    def open_mmap_count(self) -> int:
        mmap = self._active_mmap
        return int(
            mmap is not None
            and getattr(mmap, "_mmap", None) is not None
            and not mmap._mmap.closed
        )

    def _activate(self, shard_id: int) -> np.memmap:
        if self._closed:
            raise RuntimeError("packed signal source is closed")
        if self._active_shard_id == shard_id and self._active_mmap is not None:
            return self._active_mmap
        if self._active_mmap is not None:
            old = self._active_mmap
            self._active_mmap = None
            self._active_shard_id = None
            _close_memmap(old)
        path, size_bytes, expected_state = self._shards[shard_id]
        try:
            changed = _file_state(path) != expected_state or path.stat().st_size != size_bytes
        except OSError as error:
            raise RuntimeError("packed signal shard changed after validation") from error
        if changed:
            raise RuntimeError("packed signal shard changed after validation")
        try:
            mmap = np.memmap(path, dtype="<f4", mode="r", shape=(size_bytes // 4,))
        except (OSError, ValueError) as error:
            raise RuntimeError("packed signal shard changed after validation") from error
        mmap.flags.writeable = False
        self._active_shard_id = shard_id
        self._active_mmap = mmap
        return mmap

    def __getitem__(self, key: tuple[str, str]) -> np.ndarray:
        """Return a safe read-only record snapshot.

        Dataset hot paths use read_slice, avoiding this whole-record copy.  A
        snapshot is required here because switching the single active shard
        must never invalidate an ndarray already returned to a caller.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("packed signal source is closed")
            try:
                location = self._locations[key]
            except KeyError:
                raise KeyError(f"packed recording not found for {key!r}") from None
            mmap = self._activate(location.shard_id)
            start = location.byte_offset // 4
            stop = start + self.channels * location.samples
            snapshot = np.array(
                mmap[start:stop].reshape(self.channels, location.samples), copy=True
            )
            snapshot.flags.writeable = False
            return snapshot

    def record_samples(self, key: tuple[str, str]) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("packed signal source is closed")
            try:
                return self._locations[key].samples
            except KeyError:
                raise KeyError(f"packed recording not found for {key!r}") from None

    def read_slice(self, key: tuple[str, str], start: int, stop: int) -> np.ndarray:
        """Copy one bounded history while holding the shard lifecycle lock."""

        with self._lock:
            if self._closed:
                raise RuntimeError("packed signal source is closed")
            try:
                location = self._locations[key]
            except KeyError:
                raise KeyError(f"packed recording not found for {key!r}") from None
            if not 0 <= int(start) < int(stop) <= location.samples:
                raise ValueError("packed signal slice is outside its record")
            mmap = self._activate(location.shard_id)
            base = location.byte_offset // 4
            shaped = mmap[
                base:base + self.channels * location.samples
            ].reshape(self.channels, location.samples)
            return np.array(shaped[:, int(start):int(stop)], dtype=np.float32, copy=True)

    def close(self) -> None:
        with self._lock:
            if self._active_mmap is not None:
                _close_memmap(self._active_mmap)
            self._active_mmap = None
            self._active_shard_id = None
            self._closed = True

    def __enter__(self) -> "PackedSignalSource":
        if self._closed:
            raise RuntimeError("packed signal source is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _file_state(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return int(stat.st_size), int(stat.st_mtime_ns)


def _safe_packed_artifact(root: Path, relative: object, suffix: str) -> Path:
    value = Path(str(relative))
    if value.is_absolute() or ".." in value.parts or value.suffix.lower() != suffix:
        raise ValueError("packed signal artifact path is unsafe")
    resolved_root = root.resolve()
    resolved = (root / value).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError("packed signal artifact escapes bundle root") from error
    if not resolved.is_file():
        raise ValueError("packed signal artifact is missing")
    return resolved


def _canonical_packed_union(
    record_identities: Sequence[tuple[str, str]], indices: Sequence[int]
) -> str:
    values = [
        f"{record_identities[index][0]}\0{record_identities[index][1]}"
        for index in sorted(indices)
    ]
    raw = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _authenticate_packed_resume_evidence(
    root: Path,
    *,
    scope_mode: str,
    snapshot: object,
    shards_raw: Sequence[Mapping[str, object]],
    record_count: int,
    resolved_paths: set[Path],
    tracked: dict[Path, tuple[tuple[int, int], str]],
) -> dict[str, str]:
    """Strictly bind a resumed bundle to closed shards and its preserved orphan."""

    if not isinstance(snapshot, dict) or "resume" not in snapshot:
        return {}
    evidence = snapshot["resume"]
    required = {
        "schema_version", "completed_closed_records", "closed_shards",
        "orphan_path", "orphan_sha256", "orphan_size_bytes",
        "closed_signal_content_reverified", "reverification_method",
    }
    strict_contract = isinstance(evidence, dict) and (
        evidence.get("closed_signal_content_reverified") is True
        and evidence.get("reverification_method")
        == "current_causal_edf_reader_sha256_per_record"
    )
    fast_contract = isinstance(evidence, dict) and (
        evidence.get("closed_signal_content_reverified") is False
        and evidence.get("reverification_method")
        == "checkpoint_shard_sha256_plus_single_pass_edf_header_metadata_v1"
    )
    if (
        scope_mode != "complete_official"
        or not isinstance(evidence, dict)
        or set(evidence) != required
        or evidence.get("schema_version") != "packed_signal_resume_v1"
        or not (strict_contract or fast_contract)
    ):
        raise ValueError("packed signal resume evidence schema/scope is invalid")
    closed = evidence.get("closed_shards")
    completed = evidence.get("completed_closed_records")
    if (
        not isinstance(closed, list)
        or len(closed) >= len(shards_raw)
        or isinstance(completed, bool)
        or not isinstance(completed, int)
        or not 0 <= completed < record_count
    ):
        raise ValueError("packed signal resume closed coverage is invalid")
    if any(not isinstance(row, dict) or row != dict(shards_raw[index]) for index, row in enumerate(closed)):
        raise ValueError("packed signal resume closed shard descriptors disagree")
    if sum(int(row["records"]) for row in closed) != completed:
        raise ValueError("packed signal resume closed record count disagrees")
    expected_orphan = f"packed/orphan_signals-{len(closed):03d}.raw"
    orphan_relative = str(evidence.get("orphan_path", ""))
    orphan_sha = str(evidence.get("orphan_sha256", "")).lower()
    orphan_size = evidence.get("orphan_size_bytes")
    if (
        orphan_relative != expected_orphan
        or len(orphan_sha) != 64
        or any(value not in "0123456789abcdef" for value in orphan_sha)
        or isinstance(orphan_size, bool)
        or not isinstance(orphan_size, int)
        or orphan_size < 0
    ):
        raise ValueError("packed signal resume orphan descriptor is invalid")
    orphan_path = _safe_packed_artifact(root, orphan_relative, ".raw")
    if orphan_path in resolved_paths:
        raise ValueError("packed signal resume orphan aliases another artifact")
    resolved_paths.add(orphan_path)
    state = _file_state(orphan_path)
    digest, size = _stream_file_sha256(orphan_path)
    if digest != orphan_sha or size != orphan_size:
        raise ValueError("packed signal resume orphan fingerprint mismatch")
    tracked[orphan_path] = (state, digest)
    return {orphan_relative: digest}


def load_packed_signal_source(
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    record_identities: Sequence[tuple[str, str]],
    record_durations_seconds: Mapping[str, float],
    expected_record_indices: set[int],
    expected_patient_codes: Mapping[str, int] | None = None,
    max_open_mmaps: int = 32,
    scope_mode: str = "complete_official",
    expected_builder_code_sha256: Mapping[str, str] | None = None,
) -> PackedSignalSource:
    """Authenticate a packed whole-record bundle before opening any live shard."""

    if isinstance(max_open_mmaps, bool) or not isinstance(max_open_mmaps, int) or max_open_mmaps < 1:
        raise ValueError("packed signal mmap limit must be a positive integer")
    path = Path(manifest_path)
    manifest_state = _file_state(path)
    raw = path.read_bytes()
    expected_digest = _full_sha256(expected_manifest_sha256, "packed manifest SHA-256")
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("packed signal manifest fingerprint mismatch")
    payload = json.loads(raw.decode("utf-8"))
    if json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8") != raw:
        raise ValueError("packed signal manifest must be canonical JSON")
    required = {
        "schema_version", "scope", "promotable", "source_split",
        "sample_rate_hz", "channels", "max_shard_bytes", "record_count",
        "record_union_sha256", "index_columns", "shards", "source_index",
        "source_snapshot", "config", "artifacts_sha256", "disk_preflight",
        "resource", "elapsed_seconds",
    }
    scope_contracts = {
        "complete_official": "non_promotable_diagnostic_packed_signals_v1",
        "prefix_official": "non_promotable_diagnostic_packed_signals_prefix_smoke_v1",
        "synthetic": "synthetic_packed_signals_test_fixture_v1",
    }
    if scope_mode not in scope_contracts:
        raise ValueError("packed signal loader scope mode is invalid")
    allowed_scopes = {scope_contracts[scope_mode]}
    if (
        not isinstance(payload, dict)
        or set(payload) != required
        or payload.get("schema_version") != "packed_signal_shards_v1"
        or payload.get("scope") not in allowed_scopes
        or payload.get("promotable") is not False
        or payload.get("source_split") != "train"
    ):
        raise ValueError("packed signal manifest schema/scope is invalid")
    channels = int(payload["channels"])
    sample_rate = int(payload["sample_rate_hz"])
    max_shard_bytes = int(payload["max_shard_bytes"])
    if channels != 8 or sample_rate != 50:
        raise ValueError("packed signal channels/sample rate are invalid")
    if max_shard_bytes <= 0 or max_shard_bytes > 256 * 1024 * 1024:
        raise ValueError("packed signal shard size limit is invalid")
    root = path.parent
    descriptors = payload.get("index_columns")
    if not isinstance(descriptors, dict) or set(descriptors) != set(_PACKED_INDEX_DTYPES):
        raise ValueError("packed signal index schema is invalid")
    resolved_paths: set[Path] = {path.resolve()}
    columns: dict[str, np.ndarray] = {}
    tracked: dict[Path, tuple[tuple[int, int], str]] = {}
    try:
        count = None
        for name, dtype in _PACKED_INDEX_DTYPES.items():
            descriptor = descriptors[name]
            if not isinstance(descriptor, dict) or set(descriptor) != {
                "path", "sha256", "size_bytes", "dtype", "shape"
            }:
                raise ValueError("packed signal index descriptor schema is invalid")
            index_path = _safe_packed_artifact(root, descriptor["path"], ".npy")
            if index_path in resolved_paths:
                raise ValueError("packed signal artifact alias is forbidden")
            resolved_paths.add(index_path)
            state = _file_state(index_path)
            digest, size = _stream_file_sha256(index_path)
            if digest != descriptor["sha256"] or size != int(descriptor["size_bytes"]):
                raise ValueError("packed signal index fingerprint mismatch")
            array = np.load(index_path, mmap_mode="r", allow_pickle=False)
            if not isinstance(array, np.memmap):
                raise ValueError("packed signal index must be mmap-compatible")
            try:
                expected_shape = tuple(int(value) for value in descriptor["shape"])
                if array.dtype != dtype or array.dtype.str != descriptor["dtype"]:
                    raise ValueError("packed signal index dtype mismatch")
                if array.shape != expected_shape:
                    raise ValueError("packed signal index shape mismatch")
                rows = int(array.shape[0])
                if name != "lead_mask" and array.ndim != 1:
                    raise ValueError("packed signal index columns must be one-dimensional")
                if name == "lead_mask" and array.shape != (rows, channels):
                    raise ValueError("packed signal lead_mask shape mismatch")
                count = rows if count is None else count
                if rows != count:
                    raise ValueError("packed signal index columns are misaligned")
                # The packed index is only a few columns x candidate-bearing
                # records (4,282 in the official plan).  Copying one column at
                # a time keeps exactly one mmap live and avoids dangling views.
                columns[name] = np.array(array, copy=True)
            finally:
                _close_memmap(array)
            tracked[index_path] = (state, digest)
        if count != int(payload["record_count"]):
            raise ValueError("packed signal record count mismatch")
        if not np.isin(columns["lead_mask"], (0, 1)).all() or np.any(
            np.sum(columns["lead_mask"], axis=1) < 1
        ):
            raise ValueError("packed signal lead mask must be finite binary and nonempty")
        record_codes = np.asarray(columns["record_code"], dtype=np.int64)
        if record_codes.size and (
            np.any(np.diff(record_codes) <= 0)
            or int(record_codes.min()) < 0
            or int(record_codes.max()) >= len(record_identities)
        ):
            raise ValueError("packed signal record identity/order is invalid")
        actual_indices = {int(value) for value in record_codes.tolist()}
        if actual_indices != set(expected_record_indices):
            raise ValueError("packed signal record union mismatch")
        if payload["record_union_sha256"] != _canonical_packed_union(
            record_identities, sorted(actual_indices)
        ):
            raise ValueError("packed signal record union fingerprint mismatch")
        patient_names = sorted({patient for patient, _ in record_identities})
        patient_code = (
            {patient: index for index, patient in enumerate(patient_names)}
            if expected_patient_codes is None else dict(expected_patient_codes)
        )
        if set(patient_names) - set(patient_code):
            raise ValueError("packed signal expected patient-code mapping is incomplete")
        expected_patient_codes = np.asarray([
            patient_code[record_identities[index][0]] for index in record_codes
        ], dtype="<u2")
        if not np.array_equal(columns["patient_code"], expected_patient_codes):
            raise ValueError("packed signal patient identity mismatch")
        shards_raw = payload.get("shards")
        if not isinstance(shards_raw, list) or not shards_raw:
            raise ValueError("packed signal shards are missing")
        shards: dict[int, tuple[Path, int, tuple[int, int]]] = {}
        for expected_id, descriptor in enumerate(shards_raw):
            if not isinstance(descriptor, dict) or set(descriptor) != {
                "shard_id", "path", "sha256", "size_bytes", "records"
            } or descriptor["shard_id"] != expected_id:
                raise ValueError("packed signal shard schema/order is invalid")
            shard_path = _safe_packed_artifact(root, descriptor["path"], ".raw")
            if shard_path in resolved_paths:
                raise ValueError("packed signal artifact alias is forbidden")
            resolved_paths.add(shard_path)
            state = _file_state(shard_path)
            digest, size = _stream_file_sha256(shard_path)
            if digest != descriptor["sha256"] or size != int(descriptor["size_bytes"]):
                raise ValueError("packed signal shard fingerprint mismatch")
            if size <= 0 or size % 4 or size > max_shard_bytes:
                raise ValueError("packed signal shard bounds/size are invalid")
            if isinstance(descriptor["records"], bool) or not isinstance(descriptor["records"], int) or descriptor["records"] < 1:
                raise ValueError("packed signal shard record count is invalid")
            scan = np.memmap(shard_path, dtype="<f4", mode="r", shape=(size // 4,))
            try:
                for start in range(0, scan.size, 1_048_576):
                    if not bool(np.isfinite(scan[start:start + 1_048_576]).all()):
                        raise ValueError("packed signal shard contains nonfinite values")
            finally:
                _close_memmap(scan)
            shards[expected_id] = (shard_path, size, state)
            tracked[shard_path] = (state, digest)
        source_descriptor = payload.get("source_index")
        if not isinstance(source_descriptor, dict) or set(source_descriptor) != {
            "path", "sha256", "records"
        } or int(source_descriptor["records"]) != count:
            raise ValueError("packed signal source index schema is invalid")
        source_path = _safe_packed_artifact(root, source_descriptor["path"], ".json")
        if source_path in resolved_paths:
            raise ValueError("packed signal artifact alias is forbidden")
        resolved_paths.add(source_path)
        source_state = _file_state(source_path)
        source_raw = source_path.read_bytes()
        source_digest = hashlib.sha256(source_raw).hexdigest()
        if source_digest != source_descriptor["sha256"]:
            raise ValueError("packed signal source index fingerprint mismatch")
        source_rows = json.loads(source_raw.decode("utf-8"))
        if json.dumps(source_rows, sort_keys=True, separators=(",", ":")).encode("utf-8") != source_raw:
            raise ValueError("packed signal source index must be canonical JSON")
        if not isinstance(source_rows, list) or len(source_rows) != count:
            raise ValueError("packed signal source index row count mismatch")
        tracked[source_path] = (source_state, source_digest)
        shard_ids = np.asarray(columns["shard_id"], dtype=np.int64)
        offsets = np.asarray(columns["byte_offset"], dtype=np.uint64)
        samples = np.asarray(columns["samples"], dtype=np.uint64)
        if np.any(samples < 1) or np.any(shard_ids < 0) or np.any(shard_ids >= len(shards)):
            raise ValueError("packed signal index bounds are invalid")
        locations: dict[tuple[str, str], _PackedRecordLocation] = {}
        lead_masks: dict[tuple[str, str], np.ndarray] = {}
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for row, record_index in enumerate(record_codes.tolist()):
            identity = record_identities[int(record_index)]
            duration = float(record_durations_seconds[identity[1]])
            expected_samples = duration * sample_rate
            if not np.isfinite(expected_samples) or expected_samples != round(expected_samples):
                raise ValueError("packed signal record duration/sample rate mismatch")
            if int(samples[row]) != int(round(expected_samples)):
                raise ValueError("packed signal record sample count mismatch")
            offset = int(offsets[row])
            stop = offset + channels * int(samples[row]) * 4
            shard_id = int(shard_ids[row])
            if offset % 4 or stop > shards[shard_id][1]:
                raise ValueError("packed signal record bounds/alignment are invalid")
            by_shard.setdefault(shard_id, []).append((offset, stop))
            locations[identity] = _PackedRecordLocation(shard_id, offset, int(samples[row]))
            lead_masks[identity] = np.asarray(columns["lead_mask"][row], dtype=np.float32)
            source_row = source_rows[row]
            if not isinstance(source_row, dict) or set(source_row) != {
                "patient_code", "record_code", "patient_id", "record_id",
                "edf_sha256", "samples", "lead_mask", "shard_id", "byte_offset",
            }:
                raise ValueError("packed signal source index row schema is invalid")
            if (
                source_row["patient_code"] != int(columns["patient_code"][row])
                or source_row["record_code"] != int(record_index)
                or source_row["patient_id"] != identity[0]
                or source_row["record_id"] != identity[1]
                or source_row["samples"] != int(samples[row])
                or source_row["lead_mask"] != columns["lead_mask"][row].tolist()
                or source_row["shard_id"] != shard_id
                or source_row["byte_offset"] != offset
                or len(str(source_row["edf_sha256"])) != 64
                or any(value not in "0123456789abcdef" for value in str(source_row["edf_sha256"]).lower())
            ):
                raise ValueError("packed signal source index disagrees with fixed columns")
        for ranges in by_shard.values():
            ordered = sorted(ranges)
            if any(current[0] < previous[1] for previous, current in zip(ordered, ordered[1:])):
                raise ValueError("packed signal record ranges overlap")
        if set(by_shard) != set(shards):
            raise ValueError("packed signal contains an unreferenced shard")
        for shard_index, ranges in by_shard.items():
            ordered = sorted(ranges)
            if (
                len(ordered) != int(shards_raw[shard_index]["records"])
                or ordered[0][0] != 0
                or ordered[-1][1] != shards[shard_index][1]
                or any(current[0] != previous[1] for previous, current in zip(ordered, ordered[1:]))
            ):
                raise ValueError("packed signal shard record coverage is not dense")
        snapshot = payload.get("source_snapshot")
        resume_artifacts = _authenticate_packed_resume_evidence(
            root,
            scope_mode=scope_mode,
            snapshot=snapshot,
            shards_raw=shards_raw,
            record_count=int(count),
            resolved_paths=resolved_paths,
            tracked=tracked,
        )
        for tracked_path, (state, digest) in tracked.items():
            if _file_state(tracked_path) != state or _stream_file_sha256(tracked_path)[0] != digest:
                raise RuntimeError("packed signal artifact changed during validation")
        if _file_state(path) != manifest_state or hashlib.sha256(path.read_bytes()).hexdigest() != expected_digest:
            raise RuntimeError("packed signal manifest changed during validation")
        artifact_hashes = payload.get("artifacts_sha256")
        if not isinstance(artifact_hashes, dict):
            raise ValueError("packed signal artifact hash map is invalid")
        expected_artifacts = {
            str(descriptor["path"]): str(descriptor["sha256"])
            for descriptor in descriptors.values()
        }
        expected_artifacts[str(source_descriptor["path"])] = source_digest
        expected_artifacts.update({str(row["path"]): str(row["sha256"]) for row in shards_raw})
        expected_artifacts.update(resume_artifacts)
        if artifact_hashes != expected_artifacts:
            raise ValueError("packed signal artifact hash map is incomplete")
        resource = payload.get("resource")
        resource_keys = {
            "rss_start_bytes", "rss_end_bytes", "sampled_peak_rss_bytes",
            "sampled_peak_rss_delta_bytes", "rss_measurement",
            "max_sampled_peak_rss_delta_bytes", "passed",
        }
        if not isinstance(resource, dict) or set(resource) != resource_keys:
            raise ValueError("packed signal resource gate evidence is missing or failed")
        numeric_resource = (
            "rss_start_bytes", "rss_end_bytes", "sampled_peak_rss_bytes",
            "sampled_peak_rss_delta_bytes", "max_sampled_peak_rss_delta_bytes",
        )
        if any(
            isinstance(resource[name], bool) or not isinstance(resource[name], int) or resource[name] < 0
            for name in numeric_resource
        ) or resource["rss_measurement"] not in {
            "psutil_sampled_process_rss_10ms",
            "psutil_sampled_process_rss_10ms_two_phase",
            "psutil_sampled_process_rss_10ms_official_parent_plus_two_phase",
            "psutil_sampled_process_rss_10ms_official_parent_fast_single_pass",
        } or (
            scope_mode != "synthetic"
            and resource["rss_measurement"] not in {
                "psutil_sampled_process_rss_10ms_official_parent_plus_two_phase",
                "psutil_sampled_process_rss_10ms_official_parent_fast_single_pass",
            }
        ):
            raise ValueError("packed signal resource evidence types/measurement are invalid")
        expected_delta = max(0, resource["sampled_peak_rss_bytes"] - resource["rss_start_bytes"])
        if (
            resource["sampled_peak_rss_delta_bytes"] != expected_delta
            or resource["sampled_peak_rss_bytes"] < resource["rss_start_bytes"]
            or resource["sampled_peak_rss_bytes"] < resource["rss_end_bytes"]
            or resource["passed"] is not (
                expected_delta <= resource["max_sampled_peak_rss_delta_bytes"]
            )
            or resource["passed"] is not True
        ):
            raise ValueError("packed signal resource gate evidence is missing or failed")
        config = payload.get("config")
        if not isinstance(config, dict) or set(config) != {
            "sample_rate_hz", "channels", "max_shard_bytes",
            "max_sampled_peak_rss_delta_bytes", "max_open_mmaps",
            "min_free_margin_bytes",
        } or (
            config["sample_rate_hz"] != sample_rate
            or config["channels"] != channels
            or config["max_shard_bytes"] != max_shard_bytes
            or config["max_sampled_peak_rss_delta_bytes"]
            != resource["max_sampled_peak_rss_delta_bytes"]
        ):
            raise ValueError("packed signal config evidence is invalid")
        disk = payload.get("disk_preflight")
        if not isinstance(disk, dict) or set(disk) != {
            "estimated_signal_bytes", "required_free_bytes", "observed_free_bytes", "passed"
        } or disk.get("passed") is not True:
            raise ValueError("packed signal disk preflight evidence is missing or failed")
        if (
            disk["estimated_signal_bytes"] != sum(size for _path, size, _state in shards.values())
            or disk["required_free_bytes"]
            != disk["estimated_signal_bytes"] + config["min_free_margin_bytes"]
            or disk["observed_free_bytes"] < disk["required_free_bytes"]
            or (
                "resume" in snapshot
                and disk["observed_free_bytes"]
                < disk["required_free_bytes"]
                + int(snapshot["resume"]["orphan_size_bytes"])
            )
        ):
            raise ValueError("packed signal disk preflight arithmetic is invalid")
        if not isinstance(snapshot, dict):
            raise ValueError("packed signal source snapshot is invalid")
        code_paths = {
            "preparer": Path(__file__).resolve().parents[1]
            / "prepare_tusz_convnext1d_nested_store.py",
            "core": Path(__file__).resolve(),
            "nested_loader": Path(__file__).resolve().with_name(
                "convnext1d_nested_store.py"
            ),
        }
        expected_code_sha256 = {
            name: hashlib.sha256(code_path.read_bytes()).hexdigest()
            for name, code_path in code_paths.items()
        }
        if expected_builder_code_sha256 is None:
            accepted_builder_code_sha256 = expected_code_sha256
        else:
            if (
                not isinstance(expected_builder_code_sha256, Mapping)
                or set(expected_builder_code_sha256) != set(code_paths)
            ):
                raise ValueError("packed signal builder code provenance override is invalid")
            accepted_builder_code_sha256 = {
                name: _full_sha256(
                    expected_builder_code_sha256[name],
                    f"packed signal {name} builder code SHA-256",
                )
                for name in sorted(code_paths)
            }
        official_snapshot_keys = {
            "candidate_plan_manifest_sha256", "columnar_schema_sha256",
            "columnar_records_sha256", "columnar_patients_sha256",
            "columnar_record_code_sha256", "record_union_count",
            "smoke_prefix_records", "full_record_union_count",
            "train_audit_sha256", "train_durations_sha256", "edf_root",
            "source_split", "code_sha256",
        }
        if "resume" in snapshot:
            official_snapshot_keys.add("resume")
        official_count_contract_invalid = (
            count != 4282
            or snapshot.get("record_union_count") != 4282
            or snapshot.get("full_record_union_count") != 4282
            or snapshot.get("smoke_prefix_records") is not None
        ) if scope_mode == "complete_official" else (
            snapshot.get("record_union_count") != 4282
            or snapshot.get("full_record_union_count") != 4282
            or snapshot.get("smoke_prefix_records") != count
        )
        if scope_mode != "synthetic" and (
            set(snapshot) != official_snapshot_keys
            or
            snapshot.get("source_split") != "train"
            or snapshot.get("candidate_plan_manifest_sha256")
            != "dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702"
            or snapshot.get("columnar_schema_sha256")
            != "5021493c578fdb702e81542be9002133de0a2ebfb4d347d7f11c82ced3fbdd81"
            or snapshot.get("columnar_records_sha256")
            != "7c23839eb5a4a8e544fb7b9c86837468e83233372c70918c7644d4580dc6eaf5"
            or snapshot.get("columnar_patients_sha256")
            != "2ca444390496af648629a1ece199d86448b7efe5ebf1ac5f3d9dca3655cb779e"
            or snapshot.get("columnar_record_code_sha256")
            != "03ef3c8bd63dbb2d194678e5b47d6001cae8c784349214c9dde4ba65ef1d391c"
            or snapshot.get("train_audit_sha256")
            != "1e4a1062fc137953e8274cab6915eca7462db553b8945d58af943ca00a9aa1c8"
            or snapshot.get("train_durations_sha256")
            != "f41ea429ae61c01e499973fe7eada72af48c5e535fff50125f1701e87c89cc53"
            or official_count_contract_invalid
            or snapshot.get("code_sha256") != accepted_builder_code_sha256
            or os.path.normcase(os.path.normpath(str(snapshot.get("edf_root", ""))))
            != os.path.normcase(os.path.normpath(
                r"\\192.168.31.24\home\TUH_EEG\TUSZ\v2.0.6\edf"
            ))
        ):
            raise ValueError("packed signal complete official union provenance is invalid")
        elapsed = payload.get("elapsed_seconds")
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("packed signal elapsed time is invalid")
    finally:
        # Each validation mmap is closed in its own narrow try/finally above.
        # This outer guard intentionally owns no handles.
        pass
    return PackedSignalSource(locations, lead_masks, shards, channels)


@dataclass(frozen=True)
class CandidateStoreProvenance:
    dataset_id: str
    dataset_sha256: str
    record_universe_sha256: str
    event_truth_sha256: str
    candidate_generator_id: str
    candidate_generator_sha256: str
    signal_content_sha256: str
    candidate_axis_sha256: str
    timeline_sha256: str
    model_input_contract_sha256: str

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.candidate_generator_id:
            raise ValueError("dataset and candidate generator IDs must be nonempty")
        for field in (
            "dataset_sha256", "record_universe_sha256", "event_truth_sha256",
            "candidate_generator_sha256",
            "signal_content_sha256", "candidate_axis_sha256", "timeline_sha256",
            "model_input_contract_sha256",
        ):
            object.__setattr__(self, field, _full_sha256(getattr(self, field), field))


def _safe_store_path(root: Path, relative: object) -> Path:
    value = Path(str(relative))
    if value.is_absolute() or ".." in value.parts or value.suffix.lower() != ".npy":
        raise ValueError("signal_path must be a safe relative .npy path")
    resolved_root = root.resolve()
    resolved = (root / value).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError("signal_path escapes the candidate store root") from error
    if not resolved.is_file():
        raise ValueError(f"signal_path does not exist: {value}")
    return resolved


def _stream_file_sha256(path: Path, chunk_bytes: int = 1024 * 1024) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def snapshot_execution_sources(paths: Sequence[str | Path]) -> dict[str, str]:
    return {str(Path(path).resolve()): _stream_file_sha256(Path(path).resolve())[0]
            for path in paths}


def assert_execution_sources_unchanged(snapshot: Mapping[str, str]) -> None:
    for raw_path, expected in snapshot.items():
        path = Path(raw_path)
        if not path.is_file() or _stream_file_sha256(path)[0] != expected:
            raise RuntimeError(f"formal execution source drift detected: {path.name}")


def _formal_execution_source_paths() -> tuple[Path, ...]:
    root = Path(__file__).resolve().parents[2]
    return (
        Path(__file__).resolve(),
        root / "Seizure_Detection/train_tusz_convnext1d_confirmation.py",
        root / "tests/test_tusz_convnext1d_confirmation.py",
        root / "docs/convnext1d_confirmation_design.md",
        Path(__file__).with_name("nested_validation.py"),
        Path(__file__).with_name("metrics.py"),
        Path(__file__).with_name("postprocessing.py"),
        Path(__file__).with_name("convnext1d_nested_store.py"),
    )


def _validate_memmap_finite(recording: np.ndarray, chunk_samples: int = 65_536) -> None:
    """Bound temporary memory while validating a possibly large record mmap."""

    for start in range(0, recording.shape[1], chunk_samples):
        if not bool(np.isfinite(recording[:, start : start + chunk_samples]).all()):
            raise ValueError("recording samples must be finite")


# Columnar v2 is the only candidate-store contract; v1 row JSON is rejected.
_CANDIDATE_COLUMN_DTYPES: Mapping[str, np.dtype] = {
    "record_index": np.dtype("int32"),
    "end_sample": np.dtype("int64"),
    "start_seconds": np.dtype("float64"),
    "label": np.dtype("uint8"),
    "artifact_probability": np.dtype("float32"),
    "timeline_index": np.dtype("int64"),
    "xgb_oof_outer_fold_id": np.dtype("int8"),
}
_TIMELINE_COLUMN_DTYPES: Mapping[str, np.dtype] = {
    "record_index": np.dtype("int32"),
    "issuance_seconds": np.dtype("float64"),
    "label": np.dtype("uint8"),
    "artifact_probability": np.dtype("float32"),
    "candidate_index": np.dtype("int64"),
}


def _close_memmap(array: np.ndarray) -> None:
    mmap = getattr(array, "_mmap", None)
    if mmap is not None and not mmap.closed:
        mmap.close()


def _open_column_group(
    root: Path,
    descriptors: object,
    expected_dtypes: Mapping[str, np.dtype],
    opened_memmaps: list[np.memmap],
) -> tuple[dict[str, np.memmap], list[dict[str, object]], int]:
    if not isinstance(descriptors, dict) or set(descriptors) != set(expected_dtypes):
        raise ValueError("column descriptor schema mismatch")
    arrays: dict[str, np.memmap] = {}
    file_rows: list[dict[str, object]] = []
    length: int | None = None
    for name in sorted(expected_dtypes):
        relative = descriptors[name]
        column_path = _safe_store_path(root, relative)
        digest, size = _stream_file_sha256(column_path)
        stat_after_hash = column_path.stat()
        try:
            array = np.load(column_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(f"invalid {name} column array") from error
        if not isinstance(array, np.memmap):
            raise ValueError(f"{name} column must be mmap-compatible")
        opened_memmaps.append(array)
        if array.ndim != 1:
            raise ValueError(f"{name} column must be one-dimensional")
        if array.dtype != expected_dtypes[name]:
            raise ValueError(
                f"{name} column dtype must be {expected_dtypes[name].name}"
            )
        if length is None:
            length = int(array.size)
        elif array.size != length:
            raise ValueError("column lengths disagree")
        arrays[name] = array
        file_rows.append({
            "column": name,
            "path": str(relative).replace("\\", "/"),
            "sha256": digest,
            "size_bytes": size,
            "dtype": array.dtype.name,
            "shape": [int(array.size)],
        })
        digest_after, size_after = _stream_file_sha256(column_path)
        stat_after_validation = column_path.stat()
        if (
            digest_after != digest or size_after != size
            or stat_after_validation.st_mtime_ns != stat_after_hash.st_mtime_ns
            or stat_after_validation.st_size != stat_after_hash.st_size
        ):
            raise ValueError(f"{name} column changed during validation")
    return arrays, file_rows, int(length or 0)


def _column_axis_sha256(file_rows: Sequence[Mapping[str, object]]) -> str:
    return _manifest_structure_sha256({"files": list(file_rows)})


def _record_slices(record_index: np.ndarray, record_count: int) -> tuple[slice, ...]:
    """Build O(records) slice metadata without materialising row dictionaries."""

    slices: list[slice] = []
    cursor = 0
    length = int(record_index.size)
    for expected in range(record_count):
        start = cursor
        while cursor < length and int(record_index[cursor]) == expected:
            cursor += 1
        slices.append(slice(start, cursor))
        if cursor < length and int(record_index[cursor]) < expected:
            raise ValueError("record_index columns must be grouped in record order")
    if cursor != length:
        raise ValueError("record_index is outside the declared record universe")
    return tuple(slices)


class CandidateTable(Sequence[Mapping[str, object]]):
    """Lazy row view over fixed-dtype candidate memmap columns."""

    def __init__(
        self,
        columns: Mapping[str, np.memmap],
        record_identities: Sequence[tuple[str, str]],
    ) -> None:
        self.columns = dict(columns)
        self.record_identities = tuple(record_identities)
        self.record_slices = _record_slices(
            self.columns["record_index"], len(self.record_identities)
        )

    def __len__(self) -> int:
        return int(self.columns["record_index"].size)

    def __getitem__(self, index: int | slice) -> Mapping[str, object] | list[Mapping[str, object]]:
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(position)
        record_index = int(self.columns["record_index"][position])
        patient_id, record_id = self.record_identities[record_index]
        return {
            "patient_id": patient_id,
            "record_id": record_id,
            "end_sample": int(self.columns["end_sample"][position]),
            "start_seconds": float(self.columns["start_seconds"][position]),
            "label": int(self.columns["label"][position]),
            "artifact_probability": float(self.columns["artifact_probability"][position]),
            "timeline_index": int(self.columns["timeline_index"][position]),
            "xgb_oof_outer_fold_id": int(
                self.columns["xgb_oof_outer_fold_id"][position]
            ),
        }

    @property
    def nbytes(self) -> int:
        return sum(int(array.nbytes) for array in self.columns.values())


class TimelineTable(Sequence[Mapping[str, object]]):
    """Lazy complete-window timeline with precomputed per-record slices."""

    def __init__(
        self,
        columns: Mapping[str, np.memmap],
        record_identities: Sequence[tuple[str, str]],
    ) -> None:
        self.columns = dict(columns)
        self.record_identities = tuple(record_identities)
        self.record_slices = _record_slices(
            self.columns["record_index"], len(self.record_identities)
        )

    def __len__(self) -> int:
        return int(self.columns["record_index"].size)

    def __getitem__(self, index: int | slice) -> Mapping[str, object] | list[Mapping[str, object]]:
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(position)
        record_index = int(self.columns["record_index"][position])
        patient_id, record_id = self.record_identities[record_index]
        candidate_index = int(self.columns["candidate_index"][position])
        return {
            "patient_id": patient_id,
            "record_id": record_id,
            "issuance_seconds": float(self.columns["issuance_seconds"][position]),
            "label": int(self.columns["label"][position]),
            "artifact_probability": float(self.columns["artifact_probability"][position]),
            "candidate_index": None if candidate_index < 0 else candidate_index,
        }

    @property
    def nbytes(self) -> int:
        return sum(int(array.nbytes) for array in self.columns.values())


@dataclass(frozen=True)
class CandidateStore:
    """Validated v2 metadata plus signal/candidate/timeline read-only memmaps."""

    path: Path
    provenance: "SourceProvenance"
    store_provenance: CandidateStoreProvenance
    sample_rate_hz: int
    channels: int
    history_seconds: int
    local_seconds: tuple[int, int]
    window_seconds: float
    recordings: Mapping[tuple[str, str], np.ndarray]
    lead_masks: Mapping[tuple[str, str], np.ndarray]
    candidates: CandidateTable
    timeline: TimelineTable
    record_durations_seconds: Mapping[str, float]
    record_patient_ids: Mapping[str, str]
    true_events: tuple[Interval, ...]
    record_identities: tuple[tuple[str, str], ...]

    @property
    def labels(self) -> np.ndarray:
        return np.asarray(self.candidates.columns["label"])

    @property
    def patient_ids(self) -> np.ndarray:
        record_index = np.asarray(self.candidates.columns["record_index"])
        owners = np.asarray([item[0] for item in self.record_identities])
        return owners[record_index]

    @property
    def record_ids(self) -> np.ndarray:
        record_index = np.asarray(self.candidates.columns["record_index"])
        records = np.asarray([item[1] for item in self.record_identities])
        return records[record_index]

    @property
    def starts_seconds(self) -> np.ndarray:
        return np.asarray(self.candidates.columns["start_seconds"])

    @property
    def artifact_probabilities(self) -> np.ndarray:
        return np.asarray(self.candidates.columns["artifact_probability"])

    def dataset(self) -> CandidateSequenceDataset:
        dataset = CandidateSequenceDataset(
            self.recordings,
            self.candidates,
            history_samples=self.sample_rate_hz * self.history_seconds,
            channels=self.channels,
            lead_masks=self.lead_masks,
        )
        dataset.additional_mmaps = tuple(self.candidates.columns.values()) + tuple(
            self.timeline.columns.values()
        )
        return dataset

    @property
    def open_mmap_count(self) -> int:
        if isinstance(self.recordings, PackedSignalSource):
            signal_open = self.recordings.open_mmap_count
            arrays: list[np.ndarray] = []
        else:
            signal_open = 0
            arrays = list(self.recordings.values())
        arrays.extend(self.candidates.columns.values())
        arrays.extend(self.timeline.columns.values())
        return signal_open + sum(
            isinstance(array, np.memmap)
            and getattr(array, "_mmap", None) is not None
            and not array._mmap.closed
            for array in arrays
        )

    def close(self) -> None:
        seen: set[int] = set()
        if isinstance(self.recordings, PackedSignalSource):
            self.recordings.close()
            arrays: list[np.ndarray] = []
        else:
            arrays = list(self.recordings.values())
        arrays.extend(self.candidates.columns.values())
        arrays.extend(self.timeline.columns.values())
        for array in arrays:
            if id(array) not in seen:
                _close_memmap(array)
                seen.add(id(array))

    def __enter__(self) -> "CandidateStore":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _validate_binary_column(array: np.ndarray, field: str) -> None:
    for start in range(0, array.size, 65_536):
        if not np.isin(array[start : start + 65_536], [0, 1]).all():
            raise ValueError(f"{field} must be binary")


def _load_candidate_store_v2_impl(
    path: str | Path,
    validated_manifest: "ValidatedFoldManifest",
    expected_provenance: Mapping[str, object],
    opened_memmaps: list[np.memmap],
    max_open_mmaps: int,
    payload_override: Mapping[str, object] | None = None,
    validate_global_xgb_assignment: bool = True,
    allow_signal_without_candidates: bool = False,
) -> CandidateStore:
    path = Path(path)
    if payload_override is None and path.name != "candidate_store.json":
        raise ValueError("candidate store metadata must be named candidate_store.json")
    payload = (json.loads(path.read_text(encoding="utf-8"))
               if payload_override is None else dict(payload_override))
    required = {
        "schema_version", "source_split", "manifest_sha256", "sample_rate_hz",
        "channels", "history_seconds", "local_seconds", "window_seconds",
        "records", "candidate_columns", "timeline_columns", "provenance",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("candidate store top-level schema mismatch")
    if payload["schema_version"] != "convnext1d_candidate_store_v2":
        raise ValueError("unsupported candidate store schema_version; only columnar v2 is accepted")
    if not isinstance(validated_manifest, ValidatedFoldManifest):
        raise TypeError("candidate store requires a locally validated fold manifest")
    _assert_manifest_not_modified(validated_manifest)
    provenance = SourceProvenance(
        source_split=str(payload["source_split"]),
        manifest_sha256=str(payload["manifest_sha256"]),
    )
    if provenance.manifest_sha256 != validated_manifest.sha256:
        raise ValueError("candidate store manifest SHA-256 mismatch")
    if not isinstance(payload["provenance"], dict):
        raise ValueError("candidate store provenance must be an object")
    try:
        store_provenance = CandidateStoreProvenance(**payload["provenance"])
        externally_expected = CandidateStoreProvenance(**dict(expected_provenance))
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid external provenance contract: {error}") from error
    if store_provenance != externally_expected:
        raise ValueError("candidate store does not match external provenance binding")
    sample_rate = int(payload["sample_rate_hz"])
    channels = int(payload["channels"])
    history_seconds = int(payload["history_seconds"])
    local_seconds = tuple(int(value) for value in payload["local_seconds"])
    window_seconds = float(payload["window_seconds"])
    ConvNeXt1DConfig(
        channels=channels, sample_rate_hz=sample_rate,
        history_seconds=history_seconds, local_seconds=local_seconds,
    )
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive")
    if not isinstance(payload["records"], list) or not payload["records"]:
        raise ValueError("candidate store records must be a nonempty list")
    if max_open_mmaps < len(_CANDIDATE_COLUMN_DTYPES) + len(_TIMELINE_COLUMN_DTYPES):
        raise ValueError("column mmap count exceeds the pre-open mmap limit")

    root = path.parent
    candidate_columns, candidate_files, candidate_count = _open_column_group(
        root, payload["candidate_columns"], _CANDIDATE_COLUMN_DTYPES, opened_memmaps
    )
    timeline_columns, timeline_files, timeline_count = _open_column_group(
        root, payload["timeline_columns"], _TIMELINE_COLUMN_DTYPES, opened_memmaps
    )
    if candidate_count < 1 or timeline_count < 1:
        raise ValueError("candidate and complete timeline columns must be nonempty")
    candidate_axis_sha = _column_axis_sha256(candidate_files)
    timeline_sha = _column_axis_sha256(timeline_files)
    if candidate_axis_sha != store_provenance.candidate_axis_sha256:
        raise ValueError("candidate axis SHA-256 disagrees with column files")
    if timeline_sha != store_provenance.timeline_sha256:
        raise ValueError("timeline SHA-256 disagrees with column files")

    recordings: dict[tuple[str, str], np.ndarray] = {}
    lead_masks: dict[tuple[str, str], np.ndarray] = {}
    durations: dict[str, float] = {}
    record_owner: dict[str, str] = {}
    record_identities: list[tuple[str, str]] = []
    events: list[Interval] = []
    signal_rows: list[dict[str, object]] = []
    contract_rows: list[dict[str, object]] = []
    signal_paths: list[Path | None] = []
    signal_fingerprints: list[tuple[str, int, int] | None] = []
    resolved_signal_paths: set[Path] = set()
    for row in payload["records"]:
        if not isinstance(row, dict) or set(row) != {
            "patient_id", "record_id", "signal_path", "lead_mask",
            "duration_seconds", "events",
        }:
            raise ValueError("record metadata schema mismatch")
        patient, record = str(row["patient_id"]), str(row["record_id"])
        if not patient or not record or record in record_owner:
            raise ValueError("record identity must be nonempty and globally unique")
        key = (patient, record)
        record_owner[record] = patient
        record_identities.append(key)
        duration = float(row["duration_seconds"])
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("record duration must be finite and positive")
        exact_samples = duration * sample_rate
        if not np.isclose(exact_samples, round(exact_samples), rtol=0.0, atol=1e-9):
            raise ValueError("record duration times sample rate must be an integer")
        durations[record] = duration
        lead_mask = np.asarray(row["lead_mask"], dtype=float)
        if (
            lead_mask.shape != (channels,) or not np.isfinite(lead_mask).all()
            or not np.isin(lead_mask, [0, 1]).all() or lead_mask.sum() < 1
        ):
            raise ValueError("lead_mask must be a finite nonempty binary channel vector")
        lead_masks[key] = lead_mask.astype(np.float32, copy=True)
        signal_path: Path | None = None
        signal_fingerprint: tuple[str, int, int] | None = None
        if row["signal_path"] is not None:
            signal_path = _safe_store_path(root, row["signal_path"])
            if signal_path in resolved_signal_paths:
                raise ValueError("resolved signal_path cannot be shared by multiple records")
            resolved_signal_paths.add(signal_path)
            digest, size = _stream_file_sha256(signal_path)
            signal_fingerprint = (digest, size, signal_path.stat().st_mtime_ns)
            signal_rows.append({
                "patient_id": patient, "record_id": record,
                "sha256": digest, "size_bytes": size,
            })
        signal_paths.append(signal_path)
        signal_fingerprints.append(signal_fingerprint)
        contract_rows.append({
            "patient_id": patient, "record_id": record,
            "lead_mask": lead_mask.astype(np.int8).tolist(),
            "signal_present": signal_path is not None,
        })
        if not isinstance(row["events"], list):
            raise ValueError("record events must be a list")
        for event in row["events"]:
            if not isinstance(event, dict) or set(event) != {"start_seconds", "end_seconds"}:
                raise ValueError("event metadata schema mismatch")
            interval = Interval(record, float(event["start_seconds"]), float(event["end_seconds"]))
            if interval.start_seconds < 0 or interval.end_seconds > duration:
                raise ValueError("event exceeds its record boundary")
            events.append(interval)

    expected_patients = set(validated_manifest.payload["outer_assignment"])
    if set(record_owner.values()) != expected_patients:
        raise ValueError("record universe does not cover the complete manifest patient universe")
    record_count = len(record_identities)
    candidates = CandidateTable(candidate_columns, record_identities)
    timeline = TimelineTable(timeline_columns, record_identities)
    candidate_record_indices = candidate_columns["record_index"]
    timeline_record_indices = timeline_columns["record_index"]
    _validate_binary_column(candidate_columns["label"], "candidate labels")
    _validate_binary_column(timeline_columns["label"], "timeline labels")
    for array, field in (
        (candidate_columns["start_seconds"], "candidate start_seconds"),
        (candidate_columns["artifact_probability"], "candidate artifact_probability"),
        (timeline_columns["issuance_seconds"], "timeline issuance_seconds"),
        (timeline_columns["artifact_probability"], "timeline artifact_probability"),
    ):
        for start in range(0, array.size, 65_536):
            chunk = array[start : start + 65_536]
            if not np.isfinite(chunk).all():
                raise ValueError(f"{field} must be finite")
    for array, field in (
        (candidate_columns["artifact_probability"], "candidate artifact_probability"),
        (timeline_columns["artifact_probability"], "timeline artifact_probability"),
    ):
        if float(array.min()) < 0 or float(array.max()) > 1:
            raise ValueError(f"{field} must be in [0, 1]")

    # Validate each record slice once.  Formal folds reuse these exact slices.
    candidate_bearing_records = 0
    for record_index, ((patient, record), candidate_slice, timeline_slice) in enumerate(zip(
        record_identities, candidates.record_slices, timeline.record_slices
    )):
        candidate_rows = candidate_slice.stop - candidate_slice.start
        if candidate_rows:
            candidate_bearing_records += 1
            if signal_paths[record_index] is None:
                raise ValueError("candidate-bearing record requires a signal_path mmap")
        elif signal_paths[record_index] is not None and not allow_signal_without_candidates:
            raise ValueError("zero-candidate record must use signal_path=null")
        duration = durations[record]
        expected_timeline_count = int(np.floor(duration / window_seconds + 1e-9))
        if timeline_slice.stop - timeline_slice.start != expected_timeline_count:
            raise ValueError("timeline must contain the complete decision-issuance axis")
        if expected_timeline_count:
            first = float(timeline_columns["issuance_seconds"][timeline_slice.start])
            last = float(timeline_columns["issuance_seconds"][timeline_slice.stop - 1])
            if not np.isclose(first, window_seconds, rtol=0.0, atol=window_seconds * 1e-6):
                raise ValueError("timeline first issuance is incomplete")
            if not np.isclose(
                last, expected_timeline_count * window_seconds,
                rtol=0.0, atol=window_seconds * 1e-6,
            ):
                raise ValueError("timeline last issuance is incomplete")
            for chunk_start in range(timeline_slice.start, timeline_slice.stop, 65_536):
                chunk_stop = min(timeline_slice.stop, chunk_start + 65_536)
                actual = timeline_columns["issuance_seconds"][chunk_start:chunk_stop]
                local_start = chunk_start - timeline_slice.start + 1
                expected = window_seconds * np.arange(
                    local_start, local_start + actual.size, dtype=np.float64
                )
                if not np.allclose(
                    actual, expected, rtol=0.0,
                    atol=max(1e-9, window_seconds * 1e-6),
                ):
                    raise ValueError("timeline must be contiguous within each record")
        if candidate_rows:
            ends = candidate_columns["end_sample"][candidate_slice]
            if int(ends.min()) <= 0 or int(ends.max()) > int(round(duration * sample_rate)):
                raise ValueError("end_sample must remain within its own record")
            starts = candidate_columns["start_seconds"][candidate_slice]
            if float(starts.min()) < 0:
                raise ValueError("candidate start_seconds cannot be negative")
            folds = candidate_columns["xgb_oof_outer_fold_id"][candidate_slice]
            expected_fold = int(validated_manifest.payload["outer_assignment"][patient])
            if validate_global_xgb_assignment and not np.all(folds == expected_fold):
                raise ValueError("candidate XGBoost OOF outer fold disagrees with manifest assignment")

    if len(_CANDIDATE_COLUMN_DTYPES) + len(_TIMELINE_COLUMN_DTYPES) + candidate_bearing_records > max_open_mmaps:
        raise ValueError("candidate-bearing record count exceeds the pre-open mmap limit")

    timeline_index = candidate_columns["timeline_index"]
    previous_timeline_index = -1
    for start in range(0, candidate_count, 65_536):
        chunk = timeline_index[start : start + 65_536]
        if int(chunk.min()) < 0 or int(chunk.max()) >= timeline_count:
            raise ValueError("candidate timeline_index is outside timeline columns")
        if int(chunk[0]) <= previous_timeline_index or (
            chunk.size > 1 and not np.all(chunk[1:] > chunk[:-1])
        ):
            raise ValueError("candidate timeline_index must be unique and increasing")
        previous_timeline_index = int(chunk[-1])
    candidate_index = timeline_columns["candidate_index"]
    mapped_count = 0
    for start in range(0, timeline_count, 65_536):
        chunk = candidate_index[start : start + 65_536]
        if int(chunk.min()) < -1 or int(chunk.max()) >= candidate_count:
            raise ValueError("timeline candidate_index is outside candidate columns")
        for offset, value in enumerate(chunk):
            candidate_position = int(value)
            if candidate_position < 0:
                continue
            global_timeline = start + offset
            if candidate_position != mapped_count or int(timeline_index[candidate_position]) != global_timeline:
                raise ValueError("candidate/timeline index mapping is not reciprocal")
            if int(candidate_record_indices[candidate_position]) != int(timeline_record_indices[global_timeline]):
                raise ValueError("candidate/timeline identity mismatch")
            if int(candidate_columns["label"][candidate_position]) != int(timeline_columns["label"][global_timeline]):
                raise ValueError("candidate/timeline label mismatch")
            if not np.isclose(
                float(candidate_columns["artifact_probability"][candidate_position]),
                float(timeline_columns["artifact_probability"][global_timeline]),
                rtol=0.0, atol=1e-7,
            ):
                raise ValueError("candidate/timeline artifact metadata mismatch")
            if not np.isclose(
                int(candidate_columns["end_sample"][candidate_position]) / sample_rate,
                float(timeline_columns["issuance_seconds"][global_timeline]),
                rtol=0.0, atol=0.5 / sample_rate,
            ):
                raise ValueError("timeline issuance must equal candidate decision time")
            mapped_count += 1
    if mapped_count != candidate_count:
        raise ValueError("every candidate must map exactly once onto the timeline")

    canonical_records = sorted([
        {"patient_id": patient, "record_id": record,
         "duration_seconds": durations[record],
         "samples": int(round(durations[record] * sample_rate))}
        for patient, record in record_identities
    ], key=lambda row: (row["patient_id"], row["record_id"]))
    canonical_events = sorted([
        {"record_id": event.record_id, "start_seconds": event.start_seconds,
         "end_seconds": event.end_seconds} for event in events
    ], key=lambda row: (row["record_id"], row["start_seconds"], row["end_seconds"]))
    if _manifest_structure_sha256(canonical_records) != store_provenance.record_universe_sha256:
        raise ValueError("record universe SHA-256 disagrees with validated metadata")
    if _manifest_structure_sha256(canonical_events) != store_provenance.event_truth_sha256:
        raise ValueError("event truth SHA-256 disagrees with validated metadata")
    if _manifest_structure_sha256(sorted(
        signal_rows, key=lambda row: (row["patient_id"], row["record_id"])
    )) != store_provenance.signal_content_sha256:
        raise ValueError("signal content SHA-256 disagrees with validated files")
    model_contract = {
        "sample_rate_hz": sample_rate, "channels": channels,
        "history_seconds": history_seconds, "local_seconds": list(local_seconds),
        "window_seconds": window_seconds,
        "candidate_axis_sha256": candidate_axis_sha,
        "timeline_sha256": timeline_sha,
        "records": sorted(contract_rows, key=lambda row: (row["patient_id"], row["record_id"])),
    }
    if _manifest_structure_sha256(model_contract) != store_provenance.model_input_contract_sha256:
        raise ValueError("model input contract SHA-256 disagrees with validated metadata")

    # Recheck every declared signal, including zero-candidate records, after all
    # metadata/column validation to close the hash-to-use race.
    for record_index, signal_path in enumerate(signal_paths):
        if signal_path is None:
            continue
        digest_after, size_after = _stream_file_sha256(signal_path)
        fingerprint = signal_fingerprints[record_index]
        if fingerprint is None or (
            digest_after, size_after, signal_path.stat().st_mtime_ns
        ) != fingerprint:
            raise ValueError("signal file changed during validation")

    for record_index, signal_path in enumerate(signal_paths):
        candidate_slice = candidates.record_slices[record_index]
        if candidate_slice.stop == candidate_slice.start:
            continue
        try:
            recording = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError("invalid record array") from error
        if not isinstance(recording, np.memmap):
            raise ValueError("record arrays must be mmap-compatible .npy files")
        opened_memmaps.append(recording)
        if recording.ndim != 2 or recording.shape[0] != channels or recording.shape[1] < 1:
            raise ValueError("recording shape must be (channels, samples)")
        if recording.dtype != np.dtype("float32"):
            raise ValueError("recording dtype must be float32")
        patient, record = record_identities[record_index]
        if recording.shape[1] != int(round(durations[record] * sample_rate)):
            raise ValueError("record duration disagrees with signal shape/sample rate")
        _validate_memmap_finite(recording)
        digest_after, size_after = _stream_file_sha256(signal_path)
        fingerprint = signal_fingerprints[record_index]
        if fingerprint is None or (
            digest_after, size_after, signal_path.stat().st_mtime_ns
        ) != fingerprint:
            raise ValueError("signal file changed during validation")
        recordings[(patient, record)] = recording

    return CandidateStore(
        path=path.resolve(), provenance=provenance,
        store_provenance=store_provenance, sample_rate_hz=sample_rate,
        channels=channels, history_seconds=history_seconds,
        local_seconds=local_seconds, window_seconds=window_seconds,
        recordings=recordings, lead_masks=lead_masks, candidates=candidates,
        timeline=timeline, record_durations_seconds=durations,
        record_patient_ids=record_owner, true_events=tuple(sorted(events)),
        record_identities=tuple(record_identities),
    )


def load_candidate_store(
    path: str | Path,
    validated_manifest: "ValidatedFoldManifest",
    expected_provenance: Mapping[str, object],
    max_open_mmaps: int = 2048,
) -> CandidateStore:
    """Load columnar v2 and release every signal/column mmap on any failure."""

    opened_memmaps: list[np.memmap] = []
    try:
        return _load_candidate_store_v2_impl(
            path, validated_manifest, expected_provenance,
            opened_memmaps, max_open_mmaps,
        )
    except Exception:
        for array in opened_memmaps:
            _close_memmap(array)
        raise


def benchmark_columnar_candidate_store_load(
    path: str | Path,
    validated_manifest: "ValidatedFoldManifest",
    expected_provenance: Mapping[str, object],
    *,
    max_open_mmaps: int = 2048,
    max_load_rss_delta_bytes: int = 128 * 1024 * 1024,
    max_load_seconds: float = 30.0,
) -> dict[str, object]:
    """Measure v2 JSON parsing and validated mmap load without retaining handles."""

    path = Path(path)
    try:
        import psutil
        process = psutil.Process(os.getpid())
        before_rss: int | None = int(process.memory_info().rss)
    except (ImportError, OSError):
        process = None
        before_rss = None
    json_started = time.perf_counter()
    json_payload = json.loads(path.read_text(encoding="utf-8"))
    json_seconds = time.perf_counter() - json_started
    del json_payload
    peak_rss = before_rss
    stop = threading.Event()
    sampler: threading.Thread | None = None
    if process is not None:
        def sample_rss() -> None:
            nonlocal peak_rss
            while not stop.wait(0.001):
                try:
                    current = int(process.memory_info().rss)
                    peak_rss = current if peak_rss is None else max(peak_rss, current)
                except OSError:
                    return
        sampler = threading.Thread(target=sample_rss, daemon=True)
        sampler.start()
    started = time.perf_counter()
    try:
        with load_candidate_store(
            path, validated_manifest, expected_provenance,
            max_open_mmaps=max_open_mmaps,
        ) as store:
            load_seconds = time.perf_counter() - started
            after_rss = int(process.memory_info().rss) if process is not None else None
            if peak_rss is not None and after_rss is not None:
                peak_rss = max(peak_rss, after_rss)
            rss_delta = (
                max(0, after_rss - before_rss)
                if after_rss is not None and before_rss is not None else None
            )
            peak_delta = (
                max(0, peak_rss - before_rss)
                if peak_rss is not None and before_rss is not None else None
            )
            report = {
            "schema_version": "convnext1d_columnar_store_load_benchmark_v1",
            "json_parse_seconds": float(json_seconds),
            "load_seconds": float(load_seconds),
            "load_rss_delta_bytes": rss_delta,
            "load_peak_rss_delta_bytes": peak_delta,
            "rss_measurement_kind": "sampled_peak" if peak_delta is not None else "unavailable_fail_closed",
            "open_mmap_count": store.open_mmap_count,
            "candidate_rows": len(store.candidates),
            "timeline_rows": len(store.timeline),
            "candidate_column_bytes": store.candidates.nbytes,
            "timeline_column_bytes": store.timeline.nbytes,
            "limits": {
                "max_open_mmaps": max_open_mmaps,
                "max_load_rss_delta_bytes": max_load_rss_delta_bytes,
                "max_load_seconds": max_load_seconds,
            },
            }
            report["passed"] = bool(
                peak_delta is not None
                and peak_delta <= max_load_rss_delta_bytes
                and load_seconds <= max_load_seconds
                and store.open_mmap_count <= max_open_mmaps
            )
            return report
    finally:
        stop.set()
        if sampler is not None:
            sampler.join(timeout=1.0)


def sample_candidate_indices(
    labels: np.ndarray,
    patient_ids: np.ndarray,
    record_ids: np.ndarray,
    max_negatives_per_positive: int = 4,
    max_negatives_per_record: int = 64,
    random_state: int = 42,
) -> np.ndarray:
    """Keep all positives and deterministically cap negatives per record."""

    labels = np.asarray(labels)
    patient_ids = np.asarray(patient_ids).astype(str)
    record_ids = np.asarray(record_ids).astype(str)
    if labels.ndim != 1 or patient_ids.shape != labels.shape or record_ids.shape != labels.shape:
        raise ValueError("candidate identity arrays must be aligned and one-dimensional")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary")
    if max_negatives_per_positive < 0 or max_negatives_per_record < 0:
        raise ValueError("negative sampling limits cannot be negative")
    rng = np.random.default_rng(random_state)
    selected: list[int] = []
    identities = np.char.add(np.char.add(patient_ids, "\x1f"), record_ids)
    for identity in np.unique(identities):
        indices = np.flatnonzero(identities == identity)
        positives = indices[labels[indices] == 1]
        negatives = indices[labels[indices] == 0]
        negative_limit = min(
            max_negatives_per_record,
            max_negatives_per_positive * max(1, positives.size),
        )
        if negatives.size > negative_limit:
            negatives = np.sort(rng.choice(negatives, negative_limit, replace=False))
        selected.extend(positives.tolist())
        selected.extend(negatives.tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def sample_store_training_indices(
    store: CandidateStore,
    train_indices: np.ndarray,
    max_negatives_per_positive: int = 4,
    max_negatives_per_record: int = 64,
    random_state: int = 42,
) -> np.ndarray:
    """Numeric, record-linear formal sampler; returns global candidate rows."""
    train = np.asarray(train_indices, dtype=np.int64)
    if train.size == 0 or (train.size > 1 and not np.all(train[1:] > train[:-1])):
        raise ValueError("formal train indices must be nonempty, sorted, and unique")
    labels = store.candidates.columns["label"]
    record_index = store.candidates.columns["record_index"]
    rng = np.random.default_rng(random_state)
    pieces: list[np.ndarray] = []
    cursor = 0
    while cursor < train.size:
        start = cursor
        record = int(record_index[int(train[cursor])])
        while cursor < train.size and int(record_index[int(train[cursor])]) == record:
            cursor += 1
        group = train[start:cursor]
        group_labels = np.asarray(labels[group])
        positives = group[group_labels == 1]
        negatives = group[group_labels == 0]
        cap = min(max_negatives_per_record, max_negatives_per_positive * max(1, positives.size))
        if negatives.size > cap:
            negatives = np.sort(rng.choice(negatives, size=cap, replace=False))
        pieces.extend((positives, negatives))
    return np.sort(np.concatenate(pieces)) if pieces else np.empty(0, dtype=np.int64)


@dataclass(frozen=True)
class NestedFold:
    outer_fold_id: int
    inner_fold_id: int
    outer_train: np.ndarray
    outer_test: np.ndarray
    inner_train: np.ndarray
    inner_validation: np.ndarray


@dataclass(frozen=True)
class SourceProvenance:
    source_split: str
    manifest_sha256: str

    def __post_init__(self) -> None:
        validate_train_only_source(self.source_split)
        digest = str(self.manifest_sha256).lower()
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("manifest_sha256 must be a full SHA-256 hex digest")
        object.__setattr__(self, "source_split", "train")
        object.__setattr__(self, "manifest_sha256", digest)


@dataclass(frozen=True)
class ValidatedFoldManifest:
    payload: dict[str, object]
    sha256: str
    structural_sha256: str


def _manifest_structure_sha256(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _assert_manifest_not_modified(manifest: ValidatedFoldManifest) -> None:
    if _manifest_structure_sha256(manifest.payload) != manifest.structural_sha256:
        raise ValueError("validated manifest was modified after validation")


def validate_train_only_source(source_split: str) -> None:
    if str(source_split).strip().lower() != "train":
        raise ValueError("TUSZ train-only validation forbids dev/eval sources")


def build_nested_oof_folds(
    patient_ids: np.ndarray,
    record_ids: np.ndarray,
    source_split: str,
    outer_splits: int = 5,
    inner_splits: int = 4,
    random_state: int = 42,
) -> list[NestedFold]:
    """Create synthetic-only deterministic folds; formal runs use the manifest."""

    validate_train_only_source(source_split)
    patients = np.asarray(patient_ids).astype(str)
    records = np.asarray(record_ids).astype(str)
    if patients.ndim != 1 or records.shape != patients.shape:
        raise ValueError("patient_ids and record_ids must be aligned vectors")
    record_owner: dict[str, str] = {}
    for patient, record in zip(patients, records):
        if record in record_owner and record_owner[record] != patient:
            raise ValueError("record_id must not be shared by multiple patients")
        record_owner[record] = patient
    groups = np.unique(patients)
    if outer_splits < 2 or inner_splits < 2 or groups.size < outer_splits:
        raise ValueError("insufficient patients for requested nested folds")
    shuffled = np.random.default_rng(random_state).permutation(groups)
    outer_groups = np.array_split(shuffled, outer_splits)
    folds: list[NestedFold] = []
    for outer_fold_id, test_groups in enumerate(outer_groups):
        development_groups = shuffled[~np.isin(shuffled, test_groups)]
        if development_groups.size < inner_splits:
            raise ValueError("insufficient outer-train patients for inner folds")
        inner_groups = np.array_split(development_groups, inner_splits)
        outer_train = np.flatnonzero(np.isin(patients, development_groups))
        outer_test = np.flatnonzero(np.isin(patients, test_groups))
        assert_patient_record_isolation(
            set(patients[outer_train]),
            set(patients[outer_test]),
            set(records[outer_train]),
            set(records[outer_test]),
            f"convnext outer fold {outer_fold_id}",
        )
        for inner_fold_id, validation_groups in enumerate(inner_groups):
            inner_train_groups = development_groups[
                ~np.isin(development_groups, validation_groups)
            ]
            inner_train = np.flatnonzero(np.isin(patients, inner_train_groups))
            inner_validation = np.flatnonzero(
                np.isin(patients, validation_groups)
            )
            assert_patient_record_isolation(
                set(patients[inner_train]),
                set(patients[inner_validation]),
                set(records[inner_train]),
                set(records[inner_validation]),
                f"convnext outer {outer_fold_id} inner {inner_fold_id}",
            )
            folds.append(
                NestedFold(
                    outer_fold_id=outer_fold_id,
                    inner_fold_id=inner_fold_id,
                    outer_train=outer_train,
                    outer_test=outer_test,
                    inner_train=inner_train,
                    inner_validation=inner_validation,
                )
            )
    return folds


def fold_indices_from_manifest(
    manifest: ValidatedFoldManifest,
    patient_ids: np.ndarray,
    record_ids: np.ndarray,
    provenance: SourceProvenance,
    patient_universe: Sequence[str] | None = None,
) -> list[NestedFold]:
    """Resolve the already-frozen outer/inner assignments to candidate rows."""

    if not isinstance(manifest, ValidatedFoldManifest):
        raise TypeError("manifest must be returned by load_and_validate_fold_manifest")
    _assert_manifest_not_modified(manifest)
    if not isinstance(provenance, SourceProvenance):
        raise TypeError("source provenance is required")
    if provenance.manifest_sha256 != manifest.sha256:
        raise ValueError("source provenance manifest fingerprint mismatch")
    patients = np.asarray(patient_ids).astype(str)
    records = np.asarray(record_ids).astype(str)
    if patients.ndim != 1 or records.shape != patients.shape or patients.size == 0:
        raise ValueError("patient_ids and record_ids must be nonempty aligned vectors")
    expected_patients = set(manifest.payload["outer_assignment"])
    actual_patients = set(patients.tolist())
    declared_patients = (
        actual_patients
        if patient_universe is None
        else set(np.asarray(patient_universe).astype(str).tolist())
    )
    if declared_patients != expected_patients:
        missing = len(expected_patients - actual_patients)
        extra = len(declared_patients - expected_patients)
        raise ValueError(
            f"candidate patient universe mismatch: missing={missing}, extra={extra}"
        )
    if not actual_patients <= declared_patients:
        raise ValueError("candidate patients are outside the declared patient universe")
    record_owner: dict[str, str] = {}
    for patient, record in zip(patients.tolist(), records.tolist()):
        if not patient or not record:
            raise ValueError("patient and record identities must be nonempty")
        if record in record_owner and record_owner[record] != patient:
            raise ValueError("record_id must not be shared by multiple patients")
        record_owner[record] = patient
    resolved: list[NestedFold] = []
    for outer in manifest.payload["outer_folds"]:
        outer_id = int(outer["fold"])
        outer_test_patients = set(outer["held_out_patients"])
        outer_train_patients = set(outer["training_patients"])
        outer_train = np.flatnonzero(np.isin(patients, list(outer_train_patients)))
        outer_test = np.flatnonzero(np.isin(patients, list(outer_test_patients)))
        assert_patient_record_isolation(
            set(patients[outer_train].tolist()),
            set(patients[outer_test].tolist()),
            set(records[outer_train].tolist()),
            set(records[outer_test].tolist()),
            f"manifest convnext outer fold {outer_id}",
        )
        for inner in outer["inner_folds"]:
            inner_id = int(inner["fold"])
            inner_train_patients = set(inner["training_patients"])
            inner_validation_patients = set(inner["held_out_patients"])
            inner_train = np.flatnonzero(
                np.isin(patients, list(inner_train_patients))
            )
            inner_validation = np.flatnonzero(
                np.isin(patients, list(inner_validation_patients))
            )
            assert_patient_record_isolation(
                set(patients[inner_train].tolist()),
                set(patients[inner_validation].tolist()),
                set(records[inner_train].tolist()),
                set(records[inner_validation].tolist()),
                f"manifest convnext outer {outer_id} inner {inner_id}",
            )
            resolved.append(
                NestedFold(
                    outer_fold_id=outer_id,
                    inner_fold_id=inner_id,
                    outer_train=outer_train,
                    outer_test=outer_test,
                    inner_train=inner_train,
                    inner_validation=inner_validation,
                )
            )
    expected_count = (
        int(manifest.payload["outer_folds_count"])
        * int(manifest.payload["inner_folds_count"])
    )
    if len(resolved) != expected_count:
        raise ValueError("manifest did not resolve to the complete nested fold grid")
    return resolved


@dataclass(frozen=True)
class FrozenThreshold:
    value: float
    objective: str
    inner_oof_patient_hashes: tuple[str, ...]
    outer_train_patient_hashes: tuple[str, ...]
    outer_fold_id: int
    manifest_sha256: str

    @classmethod
    def fit(
        cls,
        probabilities: np.ndarray,
        labels: np.ndarray,
        validation_patient_ids: np.ndarray,
        inner_oof_patient_ids: np.ndarray,
        inner_fold_ids: np.ndarray,
        outer_train_patient_ids: np.ndarray,
        outer_fold_id: int,
        manifest_sha256: str,
        validated_manifest: ValidatedFoldManifest,
        objective: str = "youden",
    ) -> "FrozenThreshold":
        probabilities = np.asarray(probabilities, dtype=float)
        labels = np.asarray(labels)
        patients = np.asarray(validation_patient_ids).astype(str)
        inner_oof_patients = np.asarray(inner_oof_patient_ids).astype(str)
        inner_fold_ids = np.asarray(inner_fold_ids)
        outer_train_patients = np.asarray(outer_train_patient_ids).astype(str)
        provenance = SourceProvenance("train", manifest_sha256)
        if int(outer_fold_id) < 0:
            raise ValueError("outer_fold_id must be nonnegative")
        if not isinstance(validated_manifest, ValidatedFoldManifest):
            raise TypeError("a locally validated manifest is required")
        _assert_manifest_not_modified(validated_manifest)
        if validated_manifest.sha256 != provenance.manifest_sha256:
            raise ValueError("threshold manifest provenance mismatch")
        if objective != "youden":
            raise ValueError("only the predeclared youden objective is supported")
        if probabilities.ndim != 1 or labels.shape != probabilities.shape or patients.shape != probabilities.shape:
            raise ValueError("threshold inputs must be aligned vectors")
        if not np.isfinite(probabilities).all() or not np.isin(labels, [0, 1]).all():
            raise ValueError("probabilities must be finite and labels binary")
        if not np.any(labels == 0) or not np.any(labels == 1):
            raise ValueError("validation labels must contain both classes")
        if inner_oof_patients.ndim != 1 or inner_oof_patients.size == 0:
            raise ValueError("complete inner-OOF patient provenance is required")
        if inner_oof_patients.shape != probabilities.shape or not np.array_equal(
            inner_oof_patients, patients
        ):
            raise ValueError("inner-OOF patient provenance must align with threshold rows")
        if inner_fold_ids.shape != probabilities.shape:
            raise ValueError("inner fold IDs must align with threshold rows")
        matching_outer = [
            row
            for row in validated_manifest.payload["outer_folds"]
            if int(row["fold"]) == int(outer_fold_id)
        ]
        if len(matching_outer) != 1:
            raise ValueError("outer fold is absent from the validated manifest")
        outer = matching_outer[0]
        expected_patients = set(outer["training_patients"])
        if outer_train_patients.ndim != 1 or set(outer_train_patients.tolist()) != expected_patients:
            raise ValueError("threshold is not bound to the complete manifest outer-train universe")
        if not set(patients.tolist()) <= expected_patients:
            raise ValueError("inner-OOF candidate rows include patients outside outer train")
        expected_inner_assignment = outer["inner_assignment"]
        for patient, inner_fold_id in zip(patients.tolist(), inner_fold_ids.tolist()):
            if int(inner_fold_id) != int(expected_inner_assignment[patient]):
                raise ValueError("threshold row inner fold assignment disagrees with manifest")
        candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
        best_score = -np.inf
        best_threshold = 0.5
        for threshold in candidates:
            predicted = probabilities >= threshold
            sensitivity = predicted[labels == 1].mean()
            specificity = (~predicted[labels == 0]).mean()
            score = float(sensitivity + specificity - 1.0)
            if score > best_score or (score == best_score and threshold > best_threshold):
                best_score = score
                best_threshold = float(threshold)
        hashes = tuple(
            sorted(
                hashlib.sha256(patient.encode("utf-8")).hexdigest()
                for patient in np.unique(inner_oof_patients)
            )
        )
        outer_hashes = tuple(
            sorted(
                hashlib.sha256(patient.encode("utf-8")).hexdigest()
                for patient in expected_patients
            )
        )
        return cls(
            best_threshold,
            objective,
            hashes,
            outer_hashes,
            int(outer_fold_id),
            provenance.manifest_sha256,
        )


_DURATION_STRATA = ("le_10s", "10_30s", "30_60s", "gt_60s")


def make_comparison_result(
    *,
    model_name: str,
    fold_id: int,
    event_sensitivity: float,
    false_alarms_per_hour: float,
    duty_cycle: float,
    latency_seconds: float,
    window_metrics: Mapping[str, float],
    patient_metrics: Sequence[Mapping[str, object]],
    duration_metrics: Mapping[str, Mapping[str, float]],
    threshold: float,
    manifest_sha256: str,
    event_merge_semantics: str,
    alarm_config: Mapping[str, object],
    resource_report: Mapping[str, object],
    acceptance: Mapping[str, object],
) -> dict[str, object]:
    """Return the shared candidate-confirmation comparison schema."""

    if not str(model_name):
        raise ValueError("model_name is required")
    if int(fold_id) < 0:
        raise ValueError("fold_id must be nonnegative")
    provenance = SourceProvenance("train", manifest_sha256)
    if provenance.manifest_sha256 != FROZEN_FOLD_MANIFEST_SHA256:
        raise ValueError("comparison result must use the frozen manifest fingerprint")
    scalar_values = np.asarray(
        [event_sensitivity, false_alarms_per_hour, duty_cycle, latency_seconds, threshold],
        dtype=float,
    )
    if not np.isfinite(scalar_values).all():
        raise ValueError("comparison metrics and threshold must be finite")
    if not 0 <= event_sensitivity <= 1 or not 0 <= duty_cycle <= 1:
        raise ValueError("event_sensitivity and duty_cycle must be in [0, 1]")
    if false_alarms_per_hour < 0 or not 0 <= threshold <= 1:
        raise ValueError("false alarms/hour or threshold is outside its valid range")
    if event_merge_semantics not in {"overlap_only", "gap_le_1s"}:
        raise ValueError("event_merge_semantics must be explicit and supported")
    required_alarm_config = {
        "seizure_threshold",
        "artifact_suppression",
        "seizure_override_threshold",
        "vote_window",
        "votes_required",
        "min_alarm_seconds",
        "merge_gap_seconds",
        "refractory_seconds",
    }
    if set(alarm_config) != required_alarm_config:
        raise ValueError("the complete frozen AlarmConfig is required")
    try:
        validated_alarm_config = AlarmConfig(**dict(alarm_config))
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid shared AlarmConfig: {error}") from error
    if not resource_report or not isinstance(resource_report.get("passed"), bool):
        raise ValueError("a resource report with a boolean passed field is required")
    if acceptance.get("decision") not in {"accept", "controlled_reject"}:
        raise ValueError("a valid acceptance decision is required")
    if acceptance.get("decision") == "accept":
        if resource_report.get("passed") is not True:
            raise ValueError("resource failure cannot be paired with acceptance")
        raise ValueError("formal evaluator acceptance is disabled pending reviewed real TUSZ evidence")
    if not window_metrics or not patient_metrics:
        raise ValueError("window and per-patient metrics must be nonempty")
    for key, value in window_metrics.items():
        if not key or not np.isfinite(float(value)):
            raise ValueError("window metrics must have names and finite values")
    for row in patient_metrics:
        if not str(row.get("patient_id", "")):
            raise ValueError("each patient metric row needs a patient_id")
        for key, value in row.items():
            if key != "patient_id":
                numeric = float(value)
                if not np.isfinite(numeric):
                    raise ValueError("patient metric values must be finite")
                if ("sensitivity" in key or "duty_cycle" in key) and not 0 <= numeric <= 1:
                    raise ValueError("patient probability/rate metrics are outside [0, 1]")
    missing = set(_DURATION_STRATA) - set(duration_metrics)
    extra = set(duration_metrics) - set(_DURATION_STRATA)
    if missing or extra:
        raise ValueError(f"duration strata mismatch: missing={missing}, extra={extra}")
    normalized_duration: dict[str, dict[str, object]] = {}
    for key in _DURATION_STRATA:
        row = dict(duration_metrics[key])
        if not row:
            raise ValueError(f"duration stratum {key} must not be empty")
        raw_events = row.get("events", -1)
        if isinstance(raw_events, bool) or not isinstance(raw_events, (int, np.integer)):
            raise ValueError("duration events must be a nonnegative integer")
        events = int(raw_events)
        sensitivity = row.get("sensitivity")
        if events < 0:
            raise ValueError("duration event counts must be nonnegative")
        if sensitivity is None:
            if events != 0:
                raise ValueError("duration sensitivity may be null only with zero events")
        elif not np.isfinite(float(sensitivity)) or not 0 <= float(sensitivity) <= 1:
            raise ValueError("duration sensitivities must be finite and in [0, 1]")
        normalized_duration[key] = row
    return {
        "schema_version": "candidate_confirmation_comparison_v1",
        "model_name": str(model_name),
        "fold_id": int(fold_id),
        "threshold": float(threshold),
        "source_provenance": {
            "source_split": provenance.source_split,
            "manifest_sha256": provenance.manifest_sha256,
        },
        "protocol": {
            "event_merge_semantics": event_merge_semantics,
            "alarm_config": asdict(validated_alarm_config),
        },
        "event_metrics": {
            "event_sensitivity": float(event_sensitivity),
            "false_alarms_per_hour": float(false_alarms_per_hour),
            "duty_cycle": float(duty_cycle),
            "latency_seconds": float(latency_seconds),
        },
        "window_metrics": {key: float(value) for key, value in window_metrics.items()},
        "patient_metrics": [dict(row) for row in patient_metrics],
        "duration_strata": normalized_duration,
        "resource_report": dict(resource_report),
        "acceptance": dict(acceptance),
    }


def load_and_validate_fold_manifest(
    path: str | Path,
    expected_sha256: str = FROZEN_FOLD_MANIFEST_SHA256,
) -> ValidatedFoldManifest:
    """Load only the frozen fold metadata after exact SHA-256 validation."""

    path = Path(path)
    if path.name != "patient_fold_manifest.json":
        raise ValueError("expected patient_fold_manifest.json")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"frozen fold manifest SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("fold manifest must contain a JSON object")
    required = {
        "assignment_rule", "inner_folds_count", "outer_assignment",
        "outer_folds", "outer_folds_count",
    }
    if set(payload) != required:
        raise ValueError("fold manifest top-level schema mismatch")
    if payload["assignment_rule"] != PATIENT_FOLD_ASSIGNMENT_RULE:
        raise ValueError("fold manifest assignment rule mismatch")
    outer_count = int(payload["outer_folds_count"])
    inner_count = int(payload["inner_folds_count"])
    outer_folds = payload["outer_folds"]
    assignment = payload["outer_assignment"]
    if outer_count < 2 or inner_count < 2:
        raise ValueError("nested fold counts must both be at least two")
    if not isinstance(outer_folds, list) or len(outer_folds) != outer_count:
        raise ValueError("outer fold count mismatch")
    if not isinstance(assignment, dict) or not assignment:
        raise ValueError("outer patient assignment is missing")
    all_patients = set(assignment)
    if set(int(value) for value in assignment.values()) != set(range(outer_count)):
        raise ValueError("outer assignment fold IDs are incomplete")
    seen_outer_ids: set[int] = set()
    for outer in outer_folds:
        outer_id = int(outer["fold"])
        seen_outer_ids.add(outer_id)
        held = set(outer["held_out_patients"])
        training = set(outer["training_patients"])
        if not held or not training or held & training or held | training != all_patients:
            raise ValueError(f"outer fold {outer_id} patient partition is invalid")
        if held != {patient for patient, fold in assignment.items() if int(fold) == outer_id}:
            raise ValueError(f"outer fold {outer_id} disagrees with assignment")
        inner_folds = outer["inner_folds"]
        inner_assignment = outer["inner_assignment"]
        if len(inner_folds) != inner_count or set(inner_assignment) != training:
            raise ValueError(f"outer fold {outer_id} inner metadata is incomplete")
        if set(int(value) for value in inner_assignment.values()) != set(range(inner_count)):
            raise ValueError(f"outer fold {outer_id} inner assignment IDs are incomplete")
        seen_inner_ids: set[int] = set()
        for inner in inner_folds:
            inner_id = int(inner["fold"])
            seen_inner_ids.add(inner_id)
            inner_held = set(inner["held_out_patients"])
            inner_train = set(inner["training_patients"])
            if (
                not inner_held
                or not inner_train
                or inner_held & inner_train
                or inner_held | inner_train != training
            ):
                raise ValueError(
                    f"outer {outer_id} inner {inner_id} patient partition is invalid"
                )
            expected_held = {
                patient
                for patient, fold in inner_assignment.items()
                if int(fold) == inner_id
            }
            if inner_held != expected_held:
                raise ValueError(
                    f"outer {outer_id} inner {inner_id} disagrees with assignment"
                )
        if seen_inner_ids != set(range(inner_count)):
            raise ValueError(f"outer fold {outer_id} inner fold IDs are incomplete")
    if seen_outer_ids != set(range(outer_count)):
        raise ValueError("outer fold IDs are incomplete")
    return ValidatedFoldManifest(
        payload=payload,
        sha256=actual.lower(),
        structural_sha256=_manifest_structure_sha256(payload),
    )


def assess_acceptance(
    *,
    baseline_event_sensitivity: float,
    baseline_false_alarms_per_hour: float,
    candidate_event_sensitivity: float,
    candidate_false_alarms_per_hour: float,
    evidence_bundle: Mapping[str, object],
    sensitivity_noninferiority_margin: float = 0.0,
    required_false_alarm_reduction: float = 0.20,
) -> dict[str, object]:
    """Fail closed until real TUSZ evidence is aggregated and independently reviewed."""

    values = np.asarray(
        [
            baseline_event_sensitivity,
            baseline_false_alarms_per_hour,
            candidate_event_sensitivity,
            candidate_false_alarms_per_hour,
            sensitivity_noninferiority_margin,
            required_false_alarm_reduction,
        ],
        dtype=float,
    )
    if not np.isfinite(values).all():
        raise ValueError("acceptance inputs must be finite")
    if not 0 <= baseline_event_sensitivity <= 1 or not 0 <= candidate_event_sensitivity <= 1:
        raise ValueError("event sensitivities must be in [0, 1]")
    if baseline_false_alarms_per_hour < 0 or candidate_false_alarms_per_hour < 0:
        raise ValueError("false alarms/hour cannot be negative")
    if not 0 <= sensitivity_noninferiority_margin <= 1:
        raise ValueError("invalid noninferiority margin")
    if not 0 <= required_false_alarm_reduction <= 1:
        raise ValueError("invalid false alarm reduction target")
    return {
        "decision": "controlled_reject",
        "reason": "formal evaluator acceptance is disabled pending reviewed real TUSZ evidence",
        "event_sensitivity_noninferior": None,
        "false_alarm_reduction": None,
    }


def _validate_acceptance_evidence(
    evidence_bundle: Mapping[str, object] | object,
) -> str | None:
    """Return a rejection reason, never convert incomplete evidence to acceptance."""

    if not isinstance(evidence_bundle, Mapping):
        return "official evidence bundle is missing"
    if evidence_bundle.get("evidence_scope") != "official_train_only_nested_oof":
        return "evidence scope is not official train-only nested OOF"
    source = evidence_bundle.get("source_provenance")
    if not isinstance(source, Mapping):
        return "source provenance is missing"
    try:
        provenance = SourceProvenance(
            source_split=str(source.get("source_split", "")),
            manifest_sha256=str(source.get("manifest_sha256", "")),
        )
    except ValueError as error:
        return f"invalid source provenance: {error}"
    if provenance.manifest_sha256 != FROZEN_FOLD_MANIFEST_SHA256:
        return "evidence does not use the frozen manifest fingerprint"
    manifest = evidence_bundle.get("validated_manifest")
    if not isinstance(manifest, ValidatedFoldManifest):
        return "evidence is not bound to a locally validated manifest"
    try:
        _assert_manifest_not_modified(manifest)
    except ValueError as error:
        return str(error)
    if manifest.sha256 != provenance.manifest_sha256:
        return "validated manifest and source provenance fingerprints differ"
    expected_patients_value = evidence_bundle.get("expected_patient_ids")
    if not isinstance(expected_patients_value, Sequence) or isinstance(
        expected_patients_value, (str, bytes)
    ):
        return "expected patient universe is missing"
    expected_patients = [str(value) for value in expected_patients_value]
    if not expected_patients or len(set(expected_patients)) != len(expected_patients):
        return "expected patient universe is empty or duplicated"
    manifest_patients = set(manifest.payload["outer_assignment"])
    if set(expected_patients) != manifest_patients:
        return "expected patient universe differs from the validated manifest"
    outer_folds = evidence_bundle.get("outer_folds")
    if not isinstance(outer_folds, Sequence) or isinstance(outer_folds, (str, bytes)):
        return "outer fold evidence is missing"
    if len(outer_folds) != 5:
        return "official evidence must contain exactly 5 outer folds"
    outer_ids: set[int] = set()
    held_patients: list[str] = []
    protocol_reference: dict[str, object] | None = None
    manifest_outer = {
        int(row["fold"]): set(row["held_out_patients"])
        for row in manifest.payload["outer_folds"]
    }
    inner_total = 0
    for row in outer_folds:
        if not isinstance(row, Mapping):
            return "outer fold evidence row is invalid"
        try:
            outer_id = int(row["outer_fold_id"])
            inner_completed = int(row["inner_folds_completed"])
        except (KeyError, TypeError, ValueError):
            return "outer/inner fold identifiers are incomplete"
        outer_ids.add(outer_id)
        inner_total += inner_completed
        if inner_completed != 4:
            return f"outer fold {outer_id} does not contain complete 4-fold inner OOF"
        fold_patients = row.get("held_out_patient_ids")
        if not isinstance(fold_patients, Sequence) or isinstance(fold_patients, (str, bytes)):
            return f"outer fold {outer_id} held patient evidence is missing"
        fold_patients = [str(value) for value in fold_patients]
        if not fold_patients or len(fold_patients) != len(set(fold_patients)):
            return f"outer fold {outer_id} held patients are empty or duplicated"
        if set(fold_patients) != manifest_outer.get(outer_id, set()):
            return f"outer fold {outer_id} held patients differ from the validated manifest"
        held_patients.extend(fold_patients)
        if row.get("threshold_frozen") is not True:
            return f"outer fold {outer_id} threshold is not frozen from inner OOF"
        if str(row.get("threshold_manifest_sha256", "")).lower() != provenance.manifest_sha256:
            return f"outer fold {outer_id} threshold provenance mismatch"
        if row.get("resource_passed") is not True:
            return f"outer fold {outer_id} resource gate did not pass"
        protocol = row.get("protocol")
        if not isinstance(protocol, Mapping):
            return f"outer fold {outer_id} protocol evidence is missing"
        protocol = dict(protocol)
        required_protocol = {"event_merge_semantics", "alarm_config_id", "event_truth_id"}
        if not required_protocol <= set(protocol):
            return f"outer fold {outer_id} protocol is incomplete"
        if protocol["event_merge_semantics"] not in {"overlap_only", "gap_le_1s"}:
            return f"outer fold {outer_id} event merge semantics is invalid"
        if protocol_reference is None:
            protocol_reference = protocol
        elif protocol != protocol_reference:
            return "outer folds do not use one identical frozen protocol"
    if outer_ids != set(range(5)) or inner_total != 20:
        return "evidence does not contain the complete 5x4 nested fold grid"
    if len(held_patients) != len(set(held_patients)):
        return "a held-out patient appears in more than one outer fold"
    if set(held_patients) != set(expected_patients):
        return "held-out patients do not cover the expected patient universe exactly once"
    return None


@dataclass(frozen=True)
class ResourceLimits:
    max_parameters: int = 250_000
    max_activation_tensor_volume_bytes: int = 256 * 1024 * 1024
    min_candidates_per_second: float = 1.0
    max_training_peak_rss_delta_bytes: int = 512 * 1024 * 1024
    max_open_mmaps: int = 2048
    max_formal_plan_peak_rss_delta_bytes: int = 128 * 1024 * 1024
    max_formal_plan_seconds: float = 30.0

    def __post_init__(self) -> None:
        if (
            self.max_parameters < 1
            or self.max_activation_tensor_volume_bytes < 1
            or self.min_candidates_per_second < 0
            or self.max_training_peak_rss_delta_bytes < 1
            or self.max_open_mmaps < 0
            or self.max_formal_plan_peak_rss_delta_bytes < 1
            or self.max_formal_plan_seconds <= 0
        ):
            raise ValueError("resource limits must be nonnegative and memory limits positive")


def benchmark_candidate_model(
    model: ConvNeXt1DConfirmation,
    batch_size: int = 8,
    iterations: int = 10,
    warmup: int = 2,
    limits: ResourceLimits = ResourceLimits(),
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    """Measure candidate throughput and an activation-memory upper estimate."""

    if batch_size <= 0 or iterations <= 0 or warmup < 0:
        raise ValueError("invalid benchmark iteration counts")
    device = torch.device(device)
    model = model.to(device).eval()
    signal = torch.zeros(
        batch_size,
        model.config.channels,
        model.config.history_samples,
        dtype=torch.float32,
        device=device,
    )
    lead_mask = torch.ones(batch_size, model.config.channels, device=device)
    valid_mask = torch.ones(batch_size, model.config.history_samples, device=device)
    activation_bytes = 0
    hooks = []
    try:
        import psutil

        process = psutil.Process(os.getpid())
        rss_before = int(process.memory_info().rss)
    except (ImportError, OSError):
        process = None
        rss_before = None

    def measure(_module: nn.Module, _inputs: tuple[Tensor, ...], output: object) -> None:
        nonlocal activation_bytes
        tensors = (output,) if isinstance(output, Tensor) else tuple(
            item for item in output if isinstance(item, Tensor)
        ) if isinstance(output, (tuple, list)) else ()
        activation_bytes += sum(item.numel() * item.element_size() for item in tensors)

    for module in model.modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(measure))
    with torch.inference_mode():
        for _ in range(warmup):
            model(signal, lead_mask, valid_mask)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        activation_bytes = 0
        start = time.perf_counter()
        for _ in range(iterations):
            model(signal, lead_mask, valid_mask)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    for hook in hooks:
        hook.remove()
    rss_after = int(process.memory_info().rss) if process is not None else None
    # Hooks accumulate every iteration; report per-forward tensor volume plus input.
    per_forward_activation = activation_bytes // iterations
    input_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (signal, lead_mask, valid_mask)
    )
    tensor_volume_upper_bound = int(per_forward_activation + input_bytes)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    throughput = float(batch_size * iterations / max(elapsed, 1e-12))
    passed = (
        parameters <= limits.max_parameters
        and tensor_volume_upper_bound <= limits.max_activation_tensor_volume_bytes
        and throughput >= limits.min_candidates_per_second
    )
    return {
        "parameters": int(parameters),
        "parameter_bytes": int(
            sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
        ),
        "hook_tensor_volume_upper_bound_bytes": tensor_volume_upper_bound,
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "rss_delta_bytes": (
            None if rss_before is None or rss_after is None else rss_after - rss_before
        ),
        "rss_measurement_kind": "before_after_not_peak",
        "batch_size": int(batch_size),
        "history_samples": int(model.config.history_samples),
        "elapsed_seconds": float(elapsed),
        "candidates_per_second": throughput,
        "limits": {
            "max_parameters": limits.max_parameters,
            "max_activation_tensor_volume_bytes": limits.max_activation_tensor_volume_bytes,
            "min_candidates_per_second": limits.min_candidates_per_second,
            "max_training_peak_rss_delta_bytes": limits.max_training_peak_rss_delta_bytes,
            "max_open_mmaps": limits.max_open_mmaps,
            "max_formal_plan_peak_rss_delta_bytes": limits.max_formal_plan_peak_rss_delta_bytes,
            "max_formal_plan_seconds": limits.max_formal_plan_seconds,
        },
        "passed": bool(passed),
    }


def benchmark_training_step(
    model: ConvNeXt1DConfirmation,
    dataset: Dataset,
    batch_size: int = 4,
    limits: ResourceLimits = ResourceLimits(),
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    """Run one real candidate-slice DataLoader/forward/backward/AdamW step."""

    if len(dataset) < 1 or batch_size < 1:
        raise ValueError("training resource benchmark needs a nonempty dataset")
    device = torch.device(device)
    model = model.to(device)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=False)
    inference = benchmark_candidate_model(
        model,
        batch_size=min(batch_size, len(dataset)),
        iterations=1,
        warmup=0,
        limits=limits,
        device=device,
    )
    peak_rss: int | None = None
    rss_before: int | None = None
    process = None
    stop = threading.Event()
    sampler: threading.Thread | None = None
    try:
        import psutil

        process = psutil.Process(os.getpid())
        rss_before = int(process.memory_info().rss)
        peak_rss = rss_before

        def sample_rss() -> None:
            nonlocal peak_rss
            while not stop.wait(0.001):
                try:
                    current = int(process.memory_info().rss)
                except OSError:
                    return
                peak_rss = current if peak_rss is None else max(peak_rss, current)

        sampler = threading.Thread(target=sample_rss, daemon=True)
        sampler.start()
    except (ImportError, OSError):
        process = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    started = time.perf_counter()
    completed = False
    try:
        batch = next(iter(loader))
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_logits_sequence(
            batch["signal"].to(device),
            batch["lead_mask"].to(device),
            batch["valid_mask"].to(device),
        )[:, -1]
        labels = batch["label"].to(device)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("training resource step produced non-finite loss")
        loss.backward()
        optimizer.step()
        completed = True
        loss_value = float(loss.detach().cpu())
    finally:
        stop.set()
        if sampler is not None:
            sampler.join(timeout=1.0)
    elapsed = time.perf_counter() - started
    rss_after = int(process.memory_info().rss) if process is not None else None
    if peak_rss is not None and rss_after is not None:
        peak_rss = max(peak_rss, rss_after)
    base_dataset = dataset
    while isinstance(base_dataset, Subset):
        base_dataset = base_dataset.dataset
    source_recordings = getattr(base_dataset, "recordings", {})
    explicit_source_count = getattr(source_recordings, "open_mmap_count", None)
    source_arrays = (
        [] if explicit_source_count is not None else list(source_recordings.values())
    )
    additional = list(getattr(base_dataset, "additional_mmaps", ()))
    open_mmap_count = (0 if explicit_source_count is None else int(explicit_source_count)) + sum(
        isinstance(recording, np.memmap)
        and getattr(recording, "_mmap", None) is not None
        and not recording._mmap.closed
        for recording in (*source_arrays, *additional)
    )
    peak_delta = None if rss_before is None or peak_rss is None else peak_rss - rss_before
    report = dict(inference)
    report.update(
        training_step_completed=completed,
        training_step_seconds=float(elapsed),
        training_loss=loss_value,
        optimizer="AdamW",
        data_access="DataLoader_candidate_slice",
        rss_before_bytes=rss_before,
        rss_after_bytes=rss_after,
        rss_delta_bytes=(
            None if rss_before is None or rss_after is None else rss_after - rss_before
        ),
        rss_peak_bytes=peak_rss,
        rss_peak_delta_bytes=(
            peak_delta
        ),
        rss_measurement_kind=(
            "sampled_peak" if process is not None else "unavailable_fail_closed"
        ),
        open_mmap_count=int(open_mmap_count),
    )
    report["passed"] = bool(
        inference["passed"]
        and completed
        and process is not None
        and peak_delta is not None
        and peak_delta <= limits.max_training_peak_rss_delta_bytes
        and open_mmap_count <= limits.max_open_mmaps
    )
    return report


@dataclass(frozen=True)
class FormalEvaluationConfig:
    epochs: int = 5
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    event_merge_semantics: str = "overlap_only"
    alarm_config: AlarmConfig = AlarmConfig()
    model_width: int = 24
    model_depths: tuple[int, ...] = (2, 2, 2)
    model_kernel_size: int = 7
    model_expansion: int = 4

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("formal training epochs/batch size/learning rate are invalid")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.event_merge_semantics not in {"overlap_only", "gap_le_1s"}:
            raise ValueError("event merge semantics must be explicit")


FitPredict = Callable[[np.ndarray, np.ndarray, Mapping[str, object]], np.ndarray]


def _merge_truth_events(
    events: Sequence[Interval], semantics: str
) -> tuple[Interval, ...]:
    gap = 0.0 if semantics == "overlap_only" else 1.0
    merged: list[Interval] = []
    for event in sorted(events):
        overlaps = bool(merged) and event.start_seconds < merged[-1].end_seconds
        within_gap = bool(merged) and event.start_seconds - merged[-1].end_seconds <= gap
        should_merge = overlaps if semantics == "overlap_only" else within_gap
        if merged and merged[-1].record_id == event.record_id and should_merge:
            previous = merged[-1]
            merged[-1] = Interval(
                previous.record_id,
                previous.start_seconds,
                max(previous.end_seconds, event.end_seconds),
            )
        else:
            merged.append(event)
    return tuple(merged)


def _duration_key(event: Interval) -> str:
    duration = event.end_seconds - event.start_seconds
    if duration <= 10:
        return "le_10s"
    if duration <= 30:
        return "10_30s"
    if duration <= 60:
        return "30_60s"
    return "gt_60s"


def _metric_dict_with_finite_latency(metrics: object) -> dict[str, object]:
    result = metrics.to_dict()
    latency = result.get("median_detection_latency_seconds")
    if latency is not None and not np.isfinite(float(latency)):
        result["median_detection_latency_seconds"] = None
    return result


def _clip_alarms_to_record_duration(
    alarms: Sequence[Interval], durations: Mapping[str, float]
) -> list[Interval]:
    clipped: list[Interval] = []
    for alarm in alarms:
        end = min(float(alarm.end_seconds), float(durations[alarm.record_id]))
        if end > alarm.start_seconds:
            clipped.append(Interval(alarm.record_id, alarm.start_seconds, end))
    return clipped


def _evaluate_timeline_fold(
    store: CandidateStore,
    held_patient_ids: Sequence[str],
    held_candidate_indices: np.ndarray,
    candidate_probabilities: np.ndarray,
    threshold: FrozenThreshold,
    config: FormalEvaluationConfig,
) -> dict[str, object]:
    held_patients = set(str(value) for value in held_patient_ids)
    held_record_indices = [
        index for index, (patient, _record) in enumerate(store.record_identities)
        if patient in held_patients
    ]
    held_size = sum(
        store.timeline.record_slices[index].stop
        - store.timeline.record_slices[index].start
        for index in held_record_indices
    )
    timeline_probability = np.zeros(held_size, dtype=float)
    record_ids = np.empty(held_size, dtype=object)
    issuance_seconds = np.empty(held_size, dtype=np.float64)
    labels = np.empty(held_size, dtype=np.int8)
    artifacts = np.empty(held_size, dtype=np.float32)
    local_offsets: dict[int, int] = {}
    cursor = 0
    for record_index in held_record_indices:
        source = store.timeline.record_slices[record_index]
        count = source.stop - source.start
        local_offsets[record_index] = cursor
        record_ids[cursor : cursor + count] = store.record_identities[record_index][1]
        issuance_seconds[cursor : cursor + count] = (
            store.timeline.columns["issuance_seconds"][source]
        )
        labels[cursor : cursor + count] = store.timeline.columns["label"][source]
        artifacts[cursor : cursor + count] = (
            store.timeline.columns["artifact_probability"][source]
        )
        cursor += count
    for candidate_index, probability in zip(
        held_candidate_indices.tolist(), candidate_probabilities.tolist()
    ):
        record_index = int(store.candidates.columns["record_index"][candidate_index])
        global_index = int(store.candidates.columns["timeline_index"][candidate_index])
        source = store.timeline.record_slices[record_index]
        local_index = local_offsets[record_index] + global_index - source.start
        timeline_probability[local_index] = float(probability)
    alarm_config = AlarmConfig(
        seizure_threshold=threshold.value,
        artifact_suppression=config.alarm_config.artifact_suppression,
        seizure_override_threshold=config.alarm_config.seizure_override_threshold,
        vote_window=config.alarm_config.vote_window,
        votes_required=config.alarm_config.votes_required,
        min_alarm_seconds=config.alarm_config.min_alarm_seconds,
        merge_gap_seconds=config.alarm_config.merge_gap_seconds,
        refractory_seconds=config.alarm_config.refractory_seconds,
    )
    alarms = build_alarm_intervals(
        timeline_probability,
        artifacts,
        record_ids,
        issuance_seconds,
        store.window_seconds,
        config=alarm_config,
    )
    # The metric universe comes from manifest-held patients and complete record
    # metadata, never from timeline rows.  Records shorter than one decision
    # window legitimately have zero timeline rows but still contribute truth,
    # monitoring duration, and missed events.
    held_records = {
        record for record, owner in store.record_patient_ids.items()
        if owner in held_patients
    }
    durations = {
        record: duration for record, duration in store.record_durations_seconds.items()
        if record in held_records
    }
    alarms = _clip_alarms_to_record_duration(alarms, durations)
    truth = _merge_truth_events(
        [event for event in store.true_events if event.record_id in held_records],
        config.event_merge_semantics,
    )
    overall_event = event_metrics(truth, alarms, durations)
    probability = probability_metrics(labels, timeline_probability, threshold.value)
    binary = timeline_probability >= threshold.value
    windows = window_metrics(labels, binary)
    duration_rows: dict[str, dict[str, object]] = {}
    for key in _DURATION_STRATA:
        selected = [event for event in truth if _duration_key(event) == key]
        other = [event for event in truth if _duration_key(event) != key]
        metrics = event_metrics(selected, alarms, durations, ignored_events=other)
        duration_rows[key] = {
            "events": len(selected),
            "detected_events": metrics.detected_events,
            "sensitivity": metrics.event_sensitivity if selected else None,
        }
    patient_rows = []
    for patient in sorted(held_patients):
        patient_records = {
            record for record, owner in store.record_patient_ids.items()
            if owner == patient
        }
        patient_truth = [event for event in truth if event.record_id in patient_records]
        patient_alarms = [alarm for alarm in alarms if alarm.record_id in patient_records]
        patient_duration = {
            record: store.record_durations_seconds[record] for record in patient_records
        }
        metrics = event_metrics(patient_truth, patient_alarms, patient_duration)
        patient_rows.append({"patient_id": patient, **_metric_dict_with_finite_latency(metrics)})
    return {
        "event_metrics": _metric_dict_with_finite_latency(overall_event),
        "window_metrics": windows.to_dict(),
        "probability_metrics": probability.to_dict(),
        "patient_metrics": patient_rows,
        "duration_strata": duration_rows,
        "alarms": [asdict(alarm) for alarm in alarms],
        "timeline_rows": int(held_size),
        "candidate_rows": int(held_candidate_indices.size),
        "noncandidate_probability_policy": "zero_before_shared_causal_postprocessing",
        "decision_time_semantics": "candidate_window_end_issuance_time",
    }


def _pooled_oof_metrics(
    store: CandidateStore,
    outer_results: Sequence[Mapping[str, object]],
    config: FormalEvaluationConfig,
) -> dict[str, object]:
    alarms = sorted(
        Interval(**dict(alarm))
        for row in outer_results
        for alarm in row["alarms"]
    )
    truth = _merge_truth_events(store.true_events, config.event_merge_semantics)
    durations = dict(store.record_durations_seconds)
    overall = event_metrics(truth, alarms, durations)
    duration_rows: dict[str, dict[str, object]] = {}
    for key in _DURATION_STRATA:
        selected = [event for event in truth if _duration_key(event) == key]
        other = [event for event in truth if _duration_key(event) != key]
        metrics = event_metrics(selected, alarms, durations, ignored_events=other)
        duration_rows[key] = {
            "events": len(selected),
            "detected_events": metrics.detected_events,
            "sensitivity": metrics.event_sensitivity if selected else None,
        }
    patient_rows = []
    all_patients = sorted(set(store.record_patient_ids.values()))
    for patient in all_patients:
        patient_records = {
            record for record, owner in store.record_patient_ids.items() if owner == patient
        }
        metrics = event_metrics(
            [event for event in truth if event.record_id in patient_records],
            [alarm for alarm in alarms if alarm.record_id in patient_records],
            {record: durations[record] for record in patient_records},
        )
        patient_rows.append({"patient_id": patient, **_metric_dict_with_finite_latency(metrics)})
    confusion = {
        key: int(sum(int(row["window_metrics"][key]) for row in outer_results))
        for key in ("true_positives", "true_negatives", "false_positives", "false_negatives")
    }
    tp = confusion["true_positives"]
    tn = confusion["true_negatives"]
    fp = confusion["false_positives"]
    fn = confusion["false_negatives"]
    ratio = lambda numerator, denominator: float(numerator / denominator) if denominator else 0.0
    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    precision = ratio(tp, tp + fp)
    confusion.update(
        sensitivity=sensitivity,
        specificity=specificity,
        precision=precision,
        f1=ratio(2 * precision * sensitivity, precision + sensitivity),
    )
    return {
        "threshold_policy": "per_outer_frozen",
        "unified_threshold": None,
        "event_metrics": _metric_dict_with_finite_latency(overall),
        "window_metrics": confusion,
        "duration_strata": duration_rows,
        "patient_metrics": patient_rows,
        "alarms": [asdict(alarm) for alarm in alarms],
        "probability_metric_policy": "per_fold_only_no_pooled_threshold_auc",
    }


def _store_rows_for_patients(store: CandidateStore, patient_ids: Sequence[str]) -> np.ndarray:
    selected = set(str(value) for value in patient_ids)
    pieces = [
        np.arange(record_slice.start, record_slice.stop, dtype=np.int64)
        for (patient, _record), record_slice in zip(
            store.record_identities, store.candidates.record_slices
        )
        if patient in selected and record_slice.stop > record_slice.start
    ]
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)


def _readonly_indices(indices: np.ndarray) -> np.ndarray:
    view = np.asarray(indices).view()
    view.flags.writeable = False
    return view


def benchmark_formal_plan(
    store: CandidateStore,
    manifest: ValidatedFoldManifest,
    limits: ResourceLimits = ResourceLimits(),
) -> dict[str, object]:
    """Benchmark outer-at-a-time numeric index planning before any model starts."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        before = int(process.memory_info().rss)
    except (ImportError, OSError):
        process, before = None, None
    peak = before
    stop = threading.Event()
    sampler = None
    if process is not None:
        def sample() -> None:
            nonlocal peak
            while not stop.wait(0.001):
                current = int(process.memory_info().rss)
                peak = current if peak is None else max(peak, current)
        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
    started = time.perf_counter()
    max_live_rows = 0
    max_sampled_rows = 0
    try:
        for outer in manifest.payload["outer_folds"]:
            outer_train = _store_rows_for_patients(store, outer["training_patients"])
            outer_test = _store_rows_for_patients(store, outer["held_out_patients"])
            sampled_train = sample_store_training_indices(
                store, outer_train, random_state=int(outer["fold"])
            )
            max_sampled_rows = max(max_sampled_rows, sampled_train.size)
            for inner in outer["inner_folds"]:
                inner_train = _store_rows_for_patients(store, inner["training_patients"])
                inner_validation = _store_rows_for_patients(store, inner["held_out_patients"])
                max_live_rows = max(max_live_rows, sum(map(len, (
                    outer_train, outer_test, sampled_train, inner_train, inner_validation
                ))))
                del inner_train, inner_validation
            del outer_train, outer_test, sampled_train
    finally:
        stop.set()
        if sampler is not None:
            sampler.join(timeout=1.0)
    elapsed = time.perf_counter() - started
    after = int(process.memory_info().rss) if process is not None else None
    if peak is not None and after is not None:
        peak = max(peak, after)
    peak_delta = None if before is None or peak is None else max(0, peak - before)
    passed = bool(peak_delta is not None and
                  peak_delta <= limits.max_formal_plan_peak_rss_delta_bytes and
                  elapsed <= limits.max_formal_plan_seconds)
    return {
        "schema_version": "convnext1d_formal_plan_benchmark_v1",
        "candidate_rows": len(store.candidates),
        "seconds": elapsed,
        "sampled_peak_rss_delta_bytes": peak_delta,
        "rss_measurement_kind": "sampled_peak" if peak_delta is not None else "unavailable_fail_closed",
        "max_live_numeric_index_rows": max_live_rows,
        "max_sampled_training_rows": int(max_sampled_rows),
        "sampling_backend": "numeric_record_linear",
        "passed": passed,
    }


def _assert_formal_training_resource_gate(
    store: CandidateStore, resource_report: Mapping[str, object]
) -> None:
    reported_mmaps = resource_report.get("open_mmap_count")
    mmap_limit = (
        resource_report.get("limits", {}).get(
            "max_open_mmaps", ResourceLimits().max_open_mmaps
        )
        if isinstance(resource_report.get("limits", {}), Mapping)
        else ResourceLimits().max_open_mmaps
    )
    if (
        resource_report.get("passed") is not True
        or resource_report.get("training_step_completed") is not True
        or resource_report.get("rss_measurement_kind") != "sampled_peak"
        or reported_mmaps is None
        or int(reported_mmaps) != store.open_mmap_count
        or store.open_mmap_count > int(mmap_limit)
    ):
        raise RuntimeError("training resource gate failed; formal OOF was not started")


def preflight_formal_resource_gate(
    store: CandidateStore,
    manifest: ValidatedFoldManifest,
    resource_report: Mapping[str, object],
) -> dict[str, object]:
    """Validate training and numeric planning gates without starting an evaluator."""

    _assert_formal_training_resource_gate(store, resource_report)
    supplied_limits = resource_report.get("limits", {})
    if not isinstance(supplied_limits, Mapping):
        supplied_limits = {}
    defaults = ResourceLimits()
    plan_limits = ResourceLimits(
        max_formal_plan_peak_rss_delta_bytes=int(
            supplied_limits.get(
                "max_formal_plan_peak_rss_delta_bytes",
                defaults.max_formal_plan_peak_rss_delta_bytes,
            )
        ),
        max_formal_plan_seconds=float(
            supplied_limits.get("max_formal_plan_seconds", defaults.max_formal_plan_seconds)
        ),
    )
    report = benchmark_formal_plan(store, manifest, plan_limits)
    if report["passed"] is not True:
        raise RuntimeError("formal planning resource gate failed; no model was started")
    return report


def _run_formal_nested_oof_impl(
    *,
    store: CandidateStore,
    manifest: ValidatedFoldManifest,
    config: FormalEvaluationConfig = FormalEvaluationConfig(),
    resource_report: Mapping[str, object],
    fit_predict: FitPredict | None = None,
    output_dir: str | Path | None = None,
    outer_fold_ids: Sequence[int] | None = None,
    prevalidated_formal_plan_report: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Run fixed-epoch 5x4 nested OOF and score every outer held row once."""

    execution_source_snapshot = snapshot_execution_sources(
        _formal_execution_source_paths()
    )

    _assert_formal_training_resource_gate(store, resource_report)
    if store.provenance.manifest_sha256 != manifest.sha256:
        raise ValueError("candidate store and validated manifest fingerprints differ")
    if prevalidated_formal_plan_report is None:
        formal_plan_report = preflight_formal_resource_gate(
            store, manifest, resource_report
        )
    else:
        formal_plan_report = dict(prevalidated_formal_plan_report)
        if (formal_plan_report.get("passed") is not True
                or int(formal_plan_report.get("candidate_rows", -1)) != len(store.candidates)):
            raise RuntimeError("prevalidated formal planning resource gate is invalid")
    patient_names = tuple(sorted(set(store.record_patient_ids.values())))
    if set(patient_names) != set(manifest.payload["outer_assignment"]):
        raise ValueError("store patient universe differs from manifest")
    patient_code = {patient: index for index, patient in enumerate(patient_names)}
    record_patient_codes = np.asarray(
        [patient_code[patient] for patient, _record in store.record_identities],
        dtype=np.int32,
    )
    candidate_record_index = store.candidates.columns["record_index"]

    outer_count = int(manifest.payload["outer_folds_count"])
    inner_count = int(manifest.payload["inner_folds_count"])
    if outer_count != 5 or inner_count != 4:
        raise ValueError("formal evaluator requires the complete 5x4 manifest grid")
    dataset = store.dataset()

    def default_fit_predict(
        train_indices: np.ndarray,
        predict_indices: np.ndarray,
        context: Mapping[str, object],
    ) -> np.ndarray:
        seed = config.seed + int(context["outer_fold_id"]) * 10 + int(
            context.get("inner_fold_id", 9)
        )
        torch.manual_seed(seed)
        np.random.seed(seed)
        model_config = ConvNeXt1DConfig(
            channels=store.channels,
            sample_rate_hz=store.sample_rate_hz,
            history_seconds=store.history_seconds,
            local_seconds=store.local_seconds,
            width=config.model_width,
            depths=config.model_depths,
            kernel_size=config.model_kernel_size,
            expansion=config.model_expansion,
        )
        model = ConvNeXt1DConfirmation(model_config)
        sampled_train = sample_store_training_indices(
            store, train_indices, random_state=seed
        )
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            Subset(dataset, sampled_train),
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        model.train()
        for _epoch in range(config.epochs):
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model.forward_logits_sequence(
                    batch["signal"], batch["lead_mask"], batch["valid_mask"]
                )[:, -1]
                loss = F.binary_cross_entropy_with_logits(logits, batch["label"])
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("formal training produced non-finite loss")
                loss.backward()
                optimizer.step()
        model.eval()
        probabilities: list[np.ndarray] = []
        predict_loader = DataLoader(
            Subset(dataset, predict_indices),
            batch_size=config.batch_size,
            shuffle=False,
        )
        with torch.inference_mode():
            for batch in predict_loader:
                probabilities.append(
                    model(batch["signal"], batch["lead_mask"], batch["valid_mask"])
                    .cpu().numpy()
                )
        return np.concatenate(probabilities) if probabilities else np.empty(0, dtype=float)

    evaluator = fit_predict or default_fit_predict
    outer_results = []
    held_coverage = np.zeros(len(store.candidates), dtype=np.uint8)
    output_path = Path(output_dir) if output_dir is not None else None
    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)
    selected_outer_ids = tuple(range(outer_count)) if outer_fold_ids is None else tuple(outer_fold_ids)
    if not selected_outer_ids or any(value not in range(outer_count) for value in selected_outer_ids):
        raise ValueError("invalid selected outer fold IDs")
    expected_held_patients: set[str] = set()
    for outer_id in selected_outer_ids:
        manifest_outer = next(
            row for row in manifest.payload["outer_folds"]
            if int(row["fold"]) == outer_id
        )
        held_patient_ids = sorted(str(value) for value in manifest_outer["held_out_patients"])
        expected_held_patients.update(held_patient_ids)
        outer_train_patient_ids = np.asarray(
            [str(value) for value in manifest_outer["training_patients"]]
        )
        outer_train = _store_rows_for_patients(store, manifest_outer["training_patients"])
        outer_test = _store_rows_for_patients(store, manifest_outer["held_out_patients"])
        if len(manifest_outer["inner_folds"]) != inner_count:
            raise RuntimeError("incomplete inner fold grid")
        inner_probabilities = np.full(outer_train.size, np.nan, dtype=float)
        inner_fold_ids = np.full(outer_train.size, -1, dtype=np.int64)
        for inner in manifest_outer["inner_folds"]:
            inner_id = int(inner["fold"])
            inner_train = _store_rows_for_patients(store, inner["training_patients"])
            inner_validation = _store_rows_for_patients(store, inner["held_out_patients"])
            predicted = np.asarray(
                evaluator(
                    _readonly_indices(inner_train), _readonly_indices(inner_validation),
                    {"stage": "inner_oof", "outer_fold_id": outer_id,
                     "inner_fold_id": inner_id, "epochs": config.epochs},
                ),
                dtype=float,
            )
            if predicted.shape != (inner_validation.size,) or not np.isfinite(predicted).all():
                raise RuntimeError("inner evaluator returned invalid probability rows")
            positions = np.searchsorted(outer_train, inner_validation)
            if not np.array_equal(outer_train[positions], inner_validation):
                raise RuntimeError("inner validation row is outside outer train")
            for position, probability in zip(positions, predicted):
                if np.isfinite(inner_probabilities[position]):
                    raise RuntimeError("inner OOF row was scored more than once")
                inner_probabilities[position] = probability
                inner_fold_ids[position] = inner_id
            del inner_train, inner_validation, positions, predicted
        if not np.isfinite(inner_probabilities).all() or np.any(inner_fold_ids < 0):
            raise RuntimeError("inner OOF does not cover complete outer train rows")
        outer_train_record_index = np.asarray(candidate_record_index[outer_train])
        outer_train_patient_codes = record_patient_codes[outer_train_record_index]
        outer_train_patient_rows = np.asarray(
            [patient_names[int(code)] for code in outer_train_patient_codes]
        )
        threshold = FrozenThreshold.fit(
            probabilities=inner_probabilities,
            labels=store.labels[outer_train],
            validation_patient_ids=outer_train_patient_rows,
            inner_oof_patient_ids=outer_train_patient_rows,
            inner_fold_ids=inner_fold_ids,
            outer_train_patient_ids=outer_train_patient_ids,
            outer_fold_id=outer_id,
            manifest_sha256=manifest.sha256,
            validated_manifest=manifest,
        )
        held_probability = np.asarray(
            evaluator(
                _readonly_indices(outer_train), _readonly_indices(outer_test),
                {"stage": "outer_held", "outer_fold_id": outer_id,
                 "epochs": config.epochs, "threshold": threshold.value},
            ),
            dtype=float,
        )
        if held_probability.shape != (outer_test.size,) or not np.isfinite(
            held_probability
        ).all():
            raise RuntimeError("outer evaluator returned invalid probability rows")
        if np.any((held_probability < 0) | (held_probability > 1)):
            raise RuntimeError("outer evaluator probabilities are outside [0, 1]")
        if np.any(held_coverage[outer_test]):
            raise RuntimeError("outer held row was scored more than once")
        held_coverage[outer_test] = 1
        metrics = _evaluate_timeline_fold(
            store,
            held_patient_ids,
            outer_test,
            held_probability,
            threshold,
            config,
        )
        row = {
            "outer_fold_id": outer_id,
            "inner_folds_completed": inner_count,
            "inner_oof_rows": int(outer_train.size),
            "outer_train_rows": int(outer_train.size),
            "outer_held_rows": int(outer_test.size),
            "held_out_patient_ids": held_patient_ids,
            "threshold": asdict(threshold),
            "threshold_frozen": True,
            "threshold_patient_ids": sorted(outer_train_patient_ids.tolist()),
            "threshold_patient_hashes": list(threshold.inner_oof_patient_hashes),
            "resource_passed": True,
            **metrics,
        }
        outer_results.append(row)
        if output_path is not None:
            np.savez(
                output_path / f"outer_fold_{outer_id}_predictions.npz",
                candidate_indices=outer_test,
                probabilities=held_probability,
                labels=store.labels[outer_test],
            )
            provenance = {
                "outer_fold_id": outer_id,
                "manifest_sha256": manifest.sha256,
                "fixed_epochs": config.epochs,
                "threshold": asdict(threshold),
                "held_out_patient_ids": row["held_out_patient_ids"],
                "decision_time_semantics": metrics["decision_time_semantics"],
                "candidate_store_provenance": asdict(store.store_provenance),
            }
            (output_path / f"outer_fold_{outer_id}_provenance.json").write_text(
                json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    expected_coverage = np.zeros(len(store.candidates), dtype=np.uint8)
    for record_index, ((patient, _record), record_slice) in enumerate(zip(
        store.record_identities, store.candidates.record_slices
    )):
        if patient in expected_held_patients:
            expected_coverage[record_slice] = 1
    if not np.array_equal(held_coverage, expected_coverage):
        raise RuntimeError("outer held predictions do not cover every candidate exactly once")
    assert_execution_sources_unchanged(execution_source_snapshot)
    return {
        "schema_version": "formal_candidate_confirmation_oof_v2",
        "mode": "formal_nested_oof",
        "evidence_scope": "synthetic_or_unreviewed_formal_oof",
        "source_provenance": asdict(store.provenance),
        "candidate_store_provenance": asdict(store.store_provenance),
        "protocol": {
            "event_merge_semantics": config.event_merge_semantics,
            "alarm_config": asdict(config.alarm_config),
            "timeline_policy": "complete_window_axis_candidate_probabilities_zero_filled",
            "fixed_epochs": config.epochs,
            "outer_early_stopping": False,
        },
        "resource_report": dict(resource_report),
        "formal_plan_resource_report": formal_plan_report,
        "execution_source_sha256_at_start": execution_source_snapshot,
        "outer_folds": outer_results,
        "pooled_oof": (_pooled_oof_metrics(store, outer_results, config)
                       if len(selected_outer_ids) == outer_count else None),
        "acceptance": {
            "decision": "controlled_reject",
            "reason": "acceptance remains disabled pending real TUSZ train-only reviewed aggregation",
        },
    }


def run_formal_nested_oof(
    *,
    store: CandidateStore,
    manifest: ValidatedFoldManifest,
    config: FormalEvaluationConfig = FormalEvaluationConfig(),
    resource_report: Mapping[str, object],
    fit_predict: FitPredict | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    """Execute formal OOF, publishing file evidence atomically when requested."""

    if output_dir is None:
        return _run_formal_nested_oof_impl(
            store=store,
            manifest=manifest,
            config=config,
            resource_report=resource_report,
            fit_predict=fit_predict,
            output_dir=None,
        )
    target = Path(output_dir)
    if target.exists():
        raise FileExistsError("formal output target must not exist")
    target.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    staging = target.parent / f"{target.name}.staging-{run_id}"
    if staging.exists():
        raise FileExistsError("unique formal staging path unexpectedly exists")
    try:
        result = _run_formal_nested_oof_impl(
            store=store,
            manifest=manifest,
            config=config,
            resource_report=resource_report,
            fit_predict=fit_predict,
            output_dir=staging,
        )
        assert_execution_sources_unchanged(result["execution_source_sha256_at_start"])
        result["publication"] = {
            "status": "published_atomically",
            "run_id": run_id,
            "target": str(target),
        }
        (staging / "formal_result.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        files_sha256: dict[str, str] = {}
        for artifact in sorted(path for path in staging.rglob("*") if path.is_file()):
            relative = artifact.relative_to(staging).as_posix()
            files_sha256[relative] = _stream_file_sha256(artifact)[0]
        run_manifest = {
            "schema_version": "formal_candidate_confirmation_run_manifest_v1",
            "run_id": run_id,
            "config": asdict(config),
            "manifest_sha256": manifest.sha256,
            "candidate_store_provenance": asdict(store.store_provenance),
            "resource_report": dict(resource_report),
            "files_sha256": files_sha256,
            "runtime_versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
            },
        }
        run_manifest["execution_source_sha256_at_start"] = result[
            "execution_source_sha256_at_start"
        ]
        (staging / "run_manifest.json").write_text(
            json.dumps(run_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        assert_execution_sources_unchanged(result["execution_source_sha256_at_start"])
        os.replace(staging, target)
        return result
    except Exception as error:
        if staging.exists():
            failure = {
                "status": "FAILED",
                "run_id": run_id,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            try:
                (staging / "FAILED.json").write_text(
                    json.dumps(failure, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            except OSError:
                pass
        raise
