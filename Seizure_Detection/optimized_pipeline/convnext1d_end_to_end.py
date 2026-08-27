"""Pure strictly-causal ConvNeXt1D full-timeline detection.

This module deliberately has no candidate selector.  The network scores every
one-second decision point in each record, resets at record boundaries, and uses
only current/past Ceribell8 EEG.  The existing 80-dimensional XGBoost system is
represented only in the result schema as an external baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .convnext1d_confirmation import ConvNeXt1DConfig, ConvNeXt1DConfirmation


@dataclass(frozen=True)
class EndToEndConvNeXtConfig:
    channels: int = 8
    sample_rate_hz: int = 50
    history_seconds: int = 30
    local_seconds: tuple[int, int] = (2, 5)
    width: int = 24
    depths: tuple[int, ...] = (2, 2, 2)
    kernel_size: int = 7
    expansion: int = 4
    dropout: float = 0.0
    decision_seconds: int = 1
    chunk_seconds: int = 10

    def __post_init__(self) -> None:
        if self.decision_seconds != 1:
            raise ValueError("end-to-end decisions must use the shared one-second axis")
        if isinstance(self.chunk_seconds, bool) or self.chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive")
        # Reuse the already-tested architectural validation without sharing any
        # XGBoost candidate state.
        self.backbone_config

    @property
    def backbone_config(self) -> ConvNeXt1DConfig:
        return ConvNeXt1DConfig(
            channels=self.channels,
            sample_rate_hz=self.sample_rate_hz,
            history_seconds=self.history_seconds,
            local_seconds=self.local_seconds,
            width=self.width,
            depths=self.depths,
            kernel_size=self.kernel_size,
            expansion=self.expansion,
            dropout=self.dropout,
        )

    @property
    def decision_samples(self) -> int:
        return self.sample_rate_hz * self.decision_seconds

    @property
    def backbone_receptive_field_samples(self) -> int:
        return 1 + sum(
            depth * (self.kernel_size - 1) * (2**stage)
            for stage, depth in enumerate(self.depths)
        )

    @property
    def required_left_context_samples(self) -> int:
        # The history rolling mean operates after the causal ConvNeXt blocks.
        return (
            self.history_seconds * self.sample_rate_hz
            + self.backbone_receptive_field_samples
            - 2
        )


class CausalConvNeXt1DEndToEnd(nn.Module):
    """Fully-convolutional one-Hz detector with no candidate input."""

    def __init__(self, config: EndToEndConvNeXtConfig = EndToEndConvNeXtConfig()) -> None:
        super().__init__()
        self.config = config
        self.backbone = ConvNeXt1DConfirmation(config.backbone_config)

    @property
    def required_left_context_samples(self) -> int:
        return self.config.required_left_context_samples

    def decision_end_samples(
        self, sample_count: int, *, sample_offset: int = 0
    ) -> np.ndarray:
        if (
            isinstance(sample_count, bool)
            or isinstance(sample_offset, bool)
            or int(sample_count) < 0
            or int(sample_offset) < 0
        ):
            raise ValueError("sample_count and sample_offset must be nonnegative integers")
        sample_count = int(sample_count)
        sample_offset = int(sample_offset)
        stride = self.config.decision_samples
        first_end = ((sample_offset + stride - 1) // stride) * stride
        if first_end <= sample_offset:
            first_end += stride
        stop = sample_offset + sample_count
        if first_end > stop:
            return np.empty(0, dtype=np.int64)
        return np.arange(first_end, stop + 1, stride, dtype=np.int64)

    def forward_logits_sequence(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        return self.backbone.forward_logits_sequence(signal, lead_mask, valid_mask)

    def forward_logits_1hz(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
        *,
        sample_offset: int = 0,
    ) -> Tensor:
        sequence = self.forward_logits_sequence(signal, lead_mask, valid_mask)
        ends = self.decision_end_samples(signal.shape[-1], sample_offset=sample_offset)
        if ends.size == 0:
            return sequence[:, :0]
        local = torch.as_tensor(
            ends - int(sample_offset) - 1,
            dtype=torch.long,
            device=sequence.device,
        )
        return sequence.index_select(1, local)

    def forward(
        self,
        signal: Tensor,
        lead_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
        *,
        sample_offset: int = 0,
    ) -> Tensor:
        return torch.sigmoid(
            self.forward_logits_1hz(
                signal,
                lead_mask,
                valid_mask,
                sample_offset=sample_offset,
            )
        )


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _validate_recording(recording: np.ndarray, lead_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    signal = np.asarray(recording)
    mask = np.asarray(lead_mask, dtype=np.float32)
    if signal.ndim != 2 or signal.shape[0] != 8 or signal.shape[1] <= 0:
        raise ValueError("recording must have shape (8, positive samples)")
    if signal.dtype != np.float32:
        signal = np.asarray(signal, dtype=np.float32)
    if mask.shape != (8,) or not np.isfinite(mask).all() or not np.isin(mask, (0, 1)).all():
        raise ValueError("lead_mask must be a finite binary vector of length 8")
    if not bool(mask.any()):
        raise ValueError("recording must contain at least one active lead")
    active = mask.astype(bool)
    if not np.isfinite(signal[active]).all():
        raise ValueError("active recording samples must be finite")
    return signal, mask


def scan_record_dense(
    model: CausalConvNeXt1DEndToEnd,
    recording: np.ndarray,
    lead_mask: np.ndarray,
    *,
    chunk_seconds: int | None = None,
) -> np.ndarray:
    """Score every complete second of one independently reset record.

    Chunk overlap is left-only and covers the complete analytical receptive
    field.  Although multiple causal decisions are vectorised inside a chunk,
    changing any later sample cannot affect an earlier output.
    """

    signal, mask = _validate_recording(recording, lead_mask)
    seconds = model.config.chunk_seconds if chunk_seconds is None else chunk_seconds
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
        raise ValueError("chunk_seconds must be a positive integer")
    body_samples = seconds * model.config.sample_rate_hz
    total_samples = int(signal.shape[1])
    expected_decisions = total_samples // model.config.decision_samples
    device = _model_device(model)
    outputs: list[np.ndarray] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for body_start in range(0, total_samples, body_samples):
                body_stop = min(total_samples, body_start + body_samples)
                context_start = max(
                    0, body_start - model.required_left_context_samples
                )
                # Bounded copy prevents a source mmap from being invalidated
                # while Torch consumes this chunk.
                chunk = np.array(
                    signal[:, context_start:body_stop], dtype=np.float32, copy=True
                )
                chunk_tensor = torch.from_numpy(chunk[None]).to(device)
                mask_tensor = torch.from_numpy(mask[None]).to(device)
                logits = model.forward_logits_sequence(chunk_tensor, mask_tensor)
                ends = model.decision_end_samples(body_stop)
                ends = ends[(ends > body_start) & (ends <= body_stop)]
                if ends.size:
                    local = torch.as_tensor(
                        ends - context_start - 1,
                        dtype=torch.long,
                        device=device,
                    )
                    probabilities = torch.sigmoid(logits.index_select(1, local))[0]
                    outputs.append(
                        probabilities.detach().to("cpu", torch.float32).numpy().copy()
                    )
    finally:
        model.train(was_training)
    result = (
        np.concatenate(outputs).astype(np.float32, copy=False)
        if outputs
        else np.empty(0, dtype=np.float32)
    )
    if result.shape != (expected_decisions,) or not np.isfinite(result).all():
        raise RuntimeError("dense scan decision coverage is incomplete or nonfinite")
    return result


def scan_records_dense(
    model: CausalConvNeXt1DEndToEnd,
    recordings: Mapping[tuple[str, str], np.ndarray],
    lead_masks: Mapping[tuple[str, str], np.ndarray],
    record_order: Sequence[tuple[str, str]],
    *,
    chunk_seconds: int | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    if len(set(record_order)) != len(record_order):
        raise ValueError("record_order must not contain duplicates")
    result: dict[tuple[str, str], np.ndarray] = {}
    for key in record_order:
        if key not in recordings or key not in lead_masks:
            raise KeyError(f"record or lead mask is missing for {key!r}")
        result[key] = scan_record_dense(
            model,
            recordings[key],
            lead_masks[key],
            chunk_seconds=chunk_seconds,
        )
    return result


@dataclass(frozen=True)
class TimelineSamplingConfig:
    seed: int = 42
    max_positive_per_record: int = 16
    max_negative_per_record: int = 48
    background_negative_per_record: int = 2
    negative_to_positive_ratio: float = 3.0
    short_event_weight: float = 2.0
    medium_event_weight: float = 1.5

    def __post_init__(self) -> None:
        integer_fields = (
            self.max_positive_per_record,
            self.max_negative_per_record,
            self.background_negative_per_record,
        )
        if any(isinstance(value, bool) or value < 0 for value in integer_fields):
            raise ValueError("sampling caps must be nonnegative integers")
        if self.max_positive_per_record <= 0 or self.max_negative_per_record <= 0:
            raise ValueError("positive and negative sampling caps must be positive")
        if self.negative_to_positive_ratio < 0:
            raise ValueError("negative_to_positive_ratio must be nonnegative")
        if self.short_event_weight < 1 or self.medium_event_weight < 1:
            raise ValueError("event weights must be at least one")


@dataclass(frozen=True)
class TrainingSamplePlan:
    row_indices: np.ndarray
    sample_weights: np.ndarray
    provenance: tuple[str, ...]


FROZEN_TRAIN_TIMELINE_SCHEMA_SHA256 = (
    "5021493c578fdb702e81542be9002133de0a2ebfb4d347d7f11c82ced3fbdd81"
)
_FROZEN_TIMELINE_HASHES = {
    "labels.i8": "ad967d7eab16333b0a78575d7251bef92c1616104b4f062960b10b80ea23d5bf",
    "outer_fold.i8": "5f925f8356218561e36b17357422c7e67e08faf6976e2ba971889e587c0424fd",
    "patient_code.u16": "216a8137073a8a840b09f9e47b19182d7137387e31cdd3093ee97e0d67909815",
    "record_code.u16": "03ef3c8bd63dbb2d194678e5b47d6001cae8c784349214c9dde4ba65ef1d391c",
    "records.jsonl": "7c23839eb5a4a8e544fb7b9c86837468e83233372c70918c7644d4580dc6eaf5",
    "starts.f64": "e513dd2699d6ced4daee5240318f20ff47831e3425853beda72e70a97f54dda3",
}
_TIMELINE_DTYPES = {
    "labels.i8": np.dtype("i1"),
    "outer_fold.i8": np.dtype("i1"),
    "patient_code.u16": np.dtype("<u2"),
    "record_code.u16": np.dtype("<u2"),
    "starts.f64": np.dtype("<f8"),
}


def _stream_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_state(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return int(stat.st_size), int(stat.st_mtime_ns)


def _close_memmap(value: np.ndarray) -> None:
    mmap = getattr(value, "_mmap", None)
    if mmap is not None and not mmap.closed:
        mmap.close()


class TrainTimelineStore:
    """Authenticated one-second labels/identities without opening features.f32."""

    def __init__(
        self,
        root: Path,
        schema: Mapping[str, object],
        records: Sequence[Mapping[str, object]],
        arrays: Mapping[str, np.memmap],
        schema_sha256: str,
    ) -> None:
        self.root = root
        self.schema = dict(schema)
        self.records = tuple(dict(row) for row in records)
        self.labels = arrays["labels.i8"]
        self.outer_folds = arrays["outer_fold.i8"]
        self.patient_codes = arrays["patient_code.u16"]
        self.record_codes = arrays["record_code.u16"]
        self.starts = arrays["starts.f64"]
        self._arrays = tuple(arrays.values())
        self.schema_sha256 = schema_sha256
        self.rows = int(schema["rows"])
        self.features_accessed = False
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            for value in reversed(self._arrays):
                _close_memmap(value)
            self._closed = True

    def __enter__(self) -> "TrainTimelineStore":
        if self._closed:
            raise RuntimeError("timeline store is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def load_train_timeline_store(
    root: str | Path,
    *,
    expected_schema_sha256: str = FROZEN_TRAIN_TIMELINE_SCHEMA_SHA256,
    allow_non_frozen_test_store: bool = False,
) -> TrainTimelineStore:
    path = Path(root)
    schema_path = path / "schema.json"
    expected = _sha256_hex(expected_schema_sha256, "timeline schema")
    if not allow_non_frozen_test_store and expected != FROZEN_TRAIN_TIMELINE_SCHEMA_SHA256:
        raise ValueError("formal timeline store must use the frozen train schema")
    if not schema_path.is_file() or _stream_file_sha256(schema_path) != expected:
        raise ValueError("timeline schema fingerprint mismatch")
    try:
        schema = json.loads(schema_path.read_text("utf-8"))
    except (OSError, ValueError, TypeError) as error:
        raise ValueError("timeline schema JSON is invalid") from error
    if not isinstance(schema, dict):
        raise ValueError("timeline schema must be an object")
    if (
        schema.get("format_version") != 1
        or schema.get("scope") != "complete_official_train"
        or schema.get("source_binding") != "frozen_official_train"
        or schema.get("window_seconds") != 1.0
        or schema.get("feature_dim") != 80
    ):
        raise ValueError("timeline store is not the complete frozen train axis")
    rows = schema.get("rows")
    record_count = schema.get("records")
    if (
        isinstance(rows, bool)
        or not isinstance(rows, int)
        or rows <= 0
        or isinstance(record_count, bool)
        or not isinstance(record_count, int)
        or record_count <= 0
    ):
        raise ValueError("timeline row or record count is invalid")
    columns = schema.get("columns")
    hashes = schema.get("output_sha256")
    if not isinstance(columns, dict) or not isinstance(hashes, dict):
        raise ValueError("timeline column descriptors are missing")
    if not allow_non_frozen_test_store and any(
        hashes.get(name) != digest for name, digest in _FROZEN_TIMELINE_HASHES.items()
    ):
        raise ValueError("timeline store selected-column provenance mismatch")
    arrays: dict[str, np.memmap] = {}
    tracked: dict[Path, tuple[tuple[int, int], str]] = {}
    try:
        for name, dtype in _TIMELINE_DTYPES.items():
            descriptor = columns.get(name)
            if not isinstance(descriptor, dict):
                raise ValueError(f"timeline descriptor missing for {name}")
            if descriptor.get("dtype") != dtype.str or descriptor.get("shape") != [rows]:
                raise ValueError(f"timeline descriptor invalid for {name}")
            file_path = path / name
            if not file_path.is_file():
                raise ValueError(f"timeline column is missing: {name}")
            state = _file_state(file_path)
            digest = _stream_file_sha256(file_path)
            if hashes.get(name) != digest or state[0] != rows * dtype.itemsize:
                raise ValueError(f"timeline column fingerprint mismatch: {name}")
            value = np.memmap(file_path, dtype=dtype, mode="r", shape=(rows,))
            value.flags.writeable = False
            arrays[name] = value
            tracked[file_path] = (state, digest)
        records_path = path / "records.jsonl"
        records_state = _file_state(records_path)
        records_digest = _stream_file_sha256(records_path)
        if hashes.get("records.jsonl") != records_digest:
            raise ValueError("timeline record index fingerprint mismatch")
        records = []
        with records_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        if len(records) != record_count:
            raise ValueError("timeline record index count mismatch")
        cursor = 0
        patient_outer: dict[int, int] = {}
        for code, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError("timeline record row must be an object")
            start = int(record.get("row_start", -1))
            stop = int(record.get("row_stop", -1))
            windows = int(record.get("windows", -1))
            patient_code = int(record.get("patient_code", -1))
            outer_fold = int(record.get("outer_fold", -1))
            if (
                int(record.get("record_code", -1)) != code
                or start != cursor
                or stop <= start
                or stop - start != windows
                or float(record.get("duration_seconds", -1.0)) != float(windows)
                or not 0 <= outer_fold < 5
                or patient_code < 0
                or not str(record.get("patient_id", ""))
                or not str(record.get("record_id", ""))
                or not str(record.get("edf_relative_path", "")).startswith("train/")
            ):
                raise ValueError("timeline record boundary or identity is invalid")
            segment = slice(start, stop)
            if (
                not np.all(arrays["record_code.u16"][segment] == code)
                or not np.all(arrays["patient_code.u16"][segment] == patient_code)
                or not np.all(arrays["outer_fold.i8"][segment] == outer_fold)
                or not np.array_equal(
                    arrays["starts.f64"][segment],
                    np.arange(windows, dtype=np.float64),
                )
            ):
                raise ValueError("timeline record columns cross a record boundary")
            previous_outer = patient_outer.setdefault(patient_code, outer_fold)
            if previous_outer != outer_fold:
                raise ValueError("one patient spans multiple outer folds")
            cursor = stop
        if cursor != rows or not np.isin(arrays["labels.i8"], (0, 1)).all():
            raise ValueError("timeline coverage or labels are invalid")
        tracked[records_path] = (records_state, records_digest)
        for tracked_path, (state, digest) in tracked.items():
            if _file_state(tracked_path) != state or _stream_file_sha256(tracked_path) != digest:
                raise RuntimeError("timeline source changed during authentication")
        if _stream_file_sha256(schema_path) != expected:
            raise RuntimeError("timeline schema changed during authentication")
        return TrainTimelineStore(path, schema, records, arrays, expected)
    except BaseException:
        for value in reversed(tuple(arrays.values())):
            _close_memmap(value)
        raise


@dataclass(frozen=True)
class SingleOuterSamplePlan:
    outer_fold: int
    train_patient_codes: tuple[int, ...]
    held_patient_codes: tuple[int, ...]
    train_rows: int
    held_rows: int
    sample_plan: TrainingSamplePlan


def build_single_outer_sample_plan(
    store: TrainTimelineStore,
    *,
    outer_fold: int,
    config: TimelineSamplingConfig = TimelineSamplingConfig(),
) -> SingleOuterSamplePlan:
    if store._closed:
        raise RuntimeError("timeline store is closed")
    if isinstance(outer_fold, bool) or not 0 <= int(outer_fold) < 5:
        raise ValueError("outer_fold must be in 0..4")
    held_mask = np.asarray(store.outer_folds == int(outer_fold))
    held = set(np.unique(store.patient_codes[held_mask]).astype(int).tolist())
    all_patients = set(np.unique(store.patient_codes).astype(int).tolist())
    train = all_patients - held
    if not train or not held:
        raise ValueError("single outer fold has an empty train or held partition")
    sample_plan = build_training_sample_plan(
        store.labels,
        store.patient_codes,
        store.record_codes,
        store.outer_folds,
        train_patient_codes=train,
        held_patient_codes=held,
        config=config,
    )
    return SingleOuterSamplePlan(
        outer_fold=int(outer_fold),
        train_patient_codes=tuple(sorted(train)),
        held_patient_codes=tuple(sorted(held)),
        train_rows=int(np.count_nonzero(~held_mask)),
        held_rows=int(np.count_nonzero(held_mask)),
        sample_plan=sample_plan,
    )


def _positive_run_lengths(labels: np.ndarray) -> np.ndarray:
    lengths = np.zeros(labels.size, dtype=np.int32)
    index = 0
    while index < labels.size:
        if labels[index] == 0:
            index += 1
            continue
        stop = index + 1
        while stop < labels.size and labels[stop] == 1:
            stop += 1
        lengths[index:stop] = stop - index
        index = stop
    return lengths


def _readonly(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


def build_training_sample_plan(
    labels: np.ndarray,
    patient_codes: np.ndarray,
    record_codes: np.ndarray,
    outer_folds: np.ndarray,
    *,
    train_patient_codes: set[int],
    held_patient_codes: set[int],
    config: TimelineSamplingConfig = TimelineSamplingConfig(),
) -> TrainingSamplePlan:
    arrays = [
        np.asarray(labels),
        np.asarray(patient_codes),
        np.asarray(record_codes),
        np.asarray(outer_folds),
    ]
    if any(value.ndim != 1 for value in arrays) or len({value.size for value in arrays}) != 1:
        raise ValueError("timeline columns must be aligned one-dimensional arrays")
    if arrays[0].size == 0 or not np.isin(arrays[0], (0, 1)).all():
        raise ValueError("labels must be a nonempty binary timeline")
    if set(train_patient_codes) & set(held_patient_codes):
        raise ValueError("train and outer-held patient sets overlap")
    if not train_patient_codes:
        raise ValueError("train patient set must be nonempty")
    labels_i = arrays[0].astype(np.int8, copy=False)
    patient_i = arrays[1].astype(np.int64, copy=False)
    record_i = arrays[2].astype(np.int64, copy=False)
    outer_i = arrays[3].astype(np.int64, copy=False)
    if np.any(patient_i < 0) or np.any(record_i < 0) or np.any((outer_i < 0) | (outer_i > 4)):
        raise ValueError("patient, record, or outer-fold codes are invalid")
    eligible = np.isin(patient_i, np.fromiter(sorted(train_patient_codes), dtype=np.int64))
    if not eligible.any():
        raise ValueError("train patients contain no timeline rows")
    rng = np.random.default_rng(config.seed)
    eligible_rows = np.flatnonzero(eligible)
    eligible_record_codes = record_i[eligible_rows]
    boundary = np.flatnonzero(np.diff(eligible_record_codes) != 0) + 1
    record_groups = list(np.split(eligible_rows, boundary))
    record_groups = [record_groups[index] for index in rng.permutation(len(record_groups))]
    selected_rows: list[int] = []
    selected_weights: list[float] = []
    for positions in record_groups:
        if positions.size == 0:
            continue
        if np.any(np.diff(positions) != 1):
            raise ValueError("record timeline rows must be contiguous")
        if (
            np.unique(record_i[positions]).size != 1
            or np.unique(patient_i[positions]).size != 1
            or np.unique(outer_i[positions]).size != 1
        ):
            raise ValueError("one record crosses a patient or outer-fold boundary")
        local_labels = labels_i[positions]
        run_lengths = _positive_run_lengths(local_labels)
        local_positive = np.flatnonzero(local_labels == 1)
        if local_positive.size > config.max_positive_per_record:
            event_weight = np.where(
                run_lengths[local_positive] <= 10,
                config.short_event_weight,
                np.where(
                    run_lengths[local_positive] <= 30,
                    config.medium_event_weight,
                    1.0,
                ),
            ).astype(np.float64)
            event_weight /= event_weight.sum()
            local_positive = np.sort(
                rng.choice(
                    local_positive,
                    size=config.max_positive_per_record,
                    replace=False,
                    p=event_weight,
                )
            )
        desired_negative = max(
            config.background_negative_per_record,
            int(math.ceil(local_positive.size * config.negative_to_positive_ratio)),
        )
        desired_negative = min(config.max_negative_per_record, desired_negative)
        local_negative = np.flatnonzero(local_labels == 0)
        if local_negative.size > desired_negative:
            local_negative = np.sort(
                rng.choice(local_negative, size=desired_negative, replace=False)
            )
        for local in local_positive.tolist():
            length = int(run_lengths[local])
            weight = (
                config.short_event_weight
                if length <= 10
                else config.medium_event_weight if length <= 30 else 1.0
            )
            selected_rows.append(int(positions[local]))
            selected_weights.append(float(weight))
        for local in local_negative.tolist():
            selected_rows.append(int(positions[local]))
            selected_weights.append(1.0)
    if not selected_rows:
        raise ValueError("sampling produced no training rows")
    rows = np.asarray(selected_rows, dtype=np.int64)
    weights = np.asarray(selected_weights, dtype=np.float32)
    if np.any(np.isin(patient_i[rows], list(held_patient_codes))):
        raise RuntimeError("outer-held patient leaked into the training sample plan")
    return TrainingSamplePlan(
        row_indices=_readonly(rows),
        sample_weights=_readonly(weights),
        provenance=(
            "complete_one_second_timeline_labels",
            "patient_level_train_only",
            "record_bounded_sampling",
            f"deterministic_seed_{config.seed}",
        ),
    )


def _sha256_hex(value: str, field: str) -> str:
    normalized = str(value).lower()
    if len(normalized) != 64 or any(character not in "0123456789abcdef" for character in normalized):
        raise ValueError(f"{field} must be a complete SHA-256 digest")
    return normalized


@dataclass(frozen=True)
class FrozenEndToEndThreshold:
    value: float
    outer_fold: int
    inner_folds: tuple[int, ...]
    source_split: str
    provenance_sha256: str
    minimum_event_sensitivity: float
    selection_policy: str
    selected_metrics: Mapping[str, float]


def freeze_inner_oof_threshold(
    metric_rows: Sequence[Mapping[str, float]],
    *,
    outer_fold: int,
    inner_folds: Sequence[int],
    source_split: str,
    outer_held_accessed: bool,
    provenance_sha256: str,
    minimum_event_sensitivity: float,
) -> FrozenEndToEndThreshold:
    if source_split != "train":
        raise ValueError("threshold source must be TUSZ train only")
    if outer_held_accessed:
        raise ValueError("outer-held data cannot participate in threshold freezing")
    normalized_inner = tuple(sorted(int(value) for value in inner_folds))
    if normalized_inner != (0, 1, 2, 3) or len(tuple(inner_folds)) != 4:
        raise ValueError("threshold freezing requires complete four-inner OOF coverage")
    if isinstance(outer_fold, bool) or not 0 <= int(outer_fold) < 5:
        raise ValueError("outer_fold must be in 0..4")
    provenance = _sha256_hex(provenance_sha256, "threshold provenance")
    if not 0 <= minimum_event_sensitivity <= 1:
        raise ValueError("minimum_event_sensitivity must be in [0, 1]")
    eligible: list[dict[str, float]] = []
    for raw in metric_rows:
        try:
            row = {
                "threshold": float(raw["threshold"]),
                "event_sensitivity": float(raw["event_sensitivity"]),
                "false_alarms_per_hour": float(raw["false_alarms_per_hour"]),
                "duty_cycle": float(raw["duty_cycle"]),
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("inner-OOF threshold metric row is invalid") from error
        if not all(np.isfinite(list(row.values()))):
            raise ValueError("inner-OOF threshold metrics must be finite")
        if (
            not 0 <= row["threshold"] <= 1
            or not 0 <= row["event_sensitivity"] <= 1
            or row["false_alarms_per_hour"] < 0
            or not 0 <= row["duty_cycle"] <= 1
        ):
            raise ValueError("inner-OOF threshold metrics are outside valid ranges")
        if row["event_sensitivity"] >= minimum_event_sensitivity:
            eligible.append(row)
    if not eligible:
        raise ValueError("inner-OOF threshold gate has no sensitivity-feasible setting")
    selected = min(
        eligible,
        key=lambda row: (
            row["false_alarms_per_hour"],
            row["duty_cycle"],
            -row["threshold"],
        ),
    )
    return FrozenEndToEndThreshold(
        value=selected["threshold"],
        outer_fold=int(outer_fold),
        inner_folds=normalized_inner,
        source_split="train",
        provenance_sha256=provenance,
        minimum_event_sensitivity=float(minimum_event_sensitivity),
        selection_policy="sensitivity_feasible_then_min_fa_h_duty_then_max_threshold_v1",
        selected_metrics=dict(selected),
    )


def assess_end_to_end_acceptance(
    convnext_metrics: Mapping[str, float],
    xgb_baseline_metrics: Mapping[str, float],
    *,
    resource_passed: bool,
    threshold_frozen: bool,
) -> dict[str, object]:
    try:
        sensitivity = float(convnext_metrics["event_sensitivity"])
        false_alarms = float(convnext_metrics["false_alarms_per_hour"])
        baseline_sensitivity = float(xgb_baseline_metrics["event_sensitivity"])
        baseline_false_alarms = float(xgb_baseline_metrics["false_alarms_per_hour"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("acceptance metrics are incomplete") from error
    values = [sensitivity, false_alarms, baseline_sensitivity, baseline_false_alarms]
    if not all(np.isfinite(values)) or not (0 <= sensitivity <= 1 and 0 <= baseline_sensitivity <= 1):
        raise ValueError("acceptance metrics are nonfinite or outside valid ranges")
    if false_alarms < 0 or baseline_false_alarms < 0:
        raise ValueError("false alarms/hour cannot be negative")
    fa_limit = 0.8 * baseline_false_alarms
    sensitivity_passed = sensitivity >= baseline_sensitivity
    false_alarm_passed = false_alarms <= fa_limit
    passed = bool(
        resource_passed
        and threshold_frozen
        and sensitivity_passed
        and false_alarm_passed
    )
    return {
        "decision": "accept" if passed else "controlled_reject",
        "event_sensitivity_noninferiority_passed": bool(sensitivity_passed),
        "false_alarms_per_hour_reduction_20pct_passed": bool(false_alarm_passed),
        "resource_gate_passed": bool(resource_passed),
        "threshold_frozen_from_inner_oof": bool(threshold_frozen),
        "baseline_event_sensitivity": baseline_sensitivity,
        "observed_event_sensitivity": sensitivity,
        "baseline_false_alarms_per_hour": baseline_false_alarms,
        "maximum_false_alarms_per_hour": fa_limit,
        "observed_false_alarms_per_hour": false_alarms,
    }


def make_end_to_end_result(
    *,
    outer_fold: int,
    convnext_metrics: Mapping[str, object],
    xgb_baseline_metrics: Mapping[str, object],
    acceptance: Mapping[str, object],
    threshold: float,
    fold_manifest_sha256: str,
) -> dict[str, object]:
    if isinstance(outer_fold, bool) or not 0 <= int(outer_fold) < 5:
        raise ValueError("outer_fold must be in 0..4")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    manifest_sha = _sha256_hex(fold_manifest_sha256, "fold manifest")
    return {
        "schema_version": "unified_confirmation_result_v1",
        "scope": "pure_convnext1d_end_to_end_single_outer_v1",
        "promotable": False,
        "promotion_status": "single_fold_only_requires_complete_nested_oof",
        "outer_fold": int(outer_fold),
        "source_split": "train",
        "fold_manifest_sha256": manifest_sha,
        "candidate_policy": "none_full_timeline_dense_scan",
        "xgboost_role": "baseline_only_not_model_input_or_gate",
        "tcn_comparison_status": "not_accessed_parallel_boundary",
        "threshold": float(threshold),
        "convnext1d_metrics": dict(convnext_metrics),
        "xgboost_80d_baseline_metrics": dict(xgb_baseline_metrics),
        "acceptance": dict(acceptance),
    }


def _activation_upper_bound_bytes(
    model: CausalConvNeXt1DEndToEnd,
    sample_count: int,
    batch_size: int = 1,
) -> int:
    config = model.config
    blocks = sum(config.depths)
    # Conservative live-tensor envelope: input, stem/residuals, expanded
    # pointwise intermediates, three rolling branches, fused head, and logits.
    floats_per_sample = (
        config.channels
        + config.width * (6 + blocks * (4 + config.expansion))
        + 2
    )
    return int(batch_size * sample_count * floats_per_sample * 4)


def benchmark_dense_scan(
    model: CausalConvNeXt1DEndToEnd,
    *,
    seconds: int,
    chunk_seconds: int,
    max_parameters: int,
    max_activation_bytes: int,
) -> dict[str, object]:
    integer_values = (seconds, chunk_seconds, max_parameters, max_activation_bytes)
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in integer_values):
        raise ValueError("benchmark bounds must be positive integers")
    rng = np.random.default_rng(1234)
    recording = rng.normal(
        size=(model.config.channels, seconds * model.config.sample_rate_hz)
    ).astype(np.float32)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    max_chunk_samples = min(
        recording.shape[1],
        chunk_seconds * model.config.sample_rate_hz
        + model.required_left_context_samples,
    )
    activation_bytes = _activation_upper_bound_bytes(model, max_chunk_samples)
    started = time.perf_counter()
    probabilities = scan_record_dense(
        model,
        recording,
        np.ones(model.config.channels, dtype=np.float32),
        chunk_seconds=chunk_seconds,
    )
    elapsed = time.perf_counter() - started
    throughput = float(seconds / max(elapsed, np.finfo(float).tiny))
    passed = bool(
        parameter_count <= max_parameters
        and activation_bytes <= max_activation_bytes
        and probabilities.size == seconds
        and np.isfinite(probabilities).all()
        and np.isfinite(throughput)
        and throughput > 0
    )
    return {
        "schema_version": "convnext1d_end_to_end_dense_resource_v1",
        "candidate_gate_used": False,
        "future_dependency_samples": 0,
        "parameters": int(parameter_count),
        "parameter_bytes": int(parameter_count * 4),
        "activation_upper_bound_bytes": activation_bytes,
        "max_parameters": int(max_parameters),
        "max_activation_upper_bound_bytes": int(max_activation_bytes),
        "timeline_seconds": int(seconds),
        "decision_outputs": int(probabilities.size),
        "elapsed_seconds": float(elapsed),
        "timeline_seconds_per_second": throughput,
        "passed": passed,
        "model_config": asdict(model.config),
        "model_state_sha256": hashlib.sha256(
            b"".join(
                value.detach().to("cpu").contiguous().numpy().tobytes()
                for _name, value in sorted(model.state_dict().items())
            )
        ).hexdigest(),
    }


__all__ = [
    "CausalConvNeXt1DEndToEnd",
    "EndToEndConvNeXtConfig",
    "FrozenEndToEndThreshold",
    "SingleOuterSamplePlan",
    "TimelineSamplingConfig",
    "TrainTimelineStore",
    "TrainingSamplePlan",
    "assess_end_to_end_acceptance",
    "benchmark_dense_scan",
    "build_single_outer_sample_plan",
    "build_training_sample_plan",
    "freeze_inner_oof_threshold",
    "load_train_timeline_store",
    "make_end_to_end_result",
    "scan_record_dense",
    "scan_records_dense",
]
